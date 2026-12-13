"""Which models exist, which backends can run them, and a small cache of loaded ones."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path

import torch

from roadvision.api.errors import ApiError
from roadvision.inference.predictor import Prediction, Predictor
from roadvision.models import CheckpointError
from roadvision.models.checkpoints import available_checkpoints, available_onnx

BACKENDS = ("pytorch", "onnxruntime")
REFERENCE = "comma10k-segnet"

# One prediction at a time, process-wide. Frames of a running video job and a single image then
# interleave, and neither one's latency includes the other's GPU work. Re-entrant for warm-up.
_INFERENCE = threading.RLock()


class SharedPredictor(Predictor):
    """The normal predictor, made safe to call from several threads."""

    load_ms = 0.0

    def predict(self, *args, **kwargs) -> Prediction:
        with _INFERENCE:
            return super().predict(*args, **kwargs)

    def predict_warm(self, rgb, scale: float = 1.0, entropy: bool = False) -> Prediction:
        """Latency without first-call setup: the first run at each input size is discarded."""
        size = self.input_size(*rgb.shape[:2], scale)
        warmed = self.__dict__.setdefault("_warmed", set())
        with _INFERENCE:
            if size not in warmed:
                self.predict(rgb, scale)
                warmed.add(size)
            return self.predict(rgb, scale, entropy)


class Registry:
    def __init__(self, root: Path, device: str = "auto", capacity: int = 3):
        self.root, self.device, self.capacity = root, device, capacity
        self._loaded: OrderedDict[tuple[str, str, str], SharedPredictor] = OrderedDict()
        self._lock = threading.Lock()

    def checkpoints(self) -> dict[str, str]:
        """Model ID -> checkpoint. Scanned on each call, so a new run appears without a restart."""
        found = available_checkpoints(self.root)
        return {(REFERENCE if k.startswith("comma.ai") else k): v for k, v in found.items()}

    def onnx(self) -> dict[str, str]:
        return available_onnx(self.root)

    def devices(self) -> list[str]:
        available = ["cuda"] if torch.cuda.is_available() else []
        available += ["mps"] if torch.backends.mps.is_available() else []
        if self.device != "auto":
            return [self.device]
        return [*available, "cpu"]

    def loaded(self) -> list[dict]:
        with self._lock:
            return [
                {"model": m, "backend": b, "device": d, "load_ms": p.load_ms}
                for (m, b, d), p in self._loaded.items()
            ]

    def get(self, model: str, backend: str = "pytorch", device: str = "auto") -> SharedPredictor:
        source = (self.onnx() if backend == "onnxruntime" else self.checkpoints()).get(model)
        if source is None:
            known = model in self.checkpoints()
            text = (
                f"'{model}' has no verified ONNX export. Run `python -m roadvision export-onnx`."
                if known
                else f"There is no model called '{model}'."
            )
            raise ApiError(404, "model_unavailable", text)
        if device == "auto":
            device = "cpu" if backend == "onnxruntime" else self.devices()[0]
        if device not in self.devices() or (backend == "onnxruntime" and device != "cpu"):
            raise ApiError(422, "device_unavailable", f"{backend} cannot run on '{device}' here.")
        key = (model, backend, device)
        with self._lock:  # two requests for the same model load it once
            if key not in self._loaded:
                started = time.perf_counter()
                try:
                    predictor = SharedPredictor.load(source, device)
                except (CheckpointError, RuntimeError, OSError) as exc:
                    raise ApiError(503, "model_load_failed", str(exc)) from exc
                predictor.name = model
                predictor.load_ms = (time.perf_counter() - started) * 1e3
                self._loaded[key] = predictor
            self._loaded.move_to_end(key)
            while len(self._loaded) > self.capacity:
                self._loaded.popitem(last=False)
            return self._loaded[key]
