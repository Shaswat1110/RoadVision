"""The single inference path used by evaluation, image/video commands, benchmark and dashboard."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from roadvision.constants import NUM_CLASSES
from roadvision.device import amp_dtype, pick_device, sync
from roadvision.models import RoadSegmenter, load_model
from roadvision.models.checkpoints import checkpoint_file


@dataclass
class Prediction:
    class_ids: np.ndarray  # HxW uint8 at the source resolution
    confidence: np.ndarray  # HxW float32, max softmax probability (uncalibrated)
    entropy: np.ndarray | None  # HxW float32, normalized to 0..1
    input_size: tuple[int, int]  # (height, width) the network saw
    ms: dict[str, float]  # preprocess / forward / postprocess / total

    @property
    def mean_confidence(self) -> float:
        return float(self.confidence.mean())

    def class_fractions(self) -> np.ndarray:
        return np.bincount(self.class_ids.ravel(), minlength=NUM_CLASSES) / self.class_ids.size


def fit_input_size(src_h: int, src_w: int, budget_h: int, budget_w: int) -> tuple[int, int]:
    """Input size with the source's aspect ratio and about the same pixel count as training.

    Both models are fully convolutional or position-free, so a 16:9 clip can run at 16:9 instead of
    being squashed to the 4:3 training shape or padded with bars the model never saw.
    Sides are multiples of 32, the models' total stride.
    """
    area = budget_h * budget_w
    h = math.sqrt(area * src_h / src_w)
    w = area / h
    return max(32, round(h / 32) * 32), max(32, round(w / 32) * 32)


class Predictor:
    def __init__(self, model: RoadSegmenter, device="auto", half: bool = True, name: str = "model"):
        self.device = pick_device(device) if isinstance(device, str) else device
        self.model = model.to(self.device).eval()
        self.spec = model.spec
        self.name = name
        self.dtype = amp_dtype(self.device) if half else None

    @classmethod
    def load(cls, ref: str | Path, device="auto", half: bool = True) -> Predictor:
        path = checkpoint_file(ref)
        if path.suffix == ".onnx":
            from roadvision.inference.onnx_backend import OnnxSegmenter

            if device not in ("auto", "cpu"):
                raise RuntimeError("The ONNX Runtime backend runs on the CPU only.")
            return cls(OnnxSegmenter(path), "cpu", half=False, name=path.parent.name)
        name = path.parent.parent.name if path.suffix == ".pt" else path.parent.name
        return cls(load_model(ref), device, half, name=name or path.stem)

    @property
    def precision(self) -> str:
        return str(self.dtype or torch.float32).removeprefix("torch.")

    def input_size(self, src_h: int, src_w: int, scale: float = 1.0) -> tuple[int, int]:
        """`scale` multiplies each side of the checkpoint's native input (quality preset)."""
        if getattr(self.model, "fixed_size", False):
            return self.spec.height, self.spec.width
        return fit_input_size(
            src_h, src_w, round(self.spec.height * scale), round(self.spec.width * scale)
        )

    def preprocess(self, rgb: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
        interp = cv2.INTER_AREA if self.spec.resize == "area" else cv2.INTER_LINEAR
        small = cv2.resize(rgb, size[::-1], interpolation=interp)
        return torch.from_numpy(small).to(self.device).permute(2, 0, 1)[None].float()

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.device.type, self.dtype, enabled=self.dtype is not None):
            return self.model(x)

    @torch.inference_mode()
    def predict(self, rgb: np.ndarray, scale: float = 1.0, entropy: bool = False) -> Prediction:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"Expected an HxWx3 uint8 RGB image, got {rgb.shape} {rgb.dtype}")
        h, w = rgb.shape[:2]
        size = self.input_size(h, w, scale)

        t0 = time.perf_counter()
        x = self.preprocess(rgb, size)
        sync(self.device)
        t1 = time.perf_counter()
        logits = self.forward(x)
        sync(self.device)
        t2 = time.perf_counter()
        # float(): half-precision softmax would quantize confidence.
        logits = F.interpolate(logits.float(), (h, w), mode="bilinear", align_corners=False)
        probs = logits.softmax(1)[0]
        confidence, ids = probs.max(0)
        ent = None
        if entropy:
            ent = -(probs * probs.clamp_min(1e-9).log()).sum(0) / math.log(NUM_CLASSES)
            ent = ent.cpu().numpy()
        ids_np = ids.to(torch.uint8).cpu().numpy()
        conf_np = confidence.cpu().numpy()
        t3 = time.perf_counter()
        ms = {
            "preprocess": (t1 - t0) * 1e3,
            "forward": (t2 - t1) * 1e3,
            "postprocess": (t3 - t2) * 1e3,
            "total": (t3 - t0) * 1e3,
        }
        return Prediction(ids_np, conf_np, ent, size, ms)
