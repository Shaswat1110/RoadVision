"""Lets `Predictor` run an exported ONNX file, so ONNX is a backend and not a second pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from roadvision.models.factory import ModelSpec

SPEC_KEY = "roadvision_spec"


def embed_spec(path: str | Path, spec: ModelSpec) -> None:
    """Store the ModelSpec in the file's metadata, so a lone .onnx file is self-describing."""
    import onnx

    model = onnx.load(str(path))
    onnx.helper.set_model_props(model, {SPEC_KEY: json.dumps(spec.to_dict())})
    onnx.save(model, str(path))


class OnnxSegmenter(nn.Module):
    """Same contract as `RoadSegmenter`: float RGB 0..255 in, logits at input size out.

    The graph is exported at one size, so `fixed_size` tells the predictor not to pick another.
    """

    fixed_size = True

    def __init__(self, path: str | Path, threads: int | None = None):
        super().__init__()
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("ONNX Runtime is not installed (pip install onnxruntime).") from exc
        if not Path(path).is_file():
            raise FileNotFoundError(f"No ONNX model at {path}. Run `export-onnx` first.")
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        meta = self.session.get_modelmeta().custom_metadata_map
        if SPEC_KEY not in meta:
            raise RuntimeError(f"{path} has no RoadVision metadata. Re-run `export-onnx`.")
        self.spec = ModelSpec.from_dict(json.loads(meta[SPEC_KEY]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(self.session.run(None, {"rgb_0_255": x.numpy()})[0])
