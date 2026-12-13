"""ONNX export with a numerical parity check. A written file alone is not treated as success."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from roadvision.datasets.masks import read_rgb
from roadvision.evaluation.benchmark import stats
from roadvision.inference.onnx_backend import embed_spec
from roadvision.inference.predictor import Predictor


def export_onnx(ref: str, output: Path, samples: list[str], iterations: int = 50) -> dict:
    """Export the full wrapper (normalization and upsampling included) at its native input size."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "ONNX tools are not installed. Run: pip install onnx onnxruntime"
        ) from exc

    predictor = Predictor.load(ref, "cpu", half=False)
    model, spec = predictor.model, predictor.spec
    size = (spec.height, spec.width)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, *size),),
        str(output),
        input_names=["rgb_0_255"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )

    embed_spec(output, spec)

    rng = np.random.default_rng(0)
    frames = [read_rgb(s) for s in samples] or [rng.integers(0, 256, (*size, 3), dtype=np.uint8)]
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    max_diff, agree = 0.0, []
    for frame in frames:
        x = predictor.preprocess(frame, size)
        expected = predictor.forward(x).numpy()
        actual = session.run(None, {"rgb_0_255": x.numpy()})[0]
        max_diff = max(max_diff, float(np.abs(expected - actual).max()))
        agree.append(float((expected.argmax(1) == actual.argmax(1)).mean()))

    def timed(fn) -> dict:
        for _ in range(5):
            fn()
        times = []
        for _ in range(iterations):
            t = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t) * 1e3)
        return stats(times)

    feed = {"rgb_0_255": x.numpy()}
    return {
        "checkpoint": str(ref),
        "onnx": str(output),
        "onnx_mb": output.stat().st_size / 1e6,
        "input_size": f"{size[1]}x{size[0]}",
        "parity_inputs": list(samples) or ["synthetic noise"],
        "max_abs_logit_difference": max_diff,
        "argmax_agreement": min(agree),
        "passed": min(agree) > 0.999 and max_diff < 1e-2,
        "cpu_forward_pytorch": timed(lambda: predictor.forward(x)),
        "cpu_forward_onnxruntime": timed(lambda: session.run(None, feed)),
    }
