"""Measured latency. Numbers describe this machine only and are not comparable to paper FPS."""

from __future__ import annotations

import time

import numpy as np
import torch

from roadvision.device import environment, sync
from roadvision.inference.predictor import Predictor
from roadvision.models.checkpoints import checkpoint_file


def stats(samples: list[float]) -> dict:
    a = np.asarray(samples)
    return {
        "mean_ms": float(a.mean()),
        "median_ms": float(np.median(a)),
        "p95_ms": float(np.percentile(a, 95)),
    }


def benchmark(
    predictor: Predictor,
    ref: str,
    source_size: tuple[int, int] = (874, 1164),
    warmup: int = 20,
    iterations: int = 200,
    batch_sizes: tuple[int, ...] = (1,),
) -> dict:
    """Stage latency for single frames, plus forward-only throughput at each batch size.

    Frames are random noise: timing does not depend on content for these fixed-graph models.
    Decode, rendering and encode are excluded; `infer-video` reports the full pipeline rate.
    """
    h, w = source_size
    rgb = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)
    stages: dict[str, list[float]] = {}
    for i in range(warmup + iterations):
        p = predictor.predict(rgb)
        if i >= warmup:
            for k, v in p.ms.items():
                stages.setdefault(k, []).append(v)
    size = predictor.input_size(h, w)
    forward = []
    for b in batch_sizes:
        x = predictor.preprocess(rgb, size).expand(b, -1, -1, -1).contiguous()
        times = []
        for i in range(warmup + iterations):
            sync(predictor.device)
            t = time.perf_counter()
            predictor.forward(x)
            sync(predictor.device)
            if i >= warmup:
                times.append((time.perf_counter() - t) * 1e3)
        rate = b * 1e3 / float(np.mean(times))
        forward.append({"batch_size": b, **stats(times), "images_per_s": rate})
    latency = {k: stats(v) for k, v in stages.items()}
    state = predictor.model.state_dict().values()
    return {
        "model": predictor.name,
        "parameters": sum(p.numel() for p in predictor.model.parameters()),
        "checkpoint_mb": checkpoint_file(ref).stat().st_size / 1e6,
        "weights_mb": sum(t.numel() * t.element_size() for t in state) / 1e6,
        "source_size": f"{w}x{h}",
        "input_size": f"{size[1]}x{size[0]}",
        "precision": predictor.precision,
        "warmup": warmup,
        "iterations": iterations,
        "latency": latency,
        "fps_end_to_end": 1e3 / latency["total"]["mean_ms"],
        "forward": forward,
        "cpu_threads": torch.get_num_threads(),
        "environment": environment(predictor.device),
    }
