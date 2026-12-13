"""Where does inference time go? Sweeps one setting at a time around the native configuration.

Follows the benchmark's rules: synchronized clocks, warm-up discarded, one session. Laptop timings
drift with temperature, so every configuration is visited once per round, the order is reversed
every other round, and the median round is reported.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from roadvision.datasets.masks import read_rgb
from roadvision.device import environment, sync
from roadvision.inference.predictor import Predictor

ROUNDS = 3
SCALES = (0.75, 1.0, 1.5, 2.0)
BATCHES = (1, 2, 4, 8, 16)
PRECISIONS = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}
MB = 2**20

_COLD = """
import json, sys, time
t0 = time.perf_counter()
import numpy as np
from roadvision.inference.predictor import Predictor
t1 = time.perf_counter()
p = Predictor.load(sys.argv[1], sys.argv[2])
t2 = time.perf_counter()
rgb = np.random.default_rng(0).integers(0, 256, (874, 1164, 3), dtype=np.uint8)
times = []
for _ in range(20):
    t = time.perf_counter(); p.predict(rgb); times.append((time.perf_counter() - t) * 1e3)
print(json.dumps({"import_ms": (t1 - t0) * 1e3, "load_ms": (t2 - t1) * 1e3,
                  "first_ms": times[0], "warm_ms": sum(times[-10:]) / 10}))
"""


def cold_start(ref: str, device: str, repeats: int = ROUNDS) -> dict:
    """Each repeat is a fresh process, because CUDA and kernel caches live as long as one."""
    runs = []
    for _ in range(repeats):
        out = subprocess.run(
            [sys.executable, "-c", _COLD, str(ref), device],
            capture_output=True,
            text=True,
            check=True,
        )
        runs.append(json.loads(out.stdout.strip().splitlines()[-1]))
    return {k: float(np.median([r[k] for r in runs])) for k in runs[0]}


def _timed(fn: Callable[[], object], device, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iterations):
        sync(device)
        t = time.perf_counter()
        fn()
        sync(device)
        times.append((time.perf_counter() - t) * 1e3)
    return float(np.mean(times))


def _median_of_rounds(tasks: dict[str, Callable[[], float]]) -> dict[str, float]:
    samples: dict[str, list[float]] = {k: [] for k in tasks}
    for r in range(ROUNDS):
        for k in list(tasks)[:: 1 if r % 2 == 0 else -1]:
            samples[k].append(tasks[k]())
    return {k: float(np.median(v)) for k, v in samples.items()}


def profile_gpu(predictors: list[Predictor], images: list[Path]) -> dict:
    """Resolution, precision and batch size on the GPU, with peak allocated memory."""
    device = predictors[0].device
    rgb = np.random.default_rng(0).integers(0, 256, (874, 1164, 3), dtype=np.uint8)
    native = {p.name: p.dtype for p in predictors}
    tasks, peak = {}, {}

    def job(key: str, p: Predictor, dtype, call: Callable[[], object]):
        def run() -> float:
            p.dtype = dtype
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            ms = _timed(call, device, 10, 60)
            peak[key] = torch.cuda.max_memory_allocated(device) / MB
            p.dtype = native[p.name]
            return ms

        tasks[key] = run

    for p in predictors:
        dtype, size = native[p.name], p.input_size(874, 1164)
        for s in SCALES:
            job(f"{p.name}|scale|{s}", p, dtype, lambda p=p, s=s: p.predict(rgb, s))
        x = p.preprocess(rgb, size)
        for name, d in PRECISIONS.items():
            job(f"{p.name}|precision|{name}", p, d, lambda p=p, x=x: p.forward(x))
        for b in BATCHES:
            xb = x.expand(b, -1, -1, -1).contiguous()
            job(f"{p.name}|batch|{b}", p, dtype, lambda p=p, x=xb: p.forward(x))
    ms = _median_of_rounds(tasks)

    out = {}
    for p in predictors:
        agreement = _precision_agreement(p, images)
        weights = sum(t.numel() * t.element_size() for t in p.model.state_dict().values()) / MB
        n = p.name

        def row(kind, value, n=n, **extra):
            key = f"{n}|{kind}|{value}"
            return {"ms": ms[key], "peak_memory_mb": peak[key], **extra}

        out[n] = {
            "weights_mb": weights,
            "resolution": [
                {
                    "scale": s,
                    "input_size": "{1}x{0}".format(*p.input_size(874, 1164, s)),
                    **row("scale", s),
                }
                for s in SCALES
            ],
            "precision": [
                {"precision": d, "argmax_agreement_with_fp32": agreement[d], **row("precision", d)}
                for d in PRECISIONS
            ],
            "batch": [
                {
                    "batch_size": b,
                    **row("batch", b),
                    "images_per_s": b * 1e3 / ms[f"{n}|batch|{b}"],
                }
                for b in BATCHES
            ],
        }
    return out


def _precision_agreement(p: Predictor, images: list[Path]) -> dict[str, float]:
    native, same = p.dtype, {d: 0 for d in PRECISIONS}
    total = 0
    for path in images:
        rgb = read_rgb(path)
        ids = {}
        for name, dtype in PRECISIONS.items():
            p.dtype = dtype
            ids[name] = p.predict(rgb).class_ids
        for name in PRECISIONS:
            same[name] += int((ids[name] == ids["fp32"]).sum())
        total += ids["fp32"].size
    p.dtype = native
    return {d: c / total for d, c in same.items()}


def profile_cpu(checkpoints: dict[str, str], onnx: dict[str, str], threads: tuple[int, ...]):
    """Same forward pass in PyTorch and ONNX Runtime at several thread counts."""
    from roadvision.inference.onnx_backend import OnnxSegmenter

    rgb = np.random.default_rng(0).integers(0, 256, (874, 1164, 3), dtype=np.uint8)
    tasks, default_threads = {}, torch.get_num_threads()
    cpu = torch.device("cpu")
    for name, ref in checkpoints.items():
        p = Predictor.load(ref, "cpu")
        x = p.preprocess(rgb, p.input_size(874, 1164))
        last = p.preprocess(rgb, p.input_size(874, 1164)).to(memory_format=torch.channels_last)
        for t in threads:

            def torch_run(p=p, x=x, t=t) -> float:
                torch.set_num_threads(t)
                ms = _timed(lambda: p.forward(x), cpu, 3, 15)
                torch.set_num_threads(default_threads)
                return ms

            tasks[f"{name}|pytorch|{t}"] = torch_run
            if name in onnx:
                session = OnnxSegmenter(onnx[name], threads=t)

                def ort_run(session=session, x=x) -> float:
                    return _timed(lambda: session(x), cpu, 3, 15)

                tasks[f"{name}|onnxruntime|{t}"] = ort_run

        def channels_last(p=p, x=last) -> float:
            p.model.to(memory_format=torch.channels_last)
            ms = _timed(lambda: p.forward(x), cpu, 3, 15)
            p.model.to(memory_format=torch.contiguous_format)
            return ms

        tasks[f"{name}|pytorch channels-last|{default_threads}"] = channels_last
    ms = _median_of_rounds(tasks)
    out: dict[str, list[dict]] = {name: [] for name in checkpoints}
    for key, value in ms.items():
        name, runtime, t = key.split("|")
        out[name].append({"runtime": runtime, "threads": int(t), "forward_ms": value})
    return out


def profile(
    checkpoints: dict[str, str],
    onnx: dict[str, str],
    images: list[Path],
    threads: tuple[int, ...],
) -> dict:
    has_gpu = torch.cuda.is_available()
    result = {
        "method": (
            f"Median of {ROUNDS} alternating rounds in one session. 1164x874 frames. Resolution "
            "rows time the full predictor; precision, batch and CPU rows time the forward pass."
        ),
        "agreement_images": len(images),
        "cold_start": {
            device: {name: cold_start(ref, device) for name, ref in checkpoints.items()}
            for device in (["cuda"] if has_gpu else []) + ["cpu"]
        },
        "gpu": None,
        "cpu_threads_default": torch.get_num_threads(),
    }
    if has_gpu:
        predictors = []
        for name, ref in checkpoints.items():
            p = Predictor.load(ref, "cuda")
            p.name = name
            predictors.append(p)
        result["environment"] = environment(predictors[0].device)
        result["gpu"] = profile_gpu(predictors, images)
        del predictors
        gc.collect()
        torch.cuda.empty_cache()
    else:
        result["environment"] = environment(torch.device("cpu"))
    result["cpu"] = profile_cpu(checkpoints, onnx, threads)
    return result
