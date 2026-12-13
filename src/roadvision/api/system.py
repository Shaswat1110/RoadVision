"""Measured hardware and software facts. Anything that cannot be read is null, never guessed."""

from __future__ import annotations

import platform
import shutil
import sys
from contextlib import suppress
from functools import cache
from importlib import metadata
from pathlib import Path

import psutil
import torch

import roadvision
from roadvision.api.service import AnalysisService

GB = 2**30
PACKAGES = (
    "torch",
    "torchvision",
    "transformers",
    "segmentation-models-pytorch",
    "onnxruntime",
    "opencv-python-headless",
    "numpy",
    "fastapi",
    "uvicorn",
    "pydantic",
    "gradio",
)


@cache
def cpu_name() -> str:
    """`platform.processor()` names only the family on Windows; the registry has the model."""
    if sys.platform == "win32":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with suppress(OSError), winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    with suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def gpu_info() -> dict | None:
    if not torch.cuda.is_available():
        return None
    properties = torch.cuda.get_device_properties(0)
    info = {
        "name": torch.cuda.get_device_name(0),
        "memory_total_gb": properties.total_memory / GB,
        "app_allocated_gb": torch.cuda.memory_allocated(0) / GB,
        "app_reserved_gb": torch.cuda.memory_reserved(0) / GB,
        "cuda": torch.version.cuda,
        "bf16": torch.cuda.is_bf16_supported(),
        "memory_used_gb": None,
        "utilization_percent": None,
        "temperature_c": None,
        "driver": None,
    }
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info |= {
                "memory_used_gb": pynvml.nvmlDeviceGetMemoryInfo(handle).used / GB,
                "utilization_percent": pynvml.nvmlDeviceGetUtilizationRates(handle).gpu,
                "temperature_c": pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU
                ),
                "driver": pynvml.nvmlSystemGetDriverVersion(),
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # no NVML, or a driver without one of the counters
        pass
    return info


def versions() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def system_info(service: AnalysisService) -> dict:
    memory, settings = psutil.virtual_memory(), service.settings
    checkpoints, onnx = service.registry.checkpoints(), service.registry.onnx()
    devices = service.registry.devices()
    stored = sum(f.stat().st_size for f in service.storage.files.rglob("*") if f.is_file())
    has_ort = "onnxruntime" in versions()
    return {
        "version": roadvision.__version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": {
            "name": cpu_name(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(),
            "utilization_percent": psutil.cpu_percent(interval=0.1),
            "torch_threads": torch.get_num_threads(),
        },
        "memory": {
            "total_gb": memory.total / GB,
            "used_gb": (memory.total - memory.available) / GB,
            "app_gb": psutil.Process().memory_info().rss / GB,
        },
        "gpu": gpu_info(),
        "storage": {
            "results_gb": stored / GB,
            "free_gb": shutil.disk_usage(service.storage.files).free / GB,
            "schema_version": service.db.version(),
        },
        "devices": devices,
        "backends": [
            {"id": "pytorch", "available": True, "devices": devices},
            {"id": "onnxruntime", "available": has_ort, "devices": ["cpu"]},
        ],
        "models": [
            {
                "id": id,
                "checkpoint_mb": _checkpoint_size(Path(path)) / 1e6,
                "onnx": id in onnx,
            }
            for id, path in checkpoints.items()
        ],
        "loaded_models": service.registry.loaded(),
        "packages": versions(),
        "limits": {
            "max_image_mb": settings.max_image_mb,
            "max_video_mb": settings.max_video_mb,
            "max_image_megapixels": settings.max_image_megapixels,
            "max_video_seconds": settings.max_video_seconds,
            "max_queued_jobs": settings.max_queued_jobs,
        },
        "jobs": {s: service.db.count(s) for s in ("queued", "running", "completed", "failed")},
    }


def _checkpoint_size(path: Path) -> int:
    return (path / "model.safetensors" if path.is_dir() else path).stat().st_size


def health(service: AnalysisService) -> dict:
    checks = {}
    try:
        checks["database"] = f"ok (schema {service.db.version()})"
    except Exception as exc:
        checks["database"] = f"error: {exc}"
    try:
        probe = service.storage.files / ".write-test"
        probe.write_bytes(b"")
        probe.unlink()
        checks["storage"] = "ok"
    except OSError as exc:
        checks["storage"] = f"error: {exc}"
    count = len(service.registry.checkpoints())
    checks["models"] = f"ok ({count} available)" if count else "error: no checkpoint found"
    worker = service.jobs.alive
    checks["job_worker"] = "ok" if worker else "error: the job thread is not running"
    ok = all(v.startswith("ok") for v in checks.values())
    return {"status": "ok" if ok else "degraded", "checks": checks}
