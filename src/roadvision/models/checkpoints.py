"""Checkpoint IO. Loads with weights_only=True, so a checkpoint file cannot execute code."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from roadvision.models import comma
from roadvision.models.factory import ModelSpec, RoadSegmenter, rebuild


class CheckpointError(RuntimeError):
    pass


def save_checkpoint(path: str | Path, model: RoadSegmenter, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"spec": model.spec.to_dict(), "model": model.net.state_dict(), **extra}, tmp)
    os.replace(tmp, path)  # atomic: an interrupted save cannot corrupt the previous checkpoint


def read_checkpoint(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"No checkpoint found at {path}")
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"{path} is not a readable RoadVision checkpoint: {exc}") from exc
    if not isinstance(data, dict) or not {"spec", "model"} <= data.keys():
        raise CheckpointError(f"{path} is not a RoadVision checkpoint")
    return data


def load_model(ref: str | Path) -> RoadSegmenter:
    """Load a RoadVision `.pt` file, or comma.ai's checkpoint from its directory or 'comma'."""
    path = comma.DEFAULT_DIR if str(ref) == "comma" else Path(ref)
    if path.is_dir() or str(ref) == "comma":
        if not (path / "model.safetensors").is_file():
            raise CheckpointError(
                f"No checkpoint found in {path}. Run `python -m roadvision fetch-demo-model`."
            )
        return comma.load(path).eval()
    data = read_checkpoint(path)
    model = rebuild(ModelSpec.from_dict(data["spec"]))
    model.net.load_state_dict(data["model"])
    return model.eval()


def checkpoint_file(ref: str | Path) -> Path:
    path = comma.DEFAULT_DIR if str(ref) == "comma" else Path(ref)
    return path / "model.safetensors" if path.is_dir() else path


def available_onnx(root: str | Path = ".") -> dict[str, str]:
    """Run name -> ONNX file, only for exports whose parity check passed."""
    found = {}
    for p in sorted(Path(root).glob("outputs/*/model.onnx")):
        report = p.with_suffix(".json")
        if report.is_file() and json.loads(report.read_text("utf-8")).get("passed"):
            found[p.parent.name] = str(p)
    return found


def available_checkpoints(root: str | Path = ".") -> dict[str, str]:
    """Display label -> reference, for checkpoints that really exist on disk."""
    root = Path(root)
    found: dict[str, str] = {}
    for p in sorted(root.glob("outputs/*/checkpoints/best.pt")):
        found[p.parent.parent.name] = str(p)
    reference = root / comma.DEFAULT_DIR
    if (reference / "model.safetensors").is_file():
        found["comma.ai reference U-Net"] = str(reference)
    return found
