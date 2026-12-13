"""Read-only view of `outputs/`. Every metric the UI shows comes from a file written by the CLI."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from roadvision.api.errors import not_found
from roadvision.api.registry import REFERENCE, Registry
from roadvision.constants import CLASS_DESCRIPTIONS, CLASS_NAMES, hex_color
from roadvision.datasets.comma10k import mask_path_for
from roadvision.datasets.masks import ids_to_rgb, read_rgb, rgb_to_ids
from roadvision.evaluation.reports import collect

TITLES = {
    "segformer_b0": "SegFormer-B0",
    "deeplabv3plus": "DeepLabV3+",
    "segformer_b0_small": "SegFormer-B0 (trial, 1,000 images)",
    REFERENCE: "comma.ai U-Net (reference)",
}
ARCHITECTURES = {
    "segformer_b0": "SegFormer (transformer)",
    "deeplabv3plus": "DeepLabV3+ (CNN)",
    REFERENCE: "U-Net (CNN)",
}
SORTS = ("miou", "pixel_accuracy", "mean_entropy", "disagreement", *CLASS_NAMES)


@lru_cache(maxsize=64)
def _parse(path: str, stamp: int) -> dict | list:
    return json.loads(Path(path).read_text("utf-8"))


def load_json(path: Path):
    """Cached until the file changes, so re-running a CLI command shows up without a restart."""
    return _parse(str(path), path.stat().st_mtime_ns) if path.is_file() else None


class Artifacts:
    def __init__(self, root: Path, registry: Registry):
        self.root, self.registry = root, registry
        self.outputs, self.data = root / "outputs", root / "data/comma10k"
        self.analysis = root / "outputs/analysis"

    # -- evaluation --------------------------------------------------------------------------
    def evaluation(self) -> dict:
        checkpoints, onnx = self.registry.checkpoints(), self.registry.onnx()
        runs = {r["run"]: r for r in collect(self.outputs)} if self.outputs.is_dir() else {}
        cards = []
        for id in sorted({*runs, *checkpoints}, key=_order):
            folder, row = self.outputs / id, runs.get(id, {})
            val, test = (load_json(folder / f"eval_{s}/metrics.json") for s in ("val", "test"))
            spec = (val or test or {}).get("spec", {})
            name = spec.get("name", id)
            cards.append(
                {
                    "id": id,
                    "title": TITLES.get(id, id),
                    "architecture": ARCHITECTURES.get(name, name),
                    "encoder": spec.get("encoder", "unknown"),
                    "pretraining": spec.get("pretraining", "unknown"),
                    "parameters": (val or test or {}).get("parameters"),
                    "input_size": f"{spec['width']}x{spec['height']}" if spec else "unknown",
                    "weights_license": spec.get("weights_license", "unknown"),
                    "trained_here": bool(row.get("trained_here")),
                    "available": id in checkpoints,
                    "backends": ["pytorch"] * (id in checkpoints) + ["onnxruntime"] * (id in onnx),
                    "val": val,
                    "test": test,
                    "benchmarks": {
                        d: b
                        for d in ("cuda", "cpu")
                        if (b := load_json(folder / f"benchmark_{d}.json"))
                    },
                    "onnx": row.get("onnx"),
                }
            )
        comparisons = [load_json(p) for p in sorted(self.outputs.glob("*/compare_*.json"))]
        return {
            "classes": [
                {"id": i, "name": c, "color": hex_color(i), "description": CLASS_DESCRIPTIONS[i]}
                for i, c in enumerate(CLASS_NAMES)
            ],
            "models": cards,
            "comparisons": comparisons,
            "dataset": self.dataset(),
        }

    def dataset(self) -> dict:
        report = load_json(self.outputs / "data_validation.json") or {}
        split_dir = self.root / "splits/comma10k_v1"
        meta = load_json(split_dir / "split.json") or {}
        sizes = report.get("image_sizes") or {}
        return {
            "pairs": report.get("pair_count"),
            "devices": report.get("device_count"),
            "image_size": max(sizes, key=sizes.get) if sizes else None,
            "class_pixel_share": {
                c: v["pixel_fraction"] for c, v in report.get("classes", {}).items()
            },
            "splits": {s: len(self.split(s)) for s in ("train", "val", "test")},
            "split_strategy": meta.get("strategy"),
            "labelled_images_available": (self.data / "imgs").is_dir(),
        }

    def split(self, name: str) -> list[str]:
        path = self.root / f"splits/comma10k_v1/{name}.txt"
        return path.read_text("utf-8").split() if path.is_file() else []

    # -- validation images -------------------------------------------------------------------
    def val_images(self) -> dict[str, str]:
        """Stem -> relative path. Also the allow-list for every endpoint that takes a name."""
        return {Path(p).stem: p for p in self.split("val")}

    def labelled(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        rel = self.val_images().get(name)
        if rel is None or not (self.data / rel).is_file():
            raise not_found(f"Validation image '{name}'")
        mask = mask_path_for(rel)
        return read_rgb(self.data / rel), rgb_to_ids(read_rgb(self.data / mask), mask)

    def render(self, name: str, layer: str, model: str | None, width: int) -> np.ndarray:
        """`image`, `truth`, `prediction`, `errors` or `entropy`, at a display size."""
        rgb, truth = self.labelled(name)
        size = (width, round(rgb.shape[0] * width / rgb.shape[1]))
        if layer == "image":
            return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        if layer == "truth":
            return _blend(rgb, ids_to_rgb(truth), size)
        stored = self.analysis / "val" / str(model)
        if model not in ((self.errors() or {}).get("models") or {}):
            raise not_found(f"Stored predictions for '{model}'")
        if layer == "entropy":
            gray = read_rgb(stored / "entropy" / f"{name}.jpg")[..., 0]
            heat = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
            return cv2.resize(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), size)
        pred = read_rgb(stored / "pred" / f"{name}.png")[..., 0]
        if layer == "prediction":
            return _blend(rgb, ids_to_rgb(pred), size)
        out = (0.4 * rgb).astype(np.uint8)
        out[pred != truth] = (255, 170, 0)
        return cv2.resize(out, size, interpolation=cv2.INTER_AREA)

    def errors(self) -> dict | None:
        return load_json(self.analysis / "val/errors.json")

    def robustness(self) -> dict | None:
        return load_json(self.analysis / "robustness.json")

    def profile(self) -> dict | None:
        return load_json(self.analysis / "profile.json")

    def error_images(
        self, model: str, sort: str, descending: bool, low: float, high: float, has: str | None
    ) -> list[dict]:
        rows = (load_json(self.analysis / "val/images.json") or {}).get(model)
        if rows is None:
            raise not_found(f"An error analysis for '{model}'")

        def value(row):
            return row["iou"][sort] if sort in CLASS_NAMES else row[sort]

        kept = [
            r
            for r in rows
            if (v := value(r)) is not None
            and low <= v <= high
            and (has is None or r["truth_share"][has] > 0)
        ]
        return sorted(kept, key=value, reverse=descending)


def _blend(rgb: np.ndarray, color: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    blended = cv2.addWeighted(rgb, 0.45, color, 0.55, 0)
    return cv2.resize(blended, size, interpolation=cv2.INTER_AREA)


def _order(id: str) -> tuple[int, str]:
    known = list(TITLES)
    return (known.index(id) if id in known else len(known), id)
