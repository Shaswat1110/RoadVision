"""Evaluate a checkpoint at native image resolution and write every artifact the README cites."""

from __future__ import annotations

import csv
import json
import random
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from roadvision.constants import CLASS_NAMES, NUM_CLASSES
from roadvision.datasets.comma10k import Comma10kDataset, parse_name
from roadvision.datasets.masks import ids_to_rgb, write_rgb
from roadvision.device import environment
from roadvision.evaluation import metrics
from roadvision.inference.predictor import Predictor
from roadvision.visualization import plots
from roadvision.visualization.overlays import overlay

# Mean luma below this counts as low light. A brightness proxy, not a verified night label.
LOW_LIGHT_LUMA = 50


def _prefetch(dataset: Comma10kDataset, threads: int = 6, window: int = 16) -> Iterator:
    """Decode ahead in order, holding at most `window` images in memory."""
    with ThreadPoolExecutor(threads) as pool:
        pending = deque()
        for i in range(len(dataset)):
            pending.append(pool.submit(dataset.load_raw, i))
            if len(pending) >= window:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _panel(dataset: Comma10kDataset, predictor: Predictor, index: int, caption: str) -> np.ndarray:
    rgb, truth = dataset.load_raw(index)
    p = predictor.predict(rgb)
    error = (0.35 * rgb).astype(np.uint8)
    error[p.class_ids != truth] = (255, 170, 0)
    w = 480
    h = round(rgb.shape[0] * w / rgb.shape[1])
    tiles = [rgb, ids_to_rgb(truth), overlay(rgb, p.class_ids, 0.55), error]
    row = np.concatenate([cv2.resize(t, (w, h), interpolation=cv2.INTER_AREA) for t in tiles], 1)
    bar = np.full((34, row.shape[1], 3), 20, np.uint8)
    for k, text in enumerate([caption, "ground truth", "prediction", "errors (orange)"]):
        origin = (k * w + 8, 23)
        cv2.putText(
            bar, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA
        )
    return np.concatenate([bar, row], 0)


def evaluate(
    predictor: Predictor,
    root: str | Path,
    images: list[str],
    split_meta: dict,
    split_name: str,
    out_dir: str | Path,
    gallery: int = 6,
) -> dict:
    if not images:
        raise ValueError(f"The '{split_name}' split is empty.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = Comma10kDataset(root, images)
    per_image = np.zeros((len(images), NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    luma = np.zeros(len(images))
    calibration = metrics.Calibration()
    bar = tqdm(_prefetch(dataset), total=len(images), desc=f"evaluate {split_name}", mininterval=5)
    for i, (rgb, truth) in enumerate(bar):
        p = predictor.predict(rgb)
        pred, target = torch.from_numpy(p.class_ids), torch.from_numpy(truth)
        per_image[i] = metrics.confusion_matrix(pred, target).numpy()
        calibration.update(torch.from_numpy(p.confidence), pred == target)
        luma[i] = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).mean()

    names = [parse_name(i) for i in images]
    devices = [n.device if n else image for n, image in zip(names, images, strict=True)]
    cm = per_image.sum(0)
    result = {
        "model": predictor.name,
        "spec": predictor.spec.to_dict(),
        "parameters": sum(p.numel() for p in predictor.model.parameters()),
        "split": split_name,
        "split_strategy": split_meta["strategy"],
        "split_fingerprint": split_meta["dataset_fingerprint_sha256"],
        "images": len(images),
        "devices": len(set(devices)),
        "resolution": "native image resolution",
        "precision": predictor.precision,
        "environment": environment(predictor.device),
        **metrics.summarize(cm),
        "bootstrap_95ci": metrics.bootstrap_ci(per_image, devices),
        "calibration": calibration.result(),
        "slices": {},
    }
    dark = luma < LOW_LIGHT_LUMA
    # comma's README validates on names ending in "9.png". A model trained under that convention has
    # seen the other names, so a gap between these two slices reveals test contamination.
    nine = np.array([i.endswith("9.png") for i in images])
    for label, definition, chosen in (
        ("low_light", f"mean luma < {LOW_LIGHT_LUMA}", dark),
        ("normal_light", f"mean luma >= {LOW_LIGHT_LUMA}", ~dark),
        ("name_ends_9", "file name ends in 9.png (comma's historical validation set)", nine),
        ("name_other", "all other file names", ~nine),
    ):
        if chosen.any():
            s = metrics.summarize(per_image[chosen].sum(0))
            chosen_devices = [d for d, keep in zip(devices, chosen, strict=True) if keep]
            result["slices"][label] = {
                "definition": definition,
                "images": int(chosen.sum()),
                "miou": s["miou"],
                "miou_95ci": metrics.bootstrap_ci(per_image[chosen], chosen_devices)["miou"],
                "iou": {c: s["per_class"][c]["iou"] for c in CLASS_NAMES},
            }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), "utf-8")

    np.savez_compressed(
        out_dir / "per_image.npz", images=images, devices=devices, confusion=per_image
    )
    image_miou = np.array([metrics.mean_iou(m) for m in per_image])
    _write_tables(out_dir, result, images, image_miou, luma)
    plots.confusion(cm, out_dir / "confusion_matrix.png")
    plots.class_iou(result, out_dir / "per_class_iou.png")
    plots.reliability(result["calibration"], out_dir / "reliability.png")
    if gallery:
        # Typical samples are drawn at random, not hand-picked; failures have the lowest mIoU.
        typical = random.Random(0).sample(range(len(images)), min(gallery, len(images)))
        worst = np.argsort(image_miou)[:gallery]
        for name, chosen in (("gallery_random", typical), ("gallery_failures", worst)):
            rows = []
            for i in map(int, chosen):
                caption = f"{Path(images[i]).name.split('_')[0]}  mIoU {image_miou[i]:.2f}"
                rows.append(_panel(dataset, predictor, i, caption))
            write_rgb(out_dir / f"{name}.jpg", np.concatenate(rows, 0))
    return result


def _write_tables(out_dir: Path, result: dict, images, image_miou, luma) -> None:
    with open(out_dir / "per_class_iou.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "iou", "ci95_low", "ci95_high", "support_pixels"])
        for c in CLASS_NAMES:
            row = result["per_class"][c]
            ci = result["bootstrap_95ci"]["per_class"][c] or ["", ""]
            writer.writerow([c, row["iou"], *ci, row["support_pixels"]])
    with open(out_dir / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "miou", "mean_luma"])
        writer.writerows(zip(images, image_miou.round(5), luma.round(1), strict=True))
