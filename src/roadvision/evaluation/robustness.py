"""Synthetic corruption experiment on validation images.

These are image-processing effects applied to ordinary photos. They show how sensitive a model is
to a kind of degradation; they do not measure performance in real rain, fog or darkness.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from roadvision.constants import CLASS_NAMES, NUM_CLASSES
from roadvision.datasets.comma10k import Comma10kDataset, parse_name
from roadvision.device import environment
from roadvision.evaluation import metrics
from roadvision.evaluation.evaluator import _prefetch
from roadvision.inference.predictor import Predictor


def motion_blur(rgb, length, _):
    """Horizontal smear, as from a sideways camera shake."""
    return cv2.blur(rgb, (length, 1), borderType=cv2.BORDER_REFLECT)


def gaussian_noise(rgb, sigma, rng):
    """Independent noise on every pixel and channel."""
    return _clip(rgb + sigma * rng.standard_normal(rgb.shape, np.float32))


def low_brightness(rgb, gain, rng):
    """Scaled down, plus weak fixed noise, so the dark image also loses information."""
    return _clip(rgb * np.float32(gain) + 3 * rng.standard_normal(rgb.shape, np.float32))


def overexposure(rgb, gain, _):
    """Scaled up and clipped, so bright areas burn out."""
    return _clip(rgb * np.float32(gain))


def jpeg(rgb, quality, _):
    """Re-encoded at a low JPEG quality."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def fog(rgb, density, _):
    """Grey haze that thickens towards the horizon. Distance is guessed from the image row."""
    h = rgb.shape[0]
    below_horizon = (np.arange(h, dtype=np.float32) / h - 0.5).clip(0.02, None)
    transmission = np.exp(-density * 0.02 / below_horizon)[:, None, None]
    return _clip(rgb * transmission + 215 * (1 - transmission))


def _clip(values: np.ndarray) -> np.ndarray:
    return values.round().clip(0, 255).astype(np.uint8)


CORRUPTIONS = {
    "motion blur": (motion_blur, (7, 15, 31), "blur length in px"),
    "gaussian noise": (gaussian_noise, (10, 25, 50), "standard deviation, 0-255 scale"),
    "low brightness": (low_brightness, (0.5, 0.25, 0.1), "brightness factor"),
    "overexposure": (overexposure, (1.5, 2.5, 4.0), "brightness factor"),
    "jpeg compression": (jpeg, (30, 15, 5), "JPEG quality"),
    "synthetic fog": (fog, (0.5, 1.0, 2.0), "haze density"),
}


def corrupt(rgb: np.ndarray, name: str, severity: int, seed: int = 0) -> np.ndarray:
    fn, levels, _ = CORRUPTIONS[name]
    return fn(rgb, levels[severity], np.random.default_rng(seed))


def run(
    predictors: list[Predictor],
    root: str | Path,
    val_images: list[str],
    count: int = 200,
    seed: int = 0,
) -> dict:
    """Every condition uses the same images, so each drop is measured against a paired baseline."""
    images = sorted(random.Random(seed).sample(val_images, min(count, len(val_images))))
    parsed = [parse_name(i) for i in images]
    devices = [p.device if p else i for p, i in zip(parsed, images, strict=True)]
    conditions = [("clean", 0)] + [(c, s) for c in CORRUPTIONS for s in range(3)]
    shape = (len(predictors), len(conditions), len(images), NUM_CLASSES, NUM_CLASSES)
    cms = np.zeros(shape, np.int64)
    dataset = Comma10kDataset(root, images)
    bar = tqdm(_prefetch(dataset), total=len(images), desc="robustness", mininterval=10)
    for i, (rgb, truth) in enumerate(bar):
        for k, (name, severity) in enumerate(conditions):
            shown = rgb if name == "clean" else corrupt(rgb, name, severity, seed=i)
            for m, predictor in enumerate(predictors):
                ids = torch.from_numpy(predictor.predict(shown).class_ids)
                cms[m, k, i] = metrics.confusion_matrix(ids, torch.from_numpy(truth))

    def difference(a: np.ndarray, b: np.ndarray) -> dict:
        return metrics.paired_difference(a, b, devices, n=1000)["difference"]

    def row(m: int, k: int) -> dict:
        s = metrics.summarize(cms[m, k].sum(0))
        out = {"miou": s["miou"], "iou": {c: s["per_class"][c]["iou"] for c in CLASS_NAMES}}
        return out | ({"change": difference(cms[m, k], cms[m, 0])} if k else {})

    result = {
        "note": "Synthetic corruptions of validation images. Not a real-weather evaluation.",
        "split": "val",
        "images": len(images),
        "devices": len(set(devices)),
        "seed": seed,
        "environment": environment(predictors[0].device),
        "corruptions": {
            c: {"levels": list(levels), "unit": unit, "description": fn.__doc__}
            for c, (fn, levels, unit) in CORRUPTIONS.items()
        },
        "models": {
            p.name: {
                "clean": row(m, 0),
                "corrupted": {
                    c: [row(m, conditions.index((c, s))) for s in range(3)] for c in CORRUPTIONS
                },
            }
            for m, p in enumerate(predictors)
        },
        "first_minus_second": None,
    }
    if len(predictors) == 2:
        result["first_minus_second"] = [
            {
                "corruption": c,
                "severity": s + 1 if k else None,
                **difference(cms[0, k], cms[1, k])["miou"],
            }
            for k, (c, s) in enumerate(conditions)
        ]
    return result


def examples(rgb: np.ndarray, severity: int = 1, width: int = 480) -> dict[str, np.ndarray]:
    size = (width, round(rgb.shape[0] * width / rgb.shape[1]))
    return {
        c: cv2.resize(corrupt(rgb, c, severity), size, interpolation=cv2.INTER_AREA)
        for c in CORRUPTIONS
    }
