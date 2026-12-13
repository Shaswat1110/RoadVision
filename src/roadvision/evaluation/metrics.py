"""Confusion-matrix metrics.

Policy for absent classes: if a class has zero union (never in the labels, never predicted), its IoU
is undefined. It is reported as NaN/null and excluded from the mean, not scored 0 or 1.
"""

from __future__ import annotations

import numpy as np
import torch

from roadvision.constants import CLASS_NAMES, NUM_CLASSES


def confusion_matrix(pred: torch.Tensor, target: torch.Tensor, n: int = NUM_CLASSES):
    """Rows are ground truth, columns are predictions."""
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    target, pred = target.reshape(-1).long(), pred.reshape(-1).long()
    return torch.bincount(target * n + pred, minlength=n * n).reshape(n, n)


def iou_per_class(cm: np.ndarray) -> np.ndarray:
    """Works on one matrix or any batch of them (..., C, C)."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp
    return np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)


def mean_iou(cm: np.ndarray) -> float:
    iou = iou_per_class(cm)
    return float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan")


def pixel_accuracy(cm: np.ndarray) -> float:
    total = cm.sum()
    return float(np.trace(cm) / total) if total else float("nan")


def summarize(cm: np.ndarray) -> dict:
    cm = np.asarray(cm)
    iou = iou_per_class(cm)
    return {
        "miou": mean_iou(cm),
        "pixel_accuracy": pixel_accuracy(cm),
        "per_class": {
            name: {
                "iou": None if np.isnan(iou[i]) else float(iou[i]),
                "support_pixels": int(cm[i].sum()),
                "predicted_pixels": int(cm[:, i].sum()),
            }
            for i, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": cm.astype(np.int64).tolist(),
    }


def bootstrap_ci(per_image: np.ndarray, groups: list[str], n: int = 1000, seed: int = 0) -> dict:
    """95% CI from resampling whole devices, since frames from one device are not independent."""
    names = sorted(set(groups))
    index = {g: i for i, g in enumerate(names)}
    per_group = np.zeros((len(names), *per_image.shape[1:]), dtype=np.float64)
    np.add.at(per_group, [index[g] for g in groups], per_image)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=n)
    iou = iou_per_class(np.tensordot(weights, per_group, axes=1))

    def interval(values):
        values = values[np.isfinite(values)]
        return [float(v) for v in np.percentile(values, [2.5, 97.5])] if values.size else None

    return {
        "method": f"device-level bootstrap, {n} resamples, {len(names)} devices",
        "miou": interval(np.nanmean(iou, axis=1)),
        "per_class": {c: interval(iou[:, i]) for i, c in enumerate(CLASS_NAMES)},
    }


def paired_difference(
    a: np.ndarray, b: np.ndarray, groups: list[str], n: int = 2000, seed: int = 0
) -> dict:
    """IoU(a) - IoU(b) on the same images, resampling the same devices for both models.

    Image difficulty is shared by the two models and cancels out, so this is more sensitive than
    checking whether two separate intervals overlap. It does not cover training-seed variation.
    """
    if a.shape != b.shape:
        raise ValueError("Both models must be evaluated on the same images")
    names, inverse = np.unique(groups, return_inverse=True)
    stacked = np.zeros((len(names), 2, *a.shape[1:]))
    np.add.at(stacked, inverse, np.stack([a, b], axis=1))
    weights = np.random.default_rng(seed).multinomial(
        len(names), np.full(len(names), 1 / len(names)), size=n
    )

    def differences(cm: np.ndarray) -> np.ndarray:
        iou = iou_per_class(cm)
        delta = iou[..., 0, :] - iou[..., 1, :]
        return np.concatenate([np.nanmean(delta, axis=-1, keepdims=True), delta], axis=-1)

    point = differences(stacked.sum(0))
    low, high = np.nanpercentile(
        differences(np.tensordot(weights, stacked, axes=1)), [2.5, 97.5], axis=0
    )
    return {
        "method": f"paired device-level bootstrap, {n} resamples, {len(names)} devices",
        "difference": {
            name: {"value": float(point[i]), "ci95": [float(low[i]), float(high[i])]}
            for i, name in enumerate(("miou", *CLASS_NAMES))
        },
    }


class Calibration:
    """Expected calibration error of max-softmax confidence, over equal-width bins."""

    def __init__(self, bins: int = 15):
        self.bins = bins
        self.count = np.zeros(bins)
        self.confidence = np.zeros(bins)
        self.correct = np.zeros(bins)

    def update(self, confidence: torch.Tensor, correct: torch.Tensor) -> None:
        confidence = confidence.reshape(-1).float()
        idx = (confidence * self.bins).long().clamp(0, self.bins - 1)
        correct = correct.reshape(-1).float()
        self.count += torch.bincount(idx, minlength=self.bins).cpu().numpy()
        self.confidence += torch.bincount(idx, confidence, self.bins).cpu().numpy()
        self.correct += torch.bincount(idx, correct, self.bins).cpu().numpy()

    def result(self) -> dict:
        n = np.maximum(self.count, 1)
        gap = np.abs(self.confidence / n - self.correct / n)
        return {
            "ece": float((gap * self.count).sum() / max(self.count.sum(), 1)),
            "bins": [
                {
                    "pixels": int(c),
                    "mean_confidence": float(conf / c) if c else None,
                    "accuracy": float(acc / c) if c else None,
                }
                for c, conf, acc in zip(self.count, self.confidence, self.correct, strict=True)
            ],
        }
