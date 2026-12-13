"""Distance-based measurements: how good are the edges, and how far are mistakes from them?

All distances are in pixels of the native image.
"""

from __future__ import annotations

import cv2
import numpy as np

from roadvision.constants import NUM_CLASSES

_KERNEL = np.ones((3, 3), np.uint8)


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    """Inner edge of a binary mask. The image border is not an edge: a road that leaves the frame
    has no boundary there (cv2.erode treats the outside as foreground)."""
    mask = mask.astype(np.uint8)
    return (mask & ~cv2.erode(mask, _KERNEL)).astype(bool)


def class_edges(ids: np.ndarray) -> np.ndarray:
    """Pixels whose neighbourhood contains more than one class."""
    return cv2.dilate(ids, _KERNEL) != cv2.erode(ids, _KERNEL)


def distance_to(mask: np.ndarray) -> np.ndarray:
    """Distance from every pixel to the nearest True pixel; infinite if there is none."""
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def boundary_counts(pred: np.ndarray, truth: np.ndarray, tolerances: tuple[int, ...]):
    """Counts for boundary precision and recall, summable over images.

    Shape (classes, tolerances, 4): predicted edge pixels near a true edge, all predicted edge
    pixels, true edge pixels near a predicted edge, all true edge pixels.
    """
    out = np.zeros((NUM_CLASSES, len(tolerances), 4), np.int64)
    for c in range(NUM_CLASSES):
        p, t = mask_boundary(pred == c), mask_boundary(truth == c)
        to_truth, to_pred = distance_to(t)[p], distance_to(p)[t]
        for k, tolerance in enumerate(tolerances):
            out[c, k] = (
                (to_truth <= tolerance).sum(),
                to_truth.size,
                (to_pred <= tolerance).sum(),
                to_pred.size,
            )
    return out


def precision_recall_f1(counts: np.ndarray) -> np.ndarray:
    """(..., 4) counts -> (..., 3) precision, recall, F1. NaN where nothing was counted."""
    counts = np.asarray(counts, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = counts[..., 0] / counts[..., 1]
        recall = counts[..., 2] / counts[..., 3]
        f1 = 2 * precision * recall / (precision + recall)
        f1 = np.where(precision + recall == 0, 0.0, f1)  # nothing matched is a score of zero
    return np.stack([precision, recall, f1], axis=-1)
