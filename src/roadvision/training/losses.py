"""Cross-entropy with optional soft Dice, and class weights derived from real training masks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from roadvision.constants import NUM_CLASSES
from roadvision.datasets.comma10k import mask_path_for
from roadvision.datasets.masks import read_rgb, rgb_to_ids


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """1 - mean soft Dice over the classes present in this batch."""
    probs = logits.float().softmax(1)
    onehot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).to(probs.dtype)
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    total = probs.sum(dims) + onehot.sum(dims)
    present = onehot.sum(dims) > 0
    return 1 - ((2 * inter + eps) / (total + eps))[present].mean()


class SegmentationLoss(nn.Module):
    def __init__(self, dice_weight: float = 0.0, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.dice_weight = dice_weight
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = F.cross_entropy(logits.float(), target, weight=self.class_weights)
        if self.dice_weight:
            loss = loss + self.dice_weight * dice_loss(logits, target)
        return loss


def compute_class_weights(root: str | Path, images: list[str], clamp: tuple[float, float]) -> dict:
    """Inverse-sqrt pixel frequency over the training masks, normalized to mean 1 then clamped."""

    def count(rel: str) -> np.ndarray:
        rel = mask_path_for(rel)
        ids = rgb_to_ids(read_rgb(Path(root) / rel), rel)
        return np.bincount(ids.ravel(), minlength=NUM_CLASSES)

    with ThreadPoolExecutor(8) as pool:
        pixels = sum(pool.map(count, images))
    raw = 1 / np.sqrt(np.maximum(pixels / pixels.sum(), 1e-8))
    weights = np.clip(raw / raw.mean(), *clamp)
    return {"pixels": pixels.tolist(), "raw": raw.tolist(), "weights": weights.tolist()}
