"""Pure-NumPy/OpenCV rendering. No function here invents data; each draws model output only."""

from __future__ import annotations

import cv2
import numpy as np

from roadvision.constants import CLASS_COLORS, CLASS_NAMES, NUM_CLASSES
from roadvision.datasets.masks import ids_to_rgb

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def class_id_set(names: list[str] | None) -> set[int]:
    if names is None:
        return set(range(NUM_CLASSES))
    unknown = set(names) - set(CLASS_NAMES)
    if unknown:
        raise ValueError(f"Unknown classes {sorted(unknown)}. Choose from {list(CLASS_NAMES)}")
    return {CLASS_NAMES.index(n) for n in names}


def overlay(
    rgb: np.ndarray,
    class_ids: np.ndarray,
    alpha: float = 0.5,
    visible: set[int] | None = None,
) -> np.ndarray:
    """Blend the official palette over the image; hidden classes show the untouched image."""
    if rgb.shape[:2] != class_ids.shape:
        raise ValueError("Image and mask sizes differ")
    blended = cv2.addWeighted(rgb, 1 - alpha, ids_to_rgb(class_ids), alpha, 0)
    if visible is None or len(visible) == NUM_CLASSES:
        return blended
    shown = np.isin(class_ids, list(visible))
    return np.where(shown[..., None], blended, rgb)


def confidence_heatmap(confidence: np.ndarray) -> np.ndarray:
    """Max-softmax confidence, scaled from 1/num_classes (its minimum) to 1."""
    low = 1 / NUM_CLASSES
    scaled = np.clip((confidence - low) / (1 - low), 0, 1)
    bgr = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def mark_low_confidence(rgb: np.ndarray, confidence: np.ndarray, threshold: float) -> np.ndarray:
    """Tint pixels below the threshold white. Low confidence is not a hazard indicator."""
    low = confidence < threshold
    out = rgb.copy()
    out[low] = (0.35 * out[low] + 0.65 * 255).astype(np.uint8)
    return out


def draw_legend(rgb: np.ndarray, visible: set[int] | None = None) -> np.ndarray:
    ids = sorted(visible if visible is not None else range(NUM_CLASSES))
    if not ids:
        return rgb
    s = max(rgb.shape[0] / 720, 0.5)
    line, pad = int(24 * s), int(10 * s)
    width = int(175 * s)
    x0, y0 = pad, rgb.shape[0] - pad - line * len(ids) - pad
    out = _panel(rgb, x0, y0, width, line * len(ids) + pad)
    for row, i in enumerate(ids):
        y = y0 + pad // 2 + row * line
        box = (x0 + pad, y + int(5 * s)), (x0 + pad + int(16 * s), y + int(19 * s))
        cv2.rectangle(out, *box, CLASS_COLORS[i], -1)
        cv2.rectangle(out, *box, (200, 200, 200), 1)
        _text(out, CLASS_NAMES[i], x0 + pad + int(26 * s), y + int(17 * s), s)
    return out


def draw_metadata(rgb: np.ndarray, lines: list[str]) -> np.ndarray:
    s = max(rgb.shape[0] / 720, 0.5)
    line, pad = int(22 * s), int(10 * s)
    width = max(cv2.getTextSize(t, _FONT, 0.5 * s, 1)[0][0] for t in lines) + 2 * pad
    out = _panel(rgb, pad, pad, width, line * len(lines) + pad)
    for row, text in enumerate(lines):
        _text(out, text, 2 * pad, pad + int(20 * s) + row * line, s)
    return out


def _panel(rgb: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    out = rgb.copy()
    region = out[max(y, 0) : y + h, max(x, 0) : x + w]
    region[:] = (region * 0.3).astype(np.uint8)
    return out


def _text(img: np.ndarray, text: str, x: int, y: int, s: float) -> None:
    cv2.putText(img, text, (x, y), _FONT, 0.5 * s, (240, 240, 240), 1, cv2.LINE_AA)
