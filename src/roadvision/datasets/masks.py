"""Exact conversion between comma10k RGB masks and contiguous class IDs."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from roadvision.constants import CLASS_COLORS, COLOR_TO_ID, INTERIOR_ONLY_COLOR, UNKNOWN_ID


class UnknownMaskColorError(ValueError):
    """A mask contains a colour outside the documented five-class exterior palette."""


@lru_cache(maxsize=1)
def _color_lut() -> np.ndarray:
    # One byte per 24-bit colour (16 MB): O(1) per pixel and exact, unlike distance matching.
    lut = np.full(1 << 24, UNKNOWN_ID, dtype=np.uint8)
    for (r, g, b), class_id in COLOR_TO_ID.items():
        lut[(r << 16) | (g << 8) | b] = class_id
    return lut


def pack_rgb(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected an HxWx3 uint8 RGB mask, got {rgb.shape} {rgb.dtype}")
    c = rgb.astype(np.uint32)
    return (c[..., 0] << 16) | (c[..., 1] << 8) | c[..., 2]


def unknown_colors(rgb: np.ndarray) -> dict[str, int]:
    """Pixel counts of colours that are not in the five-class palette, keyed by hex."""
    packed = pack_rgb(rgb)
    values, counts = np.unique(packed[_color_lut()[packed] == UNKNOWN_ID], return_counts=True)
    return {f"#{int(v):06x}": int(n) for v, n in zip(values, counts, strict=True)}


def rgb_to_ids(rgb: np.ndarray, source: str = "mask") -> np.ndarray:
    """Map an RGB mask to IDs 0..4, raising if any pixel is off-palette."""
    ids = _color_lut()[pack_rgb(rgb)]
    if (ids == UNKNOWN_ID).any():
        bad = unknown_colors(rgb)
        hint = ""
        if "#{:02x}{:02x}{:02x}".format(*INTERIOR_ONLY_COLOR) in bad:
            hint = " #00ccff is the interior-camera class; imgsd must not be mixed into this task."
        raise UnknownMaskColorError(
            f"{source}: {sum(bad.values())} px in {len(bad)} unknown colour(s), "
            f"e.g. {dict(list(bad.items())[:5])}.{hint} "
            "Inspect with `validate-data`; repair explicitly with `repair-masks`."
        )
    return ids


def ids_to_rgb(ids: np.ndarray) -> np.ndarray:
    if ids.size and int(ids.max()) >= len(CLASS_COLORS):
        raise ValueError(f"Class ID {int(ids.max())} is outside the palette")
    return np.asarray(CLASS_COLORS, dtype=np.uint8)[ids]


def nearest_known_color(rgb: np.ndarray) -> np.ndarray:
    """Snap off-palette pixels to the closest palette colour. Only used by `repair-masks`."""
    packed = pack_rgb(rgb)
    ids = _color_lut()[packed].copy()
    bad = ids == UNKNOWN_ID
    if bad.any():
        palette = np.asarray(CLASS_COLORS, dtype=np.int32)
        pixels = rgb[bad].astype(np.int32)
        unique, inverse = np.unique(pixels, axis=0, return_inverse=True)
        distance = ((unique[:, None] - palette[None]) ** 2).sum(-1)
        ids[bad] = distance.argmin(1).astype(np.uint8)[inverse.ravel()]
    return ids_to_rgb(ids)


def read_rgb(path: str | Path) -> np.ndarray:
    # np.fromfile + imdecode rather than imread: imread fails on non-ASCII Windows paths.
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if bgr is None:
        raise OSError(f"Could not decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_rgb(path: str | Path, rgb: np.ndarray) -> None:
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix or ".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError(f"Could not encode image: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))
