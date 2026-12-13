"""Files on disk. A client never supplies a path: it names an analysis ID and a known artifact."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from roadvision.api.errors import ApiError, not_found

IMAGE_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".hevc"}


class Storage:
    def __init__(self, root: Path):
        self.files = root / "files"
        self.files.mkdir(parents=True, exist_ok=True)

    def create(self) -> tuple[str, Path]:
        id = uuid.uuid4().hex
        folder = self.files / id
        folder.mkdir()
        return id, folder

    def folder(self, id: str) -> Path:
        try:
            return self.files / uuid.UUID(id).hex
        except ValueError:
            raise not_found("That analysis") from None

    def delete(self, id: str) -> None:
        shutil.rmtree(self.folder(id), ignore_errors=True)


def display_name(filename: str | None) -> str:
    """The client's name is only ever shown, so keep the last part and drop control characters."""
    name = (filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    return "".join(c for c in name if c.isprintable())[:120] or "upload"


def read_image(stream, max_megapixels: int) -> np.ndarray:
    """Decode by content, not by extension. EXIF rotation is applied; metadata is not kept."""
    try:
        image = Image.open(stream)
        if image.format not in IMAGE_FORMATS:
            raise ApiError(415, "unsupported_image", "Use a PNG, JPEG, WebP or BMP image.")
        # The size is in the header, so a decompression bomb is refused before it is decoded.
        if image.width * image.height > max_megapixels * 1_000_000:
            raise ApiError(
                413, "too_many_pixels", f"Images can have at most {max_megapixels} megapixels."
            )
        if min(image.size) < 32:
            raise ApiError(422, "image_too_small", "Images must be at least 32 pixels per side.")
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ApiError(415, "unreadable_image", "This file could not be read as an image.") from exc


def write_gray(path: Path, gray: np.ndarray) -> None:
    ok, data = cv2.imencode(path.suffix, gray)
    if not ok:
        raise OSError(f"Could not encode {path}")
    data.tofile(str(path))
