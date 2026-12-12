import cv2
import numpy as np
import pytest

from roadvision.constants import NUM_CLASSES
from roadvision.datasets.comma10k import discover
from roadvision.datasets.masks import ids_to_rgb, write_rgb
from roadvision.datasets.splits import make_split, save_split


def frame_name(index: int, device: int, frame: int = 10) -> str:
    return f"{index:04d}_{device:016x}_2018-08-19--13-26-08_11_{frame}.png"


@pytest.fixture
def tiny_root(tmp_path):
    """Synthetic comma10k-shaped dataset: 12 pairs from 6 devices. Not real imagery."""
    root = tmp_path / "comma10k"
    rng = np.random.default_rng(0)
    for i in range(12):
        ids = cv2.resize(
            rng.integers(0, NUM_CLASSES, (3, 4), dtype=np.uint8),
            (64, 48),
            interpolation=cv2.INTER_NEAREST,
        )
        name = frame_name(i, i // 2)
        write_rgb(root / "masks" / name, ids_to_rgb(ids))
        write_rgb(root / "imgs" / name, rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
    return root


@pytest.fixture
def tiny_split(tiny_root, tmp_path):
    split, meta = make_split(discover(tiny_root).images, ratios=(0.5, 0.25, 0.25))
    save_split(split, meta, tmp_path / "split")
    return tmp_path / "split"
