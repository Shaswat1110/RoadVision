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


def random_checkpoint(root, name="random", arch="segformer_b0"):
    """A real checkpoint file with untrained weights. Good for plumbing, useless for accuracy."""
    from roadvision.models.checkpoints import save_checkpoint
    from roadvision.models.factory import build_model

    path = root / f"outputs/{name}/checkpoints/best.pt"
    save_checkpoint(path, build_model(arch, 64, 96, pretrained=False))
    return path


def write_clip(path, frames=12, size=(96, 64)):
    from roadvision.inference.video import H264Writer

    writer = H264Writer(path, *size, 10)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), i * 5 % 256, np.uint8))
    writer.close()
    return path


@pytest.fixture
def api_root(tmp_path):
    """A project folder with two untrained models and a labelled synthetic validation split."""
    root = tmp_path / "project"
    random_checkpoint(root, "model_a")
    random_checkpoint(root, "model_b")
    name = frame_name(1, 1)
    rng = np.random.default_rng(1)
    ids = rng.integers(0, NUM_CLASSES, (64, 96), dtype=np.uint8)
    write_rgb(root / "data/comma10k/masks" / name, ids_to_rgb(ids))
    write_rgb(root / "data/comma10k/imgs" / name, rng.integers(0, 256, (64, 96, 3), dtype=np.uint8))
    split = root / "splits/comma10k_v1"
    split.mkdir(parents=True)
    (split / "val.txt").write_text(f"imgs/{name}\n")
    return root


@pytest.fixture
def client(api_root):
    from fastapi.testclient import TestClient

    from roadvision.api.app import create_app
    from roadvision.api.settings import Settings

    settings = Settings(root=api_root, device="cpu", max_image_mb=1, max_video_mb=2)
    with TestClient(create_app(settings), base_url="http://localhost") as c:
        c.root = api_root
        yield c
