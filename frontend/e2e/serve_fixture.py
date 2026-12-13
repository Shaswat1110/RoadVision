"""Serves the app for browser tests from a throwaway project folder.

Everything is synthetic: random blocks as images and untrained weights as models. The scores mean
nothing. They are produced by the real CLI, so the tests cover CLI -> files -> API -> page.
"""

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "tests")]

from conftest import frame_name, random_checkpoint, write_clip  # noqa: E402
from roadvision.cli import main  # noqa: E402
from roadvision.constants import NUM_CLASSES  # noqa: E402
from roadvision.datasets.masks import ids_to_rgb, write_rgb  # noqa: E402

RUNS = {"segformer_b0": "segformer_b0", "deeplabv3plus": "deeplabv3plus"}


def build(root: Path) -> None:
    rng = np.random.default_rng(0)
    for i in range(40):
        blocks = rng.integers(0, NUM_CLASSES, (6, 8), dtype=np.uint8)
        ids = cv2.resize(blocks, (192, 128), interpolation=cv2.INTER_NEAREST)
        rgb = np.clip(ids_to_rgb(ids) * 0.6 + rng.integers(0, 90, (128, 192, 3)), 0, 255)
        write_rgb(root / "data/comma10k/masks" / frame_name(i, i // 2), ids_to_rgb(ids))
        write_rgb(root / "data/comma10k/imgs" / frame_name(i, i // 2), rgb.astype(np.uint8))
    write_clip(root / "clip.mp4", frames=60, size=(192, 128))
    write_rgb(root / "upload.png", rgb.astype(np.uint8))
    (root / "broken.png").write_bytes(b"this is not an image")

    os.chdir(root)
    run("validate-data")
    run("make-splits", "--train-ratio", "0.4", "--val-ratio", "0.3", "--test-ratio", "0.3")
    weights = [str(random_checkpoint(Path("."), name, arch)) for name, arch in RUNS.items()]
    for checkpoint in weights:
        for split in ("val", "test"):
            run("evaluate", "--checkpoint", checkpoint, "--split", split, "--device", "cpu")
        run("benchmark", "--checkpoint", checkpoint, "--device", "cpu", "--warmup", "1",
            "--iterations", "3", "--source-size", "192x128")  # fmt: skip
    for split in ("val", "test"):
        run("compare", "--a", "segformer_b0", "--b", "deeplabv3plus", "--split", split)
    run("analyze-errors", "--device", "cpu", "--scales", "1.5")
    run("robustness", "--device", "cpu", "--images", "4")


def run(*args: str) -> None:
    if main(list(args)):
        raise SystemExit(f"`roadvision {' '.join(args)}` failed")


if __name__ == "__main__":
    folder = Path(tempfile.mkdtemp(prefix="roadvision-e2e-"))
    build(folder)
    # Tells the specs where the sample files are.
    (REPO / "frontend/e2e/.fixture").write_text(folder.as_posix())
    os.environ["ROADVISION_FRONTEND"] = str(REPO / "frontend/dist")
    main(["serve", "--port", sys.argv[1], "--device", "cpu"])
