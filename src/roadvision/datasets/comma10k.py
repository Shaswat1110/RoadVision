"""comma10k discovery, filename parsing and the PyTorch dataset."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from roadvision.datasets.masks import read_rgb, rgb_to_ids

# Exterior subsets share the five-class schema. imgsd (interior, six classes) is absent on purpose.
EXTERIOR_SUBSETS = {"imgs": "masks", "imgs2": "masks2"}

GROUP_PARSER_VERSION = "1"
# 0000_0085e9e41513078a_2018-08-19--13-26-08_11_864.png      (imgs)
# 00000_e_20f59690c1da9379_2021-02-08--09-26-00_7_646.png    (imgs2, e/f = camera)
_NAME = re.compile(
    r"^(?P<index>[0-9a-z]+)_(?:[a-z]_)?(?P<device>[0-9a-f]{16})_"
    r"(?P<drive>\d{4}-\d{2}-\d{2}--\d{2}-\d{2}-\d{2})_(?P<segment>\d+)_(?P<frame>\d+)$"
)


@dataclass(frozen=True)
class FrameName:
    device: str
    drive: str
    segment: int
    frame: int


def parse_name(path: str | Path) -> FrameName | None:
    m = _NAME.match(Path(path).stem)
    if m is None:
        return None
    return FrameName(m["device"], m["drive"], int(m["segment"]), int(m["frame"]))


def mask_path_for(image_rel: str) -> str:
    subset, name = image_rel.split("/", 1)
    return f"{EXTERIOR_SUBSETS[subset]}/{name}"


@dataclass
class Discovery:
    images: list[str]  # POSIX paths relative to the root, with a paired mask
    missing_masks: list[str]
    orphan_masks: list[str]


def discover(root: str | Path, subsets: tuple[str, ...] = ("imgs",)) -> Discovery:
    root = Path(root)
    found = Discovery([], [], [])
    for subset in subsets:
        if subset not in EXTERIOR_SUBSETS:
            raise ValueError(
                f"Unsupported subset '{subset}'. Choose from {sorted(EXTERIOR_SUBSETS)}; "
                "imgsd uses a different six-class schema."
            )
        image_dir, mask_dir = root / subset, root / EXTERIOR_SUBSETS[subset]
        for d in (image_dir, mask_dir):
            if not d.is_dir():
                raise FileNotFoundError(
                    f"{d} does not exist. See 'Dataset preparation' in README.md."
                )
        images = {p.name for p in image_dir.glob("*.png")}
        masks = {p.name for p in mask_dir.glob("*.png")}
        found.images += [f"{subset}/{n}" for n in sorted(images & masks)]
        found.missing_masks += [f"{subset}/{n}" for n in sorted(images - masks)]
        found.orphan_masks += [f"{mask_dir.name}/{n}" for n in sorted(masks - images)]
    return found


class Comma10kDataset(Dataset):
    """Yields (float RGB CHW in 0..255, int64 class IDs HW).

    Normalization lives inside the model, so it cannot be applied twice, forgotten at inference,
    or accidentally applied to a mask.
    """

    def __init__(self, root: str | Path, images: list[str], transform=None):
        self.root = Path(root)
        self.images = images
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def load_raw(self, index: int):
        rel = self.images[index]
        mask_rel = mask_path_for(rel)
        return read_rgb(self.root / rel), rgb_to_ids(read_rgb(self.root / mask_rel), mask_rel)

    def __getitem__(self, index: int):
        image, mask = self.load_raw(index)
        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        x = torch.from_numpy(image.copy()).permute(2, 0, 1).float()
        return x, torch.from_numpy(mask.copy()).long()
