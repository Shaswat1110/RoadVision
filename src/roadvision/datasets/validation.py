"""Dataset validation: pairing, dimensions, exact palette and class statistics."""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from roadvision.constants import CLASS_NAMES, NUM_CLASSES
from roadvision.datasets.comma10k import discover, mask_path_for, parse_name
from roadvision.datasets.masks import _color_lut, pack_rgb, read_rgb, unknown_colors


def _check(root: Path, rel: str):
    try:
        with Image.open(root / rel) as im:
            image_size = im.size
            im.verify()
        mask = read_rgb(root / mask_path_for(rel))
    except Exception as exc:  # corrupt files are a finding, not a crash
        return rel, None, None, None, {}, f"{type(exc).__name__}: {exc}"
    counts = np.bincount(_color_lut()[pack_rgb(mask)].ravel(), minlength=256)
    bad = unknown_colors(mask) if counts[255] else {}
    return rel, image_size, mask.shape[1::-1], counts[:NUM_CLASSES], bad, None


def validate_dataset(root: str | Path, subsets=("imgs",), workers: int = 8) -> dict:
    root = Path(root)
    found = discover(root, tuple(subsets))
    pixels = np.zeros(NUM_CLASSES, dtype=np.int64)
    present = np.zeros(NUM_CLASSES, dtype=np.int64)
    sizes: Counter[str] = Counter()
    mismatched, unreadable, unknown = [], [], {}
    with ThreadPoolExecutor(workers) as pool:
        results = pool.map(lambda r: _check(root, r), found.images)
        for rel, image_size, mask_size, counts, bad, error in tqdm(
            results, total=len(found.images), desc="validate", unit="pair", mininterval=10
        ):
            if error:
                unreadable.append({"path": rel, "error": error})
                continue
            sizes["{}x{}".format(*image_size)] += 1
            if image_size != mask_size:
                mismatched.append({"path": rel, "image": image_size, "mask": mask_size})
            if bad:
                unknown[mask_path_for(rel)] = bad
            pixels += counts
            present += counts > 0
    n = len(found.images)
    unparsed = [i for i in found.images if parse_name(i) is None]
    return {
        "root": str(root),
        "subsets": list(subsets),
        "pair_count": n,
        "missing_masks": found.missing_masks,
        "orphan_masks": found.orphan_masks,
        "unreadable": unreadable,
        "dimension_mismatches": mismatched,
        "masks_with_unknown_colors": unknown,
        "image_sizes": dict(sizes.most_common()),
        "device_count": len({parse_name(i).device for i in found.images if parse_name(i)}),
        "unparsed_names": unparsed[:20],
        "unparsed_name_count": len(unparsed),
        "classes": {
            name: {
                "pixels": int(pixels[i]),
                "pixel_fraction": float(pixels[i] / max(pixels.sum(), 1)),
                "images": int(present[i]),
                "image_fraction": float(present[i] / max(n, 1)),
            }
            for i, name in enumerate(CLASS_NAMES)
        },
        "example_paths": found.images[:3],
    }


def is_clean(report: dict) -> bool:
    keys = (
        "missing_masks",
        "orphan_masks",
        "unreadable",
        "dimension_mismatches",
        "masks_with_unknown_colors",
    )
    return report["pair_count"] > 0 and not any(report[k] for k in keys)


def summarize(report: dict) -> str:
    lines = [
        f"pairs                {report['pair_count']}",
        f"devices              {report['device_count']}",
        f"image sizes          {report['image_sizes']}",
        f"missing masks        {len(report['missing_masks'])}",
        f"orphan masks         {len(report['orphan_masks'])}",
        f"unreadable           {len(report['unreadable'])}",
        f"dimension mismatches {len(report['dimension_mismatches'])}",
        f"off-palette masks    {len(report['masks_with_unknown_colors'])}",
        f"unparsed names       {report['unparsed_name_count']}",
        "",
        f"{'class':<15}{'pixels':>9}{'images':>9}",
    ]
    for name, c in report["classes"].items():
        lines.append(f"{name:<15}{c['pixel_fraction']:>9.2%}{c['image_fraction']:>9.2%}")
    return "\n".join(lines)


def write_report(report: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), "utf-8")
