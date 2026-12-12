"""Deterministic project splits, grouped by recording device to prevent leakage.

comma10k has no official split. Its filenames carry the 16-hex-digit ID of the recording device, and
single devices contribute up to ~200 frames: same car, same windshield, often the same commute. A
random per-image split would put near-duplicates on both sides, so whole devices are assigned.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from roadvision.datasets.comma10k import GROUP_PARSER_VERSION, parse_name

SPLITS = ("train", "val", "test")


def fingerprint(images: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(images)).encode()).hexdigest()


def group_split(
    images: list[str],
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    max_eval_group: int | None = None,
    test_devices: tuple[str, ...] = (),
) -> dict[str, list[str]]:
    """Assign whole devices to splits.

    Devices with more than `max_eval_group` frames always go to train, so val/test are not dominated
    by a handful of prolific devices and cover many more distinct cars. `test_devices` are pinned to
    test, e.g. because a demo clip was recorded on them.
    """
    if abs(sum(ratios) - 1) > 1e-6 or min(ratios) < 0 or ratios[0] == 0:
        raise ValueError(f"Ratios must be non-negative, sum to 1 and leave training data: {ratios}")
    groups: dict[str, list[str]] = defaultdict(list)
    for image in sorted(images):
        parsed = parse_name(image)
        if parsed is None:
            raise ValueError(
                f"Cannot read a device ID from '{image}'. Use strategy 'hash' to split ungrouped."
            )
        groups[parsed.device].append(image)

    target = {s: r * len(images) for s, r in zip(SPLITS, ratios, strict=True)}
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    unknown = set(test_devices) - set(groups)
    if unknown:
        raise ValueError(f"Pinned test device(s) not in the dataset: {sorted(unknown)}")
    for device in sorted(set(test_devices)):
        out["test"] += groups.pop(device)
    devices = sorted(groups)
    random.Random(seed).shuffle(devices)
    for device in devices:
        members = groups[device]
        if max_eval_group is not None and len(members) > max_eval_group:
            chosen = "train"
        else:
            # Fill whichever split is proportionally furthest from its target.
            chosen = max(
                (s for s in SPLITS if target[s] > 0),
                key=lambda s: (target[s] - len(out[s])) / target[s],
            )
        out[chosen] += members
    return {s: sorted(v) for s, v in out.items()}


def hash_split(images, ratios=(0.8, 0.1, 0.1), seed=42) -> dict[str, list[str]]:
    """Fallback for unparseable names. Deterministic, but does NOT prevent scene leakage."""
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    for image in sorted(images):
        digest = hashlib.sha256(f"{seed}:{image}".encode()).digest()
        u = int.from_bytes(digest[:8], "big") / 2**64
        out["train" if u < ratios[0] else "val" if u < ratios[0] + ratios[1] else "test"].append(
            image
        )
    return out


def suffix9_split(images: list[str]) -> dict[str, list[str]]:
    """comma10k README's historical convention: validate on names ending in '9.png'. No test set."""
    val = [i for i in sorted(images) if i.endswith("9.png")]
    chosen = set(val)
    return {"train": [i for i in sorted(images) if i not in chosen], "val": val, "test": []}


def devices_of(images: list[str]) -> set[str]:
    return {p.device for p in map(parse_name, images) if p is not None}


def check_split(split: dict[str, list[str]], grouped: bool, root: Path | None = None) -> None:
    everything = [i for s in SPLITS for i in split[s]]
    if len(everything) != len(set(everything)):
        raise ValueError("Split contains duplicated image paths")
    if grouped:
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = devices_of(split[a]) & devices_of(split[b])
            if overlap:
                raise ValueError(f"{len(overlap)} device(s) appear in both {a} and {b}")
    if root is not None:
        missing = [i for i in everything if not (root / i).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} split entries missing under {root}, e.g. {missing[0]}"
            )


def make_split(
    images: list[str],
    strategy: str = "device",
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    max_eval_group: int | None = 50,
    test_devices: tuple[str, ...] = (),
) -> tuple[dict[str, list[str]], dict]:
    if test_devices and strategy != "device":
        raise ValueError("Pinned test devices require strategy 'device'")
    if strategy == "device":
        split = group_split(images, ratios, seed, max_eval_group, test_devices)
    elif strategy == "hash":
        split = hash_split(images, ratios, seed)
    elif strategy == "suffix9":
        split = suffix9_split(images)
    else:
        raise ValueError(f"Unknown split strategy '{strategy}'")
    grouped = strategy == "device"
    check_split(split, grouped)
    meta = {
        "name": "PROJECT SPLIT (not an official comma10k split)",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "strategy": strategy,
        "grouped_by": "device" if grouped else None,
        "group_parser_version": GROUP_PARSER_VERSION if grouped else None,
        "seed": seed if strategy != "suffix9" else None,
        "ratios": list(ratios) if strategy != "suffix9" else None,
        "max_eval_group": max_eval_group if grouped else None,
        "pinned_test_devices": sorted(test_devices),
        "dataset_fingerprint_sha256": fingerprint(images),
        "counts": {s: len(split[s]) for s in SPLITS},
        "devices": {s: len(devices_of(split[s])) for s in SPLITS},
    }
    return split, meta


def save_split(split, meta, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        (out_dir / f"{s}.txt").write_text(
            "".join(f"{i}\n" for i in split[s]), "utf-8", newline="\n"
        )
    (out_dir / "split.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8", newline="\n")


def load_split(split_dir: str | Path) -> tuple[dict[str, list[str]], dict]:
    split_dir = Path(split_dir)
    if not (split_dir / "split.json").is_file():
        raise FileNotFoundError(f"No split at {split_dir}. Create one with `make-splits`.")
    split = {s: (split_dir / f"{s}.txt").read_text("utf-8").split() for s in SPLITS}
    return split, json.loads((split_dir / "split.json").read_text("utf-8"))
