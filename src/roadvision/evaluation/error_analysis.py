"""Where and why do the models fail? Runs on the validation split only.

One pass over the images feeds every measurement. It also stores each prediction, so the web app
can filter and show any validation image without running a model.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from roadvision.constants import CLASS_NAMES, NUM_CLASSES
from roadvision.datasets.comma10k import Comma10kDataset, parse_name
from roadvision.device import environment
from roadvision.evaluation import metrics
from roadvision.evaluation.boundaries import (
    boundary_counts,
    class_edges,
    distance_to,
    precision_recall_f1,
)
from roadvision.evaluation.evaluator import _prefetch
from roadvision.inference.predictor import Predictor

LANE = CLASS_NAMES.index("lane markings")
BOUNDARY_TOLERANCES = (2, 4, 8)
EDGE_BINS = (2, 4, 8, 16, 32)  # upper limits; a last bin holds everything further away
LANE_TOLERANCES = (0, 1, 2, 4, 8)
LANE_WIDTHS = (4, 8, 16, 32)  # upper limits for the widest point of a marking
ROWS = 10
ENTROPY_BINS = 100
GRID = (36, 48)  # error heatmap: rows, columns
CEILING_STRIDES = (1, 4)


@dataclass
class ImageStats:
    """What one image adds. Plain count arrays, so the split's total is just a sum."""

    confusion: np.ndarray
    boundary: np.ndarray
    edge_distance: np.ndarray  # (bins, 2): errors, pixels
    entropy: np.ndarray  # (classes, 2, bins): wrong/right by true class
    lane_tolerance: np.ndarray  # (tolerances, 4)
    lane_width: np.ndarray  # (bins, 4): markings, half-found markings, hit pixels, pixels
    lane_rows: np.ndarray  # (rows, 3): hits, true pixels, predicted pixels
    grid: np.ndarray  # (classes, rows, columns): share of the cell's pixels that are wrong

    @classmethod
    def total(cls, items: list[ImageStats]) -> dict[str, np.ndarray]:
        return {f.name: sum(getattr(i, f.name) for i in items) for f in fields(cls)}


def measure(pred: np.ndarray, truth: np.ndarray, entropy: np.ndarray) -> ImageStats:
    wrong = pred != truth
    confusion = metrics.confusion_matrix(torch.from_numpy(pred), torch.from_numpy(truth)).numpy()

    distance = np.digitize(distance_to(class_edges(truth)), EDGE_BINS, right=True)
    n = len(EDGE_BINS) + 1
    counts = [np.bincount(d, minlength=n) for d in (distance[wrong], distance.ravel())]

    level = (entropy * ENTROPY_BINS).astype(np.int64).clip(0, ENTROPY_BINS - 1)
    key = (truth.astype(np.int64) * 2 + ~wrong) * ENTROPY_BINS + level
    by_entropy = np.bincount(key.ravel(), minlength=NUM_CLASSES * 2 * ENTROPY_BINS)

    cells = [
        cv2.resize(
            (wrong & (truth == c)).astype(np.float32), GRID[::-1], interpolation=cv2.INTER_AREA
        )
        for c in range(NUM_CLASSES)
    ]
    return ImageStats(
        confusion,
        boundary_counts(pred, truth, BOUNDARY_TOLERANCES),
        np.stack(counts, axis=1),
        by_entropy.reshape(NUM_CLASSES, 2, ENTROPY_BINS),
        *_lanes(pred == LANE, truth == LANE),
        np.stack(cells),
    )


def _lanes(pred: np.ndarray, truth: np.ndarray):
    to_truth, to_pred = distance_to(truth)[pred], distance_to(pred)[truth]
    tolerance = np.array(
        [
            [(to_truth <= t).sum(), to_truth.size, (to_pred <= t).sum(), to_pred.size]
            for t in LANE_TOLERANCES
        ]
    )

    width = np.zeros((len(LANE_WIDTHS) + 1, 4), np.int64)
    count, labels = cv2.connectedComponents(truth.astype(np.uint8), connectivity=8)
    if count > 1:
        inside = cv2.distanceTransform(truth.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        pixels = np.bincount(labels.ravel(), minlength=count)[1:]
        hits = np.bincount(labels[pred & truth], minlength=count)[1:]
        widest = np.zeros(count, np.float32)
        np.maximum.at(widest, labels[truth], inside[truth])
        bins = np.digitize(2 * widest[1:], LANE_WIDTHS, right=True)
        for column, values in enumerate((np.ones_like(pixels), hits * 2 >= pixels, hits, pixels)):
            np.add.at(width[:, column], bins, values)

    band = np.arange(truth.shape[0]) * ROWS // truth.shape[0]
    rows = np.zeros((ROWS, 3), np.int64)
    for column, mask in enumerate((pred & truth, truth, pred)):
        np.add.at(rows[:, column], band, mask.sum(1))
    return tolerance, width, rows


def label_ceiling(truth: np.ndarray, size: tuple[int, int], stride: int, device) -> np.ndarray:
    """What output resolution alone costs: shrink the labels to `size / stride`, enlarge them back.

    Uses the predictor's own bilinear upsampling and argmax. It is a reference point, not a strict
    upper bound: a network is free to output sharper logits than area-averaged labels.
    """
    with torch.inference_mode():
        t = torch.from_numpy(truth).to(device).long()
        one_hot = F.one_hot(t, NUM_CLASSES).permute(2, 0, 1)[None].float()
        small = F.interpolate(one_hot, (size[0] // stride, size[1] // stride), mode="area")
        back = F.interpolate(small, truth.shape, mode="bilinear", align_corners=False)
        return metrics.confusion_matrix(back.argmax(1)[0], t).cpu().numpy()


def analyze(
    predictors: list[Predictor],
    root: str | Path,
    images: list[str],
    split_meta: dict,
    class_shares: dict[str, float],
    out_dir: Path,
    scales: tuple[float, ...] = (),
) -> dict:
    dataset = Comma10kDataset(root, images)
    parsed = [parse_name(i) for i in images]
    devices = [p.device if p else i for p, i in zip(parsed, images, strict=True)]
    names = [p.name for p in predictors]
    for name in names:
        for kind in ("pred", "entropy"):
            (out_dir / name / kind).mkdir(parents=True, exist_ok=True)

    n = len(images)
    stats: dict[str, list[ImageStats]] = {m: [] for m in names}
    rows: dict[str, list[dict]] = {m: [] for m in names}
    ceiling = np.zeros((len(CEILING_STRIDES), NUM_CLASSES, NUM_CLASSES), np.int64)
    scaled = np.zeros((len(names), len(scales), n, NUM_CLASSES, NUM_CLASSES), np.int64)
    # Columns: both right, same wrong answer, only A right, only B right, two different wrongs.
    versus = np.zeros((NUM_CLASSES, 5), np.int64)
    size = (predictors[0].spec.height, predictors[0].spec.width)

    with ThreadPoolExecutor(4) as pool:
        bar = tqdm(_prefetch(dataset), total=n, desc="analyze val", mininterval=10)
        for i, (rgb, truth) in enumerate(bar):
            predictions = [p.predict(rgb, entropy=True) for p in predictors]
            measured = list(
                pool.map(lambda p, t=truth: measure(p.class_ids, t, p.entropy), predictions)
            )
            for k, stride in enumerate(CEILING_STRIDES):
                ceiling[k] += label_ceiling(truth, size, stride, predictors[0].device)
            for m, predictor in enumerate(predictors):
                for s, scale in enumerate(scales):
                    ids = torch.from_numpy(predictor.predict(rgb, scale).class_ids)
                    scaled[m, s, i] = metrics.confusion_matrix(ids, torch.from_numpy(truth))

            disagreement = None
            if len(predictions) == 2:
                a, b = (p.class_ids for p in predictions)
                outcome = np.select(
                    [(a == b) & (a == truth), a == b, a == truth, b == truth], [0, 1, 2, 3], 4
                )
                key = truth.astype(np.int64) * 5 + outcome
                versus += np.bincount(key.ravel(), minlength=NUM_CLASSES * 5).reshape(-1, 5)
                disagreement = float((a != b).mean())

            stem = Path(images[i]).stem
            common = {
                "name": stem,
                "truth_share": _named(np.bincount(truth.ravel(), minlength=5) / truth.size),
                "mean_luma": float(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).mean()),
                "disagreement": disagreement,
            }
            for name, p, s in zip(names, predictions, measured, strict=True):
                stats[name].append(s)
                rows[name].append(
                    common
                    | {
                        "miou": metrics.mean_iou(s.confusion),
                        "pixel_accuracy": metrics.pixel_accuracy(s.confusion),
                        "iou": _named(metrics.iou_per_class(s.confusion)),
                        "mean_entropy": float(p.entropy.mean()),
                    }
                )
                _store(out_dir / name, stem, p)

    result = {
        "split": "val",
        "split_fingerprint": split_meta["dataset_fingerprint_sha256"],
        "images": n,
        "devices": len(set(devices)),
        "environment": environment(predictors[0].device),
        "native_px_per_network_px": rgb.shape[1] / size[1],
        "dataset_pixel_share": class_shares,
        "label_ceiling": [
            {
                "output_size": f"{size[1] // s}x{size[0] // s}",
                "stride": s,
                "miou": metrics.mean_iou(cm),
                "iou": _named(metrics.iou_per_class(cm)),
            }
            for s, cm in zip(CEILING_STRIDES, ceiling, strict=True)
        ],
        "disagreement": compare_outcomes(names, versus) if len(names) == 2 else None,
        "models": {},
    }
    for m, (name, predictor) in enumerate(zip(names, predictors, strict=True)):
        native = np.stack([s.confusion for s in stats[name]])
        runs = {1.0: native} | {scale: scaled[m, s] for s, scale in enumerate(scales)}
        result["models"][name] = summarize(ImageStats.total(stats[name]), n) | {
            "input_scales": [
                _scale_row(scale, runs[scale], native, devices, predictor, rgb.shape[:2])
                for scale in sorted(runs)
            ]
        }
    (out_dir / "images.json").write_text(json.dumps(rows), "utf-8")
    (out_dir / "errors.json").write_text(json.dumps(result, indent=1), "utf-8")
    return result


def _store(folder: Path, stem: str, p) -> None:
    cv2.imencode(".png", p.class_ids)[1].tofile(str(folder / f"pred/{stem}.png"))
    h, w = p.class_ids.shape
    gray = (p.entropy * 255).astype(np.uint8)
    gray = cv2.resize(gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    jpg = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
    jpg.tofile(str(folder / f"entropy/{stem}.jpg"))


def _scale_row(scale, cm, native, devices, predictor: Predictor, shape) -> dict:
    h, w = predictor.input_size(*shape, scale)
    total = cm.sum(0)
    change = None
    if scale != 1:
        change = metrics.paired_difference(cm, native, devices)["difference"]
    return {
        "scale": scale,
        "input_size": f"{w}x{h}",
        "miou": metrics.mean_iou(total),
        "iou": _named(metrics.iou_per_class(total)),
        "change_from_native": change,
    }


def summarize(total: dict[str, np.ndarray], images: int) -> dict:
    """Turn summed counts into the reported numbers."""
    cm = total["confusion"]
    boundary = precision_recall_f1(total["boundary"])
    return {
        **metrics.summarize(cm),
        "boundary": {
            "tolerances_px": list(BOUNDARY_TOLERANCES),
            **{
                kind: {c: _floats(boundary[i, :, k]) for i, c in enumerate(CLASS_NAMES)}
                for k, kind in enumerate(("precision", "recall", "f1"))
            },
        },
        "edge_distance": [
            {
                "label": label,
                "error_share": _ratio(e, total["edge_distance"][:, 0].sum()),
                "pixel_share": _ratio(p, total["edge_distance"][:, 1].sum()),
                "error_rate": _ratio(e, p),
            }
            for label, (e, p) in zip(_labels(EDGE_BINS), total["edge_distance"], strict=True)
        ],
        "uncertainty": uncertainty(total["entropy"]),
        "lanes": _summarize_lanes(total, cm),
        "heatmap": {
            "rows": GRID[0],
            "columns": GRID[1],
            "classes": {
                "all": np.round(total["grid"].sum(0) / images, 4).tolist(),
                **{
                    c: np.round(total["grid"][i] / images, 4).tolist()
                    for i, c in enumerate(CLASS_NAMES)
                },
            },
        },
    }


def _summarize_lanes(total: dict[str, np.ndarray], cm: np.ndarray) -> dict:
    tolerance = precision_recall_f1(total["lane_tolerance"])
    width, rows, lane = total["lane_width"], total["lane_rows"], cm[LANE]
    return {
        "tolerance": [
            {"px": t, **dict(zip(("precision", "recall", "f1"), _floats(v), strict=True))}
            for t, v in zip(LANE_TOLERANCES, tolerance, strict=True)
        ],
        "by_width": [
            {
                "label": label,
                "markings": int(count),
                "pixel_share": _ratio(pixels, width[:, 3].sum()),
                "found_share": _ratio(found, count),
                "pixel_recall": _ratio(hits, pixels),
            }
            for label, (count, found, hits, pixels) in zip(_labels(LANE_WIDTHS), width, strict=True)
        ],
        "by_row": [
            {
                "from_top": f"{100 * i // ROWS}-{100 * (i + 1) // ROWS}%",
                "pixel_share": _ratio(t, rows[:, 1].sum()),
                "recall": _ratio(h, t),
                "precision": _ratio(h, p),
            }
            for i, (h, t, p) in enumerate(rows)
        ],
        "missed_as": {
            c: _ratio(lane[i], lane.sum() - lane[LANE])
            for i, c in enumerate(CLASS_NAMES)
            if i != LANE
        },
        "predicted_to_true_area": _ratio(cm[:, LANE].sum(), lane.sum()),
    }


def uncertainty(histogram: np.ndarray) -> dict:
    """How well does high entropy point at wrong pixels?

    AUROC is the chance that a random wrong pixel has higher entropy than a random right one.
    The rejection curve shows the error left if the most uncertain pixels were set aside.
    """
    wrong, right = histogram[:, 0].sum(0), histogram[:, 1].sum(0)
    both = wrong + right
    curve = [{"rejected": 0.0, "error_rate": _ratio(wrong.sum(), both.sum()), "errors_caught": 0.0}]
    # Walk from the most uncertain bin down.
    for removed, caught in zip(np.cumsum(both[::-1]), np.cumsum(wrong[::-1]), strict=True):
        rejected = _ratio(removed, both.sum()) or 0.0
        if rejected > 0.3:
            break
        if rejected - curve[-1]["rejected"] >= 0.002:
            curve.append(
                {
                    "rejected": rejected,
                    "error_rate": _ratio(wrong.sum() - caught, both.sum() - removed),
                    "errors_caught": _ratio(caught, wrong.sum()),
                }
            )
    levels = (np.arange(ENTROPY_BINS) + 0.5) / ENTROPY_BINS

    def mean(row: int) -> dict:
        return {
            c: _ratio((histogram[i, row] * levels).sum(), histogram[i, row].sum())
            for i, c in enumerate(CLASS_NAMES)
        }

    return {
        "auroc": _auroc(wrong, right),
        "auroc_by_class": {c: _auroc(*histogram[i]) for i, c in enumerate(CLASS_NAMES)},
        "mean_entropy_wrong": mean(0),
        "mean_entropy_right": mean(1),
        "rejection": curve,
    }


def _auroc(positive: np.ndarray, negative: np.ndarray) -> float | None:
    p, n = float(positive.sum()), float(negative.sum())
    if not p or not n:
        return None
    below = np.cumsum(negative) - negative
    return float((positive * (below + negative / 2)).sum() / (p * n))


def compare_outcomes(names: list[str], counts: np.ndarray) -> dict:
    def row(c: np.ndarray) -> dict:
        right, same_wrong, only_a, only_b, neither = c
        differ = only_a + only_b + neither
        return {
            "differ": _ratio(differ, c.sum()),
            "accuracy_when_agree": _ratio(right, right + same_wrong),
            "only_a_right": _ratio(only_a, differ),
            "only_b_right": _ratio(only_b, differ),
            "neither_right": _ratio(neither, differ),
        }

    _, same_wrong, only_a, only_b, neither = counts.sum(0)
    both_wrong = same_wrong + neither
    return {
        "a": names[0],
        "b": names[1],
        "all": row(counts.sum(0)),
        "by_true_class": {c: row(counts[i]) for i, c in enumerate(CLASS_NAMES)},
        # Of the pixels one model gets wrong, how many does the other get wrong too?
        "a_errors_shared": _ratio(both_wrong, both_wrong + only_b),
        "b_errors_shared": _ratio(both_wrong, both_wrong + only_a),
    }


def _labels(limits: tuple[int, ...]) -> list[str]:
    inner = [f"{a}-{b} px" for a, b in zip((0, *limits[:-1]), limits, strict=True)]
    return [*inner, f"over {limits[-1]} px"]


def _ratio(a, b) -> float | None:
    return float(a) / float(b) if b else None


def _floats(values) -> list[float | None]:
    return [None if not np.isfinite(v) else float(v) for v in values]


def _named(values) -> dict[str, float | None]:
    return dict(zip(CLASS_NAMES, _floats(values), strict=True))
