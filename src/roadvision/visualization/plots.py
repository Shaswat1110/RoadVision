"""Static report figures. Each reads measured values only."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from roadvision.constants import CLASS_NAMES  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "grid.color": GRID,
    }
)


def _save(fig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def learning_curves(history: list[dict], path) -> None:
    epochs = [r["epoch"] for r in history]
    marker = "o" if len(epochs) == 1 else None
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
    for key, label, color in (
        ("train_loss", "train (augmented)", BLUE),
        ("val_loss", "validation", ORANGE),
    ):
        a.plot(epochs, [r[key] for r in history], color=color, lw=2, label=label, marker=marker)
    a.set(title="Loss", xlabel="epoch")
    a.legend(frameon=False)
    b.plot(epochs, [r["val_miou"] for r in history], color=BLUE, lw=2, marker=marker)
    b.set(title="Validation mIoU (model resolution)", xlabel="epoch")
    for ax in (a, b):
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    _save(fig, path)


def confusion(cm: np.ndarray, path) -> None:
    cm = np.asarray(cm, dtype=float)
    support = cm.sum(1, keepdims=True)
    norm = np.divide(cm, support, out=np.zeros_like(cm), where=support > 0)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set(xlabel="predicted", ylabel="ground truth", title="Share of each true class's pixels")
    for i in range(len(cm)):
        for j in range(len(cm)):
            color = "white" if norm[i, j] > 0.55 else INK
            ax.text(j, i, f"{norm[i, j]:.1%}", ha="center", va="center", color=color, fontsize=9)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    _save(fig, path)


def class_iou(metrics: dict, path) -> None:
    ci = metrics.get("bootstrap_95ci", {}).get("per_class", {})
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for y, name in enumerate(CLASS_NAMES):
        value = metrics["per_class"][name]["iou"]
        if value is None:
            ax.text(0.01, y, "n/a (absent)", va="center", color=MUTED)
            continue
        ax.barh(y, value, height=0.55, color=BLUE)
        end = value
        if ci.get(name):
            lo, hi = ci[name]
            ax.plot([lo, hi], [y, y], color=INK, lw=1.2, solid_capstyle="butt")
            end = max(value, hi)
        ax.text(end + 0.012, y, f"{value:.3f}", va="center", color=INK)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.1), xlabel="IoU", title="IoU by class (line: 95% CI over devices)")
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    _save(fig, path)


def reliability(calibration: dict, path) -> None:
    bins = [b for b in calibration["bins"] if b["pixels"]]
    x = [b["mean_confidence"] for b in bins]
    y = [b["accuracy"] for b in bins]
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=5)
    ax.text(0.05, 0.93, f"ECE = {calibration['ece']:.4f}", color=INK)
    ax.text(0.05, 0.86, "dashed: perfectly calibrated", color=MUTED, fontsize=9)
    ax.set(xlabel="softmax confidence", ylabel="pixel accuracy", title="Reliability")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.grid(True)
    ax.set_axisbelow(True)
    _save(fig, path)
