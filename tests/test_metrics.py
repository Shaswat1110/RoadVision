import math

import numpy as np
import pytest
import torch

from roadvision.evaluation.metrics import (
    Calibration,
    bootstrap_ci,
    confusion_matrix,
    iou_per_class,
    mean_iou,
    paired_difference,
    pixel_accuracy,
    summarize,
)


def test_confusion_matrix_rows_are_truth():
    cm = confusion_matrix(torch.tensor([0, 1, 1, 2]), torch.tensor([0, 0, 1, 2]), n=3)
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_hand_calculated_iou():
    # truth 0 0 0 1 / pred 0 0 1 1 -> IoU0 = 2/3, IoU1 = 1/2
    cm = confusion_matrix(torch.tensor([0, 0, 1, 1]), torch.tensor([0, 0, 0, 1])).numpy()
    iou = iou_per_class(cm)
    assert iou[0] == pytest.approx(2 / 3) and iou[1] == pytest.approx(1 / 2)
    assert np.isnan(iou[2:]).all()  # absent classes are undefined
    assert mean_iou(cm) == pytest.approx((2 / 3 + 1 / 2) / 2)  # and excluded from the mean
    assert pixel_accuracy(cm) == pytest.approx(3 / 4)


def test_false_positive_on_absent_class_scores_zero_not_nan():
    cm = confusion_matrix(torch.tensor([3, 0]), torch.tensor([0, 0])).numpy()
    assert iou_per_class(cm)[3] == 0


def test_empty_matrix_is_nan():
    assert math.isnan(mean_iou(np.zeros((5, 5))))


def test_summary_serializes_absent_classes_as_null():
    s = summarize(confusion_matrix(torch.tensor([0]), torch.tensor([0])).numpy())
    assert s["per_class"]["road"]["iou"] == 1 and s["per_class"]["movable"]["iou"] is None


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        confusion_matrix(torch.zeros(2, 2), torch.zeros(4))


def test_bootstrap_interval_brackets_the_estimate():
    rng = np.random.default_rng(0)
    per_image = rng.integers(1, 20, (60, 5, 5)) + 80 * np.eye(5, dtype=int)
    ci = bootstrap_ci(per_image, [f"d{i % 20}" for i in range(60)], n=300)
    lo, hi = ci["miou"]
    assert lo < mean_iou(per_image.sum(0)) < hi


def test_paired_difference():
    rng = np.random.default_rng(0)
    base = rng.integers(1, 20, (60, 5, 5)) + 80 * np.eye(5, dtype=int)
    groups = [f"d{i % 20}" for i in range(60)]
    same = paired_difference(base, base, groups, n=200)["difference"]["miou"]
    assert same == {"value": 0.0, "ci95": [0.0, 0.0]}
    better = base + 10 * np.eye(5, dtype=int)
    d = paired_difference(better, base, groups, n=200)["difference"]["miou"]
    assert d["value"] == pytest.approx(mean_iou(better.sum(0)) - mean_iou(base.sum(0)))
    assert 0 < d["ci95"][0] < d["value"] < d["ci95"][1]


def test_calibration_error_by_hand():
    c = Calibration(bins=10)
    # 90% confident but right half the time: ECE = 0.4
    c.update(torch.full((10,), 0.9), torch.tensor([1, 0] * 5))
    assert c.result()["ece"] == pytest.approx(0.4, abs=1e-5)
