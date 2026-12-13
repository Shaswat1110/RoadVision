import numpy as np
import pytest

from roadvision.constants import CLASS_NAMES, NUM_CLASSES
from roadvision.evaluation import error_analysis as ea
from roadvision.evaluation import robustness
from roadvision.evaluation.boundaries import (
    boundary_counts,
    distance_to,
    mask_boundary,
    precision_recall_f1,
)


def scene(lane_x=40):
    """Undrivable above, road below, one 4 px wide marking."""
    ids = np.full((80, 100), 2, np.uint8)
    ids[30:] = 0
    ids[40:70, lane_x : lane_x + 4] = ea.LANE
    return ids


def test_image_border_is_not_a_boundary():
    mask = np.zeros((10, 10), bool)
    mask[4:] = True
    edge = mask_boundary(mask)
    assert edge[4].all() and edge.sum() == 10


def test_distance_to_nothing_is_infinite():
    assert np.isinf(distance_to(np.zeros((3, 3), bool))).all()


def test_boundary_score_depends_on_tolerance():
    truth, shifted = scene(40), scene(46)
    f1 = precision_recall_f1(boundary_counts(shifted, truth, (2, 6)))[ea.LANE, :, 2]
    assert f1[0] < 1 and f1[1] == 1
    perfect = precision_recall_f1(boundary_counts(truth, truth, (2,)))
    assert perfect[ea.LANE, 0].tolist() == [1, 1, 1]
    assert np.isnan(perfect[CLASS_NAMES.index("movable"), 0]).all()  # absent, so undefined


def test_lane_measurements_by_hand():
    truth, pred = scene(40), scene(42)  # half of the marking is found
    stats = ea.measure(pred, truth, np.zeros(truth.shape, np.float32))
    lanes = ea.summarize(ea.ImageStats.total([stats]), 1)["lanes"]
    assert lanes["tolerance"][0]["recall"] == pytest.approx(0.5)
    assert lanes["tolerance"][2]["recall"] == 1  # two pixels of slack
    assert lanes["missed_as"]["road"] == 1
    assert lanes["predicted_to_true_area"] == 1
    widths = {w["label"]: w["markings"] for w in lanes["by_width"]}
    assert widths["0-4 px"] == 1 and sum(widths.values()) == 1
    assert sum(r["pixel_share"] for r in lanes["by_row"]) == pytest.approx(1)


def test_auroc_by_hand():
    # Wrong pixels sit in the highest bin, right ones in the lowest.
    assert ea._auroc(np.array([0, 5]), np.array([5, 0])) == 1
    assert ea._auroc(np.array([5, 5]), np.array([5, 5])) == 0.5
    assert ea._auroc(np.array([0, 0]), np.array([5, 0])) is None


def test_label_ceiling_hurts_thin_markings_most():
    truth = scene()
    coarse = ea.label_ceiling(truth, truth.shape, 4, "cpu")
    assert np.trace(ea.label_ceiling(truth, truth.shape, 1, "cpu")) == truth.size
    iou = ea.metrics.iou_per_class(coarse)
    assert iou[ea.LANE] < iou[0] <= 1


def test_disagreement_shares():
    counts = np.zeros((NUM_CLASSES, 5), np.int64)
    counts[0] = [80, 10, 4, 2, 4]
    r = ea.compare_outcomes(["a", "b"], counts)
    assert r["all"]["differ"] == pytest.approx(0.1)
    assert r["all"]["only_a_right"] == pytest.approx(0.4)
    # A is wrong on 10 + 2 + 4 pixels; B is wrong on 14 of those too.
    assert r["a_errors_shared"] == pytest.approx(14 / 16)


@pytest.mark.parametrize("name", list(robustness.CORRUPTIONS))
def test_corruptions_get_stronger_and_are_repeatable(name):
    rng = np.random.default_rng(0)
    rgb = np.repeat(rng.integers(40, 200, (64, 16, 3), dtype=np.uint8), 6, axis=1)
    out = [robustness.corrupt(rgb, name, s, seed=1) for s in range(3)]
    assert all(o.shape == rgb.shape and o.dtype == np.uint8 for o in out)
    change = [np.abs(o.astype(int) - rgb).mean() for o in out]
    assert 0 < change[0] < change[1] < change[2]
    assert np.array_equal(out[2], robustness.corrupt(rgb, name, 2, seed=1))
