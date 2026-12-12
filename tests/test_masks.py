import numpy as np
import pytest

from roadvision.constants import CLASS_COLORS, CLASS_NAMES, INTERIOR_ONLY_COLOR, hex_color
from roadvision.datasets.masks import (
    UnknownMaskColorError,
    ids_to_rgb,
    nearest_known_color,
    read_rgb,
    rgb_to_ids,
    write_rgb,
)


def test_palette_is_the_documented_one():
    assert [hex_color(i) for i in range(5)] == [
        "#402020",
        "#ff0000",
        "#808060",
        "#00ff66",
        "#cc00ff",
    ]
    assert CLASS_NAMES == ("road", "lane markings", "undrivable", "movable", "my car")


def test_palette_to_ids_is_exact():
    rgb = np.array([CLASS_COLORS], dtype=np.uint8)
    assert rgb_to_ids(rgb).tolist() == [[0, 1, 2, 3, 4]]


def test_round_trip_through_png(tmp_path):
    ids = np.random.default_rng(1).integers(0, 5, (17, 23), dtype=np.uint8)
    rgb = ids_to_rgb(ids)
    write_rgb(tmp_path / "mäsk.png", rgb)  # non-ASCII name on purpose
    loaded = read_rgb(tmp_path / "mäsk.png")
    assert np.array_equal(loaded, rgb)
    assert np.array_equal(rgb_to_ids(loaded), ids)


def test_off_by_one_color_is_rejected():
    rgb = np.array([[CLASS_COLORS[0], (0x41, 0x20, 0x20)]], dtype=np.uint8)
    with pytest.raises(UnknownMaskColorError, match="#412020"):
        rgb_to_ids(rgb, "bad.png")


def test_interior_class_is_rejected_by_name():
    with pytest.raises(UnknownMaskColorError, match="interior"):
        rgb_to_ids(np.array([[INTERIOR_ONLY_COLOR]], dtype=np.uint8))


def test_repair_snaps_only_unknown_pixels():
    rgb = np.array([[(250, 5, 5), CLASS_COLORS[3]]], dtype=np.uint8)
    assert rgb_to_ids(nearest_known_color(rgb)).tolist() == [[1, 3]]


def test_out_of_range_id_is_rejected():
    with pytest.raises(ValueError):
        ids_to_rgb(np.array([[5]], dtype=np.uint8))
