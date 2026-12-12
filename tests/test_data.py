import numpy as np
import pytest

from roadvision.config import AugmentConfig
from roadvision.datasets.comma10k import Comma10kDataset, discover, parse_name
from roadvision.datasets.masks import ids_to_rgb, read_rgb, write_rgb
from roadvision.datasets.splits import (
    check_split,
    devices_of,
    group_split,
    load_split,
    make_split,
)
from roadvision.datasets.transforms import eval_transform, train_transform
from roadvision.datasets.validation import is_clean, validate_dataset
from tests.conftest import frame_name

IMAGES = [f"imgs/{frame_name(i, (i * i) % 37)}" for i in range(400)]


def test_parse_both_filename_layouts():
    a = parse_name("imgs/0000_0085e9e41513078a_2018-08-19--13-26-08_11_864.png")
    b = parse_name("imgs2/00000_e_20f59690c1da9379_2021-02-08--09-26-00_7_646.png")
    assert (a.device, a.segment, a.frame) == ("0085e9e41513078a", 11, 864)
    assert b.device == "20f59690c1da9379"
    assert parse_name("holiday.png") is None


def test_split_is_reproducible_and_ignores_input_order():
    assert group_split(IMAGES, seed=7) == group_split(IMAGES[::-1], seed=7)
    assert group_split(IMAGES, seed=7) != group_split(IMAGES, seed=8)


def test_split_has_no_image_or_device_overlap():
    split, meta = make_split(IMAGES, seed=3)
    everything = split["train"] + split["val"] + split["test"]
    assert sorted(everything) == sorted(IMAGES)
    assert not devices_of(split["train"]) & devices_of(split["val"])
    assert not devices_of(split["train"]) & devices_of(split["test"])
    assert not devices_of(split["val"]) & devices_of(split["test"])
    assert "not an official" in meta["name"]


def test_pinned_device_lands_in_test_only():
    device = f"{0:016x}"
    split, meta = make_split(IMAGES, test_devices=(device,))
    assert device in devices_of(split["test"]) and device not in devices_of(split["train"])
    assert meta["pinned_test_devices"] == [device]
    with pytest.raises(ValueError, match="not in the dataset"):
        make_split(IMAGES, test_devices=("f" * 16,))


def test_check_split_detects_leakage():
    a, b = f"imgs/{frame_name(1, 5)}", f"imgs/{frame_name(2, 5)}"
    with pytest.raises(ValueError, match="device"):
        check_split({"train": [a], "val": [b], "test": []}, grouped=True)
    with pytest.raises(ValueError, match="duplicated"):
        check_split({"train": [a], "val": [a], "test": []}, grouped=False)


def test_suffix9_matches_the_readme_convention():
    images = [f"imgs/{frame_name(i, i, frame=i)}" for i in range(40)]
    split, _ = make_split(images, strategy="suffix9")
    assert len(split["val"]) == 4 and all(i.endswith("9.png") for i in split["val"])


def test_unparseable_names_need_the_explicit_fallback():
    with pytest.raises(ValueError, match="hash"):
        make_split(["imgs/a.png", "imgs/b.png"])
    split, meta = make_split(["imgs/a.png", "imgs/b.png"], strategy="hash")
    assert sum(map(len, split.values())) == 2 and meta["grouped_by"] is None


def test_saved_split_loads_back(tiny_split):
    split, meta = load_split(tiny_split)
    assert {k: len(v) for k, v in split.items()} == meta["counts"]


def test_interior_subset_is_refused(tiny_root):
    with pytest.raises(ValueError, match="six-class"):
        discover(tiny_root, ("imgsd",))


def test_validator_reports_every_problem_type(tiny_root):
    assert is_clean(validate_dataset(tiny_root))
    names = sorted(p.name for p in (tiny_root / "masks").iterdir())
    (tiny_root / "masks" / names[0]).unlink()
    write_rgb(tiny_root / "masks" / names[1], np.full((48, 64, 3), 7, np.uint8))
    write_rgb(tiny_root / "masks" / names[2], ids_to_rgb(np.zeros((10, 10), np.uint8)))
    (tiny_root / "imgs" / names[3]).write_bytes(b"not a png")
    report = validate_dataset(tiny_root)
    assert not is_clean(report)
    assert report["missing_masks"] == [f"imgs/{names[0]}"]
    assert report["masks_with_unknown_colors"] == {f"masks/{names[1]}": {"#070707": 48 * 64}}
    assert report["dimension_mismatches"][0]["path"] == f"imgs/{names[2]}"
    assert report["unreadable"][0]["path"] == f"imgs/{names[3]}"


def test_augmentation_keeps_image_and_mask_aligned():
    """Encode the class ID in the image; after geometry the two must still agree."""
    ids = np.kron(np.arange(20).reshape(4, 5) % 5, np.ones((40, 40))).astype(np.uint8)
    image = np.repeat((ids * 50)[..., None], 3, 2)
    cfg = AugmentConfig(photometric=0, blur_noise=0)
    transform = train_transform(96, 128, cfg)
    transform.set_random_seed(0)
    for _ in range(10):
        out = transform(image=image, mask=ids)
        assert out["mask"].shape == (96, 128)
        assert set(np.unique(out["mask"])) <= set(range(5))
        agree = np.abs(out["image"][..., 0].astype(int) - out["mask"].astype(int) * 50) < 25
        assert agree.mean() > 0.93  # only interpolated borders may differ


def test_photometric_augmentation_never_touches_the_mask():
    ids = np.random.default_rng(0).integers(0, 5, (64, 64), dtype=np.uint8)
    cfg = AugmentConfig(crop_scale_min=1, hflip=0, photometric=1, blur_noise=1, synthetic_weather=1)
    weather_only = [t for t in train_transform(64, 64, cfg).transforms[2:]]
    import albumentations as A

    out = A.Compose(weather_only)(image=np.full((64, 64, 3), 90, np.uint8), mask=ids)
    assert np.array_equal(out["mask"], ids)
    assert not np.array_equal(out["image"], np.full((64, 64, 3), 90, np.uint8))


def test_dataset_item_types(tiny_root):
    ds = Comma10kDataset(tiny_root, discover(tiny_root).images, eval_transform(32, 64))
    x, y = ds[0]
    assert x.shape == (3, 32, 64) and str(x.dtype) == "torch.float32" and x.max() > 1
    assert y.shape == (32, 64) and str(y.dtype) == "torch.int64" and y.max() < 5


def test_corrupt_image_error_names_the_file(tmp_path):
    (tmp_path / "x.png").write_bytes(b"")
    with pytest.raises(OSError, match="x.png"):
        read_rgb(tmp_path / "x.png")
