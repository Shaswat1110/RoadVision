import cv2
import numpy as np
import pytest
import torch

from roadvision.cli import main
from roadvision.config import RunConfig, load_config
from roadvision.constants import CLASS_COLORS
from roadvision.inference.predictor import Predictor, fit_input_size
from roadvision.inference.video import RenderOptions, VideoError, probe, process_video
from roadvision.models import CheckpointError, build_model, load_model
from roadvision.training.losses import SegmentationLoss, dice_loss
from roadvision.training.trainer import Trainer, lr_lambda
from roadvision.visualization import overlays


@pytest.fixture(scope="module")
def predictor():
    """Randomly initialized: checks plumbing only, says nothing about accuracy."""
    torch.manual_seed(0)
    return Predictor(build_model("segformer_b0", 64, 96, pretrained=False), "cpu", name="random")


@pytest.fixture
def config(tiny_root, tiny_split, tmp_path):
    return {
        "run_name": "t",
        "output_dir": str(tmp_path / "out"),
        "device": "cpu",
        "data": dict(
            root=str(tiny_root), split_dir=str(tiny_split), height=32, width=64, workers=0
        ),
        "model": {"name": "segformer_b0", "pretrained": False},
        "train": {"epochs": 2, "batch_size": 2, "micro_batch_size": 1},
    }


@pytest.mark.parametrize("name", ["segformer_b0", "deeplabv3plus"])
def test_logits_match_input_resolution(name):
    model = build_model(name, 64, 96, pretrained=False).eval()
    with torch.inference_mode():
        assert model(torch.zeros(2, 3, 64, 96)).shape == (2, 5, 64, 96)
    groups = model.parameter_groups(1e-5, 1e-3, 0.01)
    grouped = sum(p.numel() for g in groups for p in g["params"])
    assert grouped == sum(p.numel() for p in model.parameters())
    assert {g["lr"] for g in groups} == {1e-5, 1e-3}


def test_input_size_keeps_aspect_and_budget():
    assert fit_input_size(874, 1164, 384, 512) == (384, 512)
    h, w = fit_input_size(1080, 1920, 384, 512)
    assert h % 32 == w % 32 == 0
    assert abs((w / h) / (16 / 9) - 1) < 0.08 and abs(h * w / (384 * 512) - 1) < 0.1


def test_tiny_image_inference(predictor):
    rgb = np.random.default_rng(0).integers(0, 256, (50, 70, 3), dtype=np.uint8)
    p = predictor.predict(rgb, entropy=True)
    assert p.class_ids.shape == p.confidence.shape == p.entropy.shape == (50, 70)
    assert p.class_ids.dtype == np.uint8 and p.class_ids.max() < 5
    assert 0.2 - 1e-5 <= p.confidence.min() and p.confidence.max() <= 1 + 1e-5
    assert 0 <= p.entropy.min() and p.entropy.max() <= 1 + 1e-5
    assert p.class_fractions().sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        predictor.predict(rgb.astype(np.float32))


def test_overlay_blending_and_class_toggle():
    rgb = np.full((4, 6, 3), 100, np.uint8)
    ids = np.zeros((4, 6), np.uint8)
    ids[:, 3:] = 3
    out = overlays.overlay(rgb, ids, alpha=1.0, visible={3})
    assert out.shape == rgb.shape and out.dtype == np.uint8
    assert (out[:, :3] == 100).all() and (out[0, 5] == CLASS_COLORS[3]).all()
    assert (overlays.overlay(rgb, ids, alpha=0.0) == rgb).all()
    assert (rgb == 100).all()  # input untouched


def test_every_render_layer_keeps_shape():
    rgb = np.zeros((90, 120, 3), np.uint8)
    conf = np.linspace(0.2, 1, 90 * 120, dtype=np.float32).reshape(90, 120)
    for out in (
        overlays.draw_legend(rgb),
        overlays.draw_legend(rgb, set()),
        overlays.draw_metadata(rgb, ["model", "5 ms"]),
        overlays.confidence_heatmap(conf),
        overlays.mark_low_confidence(rgb, conf, 0.5),
    ):
        assert out.shape == rgb.shape and out.dtype == np.uint8


def test_dice_is_zero_for_perfect_and_high_for_wrong():
    y = torch.randint(0, 5, (2, 16, 16))
    perfect = 50.0 * torch.nn.functional.one_hot(y, 5).permute(0, 3, 1, 2).float()
    assert dice_loss(perfect, y) < 0.01 < 0.9 < dice_loss(perfect.roll(1, 1), y)
    assert SegmentationLoss(dice_weight=1.0)(perfect, y) < 0.01


def test_lr_warms_up_then_decays_to_zero():
    f = lr_lambda(100, 0.1, 1.0)
    assert f(0) < f(5) < f(10) == 1 and f(55) == pytest.approx(0.5) and f(100) == f(150) == 0


def test_config_rejects_typos_and_bad_values(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("run_name: x\ntrain: {epochs: 2}\n")
    assert load_config(path, ["train.epochs=5", "data.limit_train=3"]).train.epochs == 5
    for bad in ("train.epoch=5", "data.height=100", "train.micro_batch_size=99"):
        with pytest.raises(ValueError):
            load_config(path, [bad])


def test_train_checkpoint_resume_evaluate(config, tiny_root, tiny_split, tmp_path, capsys):
    cfg = RunConfig.model_validate(config)
    trainer = Trainer(cfg)
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    trainer._run_epoch()
    assert any(not torch.equal(before[k], v) for k, v in trainer.model.state_dict().items())

    with pytest.raises(FileExistsError):
        Trainer(cfg)
    resumed = Trainer(cfg, resume=True)
    assert resumed.epoch == 1
    for k, v in resumed.model.state_dict().items():
        assert torch.equal(v, trainer.model.state_dict()[k])
    assert resumed.fit()["epochs"] == 2

    changed = cfg.model_copy(deep=True)
    changed.train.encoder_lr = 1.0
    with pytest.raises(CheckpointError, match="train.encoder_lr"):
        Trainer(changed, resume=True)

    best = tmp_path / "out/t/checkpoints/best.pt"
    args = ["--checkpoint", str(best), "--device", "cpu"]
    data = ["--data-root", str(tiny_root), "--split-dir", str(tiny_split)]
    assert main(["evaluate", *args, *data, "--split", "test"]) == 0
    produced = {p.name for p in (tmp_path / "out/t/eval_test").iterdir()}
    assert {"metrics.json", "per_class_iou.csv", "confusion_matrix.png"} <= produced
    assert {"gallery_random.jpg", "gallery_failures.jpg"} <= produced


def test_gradient_accumulation_matches_full_batch(config):
    x, y = torch.rand(4, 3, 32, 64) * 255, torch.randint(0, 5, (4, 32, 64))
    grads = []
    for micro in (4, 1):
        trainer = Trainer(RunConfig.model_validate(config), overwrite=True)
        trainer.model.eval()  # dropout/batch-norm off, so only accumulation differs
        trainer.micro = micro
        trainer._backward(x, y)
        grads.append(torch.cat([p.grad.flatten() for p in trainer.model.parameters()]))
    assert torch.allclose(*grads, atol=1e-5)


def test_oom_retries_with_smaller_micro_batch(config, monkeypatch):
    trainer = Trainer(RunConfig.model_validate(config))
    trainer.micro = 2
    real = trainer._backward

    def flaky(x, y):
        if trainer.micro > 1:
            raise torch.cuda.OutOfMemoryError("simulated")
        return real(x, y)

    monkeypatch.setattr(trainer, "_backward", flaky)
    trainer.step(torch.rand(2, 3, 32, 64), torch.zeros(2, 32, 64, dtype=torch.long))
    assert trainer.micro == 1


def test_missing_and_foreign_checkpoints_fail_clearly(tmp_path):
    with pytest.raises(CheckpointError, match="No checkpoint found"):
        load_model(tmp_path / "nope.pt")
    (tmp_path / "junk.pt").write_bytes(b"junk")
    with pytest.raises(CheckpointError, match="not a readable"):
        load_model(tmp_path / "junk.pt")


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "in.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.5, (98, 66))
    for i in range(9):
        out.write(np.full((66, 98, 3), i * 25, np.uint8))
    out.release()
    return path


def test_video_round_trip(predictor, clip, tmp_path):
    seen = []
    out = tmp_path / "o.mp4"
    stats = process_video(
        predictor,
        clip,
        out,
        RenderOptions(side_by_side=True),
        max_frames=6,
        progress=lambda *a: seen.append(a),
    )
    info = probe(out)
    assert stats["frames_processed"] == info["frames"] == 6 and seen[-1] == (6, 6)
    assert info["fps"] == pytest.approx(12.5) and (info["width"], info["height"]) == (196, 66)
    head = out.read_bytes()
    assert b"avc1" in head and head.index(b"moov") < head.index(b"mdat")  # H.264, faststart
    assert not list(tmp_path.glob(".*partial*"))


def test_video_errors_are_readable(predictor, clip, tmp_path):
    with pytest.raises(VideoError, match="not found"):
        probe(tmp_path / "no.mp4")
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    with pytest.raises(VideoError, match="Could not open"):
        probe(bad)
    with pytest.raises(VideoError, match="differ"):
        process_video(predictor, clip, clip)


def test_cli_reports_errors_without_traceback(capsys):
    assert main(["infer-image", "--checkpoint", "nope.pt", "--input", "x.png"]) == 2
    assert "No checkpoint found" in capsys.readouterr().err
