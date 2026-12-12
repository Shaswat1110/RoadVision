"""Dashboard logic without a browser. Uses a random-weight model saved as a real checkpoint."""

import numpy as np
import pytest

gr = pytest.importorskip("gradio")

from roadvision.constants import CLASS_NAMES  # noqa: E402
from roadvision.models.checkpoints import save_checkpoint  # noqa: E402
from roadvision.models.factory import build_model  # noqa: E402
from roadvision.ui import app  # noqa: E402


def test_missing_checkpoint_shows_instructions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    board = app.Dashboard(None, "cpu")
    assert board.models == {}
    html = " ".join(str(b.value) for b in board.build().blocks.values() if hasattr(b, "value"))
    assert "No checkpoint found" in html and "fetch-demo-model" in html


def test_image_mode_uses_model_output_and_rerenders_without_inference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "outputs/random/checkpoints/best.pt"
    save_checkpoint(path, build_model("segformer_b0", 64, 96, pretrained=False))
    board = app.Dashboard(None, "cpu")
    board.build()
    assert list(board.models) == ["random"]
    rgb = np.random.default_rng(0).integers(0, 256, (48, 72, 3), dtype=np.uint8)
    state, metrics, legend = board.infer_image(rgb, "random", "Native (1x)")
    assert "random" in metrics and "%" in legend

    monkeypatch.setattr(app.Predictor, "predict", lambda *a, **k: pytest.fail("re-ran inference"))
    for view in app.VIEWS:
        before, after = board.draw_image(state, view, 0.5, list(CLASS_NAMES), False, True, 0.5)
        assert before is rgb and after.shape == rgb.shape
    _, hidden = board.draw_image(state, "Overlay", 1.0, [], False, False, 0.5)
    assert np.array_equal(hidden, rgb)


def test_video_mode_without_a_file_explains_itself(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    board = app.Dashboard(None, "cpu")
    with pytest.raises(gr.Error, match="Upload a prerecorded video"):
        board.run_video(None, "x", "Native (1x)", "Overlay", 0.5, [], True, False, 0.7, False, 5)
