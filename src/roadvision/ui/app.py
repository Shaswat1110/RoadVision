"""Local Gradio dashboard. Everything shown is computed from a real checkpoint on this machine."""

from __future__ import annotations

import os

# Must be set before gradio is imported.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import random  # noqa: E402
import tempfile  # noqa: E402
from functools import lru_cache  # noqa: E402
from html import escape  # noqa: E402
from pathlib import Path  # noqa: E402

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from roadvision.constants import (  # noqa: E402
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    DISCLAIMER,
    hex_color,
)
from roadvision.datasets.masks import ids_to_rgb, read_rgb  # noqa: E402
from roadvision.inference.predictor import Predictor  # noqa: E402
from roadvision.inference.video import (  # noqa: E402
    RenderOptions,
    VideoError,
    probe,
    process_video,
    render,
)
from roadvision.models import CheckpointError  # noqa: E402
from roadvision.models.checkpoints import available_checkpoints  # noqa: E402
from roadvision.visualization.overlays import class_id_set, confidence_heatmap  # noqa: E402

CSS = (Path(__file__).parent / "style.css").read_text("utf-8")
QUALITY = {"Fast (0.75x)": 0.75, "Native (1x)": 1.0, "Detailed (1.5x)": 1.5}
VIEWS = ("Overlay", "Class mask", "Confidence")
SAMPLE_VIDEO = Path("data/demo_src/comma2k19_example.mp4")
SAMPLE_SPLIT, SAMPLE_ROOT = Path("splits/comma10k_v1/test.txt"), Path("data/comma10k")

# Runs while the page is parsed, so the dark theme is in place before anything is painted.
DARK = """<script>
document.documentElement.classList.add("dark");
document.addEventListener("DOMContentLoaded", () => document.body.classList.add("dark"));
</script>"""

HEADER = f"""
<header class="rv-header">
  <div>
    <h1>RoadVision <span>Single-Camera Scene Perception Lab</span></h1>
    <p>Semantic segmentation for offline road-scene research.</p>
  </div>
  <div class="rv-badge" title="{DISCLAIMER}">Research demo — not for vehicle control</div>
</header>
"""

NO_CHECKPOINT = """
<div class="rv-empty">
  <h3>No checkpoint found</h3>
  <p>Nothing is shown until a real model is available. Either fetch comma.ai's MIT-licensed
  reference model (38 MB):</p>
  <code>python -m roadvision fetch-demo-model</code>
  <p>or train your own:</p>
  <code>python -m roadvision train --config configs/segformer_b0.yaml</code>
  <p>Then restart the app.</p>
</div>
"""


def cards(items: list[tuple[str, str]]) -> str:
    cells = "".join(
        f'<div class="rv-card"><span>{escape(k)}</span><strong>{escape(v)}</strong></div>'
        for k, v in items
    )
    return f'<div class="rv-cards">{cells}</div>'


def legend(fractions: np.ndarray | None = None) -> str:
    """Legend; after inference it doubles as the per-class area readout."""
    rows = []
    for i, name in enumerate(CLASS_NAMES):
        area, track = "", ""
        if fractions is not None:
            pct = 100 * float(fractions[i])
            area = f"<b>{pct:.1f}%</b>"
            track = (
                f'<div class="rv-track"><i style="width:{pct:.2f}%;'
                f'background:{hex_color(i)}"></i></div>'
            )
        rows.append(
            f'<li><i class="rv-swatch" style="background:{hex_color(i)}"></i>'
            f"<div><div class='rv-row'><em>{name}</em>{area}</div>{track}"
            f"<small>{CLASS_DESCRIPTIONS[i]}</small></div></li>"
        )
    title = "Share of frame by class" if fractions is not None else "Classes"
    return f'<div class="rv-legend"><h4>{title}</h4><ul>{"".join(rows)}</ul></div>'


class Dashboard:
    def __init__(self, checkpoint: str | None, device: str):
        self.device = device
        self.models = available_checkpoints()
        if checkpoint:
            predictor = Predictor.load(checkpoint, device)  # fail at startup, not on first click
            label = next(
                (k for k, v in self.models.items() if Path(v) == Path(checkpoint)), predictor.name
            )
            if checkpoint == "comma":
                label = "comma.ai reference U-Net"
            self.models = {label: self.models.get(label, checkpoint)} | self.models
        self.predictor = lru_cache(maxsize=2)(lambda ref: Predictor.load(ref, device))
        # Rendered videos live here and vanish when the app exits.
        self.tmp = tempfile.TemporaryDirectory(prefix="roadvision_", ignore_cleanup_errors=True)

    def _load(self, label: str) -> Predictor:
        try:
            return self.predictor(self.models[label])
        except (CheckpointError, RuntimeError, OSError) as exc:
            raise gr.Error(str(exc), title="Could not load the model") from exc

    # -- image mode --------------------------------------------------------------------------
    def infer_image(self, rgb, label: str, quality: str):
        """Run the network once; display controls then re-render from the cached prediction."""
        if rgb is None:
            return None, cards([("status", "Upload an image to begin")]), legend()
        predictor = self._load(label)
        scale = QUALITY[quality]
        h, w = rgb.shape[:2]
        size = predictor.input_size(h, w, scale)
        if getattr(predictor, "_warm", None) != size:
            predictor.predict(rgb, scale)  # exclude one-off kernel compilation from the latency
            predictor._warm = size
        p = predictor.predict(rgb, scale)
        metrics = cards(
            [
                ("checkpoint", predictor.name),
                ("device", f"{predictor.device.type} · {predictor.precision}"),
                ("network input", f"{size[1]}×{size[0]}"),
                ("latency", f"{p.ms['total']:.1f} ms"),
                ("equivalent rate", f"{1e3 / p.ms['total']:.0f} FPS"),
                ("mean confidence", f"{p.mean_confidence:.3f}"),
            ]
        )
        return (rgb, p), metrics, legend(p.class_fractions())

    def draw_image(self, state, view, alpha, classes, show_legend, mark_low, threshold):
        if state is None:
            return None
        rgb, p = state
        if view == "Class mask":
            out = ids_to_rgb(p.class_ids)
        elif view == "Confidence":
            out = confidence_heatmap(p.confidence)
        else:
            out = render(
                rgb, p, self._options(view, alpha, classes, show_legend, mark_low, threshold)
            )
        return rgb, out

    @staticmethod
    def _options(view, alpha, classes, show_legend, mark_low, threshold, **extra) -> RenderOptions:
        return RenderOptions(
            alpha=alpha,
            visible=class_id_set(classes),
            legend=show_legend,
            view="confidence" if view == "Confidence" else "overlay",
            low_confidence_threshold=threshold if mark_low else None,
            **extra,
        )

    # -- video mode --------------------------------------------------------------------------
    def run_video(
        self,
        path,
        label,
        quality,
        view,
        alpha,
        classes,
        show_legend,
        mark_low,
        threshold,
        side_by_side,
        max_seconds,
        progress=gr.Progress(),  # noqa: B008  (Gradio's documented injection pattern)
    ):
        if not path:
            raise gr.Error("Upload a prerecorded video first.", title="No video")
        predictor = self._load(label)
        for old in Path(self.tmp.name).glob("*.mp4"):
            old.unlink(missing_ok=True)
        options = self._options(
            "Overlay" if view == "Class mask" else view,
            1.0 if view == "Class mask" else alpha,
            classes,
            show_legend,
            mark_low,
            threshold,
            side_by_side=side_by_side,
            scale=QUALITY[quality],
        )

        def report(done: int, total: int) -> None:
            if done % 5 == 0 or done == total:
                progress((done, total or None), desc="Segmenting", unit="frames")

        try:
            limit = max(1, round(max_seconds * probe(path)["fps"]))
            out = Path(self.tmp.name) / f"{Path(path).stem}_roadvision.mp4"
            s = process_video(predictor, path, out, options, max_frames=limit, progress=report)
        except VideoError as exc:
            raise gr.Error(str(exc), title="Could not process this video") from exc
        metrics = cards(
            [
                ("checkpoint", predictor.name),
                ("device", f"{s['device']} · {s['precision']}"),
                ("network input", s["input_size"].replace("x", "×")),
                ("inference", f"{s['inference_ms_mean']:.1f} ms (p95 {s['inference_ms_p95']:.1f})"),
                ("full pipeline", f"{s['pipeline_fps']:.1f} FPS"),
                ("frames", f"{s['frames_processed']} at {s['source']['fps']:.4g} FPS source"),
                ("mean confidence", f"{s['mean_confidence']:.3f}"),
            ]
        )
        return s["output"], metrics, legend(np.array(list(s["class_area"].values())))

    # -- layout ------------------------------------------------------------------------------
    def build(self) -> gr.Blocks:
        labels = list(self.models)
        has_images = SAMPLE_SPLIT.is_file() and (SAMPLE_ROOT / "imgs").is_dir()
        # delete_cache: sweep uploads and results older than an hour, every ten minutes.
        with gr.Blocks(title="RoadVision", delete_cache=(600, 3600), fill_width=True) as demo:
            gr.HTML(HEADER)
            if not labels:
                gr.HTML(NO_CHECKPOINT)
                return demo
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=290, elem_classes="rv-side"):
                    model = gr.Dropdown(labels, value=labels[0], label="Model checkpoint")
                    quality = gr.Radio(list(QUALITY), value="Native (1x)", label="Input resolution")
                    view = gr.Radio(list(VIEWS), value="Overlay", label="View")
                    alpha = gr.Slider(0, 1, 0.5, step=0.05, label="Overlay opacity")
                    classes = gr.CheckboxGroup(
                        list(CLASS_NAMES), value=list(CLASS_NAMES), label="Visible classes"
                    )
                    show_legend = gr.Checkbox(True, label="Draw legend on output")
                    mark_low = gr.Checkbox(False, label="Highlight low-confidence pixels")
                    threshold = gr.Slider(
                        0.25,
                        0.99,
                        0.7,
                        step=0.01,
                        label="Confidence threshold",
                        info="Softmax confidence is uncalibrated and is not a hazard signal.",
                    )
                with gr.Column(scale=4, min_width=520):
                    with gr.Tab("Image"):
                        with gr.Row(equal_height=True):
                            source = gr.Image(
                                label="Input image", sources=["upload", "clipboard"], height=430
                            )
                            slider = gr.ImageSlider(
                                label="Drag to compare: original | processed",
                                interactive=False,
                                max_height=430,
                                format="png",
                            )
                        if has_images:
                            sample = gr.Button("Load a random comma10k test-split image")
                        image_cards = gr.HTML(cards([("status", "Upload an image to begin")]))
                        image_legend = gr.HTML(legend())
                        state = gr.State(None, time_to_live=3600)
                    with gr.Tab("Video"):
                        with gr.Row(equal_height=True):
                            clip = gr.Video(
                                label="Input video (prerecorded)", sources=["upload"], height=430
                            )
                            rendered = gr.Video(
                                label="Processed video",
                                interactive=False,
                                height=430,
                                autoplay=True,
                            )
                        with gr.Row():
                            side = gr.Checkbox(False, label="Render side by side with original")
                            seconds = gr.Slider(
                                1, 300, 20, step=1, label="Process at most (seconds)"
                            )
                        with gr.Row():
                            if SAMPLE_VIDEO.is_file():
                                sample_clip = gr.Button("Load sample clip (comma2k19, MIT)")
                                sample_clip.click(lambda: str(SAMPLE_VIDEO), None, clip)
                            run = gr.Button("Process video", variant="primary")
                        video_cards = gr.HTML(cards([("status", "Upload a video to begin")]))
                        video_legend = gr.HTML(legend())
            gr.HTML(
                f'<footer class="rv-foot">{DISCLAIMER} Media is processed on this machine '
                "and temporary files are deleted. "
                "Only process footage you are permitted to use.</footer>"
            )

            display = [view, alpha, classes, show_legend, mark_low, threshold]
            queue = {"concurrency_id": "gpu", "concurrency_limit": 1}
            gr.on(
                [source.change, model.change, quality.change],
                self.infer_image,
                [source, model, quality],
                [state, image_cards, image_legend],
                **queue,
            ).then(self.draw_image, [state, *display], slider, show_progress="hidden")
            gr.on(
                [c.change for c in display],
                self.draw_image,
                [state, *display],
                slider,
                show_progress="hidden",
                trigger_mode="always_last",
            )
            if has_images:
                names = SAMPLE_SPLIT.read_text("utf-8").split()
                sample.click(lambda: read_rgb(SAMPLE_ROOT / random.choice(names)), None, source)
            run.click(
                self.run_video,
                [clip, model, quality, *display, side, seconds],
                [rendered, video_cards, video_legend],
                **queue,
            )
        return demo


def launch(checkpoint: str | None, device: str, port: int, open_browser: bool) -> None:
    sans = ["ui-sans-serif", "system-ui", "Segoe UI", "sans-serif"]
    theme = gr.themes.Base(
        primary_hue="teal",
        neutral_hue="slate",
        font=sans,  # plain strings, not GoogleFont: no third-party request
        font_mono=["ui-monospace", "Consolas", "monospace"],
    )
    demo = Dashboard(checkpoint, device).build()
    demo.launch(
        server_name="127.0.0.1",  # local only; never exposed on the network
        server_port=port,
        share=False,
        inbrowser=open_browser,
        theme=theme,
        css=CSS,
        head=DARK,
        footer_links=[],
        run_history=False,  # default stores uploads in browser history
        max_file_size="2gb",
    )
