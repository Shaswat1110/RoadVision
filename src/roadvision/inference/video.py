"""Prerecorded-video pipeline: decode -> predict -> render -> H.264 encode."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from roadvision.constants import CLASS_NAMES, NUM_CLASSES
from roadvision.inference.predictor import Predictor
from roadvision.visualization import overlays


class VideoError(RuntimeError):
    """A user-presentable video problem."""


@dataclass
class RenderOptions:
    alpha: float = 0.5
    visible: set[int] | None = None
    legend: bool = True
    metadata: bool = True
    side_by_side: bool = False
    view: str = "overlay"  # overlay | confidence
    low_confidence_threshold: float | None = None
    scale: float = 1.0


def find_ffmpeg() -> str | None:
    """System ffmpeg if present, otherwise the static binary shipped by imageio-ffmpeg."""
    if system := shutil.which("ffmpeg"):
        return system
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


class H264Writer:
    """Pipes raw frames to ffmpeg. H.264 + yuv420p + faststart plays in every major browser."""

    def __init__(self, path: Path, width: int, height: int, fps: float):
        exe = find_ffmpeg()
        if exe is None:
            raise VideoError(
                "No ffmpeg found, so a browser-playable MP4 cannot be written. "
                "Run `pip install imageio-ffmpeg` in the project environment."
            )
        # yuv420p needs even dimensions.
        self._stderr = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
            + ["-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-", "-an"]
            + ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast"]
            + ["-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr,
        )

    def write(self, rgb: np.ndarray) -> None:
        try:
            self._proc.stdin.write(np.ascontiguousarray(rgb).data)
        except OSError as exc:
            raise VideoError(f"ffmpeg stopped while encoding: {self._error()}") from exc

    def close(self) -> None:
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        code = self._proc.wait()
        message = self._error()
        self._stderr.close()
        if code != 0:
            raise VideoError(f"ffmpeg failed (exit {code}): {message}")

    def abort(self) -> None:
        self._proc.kill()
        self._proc.wait()
        self._stderr.close()

    def _error(self) -> str:
        self._stderr.seek(0)
        return self._stderr.read().decode(errors="replace").strip()[-500:]


def probe(path: str | Path) -> dict:
    if not Path(path).is_file():
        raise VideoError(f"Video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError(f"Could not open {Path(path).name}. Is it a supported video file?")
        fps = cap.get(cv2.CAP_PROP_FPS)
        return {
            # Some containers report 0 or absurd rates; 30 is an assumption, flagged to the caller.
            "fps": fps if 1 <= fps <= 240 else 30.0,
            "fps_assumed": not 1 <= fps <= 240,
            "frames": max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        cap.release()


def render(rgb, prediction, options: RenderOptions, lines: list[str] | None = None) -> np.ndarray:
    if options.view == "confidence":
        out = overlays.confidence_heatmap(prediction.confidence)
    else:
        out = overlays.overlay(rgb, prediction.class_ids, options.alpha, options.visible)
        if options.low_confidence_threshold is not None:
            out = overlays.mark_low_confidence(
                out, prediction.confidence, options.low_confidence_threshold
            )
        if options.legend:
            out = overlays.draw_legend(out, options.visible)
    if options.metadata and lines:
        out = overlays.draw_metadata(out, lines)
    return np.concatenate([rgb, out], axis=1) if options.side_by_side else out


def process_video(
    predictor: Predictor,
    source: str | Path,
    output: str | Path,
    options: RenderOptions | None = None,
    start_time: float = 0.0,
    max_frames: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    original_output: str | Path | None = None,
) -> dict:
    """Render a processed MP4 and return measured statistics.

    `original_output` also writes the untouched frames as H.264. Browsers cannot play every codec
    OpenCV can read, and encoding the same frames keeps both videos in step. Its cost is included
    in `pipeline_fps`. An exception raised by `progress` stops the job and removes partial files.
    """
    options = options or RenderOptions()
    info = probe(source)
    output = Path(output)
    if output.resolve() == Path(source).resolve():
        raise VideoError("Output path must differ from the input video.")
    output.parent.mkdir(parents=True, exist_ok=True)
    targets = [output] + ([Path(original_output)] if original_output else [])
    partials = [t.with_name(f".{t.stem}.partial.mp4") for t in targets]

    cap = cv2.VideoCapture(str(source))
    if start_time > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)
    expected = max(info["frames"] - int(start_time * info["fps"]), 0)
    if max_frames is not None:
        expected = min(expected, max_frames) if expected else max_frames

    predictor.predict(np.zeros((info["height"], info["width"], 3), np.uint8), options.scale)  # warm
    writers: list[H264Writer] = []
    recent: deque[float] = deque(maxlen=30)
    stages: list[dict] = []
    fractions = np.zeros(NUM_CLASSES)
    confidence = 0.0
    n = 0
    size = None
    started = time.perf_counter()
    try:
        while max_frames is None or n < max_frames:
            frame_start = time.perf_counter()
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            p = predictor.predict(rgb, options.scale)
            size = p.input_size
            lines = [
                f"{predictor.name}",
                f"input {size[1]}x{size[0]}  {predictor.device.type} {predictor.precision}",
                f"inference {p.ms['total']:.1f} ms",
                f"pipeline {len(recent) / sum(recent):.1f} FPS" if recent else "pipeline -- FPS",
                f"mean confidence {p.mean_confidence:.2f} (uncalibrated)",
            ]
            frame = render(rgb, p, options, lines)
            frames = [frame, rgb][: len(targets)]
            if n == 0:
                for partial, f in zip(partials, frames, strict=True):
                    writers.append(H264Writer(partial, f.shape[1], f.shape[0], info["fps"]))
            for writer, f in zip(writers, frames, strict=True):
                writer.write(f)
            n += 1
            stages.append(p.ms)
            fractions += p.class_fractions()
            confidence += p.mean_confidence
            recent.append(time.perf_counter() - frame_start)
            if progress:
                progress(n, expected)
        if n == 0:
            raise VideoError("No frames could be decoded from this video at the requested start.")
        while writers:
            writers.pop().close()
        for partial, target in zip(partials, targets, strict=True):
            partial.replace(target)
    finally:
        cap.release()
        for writer in writers:
            writer.abort()
        for partial in partials:
            partial.unlink(missing_ok=True)
    wall = time.perf_counter() - started
    return {
        "output": str(output),
        "source": {**info, "name": Path(source).name},
        "frames_processed": n,
        "model": predictor.name,
        "device": predictor.device.type,
        "precision": predictor.precision,
        "input_size": f"{size[1]}x{size[0]}",
        "pipeline_fps": n / wall,
        "inference_ms_mean": float(np.mean([s["total"] for s in stages])),
        "inference_ms_p95": float(np.percentile([s["total"] for s in stages], 95)),
        "forward_ms_mean": float(np.mean([s["forward"] for s in stages])),
        "stages_ms_mean": {k: float(np.mean([s[k] for s in stages])) for k in stages[0]},
        "mean_confidence": confidence / n,
        "class_area": {c: float(fractions[i] / n) for i, c in enumerate(CLASS_NAMES)},
    }
