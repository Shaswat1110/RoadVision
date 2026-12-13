"""Use cases: turn an upload into a stored analysis. Knows nothing about HTTP routing."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch

from roadvision.api.database import ACTIVE, Database, now
from roadvision.api.errors import ApiError
from roadvision.api.jobs import JobRunner
from roadvision.api.registry import Registry, SharedPredictor
from roadvision.api.settings import Settings
from roadvision.api.storage import VIDEO_SUFFIXES, Storage, write_gray
from roadvision.constants import CLASS_NAMES, NUM_CLASSES
from roadvision.datasets.masks import ids_to_rgb, write_rgb
from roadvision.evaluation import metrics
from roadvision.inference.predictor import Prediction
from roadvision.inference.video import RenderOptions, VideoError, probe, process_video
from roadvision.visualization.overlays import confidence_heatmap, overlay

DISAGREE_COLOR = (255, 170, 0)


class AnalysisService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.db = Database(settings.storage_dir / "roadvision.db")
        self.storage = Storage(settings.storage_dir)
        self.registry = Registry(settings.root, settings.device, settings.loaded_models)
        self.jobs = JobRunner(self.db, self._run_video, _describe, self.storage.delete)

    # -- images ------------------------------------------------------------------------------
    def analyze_image(
        self,
        rgb: np.ndarray,
        name: str,
        models: list[str],
        backend: str,
        device: str,
        scale: float,
        truth: np.ndarray | None = None,
    ) -> dict:
        """Runs one model, or two for a comparison, and stores raw class IDs.

        The browser colours and blends those IDs itself, so opacity and class toggles never need
        another request.
        """
        predictors = [self.registry.get(m, backend, device) for m in models]
        for p in predictors:
            if scale != 1 and getattr(p.model, "fixed_size", False):
                raise ApiError(422, "fixed_input_size", "ONNX models run at native input only.")
        started = now()
        try:
            predictions = [p.predict_warm(rgb, scale, entropy=True) for p in predictors]
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise ApiError(507, "out_of_memory", _describe(exc)) from exc

        id, folder = self.storage.create()
        try:
            files = ["original.jpg"]
            write_rgb(folder / "original.jpg", rgb)
            for prefix, p in zip(("", "b_"), predictions, strict=False):
                files += _save_prediction(folder, prefix, rgb, p)
            if truth is not None:
                write_gray(folder / "truth_ids.png", truth)
                files.append("truth_ids.png")
            result = {
                "width": rgb.shape[1],
                "height": rgb.shape[0],
                "outputs": [
                    _output(predictor, backend, p, truth)
                    for predictor, p in zip(predictors, predictions, strict=True)
                ],
                "files": files,
            }
            if len(predictions) == 2:
                a, b = (p.class_ids for p in predictions)
                result["disagreement"] = disagreement(a, b)
                shown = (0.35 * rgb).astype(np.uint8)
                shown[a != b] = DISAGREE_COLOR
                write_rgb(folder / "disagreement.png", shown)
                files.append("disagreement.png")
            self.db.insert(
                id=id,
                kind="comparison" if len(models) == 2 else "image",
                status="completed",
                models=models,
                backend=backend,
                input_name=name,
                created_at=started,
                started_at=started,
                finished_at=now(),
                frames_done=1,
                frames_total=1,
                latency_ms=predictions[0].ms["total"] if len(models) == 1 else None,
                params={"scale": scale, "device": device},
                result=result,
            )
        except BaseException:
            self.storage.delete(id)
            raise
        return self.db.get(id)

    # -- videos ------------------------------------------------------------------------------
    def submit_video(self, stream, name: str, model: str, backend: str, params: dict) -> dict:
        if self.db.count(*ACTIVE) >= self.settings.max_queued_jobs:
            raise ApiError(429, "queue_full", "Too many jobs are waiting. Try again later.")
        suffix = Path(name).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            allowed = ", ".join(sorted(VIDEO_SUFFIXES))
            raise ApiError(415, "unsupported_video", f"Use one of these video types: {allowed}.")
        self.registry.get(model, backend, params["device"])  # fail now, not inside the job
        id, folder = self.storage.create()
        try:
            source = folder / f"upload{suffix}"
            with open(source, "wb") as f:
                shutil.copyfileobj(stream, f, 1024 * 1024)
            try:
                info = probe(source)
            except VideoError as exc:
                raise ApiError(
                    415, "unreadable_video", "This file could not be read as a video."
                ) from exc
            if not 32 <= min(info["width"], info["height"]):
                raise ApiError(415, "unreadable_video", "This file has no readable video frames.")
            if max(info["width"], info["height"]) > self.settings.max_video_side:
                side = self.settings.max_video_side
                raise ApiError(413, "video_too_large", f"Videos can be at most {side} px wide.")
            limit = max(1, round(params["max_seconds"] * info["fps"]))
            total = min(info["frames"], limit) if info["frames"] else limit
            self.db.insert(
                id=id,
                kind="video",
                status="queued",
                models=[model],
                backend=backend,
                input_name=name,
                frames_total=total,
                params=params | {"max_frames": limit, "source": source.name},
            )
        except BaseException:
            self.storage.delete(id)
            raise
        job = self.db.get(id)  # read first: the worker may start it before this returns
        self.jobs.submit(id)
        return job

    def _run_video(self, job: dict, progress) -> dict:
        params, folder = job["params"], self.storage.folder(job["id"])
        predictor = self.registry.get(job["models"][0], job["backend"], params["device"])
        options = RenderOptions(
            alpha=params["opacity"],
            legend=params["legend"],
            metadata=params["metadata"],
            view=params["view"],
            scale=params["scale"],
        )
        source = folder / params["source"]
        s = process_video(
            predictor,
            source,
            folder / "result.mp4",
            options,
            max_frames=params["max_frames"],
            progress=progress,
            original_output=folder / "original.mp4",
        )
        # original.mp4 holds the same frames in a playable codec, so the upload is not kept.
        source.unlink(missing_ok=True)
        stages = s["stages_ms_mean"]
        result = {
            "width": s["source"]["width"],
            "height": s["source"]["height"],
            "outputs": [
                {
                    "model": predictor.name,
                    "backend": job["backend"],
                    "device": s["device"],
                    "precision": s["precision"],
                    "input_size": s["input_size"],
                    "latency": stages,
                    "mean_confidence": s["mean_confidence"],
                    "class_share": s["class_area"],
                }
            ],
            "video": {
                "frames": s["frames_processed"],
                "source_fps": s["source"]["fps"],
                "source_fps_assumed": s["source"]["fps_assumed"],
                "source_size": f"{s['source']['width']}x{s['source']['height']}",
                **{
                    k: s[k]
                    for k in (
                        "pipeline_fps",
                        "inference_ms_mean",
                        "inference_ms_p95",
                        "forward_ms_mean",
                    )
                },
            },
            "files": ["original.mp4", "result.mp4"],
        }
        n = s["frames_processed"]
        return {
            "result": result,
            "latency_ms": s["inference_ms_mean"],
            "frames_done": n,
            "frames_total": n,
        }

    def delete(self, job: dict) -> None:
        if job["status"] in ACTIVE:
            raise ApiError(409, "still_active", "Cancel this job before deleting it.")
        self.db.delete(job["id"])
        self.storage.delete(job["id"])


def disagreement(a: np.ndarray, b: np.ndarray) -> dict:
    """Treats the second prediction as if it were labels: IoU is symmetric, so order is moot."""
    cm = metrics.confusion_matrix(torch.from_numpy(a), torch.from_numpy(b)).numpy()
    pairs = (cm + cm.T) / cm.sum()
    found = [
        {"a": CLASS_NAMES[i], "b": CLASS_NAMES[j], "share": float(pairs[i, j])}
        for i in range(NUM_CLASSES)
        for j in range(i + 1, NUM_CLASSES)
        if pairs[i, j] > 0
    ]
    return {
        "share": 1 - metrics.pixel_accuracy(cm),
        "by_pair": sorted(found, key=lambda d: -d["share"])[:5],
        "agreement_iou": _by_class(metrics.iou_per_class(cm)),
    }


def _by_class(iou: np.ndarray) -> dict[str, float | None]:
    return {c: None if np.isnan(v) else float(v) for c, v in zip(CLASS_NAMES, iou, strict=True)}


def _output(predictor: SharedPredictor, backend: str, p: Prediction, truth) -> dict:
    score = None
    if truth is not None:
        cm = metrics.confusion_matrix(torch.from_numpy(p.class_ids), torch.from_numpy(truth))
        cm = cm.numpy()
        score = {
            "miou": metrics.mean_iou(cm),
            "pixel_accuracy": metrics.pixel_accuracy(cm),
            "iou": _by_class(metrics.iou_per_class(cm)),
        }
    return {
        "model": predictor.name,
        "backend": backend,
        "device": predictor.device.type,
        "precision": predictor.precision,
        "input_size": f"{p.input_size[1]}x{p.input_size[0]}",
        "latency": p.ms,
        "mean_confidence": p.mean_confidence,
        "class_share": dict(zip(CLASS_NAMES, p.class_fractions().tolist(), strict=True)),
        "score": score,
    }


def _save_prediction(folder: Path, prefix: str, rgb: np.ndarray, p: Prediction) -> list[str]:
    """class_ids/confidence/entropy are data for the page; the rest are for download."""
    write_gray(folder / f"{prefix}class_ids.png", p.class_ids)
    gray = {"confidence": p.confidence, "entropy": p.entropy}
    for name, values in gray.items():
        write_gray(folder / f"{prefix}{name}.png", (values.clip(0, 1) * 255).astype(np.uint8))
    write_rgb(folder / f"{prefix}mask.png", ids_to_rgb(p.class_ids))
    write_rgb(folder / f"{prefix}overlay.png", overlay(rgb, p.class_ids, 0.5))
    write_rgb(folder / f"{prefix}confidence_heatmap.png", confidence_heatmap(p.confidence))
    names = ("class_ids", "confidence", "entropy", "mask", "overlay", "confidence_heatmap")
    return [f"{prefix}{n}.png" for n in names]


def _describe(exc: Exception) -> str:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return "The GPU ran out of memory. Use a smaller input size or run on the CPU."
    if isinstance(exc, (VideoError, ApiError)):
        return str(exc)
    return "The job failed unexpectedly. The server log has the details."
