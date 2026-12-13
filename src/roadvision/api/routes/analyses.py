from __future__ import annotations

import random
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, Query, Response, UploadFile
from fastapi.responses import FileResponse

from roadvision.api import schemas
from roadvision.api.deps import Data, Service
from roadvision.api.errors import ApiError, not_found
from roadvision.api.storage import display_name, read_image

router = APIRouter(prefix="/api/analyses", tags=["analyses"])

Scale = Annotated[float, Form(ge=0.5, le=2, description="Multiplies each input side")]
Upload = Annotated[UploadFile | None, File(description="PNG, JPEG, WebP or BMP")]
SampleName = Annotated[
    str | None, Form(description="A validation image name, used instead of a file")
]


def _with_urls(row: dict) -> dict:
    """Stored results hold file names; URLs are an HTTP detail added on the way out."""
    if row["result"]:
        files = row["result"]["files"]
        urls = {f: f"/api/analyses/{row['id']}/files/{f}" for f in files}
        row = row | {"result": row["result"] | {"files": urls}}
    return row


def _input(service, data, image: UploadFile | None, sample: str | None):
    if (image is None) == (sample is None):
        raise ApiError(422, "invalid_request", "Send either an image file or a sample name.")
    if sample is not None:
        rgb, truth = data.labelled(sample)
        return rgb, f"{sample}.png", truth
    rgb = read_image(image.file, service.settings.max_image_megapixels)
    return rgb, display_name(image.filename), None


@router.post("/image", status_code=201, response_model=schemas.Analysis)
def analyze_image(
    service: Service,
    data: Data,
    model: Annotated[str, Form()],
    image: Upload = None,
    sample: SampleName = None,
    backend: Annotated[schemas.Backend, Form()] = "pytorch",
    device: Annotated[schemas.Device, Form()] = "auto",
    scale: Scale = 1.0,
):
    """Segment one image. Returns when the result is stored."""
    rgb, name, truth = _input(service, data, image, sample)
    return _with_urls(service.analyze_image(rgb, name, [model], backend, device, scale, truth))


@router.post("/comparison", status_code=201, response_model=schemas.Analysis)
def compare_models(
    service: Service,
    data: Data,
    model_a: Annotated[str, Form()],
    model_b: Annotated[str, Form()],
    image: Upload = None,
    sample: SampleName = None,
    device: Annotated[schemas.Device, Form()] = "auto",
):
    """Run two models on the same image and measure where they disagree."""
    if model_a == model_b:
        raise ApiError(422, "same_model", "Choose two different models.")
    rgb, name, truth = _input(service, data, image, sample)
    models = [model_a, model_b]
    return _with_urls(service.analyze_image(rgb, name, models, "pytorch", device, 1.0, truth))


@router.post("/video", status_code=202, response_model=schemas.Analysis)
def submit_video(
    service: Service,
    model: Annotated[str, Form()],
    video: Annotated[UploadFile, File(description="A prerecorded video")],
    backend: Annotated[schemas.Backend, Form()] = "pytorch",
    device: Annotated[schemas.Device, Form()] = "auto",
    scale: Scale = 1.0,
    opacity: Annotated[float, Form(ge=0, le=1)] = 0.5,
    view: Annotated[schemas.View, Form()] = "overlay",
    legend: Annotated[bool, Form()] = True,
    metadata: Annotated[bool, Form(description="Draw measured timings on the video")] = True,
    max_seconds: Annotated[float, Form(gt=0)] = 20,
):
    """Queue a video job. Poll `GET /api/analyses/{id}` for progress."""
    if max_seconds > service.settings.max_video_seconds:
        limit = service.settings.max_video_seconds
        raise ApiError(422, "video_too_long", f"At most {limit} seconds can be processed.")
    params = {
        "device": device,
        "scale": scale,
        "opacity": opacity,
        "view": view,
        "legend": legend,
        "metadata": metadata,
        "max_seconds": max_seconds,
    }
    name = display_name(video.filename)
    return _with_urls(service.submit_video(video.file, name, model, backend, params))


@router.get("", response_model=schemas.AnalysisPage)
def list_analyses(
    service: Service,
    q: Annotated[str | None, Query(max_length=100, description="Part of the file name")] = None,
    kind: schemas.Kind | None = None,
    status: schemas.Status | None = None,
    model: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    items, total = service.db.search(q, kind, status, model, limit, offset)
    return {"items": [_with_urls(i) for i in items], "total": total}


def _get(service, id: str) -> dict:
    row = service.db.get(id)
    if row is None:
        raise not_found("That analysis")
    return row


@router.get("/{id}", response_model=schemas.Analysis)
def get_analysis(service: Service, id: str):
    return _with_urls(_get(service, id))


@router.post("/{id}/cancel", status_code=202, response_model=schemas.Analysis)
def cancel_analysis(service: Service, id: str):
    """Stop a queued or running video job. A running job stops at its next frame."""
    _get(service, id)
    if not service.jobs.cancel(id):
        raise ApiError(409, "not_active", "This job has already finished.")
    return _with_urls(_get(service, id))


@router.delete("/{id}", status_code=204)
def delete_analysis(service: Service, id: str) -> Response:
    """Permanently delete a finished analysis and its files."""
    service.delete(_get(service, id))
    return Response(status_code=204)


@router.get("/{id}/files/{name}", response_class=FileResponse)
def get_file(service: Service, id: str, name: str, download: bool = False):
    """Only names recorded in the analysis result are served, so paths cannot be probed."""
    row = _get(service, id)
    if not row["result"] or name not in row["result"]["files"]:
        raise not_found("That file")
    path = service.storage.folder(id) / name
    if not path.is_file():
        raise not_found("That file")
    stem = row["input_name"].rsplit(".", 1)[0]
    return FileResponse(
        path,
        filename=f"{stem}_{name}" if download else None,
        headers={"Cache-Control": "private, max-age=86400, immutable"},
    )


samples = APIRouter(prefix="/api/samples", tags=["dataset"])


@samples.get("", response_model=list[schemas.Sample])
def list_samples(
    data: Data,
    count: Annotated[int, Query(ge=1, le=24)] = 6,
    seed: Annotated[int, Query(description="Same seed, same images")] = 0,
    split: Literal["val"] = "val",
):
    """Random validation images. Test images are reserved for final numbers and not offered."""
    if not (data.data / "imgs").is_dir():
        return []
    names = list(data.val_images())
    chosen = random.Random(seed).sample(names, min(count, len(names)))
    return [{"name": n, "image_url": f"/api/dataset/val/{n}/image"} for n in chosen]


@samples.get("/video", response_class=FileResponse)
def sample_video(data: Data):
    """A short comma2k19 clip (MIT), if it has been downloaded."""
    path = data.root / "data/demo_src/comma2k19_example.mp4"
    if not path.is_file():
        raise not_found("The sample clip")
    return FileResponse(path, media_type="video/mp4")
