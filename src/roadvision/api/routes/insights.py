"""Read-only endpoints over evaluation and error-analysis artifacts, plus system status."""

from __future__ import annotations

from typing import Annotated, Any, Literal

import cv2
from fastapi import APIRouter, Query, Response
from fastapi.responses import FileResponse

from roadvision.api import schemas, system
from roadvision.api.artifacts import SORTS
from roadvision.api.deps import Data, Service
from roadvision.api.errors import ApiError, not_found
from roadvision.constants import CLASS_NAMES

router = APIRouter(prefix="/api")


@router.get("/evaluation", response_model=schemas.Evaluation, tags=["evaluation"])
def evaluation(data: Data):
    """Models, stored metrics, benchmarks, paired comparisons and dataset facts."""
    return data.evaluation()


def _stored(value, name: str, command: str) -> dict:
    if value is None:
        raise ApiError(404, "not_generated", f"{name} is missing. Run `{command}`.")
    return value


@router.get("/errors", response_model=dict[str, Any], tags=["error analysis"])
def errors(data: Data):
    """Summary written by `python -m roadvision analyze-errors` (validation split)."""
    return _stored(data.errors(), "The error analysis", "python -m roadvision analyze-errors")


@router.get("/errors/images", response_model=schemas.ErrorImagePage, tags=["error analysis"])
def error_images(
    data: Data,
    model: str,
    sort: str = "miou",
    order: Literal["asc", "desc"] = "asc",
    min_value: float = 0,
    max_value: float = 1,
    contains: Annotated[str | None, Query(description="Only images with this class")] = None,
    limit: Annotated[int, Query(ge=1, le=48)] = 12,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Validation images ranked by a metric or by one class's IoU."""
    if sort not in SORTS:
        raise ApiError(422, "invalid_request", f"sort must be one of: {', '.join(SORTS)}.")
    if contains is not None and contains not in CLASS_NAMES:
        raise ApiError(422, "invalid_request", f"contains must be one of: {CLASS_NAMES}.")
    rows = data.error_images(model, sort, order == "desc", min_value, max_value, contains)
    items = []
    for r in rows[offset : offset + limit]:
        base = f"/api/dataset/val/{r['name']}"
        urls = {k: f"{base}/{k}" for k in ("image", "truth")}
        urls |= {k: f"{base}/{k}?model={model}" for k in ("prediction", "errors", "entropy")}
        items.append(r | {"urls": urls})
    return {"items": items, "total": len(rows)}


@router.get(
    "/dataset/val/{name}/{layer}", response_class=Response, tags=["dataset", "error analysis"]
)
def dataset_layer(
    data: Data,
    name: str,
    layer: Literal["image", "truth", "prediction", "errors", "entropy"],
    model: str | None = None,
    width: Annotated[int, Query(ge=64, le=1164)] = 480,
):
    rgb = data.render(name, layer, model, width)
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]
    )
    if not ok:
        raise not_found("That image")
    return Response(
        encoded.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"}
    )


@router.get("/robustness", response_model=dict[str, Any], tags=["error analysis"])
def robustness(data: Data):
    """Synthetic corruption results. These are not weather measurements."""
    return _stored(
        data.robustness(), "The robustness experiment", "python -m roadvision robustness"
    )


@router.get("/robustness/examples/{name}", response_class=FileResponse, tags=["error analysis"])
def robustness_example(data: Data, name: str):
    """One validation photo with the corruption applied at its middle strength."""
    files = {p.stem: p for p in (data.analysis / "robustness").glob("*.jpg")}
    if name not in files:
        raise not_found("That example")
    return FileResponse(files[name], headers={"Cache-Control": "max-age=3600"})


@router.get("/profile", response_model=dict[str, Any], tags=["evaluation"])
def profile(data: Data):
    """Latency by resolution, precision, batch size and runtime."""
    return _stored(data.profile(), "The performance profile", "python -m roadvision profile")


@router.get("/system", response_model=schemas.SystemInfo, tags=["system"])
def system_info(service: Service):
    return system.system_info(service)


@router.get("/health", response_model=dict[str, str], tags=["system"])
def live():
    """The process is up. Does not touch the database or models."""
    return {"status": "ok"}


@router.get("/health/ready", response_model=schemas.Health, tags=["system"])
def ready(service: Service, response: Response):
    """The app can do useful work. Returns 503 when a check fails."""
    result = system.health(service)
    response.status_code = 200 if result["status"] == "ok" else 503
    return result
