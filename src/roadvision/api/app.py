"""Application factory. Tests build an app around a temporary folder; `serve` uses the repo."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

import roadvision
from roadvision.api import errors, logs
from roadvision.api.artifacts import Artifacts
from roadvision.api.middleware import RequestMiddleware
from roadvision.api.routes import analyses, insights
from roadvision.api.schemas import ErrorResponse
from roadvision.api.service import AnalysisService
from roadvision.api.settings import Settings
from roadvision.constants import DISCLAIMER


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    logs.configure()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service = AnalysisService(settings)
        app.state.service = service
        app.state.artifacts = Artifacts(settings.root, service.registry)
        service.jobs.start()
        yield
        service.jobs.stop()

    app = FastAPI(
        title="RoadVision API",
        version=roadvision.__version__,
        description=f"Offline road-scene segmentation. {DISCLAIMER}",
        lifespan=lifespan,
        # The default docs pages load scripts from a CDN, which an offline app must not do.
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
        responses={
            status: {"model": ErrorResponse} for status in (404, 409, 413, 415, 422, 429, 500)
        },
    )
    errors.install(app)
    app.include_router(analyses.router)
    app.include_router(analyses.samples)
    app.include_router(insights.router)
    app.add_middleware(
        RequestMiddleware,
        limits_mb={
            "/api/analyses/image": settings.max_image_mb,
            "/api/analyses/comparison": settings.max_image_mb,
            "/api/analyses/video": settings.max_video_mb,
        },
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    _serve_frontend(app, settings)
    return app


def _serve_frontend(app: FastAPI, settings: Settings) -> None:
    dist = settings.frontend_dir.resolve()
    if not (dist / "index.html").is_file():
        return
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    swagger = "/assets/swagger"

    @app.get("/api/docs", include_in_schema=False)
    def docs():
        return get_swagger_ui_html(
            openapi_url="/api/openapi.json",
            title="RoadVision API",
            swagger_js_url=f"{swagger}/swagger-ui-bundle.js",
            swagger_css_url=f"{swagger}/swagger-ui.css",
            swagger_favicon_url="/favicon.svg",
        )

    @app.get("/{path:path}", include_in_schema=False)
    def page(path: str):
        """React Router owns page URLs, so anything that is not a file gets index.html."""
        if path.startswith("api/"):
            raise errors.not_found("That endpoint")
        file = (dist / path).resolve()
        inside = file.is_relative_to(dist) and file.is_file()
        return FileResponse(file if inside else dist / "index.html")
