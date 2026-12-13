"""Server configuration. Every value can be overridden with a ROADVISION_* environment variable."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field


class Settings(BaseModel):
    root: Path = Field(Path("."), description="Project root holding outputs/, data/ and splits/")
    storage: Path | None = Field(None, description="Database and results; default outputs/app")
    device: str = "auto"
    max_image_mb: int = Field(25, ge=1)
    max_video_mb: int = Field(500, ge=1)
    max_image_megapixels: int = Field(25, ge=1)
    max_video_side: int = Field(4096, ge=32)
    max_video_seconds: int = Field(300, ge=1)
    max_queued_jobs: int = Field(10, ge=1)
    loaded_models: int = Field(3, ge=1, description="Models kept in memory")
    # Checked against the Host header. A public name that resolves to 127.0.0.1 is refused.
    allowed_hosts: list[str] = ["localhost", "127.0.0.1"]
    frontend: Path | None = Field(None, description="Built frontend; default frontend/dist")

    @property
    def storage_dir(self) -> Path:
        return self.storage or self.root / "outputs/app"

    @property
    def frontend_dir(self) -> Path:
        return self.frontend or self.root / "frontend/dist"

    @classmethod
    def from_env(cls, **overrides) -> Settings:
        values: dict = {}
        for name in cls.model_fields:
            raw = os.environ.get(f"ROADVISION_{name.upper()}")
            if raw:
                values[name] = raw.split(",") if name == "allowed_hosts" else raw
        return cls(**(values | {k: v for k, v in overrides.items() if v is not None}))
