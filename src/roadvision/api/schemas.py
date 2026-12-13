"""Request and response types. The frontend's TypeScript types are generated from these."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Kind = Literal["image", "video", "comparison"]
Status = Literal["queued", "running", "completed", "failed", "cancelled"]
Backend = Literal["pytorch", "onnxruntime"]
Device = Literal["auto", "cuda", "mps", "cpu"]
View = Literal["overlay", "confidence"]


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    details: Any = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class ClassInfo(BaseModel):
    id: int
    name: str
    color: str
    description: str


class Stages(BaseModel):
    preprocess: float
    forward: float
    postprocess: float
    total: float


class GroundTruthScore(BaseModel):
    miou: float
    pixel_accuracy: float
    iou: dict[str, float | None] = Field(description="null when a class is absent")


class ModelOutput(BaseModel):
    """One model's result on one image."""

    model: str
    backend: Backend
    device: str
    precision: str
    input_size: str
    latency: Stages = Field(description="Measured, warm, single frame, milliseconds")
    mean_confidence: float = Field(description="Mean softmax maximum; not a safety signal")
    class_share: dict[str, float]
    score: GroundTruthScore | None = Field(None, description="Only for labelled dataset images")


class Disagreement(BaseModel):
    share: float = Field(description="Share of pixels where the two models differ")
    by_pair: list[dict[str, Any]] = Field(description="Largest class pairs: a, b, share")
    agreement_iou: dict[str, float | None] = Field(description="IoU between the two predictions")


class VideoStats(BaseModel):
    frames: int
    source_fps: float
    source_fps_assumed: bool
    source_size: str
    pipeline_fps: float = Field(description="Decode, predict, draw and encode both videos")
    inference_ms_mean: float
    inference_ms_p95: float
    forward_ms_mean: float


class Result(BaseModel):
    width: int
    height: int
    outputs: list[ModelOutput]
    disagreement: Disagreement | None = None
    video: VideoStats | None = None
    files: dict[str, str] = Field(description="Artifact name -> URL")


class Analysis(BaseModel):
    id: str
    kind: Kind
    status: Status
    models: list[str]
    backend: Backend
    input_name: str
    created_at: str
    started_at: str | None
    finished_at: str | None
    frames_done: int
    frames_total: int
    latency_ms: float | None
    params: dict[str, Any]
    result: Result | None
    error: str | None


class AnalysisPage(BaseModel):
    items: list[Analysis]
    total: int


class ModelCard(BaseModel):
    id: str
    title: str
    architecture: str
    encoder: str
    pretraining: str
    parameters: int | None
    input_size: str
    weights_license: str
    trained_here: bool
    available: bool
    backends: list[Backend]
    val: dict[str, Any] | None
    test: dict[str, Any] | None
    benchmarks: dict[str, Any]
    onnx: dict[str, Any] | None


class Dataset(BaseModel):
    pairs: int | None
    devices: int | None
    image_size: str | None
    class_pixel_share: dict[str, float]
    splits: dict[str, int]
    split_strategy: str | None
    labelled_images_available: bool


class Evaluation(BaseModel):
    classes: list[ClassInfo]
    models: list[ModelCard]
    comparisons: list[dict[str, Any]]
    dataset: Dataset


class Sample(BaseModel):
    name: str
    image_url: str


class ErrorImage(BaseModel):
    name: str
    miou: float
    pixel_accuracy: float
    iou: dict[str, float | None]
    mean_luma: float
    mean_entropy: float
    disagreement: float | None
    urls: dict[str, str]


class ErrorImagePage(BaseModel):
    items: list[ErrorImage]
    total: int


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    checks: dict[str, str]


class SystemInfo(BaseModel):
    version: str
    platform: str
    python: str
    cpu: dict[str, Any]
    memory: dict[str, Any]
    gpu: dict[str, Any] | None
    storage: dict[str, Any]
    devices: list[str]
    backends: list[dict[str, Any]]
    models: list[dict[str, Any]]
    loaded_models: list[dict[str, Any]]
    packages: dict[str, str]
    limits: dict[str, int]
    jobs: dict[str, int]
