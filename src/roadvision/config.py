"""Typed, validated run configuration. Unknown YAML keys are errors, not silently ignored."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(Strict):
    root: str = "data/comma10k"
    split_dir: str = "splits/comma10k_v1"
    height: int = Field(384, ge=32, multiple_of=32)
    width: int = Field(512, ge=32, multiple_of=32)
    workers: int = Field(6, ge=0)
    limit_train: int | None = Field(None, ge=1)
    limit_val: int | None = Field(None, ge=1)


class AugmentConfig(Strict):
    crop_scale_min: float = Field(0.5, gt=0, le=1)
    hflip: float = Field(0.5, ge=0, le=1)
    photometric: float = Field(0.5, ge=0, le=1)
    blur_noise: float = Field(0.15, ge=0, le=1)
    synthetic_weather: float = Field(0.0, ge=0, le=1)


class ModelConfig(Strict):
    name: Literal["segformer_b0", "deeplabv3plus"] = "segformer_b0"
    pretrained: bool = True
    encoder: str = "mobilenet_v2"  # deeplabv3plus only


class LossConfig(Strict):
    dice_weight: float = Field(0.0, ge=0)
    class_weights: bool = False
    class_weight_clamp: tuple[float, float] = (0.5, 4.0)


class TrainConfig(Strict):
    epochs: int = Field(20, ge=1)
    batch_size: int = Field(16, ge=1)
    micro_batch_size: int | None = Field(None, ge=1)  # gradient accumulation; None = no split
    encoder_lr: float = Field(6e-5, gt=0)
    head_lr: float = Field(6e-4, gt=0)
    weight_decay: float = Field(0.01, ge=0)
    warmup_fraction: float = Field(0.05, ge=0, lt=1)
    poly_power: float = Field(1.0, gt=0)
    grad_clip: float | None = Field(1.0, gt=0)
    amp: bool = True
    early_stop_patience: int | None = Field(None, ge=1)


class RunConfig(Strict):
    run_name: str = Field(pattern=r"^[\w.-]+$")
    output_dir: str = "outputs"
    seed: int = 42
    device: str = "auto"
    data: DataConfig = DataConfig()
    augment: AugmentConfig = AugmentConfig()
    model: ModelConfig = ModelConfig()
    loss: LossConfig = LossConfig()
    train: TrainConfig = TrainConfig()

    @model_validator(mode="after")
    def _micro_fits(self):
        micro = self.train.micro_batch_size
        if micro is not None and micro > self.train.batch_size:
            raise ValueError("train.micro_batch_size cannot exceed train.batch_size")
        return self


def load_config(path: str | Path, overrides: list[str] | None = None) -> RunConfig:
    """Load YAML and apply dotted overrides such as `train.epochs=3`."""
    raw = yaml.safe_load(Path(path).read_text("utf-8")) or {}
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override '{item}' must look like section.key=value")
        node = raw
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return RunConfig.model_validate(raw)


def dump_config(cfg: RunConfig) -> str:
    return yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False)
