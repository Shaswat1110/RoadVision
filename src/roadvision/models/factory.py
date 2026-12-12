"""Model construction behind one interface.

Every model is wrapped in `RoadSegmenter`: float RGB in 0..255 goes in, logits at the input
resolution come out. The wrapper owns normalization and output upsampling, so the trainer,
evaluator, video pipeline and ONNX export need no architecture-specific branches.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from roadvision.constants import CLASS_NAMES, NUM_CLASSES

IMAGENET_MEAN = (123.675, 116.28, 103.53)
IMAGENET_STD = (58.395, 57.12, 57.375)

# Pinned so a later upload to the Hub cannot change what "pretrained" means here.
MIT_B0 = ("nvidia/mit-b0", "80983a413c30d36a39c20203974ae7807835e2b4")


@dataclass
class ModelSpec:
    """Everything needed to rebuild and correctly feed a model. Saved in each checkpoint."""

    name: str
    encoder: str
    pretraining: str
    height: int
    width: int
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    resize: str = "area"
    weights_license: str = "MIT"
    class_names: tuple[str, ...] = field(default=CLASS_NAMES)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ModelSpec:
        return cls(**{**d, **{k: tuple(d[k]) for k in ("mean", "std", "class_names")}})


class RoadSegmenter(nn.Module):
    def __init__(self, net: nn.Module, spec: ModelSpec, encoder_prefix: str):
        super().__init__()
        self.net = net
        self.spec = spec
        self._encoder_prefix = encoder_prefix
        self.register_buffer("mean", torch.tensor(spec.mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(spec.std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net((x - self.mean) / self.std)
        logits = out if isinstance(out, torch.Tensor) else out.logits
        if logits.shape[-2:] != x.shape[-2:]:
            # SegFormer predicts at 1/4 scale. Upsample logits, never the argmax.
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits

    def parameter_groups(self, encoder_lr: float, head_lr: float, weight_decay: float):
        """Low LR for the pretrained encoder, higher for the new head; no decay on norms/biases."""
        groups = {}
        for name, p in self.net.named_parameters():
            if not p.requires_grad:
                continue
            encoder = name.startswith(self._encoder_prefix)
            decay = p.ndim > 1
            groups.setdefault((encoder, decay), []).append(p)
        return [
            {
                "params": params,
                "lr": encoder_lr if encoder else head_lr,
                "weight_decay": weight_decay if decay else 0.0,
            }
            for (encoder, decay), params in groups.items()
        ]


def _segformer(pretrained: bool) -> nn.Module:
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    labels = {
        "num_labels": NUM_CLASSES,
        "id2label": dict(enumerate(CLASS_NAMES)),
        "label2id": {n: i for i, n in enumerate(CLASS_NAMES)},
    }
    if pretrained:
        repo, revision = MIT_B0
        return SegformerForSemanticSegmentation.from_pretrained(repo, revision=revision, **labels)
    # SegformerConfig's defaults are the B0 architecture.
    return SegformerForSemanticSegmentation(SegformerConfig(**labels))


def _deeplab(encoder: str, pretrained: bool) -> nn.Module:
    import segmentation_models_pytorch as smp

    return smp.DeepLabV3Plus(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        classes=NUM_CLASSES,
    )


def build_model(
    name: str, height: int, width: int, pretrained: bool = True, encoder: str = "mobilenet_v2"
) -> RoadSegmenter:
    if name == "segformer_b0":
        spec = ModelSpec(
            name,
            "mit_b0",
            "ImageNet-1k (nvidia/mit-b0)" if pretrained else "none (random init)",
            height,
            width,
            weights_license="NVIDIA SegFormer licence: research/evaluation only"
            if pretrained
            else "MIT",
        )
        return RoadSegmenter(_segformer(pretrained), spec, "segformer.")
    if name == "deeplabv3plus":
        spec = ModelSpec(
            name, encoder, "ImageNet-1k" if pretrained else "none (random init)", height, width
        )
        return RoadSegmenter(_deeplab(encoder, pretrained), spec, "encoder.")
    raise ValueError(f"Unknown model '{name}'")


def rebuild(spec: ModelSpec) -> RoadSegmenter:
    """Architecture for an existing checkpoint: never downloads weights."""
    built = build_model(spec.name, spec.height, spec.width, pretrained=False, encoder=spec.encoder)
    built.spec = spec
    built.mean.copy_(torch.tensor(spec.mean).view(1, 3, 1, 1))
    built.std.copy_(torch.tensor(spec.std).view(1, 3, 1, 1))
    return built
