"""Optional adapter for comma.ai's published five-class U-Net (reference/demo checkpoint).

Source: https://huggingface.co/commaai/comma10k-segnet (MIT, pinned revision below). Its model card
publishes no metrics and does not say which images it was trained on.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from roadvision.models.factory import ModelSpec, RoadSegmenter

REPO = "commaai/comma10k-segnet"
REVISION = "b642c614eb0737fe7befa229f47fbd0245033038"
SHA256 = "8208672861ad1b111dc98f3a7c54196d29875b709c7353e2dd1b7614343fb3a8"
DEFAULT_DIR = Path("checkpoints/comma10k-segnet")


def fetch(target: Path = DEFAULT_DIR) -> Path:
    from huggingface_hub import hf_hub_download

    target.mkdir(parents=True, exist_ok=True)
    for name in ("README.md", "config.json", "model.safetensors"):
        hf_hub_download(REPO, name, revision=REVISION, local_dir=target)
    verify(target)
    return target


def verify(target: Path) -> None:
    digest = hashlib.sha256((target / "model.safetensors").read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{target / 'model.safetensors'} has an unexpected SHA-256: {digest}")


def load(target: Path) -> RoadSegmenter:
    import segmentation_models_pytorch as smp
    from safetensors.torch import load_file

    verify(target)
    cfg = json.loads((target / "config.json").read_text("utf-8"))
    cfg.pop("_model_class")
    net = smp.Unet(**cfg)
    net.load_state_dict(load_file(target / "model.safetensors"))
    spec = ModelSpec(
        name="comma10k-segnet",
        encoder="efficientnet_b2 (U-Net)",
        pretraining="comma10k (comma.ai; training images undocumented)",
        height=384,
        width=512,
        # Its published eval transform is Resize + ToTensor only: raw 0..255 input.
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        resize="linear",
    )
    return RoadSegmenter(net, spec, "encoder.")
