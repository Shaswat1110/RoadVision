"""Training loop: AdamW + warmup/poly LR, AMP, micro-batching with OOM recovery, resume."""

from __future__ import annotations

import csv
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from roadvision.config import RunConfig, dump_config
from roadvision.constants import CLASS_NAMES, NUM_CLASSES, slug
from roadvision.datasets.comma10k import Comma10kDataset
from roadvision.datasets.splits import check_split, load_split
from roadvision.datasets.transforms import eval_transform, train_transform
from roadvision.device import amp_dtype, environment, pick_device, seed_everything
from roadvision.evaluation.metrics import confusion_matrix, iou_per_class, mean_iou
from roadvision.models.checkpoints import CheckpointError, read_checkpoint, save_checkpoint
from roadvision.models.factory import build_model
from roadvision.training.losses import SegmentationLoss, compute_class_weights
from roadvision.visualization import plots

OOM_HELP = (
    "CUDA ran out of memory even with one image per micro-batch. Try, in order: "
    "a smaller data.height/data.width (multiples of 32), train.amp=true, "
    "and closing other GPU applications."
)


def seed_worker(_: int) -> None:
    # DataLoader gives each worker a distinct, reproducible torch seed; forward it to the others.
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    info = torch.utils.data.get_worker_info()
    transform = getattr(info.dataset, "transform", None) if info else None
    if hasattr(transform, "set_random_seed"):
        transform.set_random_seed(seed)  # Albumentations 2 keeps its own generator


def lr_lambda(total_steps: int, warmup_fraction: float, power: float):
    warmup = int(total_steps * warmup_fraction)

    def scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / (warmup + 1)
        t = (step - warmup) / max(total_steps - warmup, 1)
        return max(1 - t, 0.0) ** power

    return scale


def subsample(items: list[str], limit: int | None, seed: int) -> list[str]:
    if limit is None or limit >= len(items):
        return items
    return sorted(random.Random(seed).sample(items, limit))


def config_changes(old: dict, new: dict) -> list[str]:
    """Settings that would change the result. Throughput-only settings may differ on resume."""
    free = {"workers", "micro_batch_size", "early_stop_patience"}
    changed = ["seed"] if old["seed"] != new["seed"] else []
    for section in ("data", "augment", "model", "loss", "train"):
        for key in new[section]:
            if key not in free and old[section].get(key) != new[section][key]:
                changed.append(f"{section}.{key}")
    return changed


class Trainer:
    def __init__(self, cfg: RunConfig, resume: bool = False, overwrite: bool = False):
        self.cfg = cfg
        self.device = pick_device(cfg.device)
        self.run_dir = Path(cfg.output_dir) / cfg.run_name
        self.ckpt_dir = self.run_dir / "checkpoints"
        if (self.ckpt_dir / "last.pt").exists() and not (resume or overwrite):
            raise FileExistsError(
                f"{self.run_dir} already has a checkpoint. Use --resume, --overwrite, "
                "or a different run_name."
            )
        seed_everything(cfg.seed)

        split, self.split_meta = load_split(cfg.data.split_dir)
        check_split(split, self.split_meta["grouped_by"] is not None, Path(cfg.data.root))
        self.train_images = subsample(split["train"], cfg.data.limit_train, cfg.seed)
        self.val_images = subsample(split["val"], cfg.data.limit_val, cfg.seed)

        d, t = cfg.data, cfg.train
        self.model = build_model(
            cfg.model.name, d.height, d.width, cfg.model.pretrained, cfg.model.encoder
        ).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameter_groups(t.encoder_lr, t.head_lr, t.weight_decay)
        )
        self.generator = torch.Generator().manual_seed(cfg.seed)
        self.train_loader = self._loader(
            self.train_images, train_transform(d.height, d.width, cfg.augment), True
        )
        self.val_loader = self._loader(self.val_images, eval_transform(d.height, d.width), False)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda(len(self.train_loader) * t.epochs, t.warmup_fraction, t.poly_power),
        )
        self.dtype = amp_dtype(self.device) if t.amp else None
        # Only fp16 needs loss scaling; bf16 has float32's exponent range.
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.dtype == torch.float16)
        self.micro = t.micro_batch_size or t.batch_size
        self.history: list[dict] = []
        self.best = -math.inf
        self.epoch = 0

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.loss_fn = SegmentationLoss(cfg.loss.dice_weight, self._class_weights()).to(self.device)
        if resume:
            self._resume()
        self._write_run_metadata()

    def _loader(self, images: list[str], transform, train: bool) -> DataLoader:
        workers = self.cfg.data.workers
        if not train:
            workers = min(workers, 2)  # validation is light, and Windows spawns workers slowly
        return DataLoader(
            Comma10kDataset(self.cfg.data.root, images, transform),
            batch_size=self.cfg.train.batch_size,
            shuffle=train,
            drop_last=train and len(images) > self.cfg.train.batch_size,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=self.device.type == "cuda",
            worker_init_fn=seed_worker,
            generator=self.generator if train else None,
        )

    def _class_weights(self) -> torch.Tensor | None:
        if not self.cfg.loss.class_weights:
            return None
        info = compute_class_weights(
            self.cfg.data.root, self.train_images, self.cfg.loss.class_weight_clamp
        )
        (self.run_dir / "class_weights.json").write_text(json.dumps(info, indent=2), "utf-8")
        return torch.tensor(info["weights"], dtype=torch.float32)

    def _write_run_metadata(self) -> None:
        (self.run_dir / "config_resolved.yaml").write_text(dump_config(self.cfg), "utf-8")
        env = environment(self.device, self.cfg.seed)
        env["amp_dtype"] = str(self.dtype).removeprefix("torch.") if self.dtype else None
        env["parameters"] = sum(p.numel() for p in self.model.parameters())
        (self.run_dir / "environment.json").write_text(json.dumps(env, indent=2), "utf-8")
        target = self.run_dir / "splits"
        target.mkdir(exist_ok=True)
        shutil.copy(Path(self.cfg.data.split_dir) / "split.json", target / "split.json")
        for name, images in (("train_used", self.train_images), ("val_used", self.val_images)):
            (target / f"{name}.txt").write_text("".join(f"{i}\n" for i in images), "utf-8")

    # -- checkpointing -----------------------------------------------------------------------
    def _save(self, name: str) -> None:
        save_checkpoint(
            self.ckpt_dir / name,
            self.model,
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            scaler=self.scaler.state_dict(),
            epoch=self.epoch,
            best=self.best,
            history=self.history,
            config=self.cfg.model_dump(mode="json"),
            rng={
                "torch": torch.get_rng_state(),
                "loader": self.generator.get_state(),
                "cuda": torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
            },
        )

    def _resume(self) -> None:
        state = read_checkpoint(self.ckpt_dir / "last.pt")
        changed = config_changes(state["config"], self.cfg.model_dump(mode="json"))
        if changed:
            raise CheckpointError(
                f"Cannot resume: {', '.join(changed)} differ from the interrupted run. "
                "Start a new run_name to change settings."
            )
        self.model.net.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.epoch, self.best, self.history = state["epoch"], state["best"], state["history"]
        torch.set_rng_state(state["rng"]["torch"])
        self.generator.set_state(state["rng"]["loader"])
        if self.device.type == "cuda" and state["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(state["rng"]["cuda"])
        print(f"Resumed after epoch {self.epoch} (best val mIoU {self.best:.4f})")

    # -- optimization ------------------------------------------------------------------------
    def _autocast(self):
        return torch.autocast(self.device.type, self.dtype, enabled=self.dtype is not None)

    def _backward(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """Accumulate over micro-batches, weighted so plain CE equals the full-batch gradient."""
        total = 0.0
        for xs, ys in zip(x.split(self.micro), y.split(self.micro), strict=True):
            with self._autocast():
                loss = self.loss_fn(self.model(xs), ys) * (len(xs) / len(x))
            self.scaler.scale(loss).backward()
            total += loss.detach()
        return float(total)

    def step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        x = x.to(self.device, non_blocking=True)
        y = y.to(self.device, non_blocking=True)
        while True:
            self.optimizer.zero_grad(set_to_none=True)
            try:
                loss = self._backward(x, y)
                break
            except torch.cuda.OutOfMemoryError:
                if self.micro == 1:
                    raise RuntimeError(OOM_HELP) from None
                self.micro = max(1, min(self.micro, len(x)) // 2)
                print(f"\nCUDA out of memory: retrying with micro_batch_size={self.micro}")
            # Outside the handler, so the failed traceback no longer pins its tensors.
            torch.cuda.empty_cache()
        if not math.isfinite(loss):
            raise RuntimeError("Training loss became non-finite. Lower the learning rates.")
        if self.cfg.train.grad_clip:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        return loss

    @torch.inference_mode()
    def validate(self) -> dict:
        self.model.eval()
        cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=self.device)
        loss, n = 0.0, 0
        for x, y in self.val_loader:
            x, y = x.to(self.device), y.to(self.device)
            for xs, ys in zip(x.split(self.micro), y.split(self.micro), strict=True):
                with self._autocast():
                    logits = self.model(xs)
                loss += float(self.loss_fn(logits, ys)) * len(xs)
                n += len(xs)
                cm += confusion_matrix(logits.argmax(1), ys)
        cm = cm.cpu().numpy()
        iou = iou_per_class(cm)
        return {
            "val_loss": loss / n,
            "val_miou": mean_iou(cm),
            **{f"val_iou_{slug(c)}": float(iou[i]) for i, c in enumerate(CLASS_NAMES)},
        }

    def fit(self) -> dict:
        t = self.cfg.train
        if self.device.type == "cuda":
            # Windows can silently spill VRAM into system RAM (much slower) instead of raising
            # OOM. A cap keeps failures loud so the micro-batch retry can react.
            torch.cuda.set_per_process_memory_fraction(0.92)
            torch.cuda.reset_peak_memory_stats()
        print(
            f"{self.cfg.run_name}: {len(self.train_images)} train / {len(self.val_images)} val, "
            f"{self.device} amp={self.dtype}, batch {t.batch_size} (micro {self.micro})"
        )
        try:
            while self.epoch < t.epochs:
                self._run_epoch()
                patience = t.early_stop_patience
                best_epoch = max(self.history, key=lambda r: r["val_miou"])["epoch"]
                if patience and self.epoch - best_epoch >= patience:
                    print(f"Early stop: no val mIoU improvement for {patience} epochs")
                    break
        except KeyboardInterrupt:
            print(
                f"\nInterrupted. {self.epoch} completed epoch(s) are saved; "
                "continue with the same command plus --resume."
            )
        return {
            "run_dir": str(self.run_dir),
            "epochs": self.epoch,
            "best_val_miou": self.best if self.history else None,
        }

    def _run_epoch(self) -> None:
        self.model.train()
        started = time.perf_counter()
        losses = []
        bar = tqdm(
            self.train_loader, desc=f"epoch {self.epoch + 1}/{self.cfg.train.epochs}", mininterval=5
        )
        for x, y in bar:
            losses.append(self.step(x, y))
            if len(losses) % 10 == 0:
                bar.set_postfix(loss=f"{np.mean(losses[-50:]):.4f}", refresh=False)
        train_seconds = time.perf_counter() - started
        cuda = self.device.type == "cuda"
        row = {
            "epoch": self.epoch + 1,
            "train_loss": float(np.mean(losses)),
            **self.validate(),
            "lr_head": max(g["lr"] for g in self.optimizer.param_groups),
            "train_seconds": round(train_seconds, 1),
            "micro_batch": self.micro,
            "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None,
        }
        self.epoch += 1
        self.history.append(row)
        improved = row["val_miou"] > self.best
        if improved:
            self.best = row["val_miou"]
            self._save("best.pt")
        self._save("last.pt")
        self._write_history()
        print(
            f"epoch {self.epoch}: train {row['train_loss']:.4f}  val {row['val_loss']:.4f}  "
            f"mIoU {row['val_miou']:.4f}{' *best' if improved else ''}  "
            f"{train_seconds:.0f}s  VRAM {row['peak_vram_gb']} GB",
            flush=True,
        )

    def _write_history(self) -> None:
        with open(self.run_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.history[0]))
            writer.writeheader()
            writer.writerows(self.history)
        (self.run_dir / "metrics.json").write_text(
            json.dumps({"best_val_miou": self.best, "history": self.history}, indent=2), "utf-8"
        )
        plots.learning_curves(self.history, self.run_dir / "plots" / "learning_curves.png")
