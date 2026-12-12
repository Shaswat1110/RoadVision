"""Command-line interface: `python -m roadvision <command>`. Run with --help for details."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from roadvision.constants import CLASS_NAMES, DISCLAIMER

# Heavy imports (torch, gradio) live inside the command functions so --help stays instant.


def _print_json(data: dict) -> None:
    print(json.dumps(data, indent=2))


def _write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), "utf-8")
    print(f"Wrote {path}")


def _classes(value: str) -> list[str]:
    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = set(names) - set(CLASS_NAMES)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown {sorted(unknown)}; choose from {CLASS_NAMES}")
    return names


def _result_dir(checkpoint: str, *parts: str) -> Path:
    """Artifacts live next to the run that produced them."""
    path = Path(checkpoint)
    if path.suffix == ".pt" and path.parent.name == "checkpoints":
        return path.parent.parent.joinpath(*parts)
    return Path("outputs", "comma10k-segnet" if checkpoint == "comma" else path.name, *parts)


def cmd_validate_data(a) -> int:
    from roadvision.datasets.validation import (
        is_clean,
        summarize,
        validate_dataset,
        write_report,
    )

    report = validate_dataset(a.data_root, a.subsets, a.workers)
    write_report(report, a.report)
    print(summarize(report))
    clean = is_clean(report)
    print(f"\n{'CLEAN' if clean else 'PROBLEMS FOUND'}. Full report: {a.report}")
    return 0 if clean else 1


def cmd_repair_masks(a) -> int:
    from roadvision.datasets.comma10k import discover, mask_path_for
    from roadvision.datasets.masks import nearest_known_color, read_rgb, unknown_colors, write_rgb

    if Path(a.output).resolve() == Path(a.data_root).resolve():
        raise ValueError("--output must differ from --data-root; originals are never overwritten")
    log = {}
    for rel in discover(a.data_root, tuple(a.subsets)).images:
        mask_rel = mask_path_for(rel)
        mask = read_rgb(Path(a.data_root) / mask_rel)
        if bad := unknown_colors(mask):
            write_rgb(Path(a.output) / mask_rel, nearest_known_color(mask))
            log[mask_rel] = bad
    _write_json(log, Path(a.output) / "repair_log.json")
    print(f"Repaired copies of {len(log)} mask(s). Review them before replacing any original.")
    return 0


def cmd_make_splits(a) -> int:
    from roadvision.datasets.comma10k import discover
    from roadvision.datasets.splits import make_split, save_split

    if (Path(a.output) / "split.json").exists() and not a.overwrite:
        raise FileExistsError(f"{a.output} already holds a split; pass --overwrite to replace it")
    images = discover(a.data_root, tuple(a.subsets)).images
    ratios = (a.train_ratio, a.val_ratio, a.test_ratio)
    split, meta = make_split(
        images, a.strategy, ratios, a.seed, a.max_eval_group, tuple(a.test_devices)
    )
    save_split(split, meta, a.output)
    _print_json(meta)
    return 0


def cmd_train(a) -> int:
    from roadvision.config import load_config
    from roadvision.training.trainer import Trainer

    cfg = load_config(a.config, a.set)
    _print_json(Trainer(cfg, resume=a.resume, overwrite=a.overwrite).fit())
    return 0


def cmd_evaluate(a) -> int:
    from roadvision.datasets.splits import load_split
    from roadvision.evaluation.evaluator import evaluate
    from roadvision.inference.predictor import Predictor

    split, meta = load_split(a.split_dir)
    images = split[a.split][: a.limit] if a.limit else split[a.split]
    # A limited run must never overwrite the full-split artifacts the README is built from.
    name = f"eval_{a.split}" + (f"_first{a.limit}" if a.limit else "")
    out = Path(a.output) if a.output else _result_dir(a.checkpoint, name)
    predictor = Predictor.load(a.checkpoint, a.device, half=not a.full_precision)
    r = evaluate(predictor, a.data_root, images, meta, a.split, out)
    print(f"\n{r['model']} on {r['images']} {a.split} images, {r['devices']} devices")
    ci = r["bootstrap_95ci"]
    print(f"{'mIoU':<15}{r['miou']:.4f}  95% CI {ci['miou'][0]:.4f}-{ci['miou'][1]:.4f}")
    for c in CLASS_NAMES:
        iou = r["per_class"][c]["iou"]
        print(f"{c:<15}{'n/a' if iou is None else f'{iou:.4f}'}")
    print(f"{'pixel accuracy':<15}{r['pixel_accuracy']:.4f}\nArtifacts: {out}")
    return 0


def _render_options(a):
    from roadvision.inference.video import RenderOptions
    from roadvision.visualization.overlays import class_id_set

    return RenderOptions(
        alpha=a.overlay_alpha,
        visible=class_id_set(a.classes),
        legend=not a.no_legend,
        metadata=not a.no_metadata,
        side_by_side=a.side_by_side,
        view="confidence" if a.display_confidence else "overlay",
        scale=a.scale,
    )


def cmd_infer_image(a) -> int:
    from roadvision.datasets.masks import ids_to_rgb, read_rgb, write_rgb
    from roadvision.inference.predictor import Predictor
    from roadvision.inference.video import render
    from roadvision.visualization.overlays import confidence_heatmap

    predictor = Predictor.load(a.checkpoint, a.device, half=not a.full_precision)
    rgb = read_rgb(a.input)
    predictor.predict(rgb, a.scale)  # warm up so the reported latency is not first-call setup
    p = predictor.predict(rgb, a.scale)
    out = Path(a.output)
    lines = [predictor.name, f"inference {p.ms['total']:.1f} ms"]
    write_rgb(out, render(rgb, p, _render_options(a), lines))
    if a.save_all:
        write_rgb(out.with_name(f"{out.stem}_mask.png"), ids_to_rgb(p.class_ids))
        heat = confidence_heatmap(p.confidence)
        write_rgb(out.with_name(f"{out.stem}_confidence.png"), heat)
    area = dict(zip(CLASS_NAMES, p.class_fractions().round(4).tolist(), strict=True))
    _print_json(
        {
            "output": str(out),
            "model": predictor.name,
            "input_size": f"{p.input_size[1]}x{p.input_size[0]}",
            "latency_ms": p.ms,
            "mean_confidence_uncalibrated": p.mean_confidence,
            "class_area": area,
        }
    )
    return 0


def cmd_infer_video(a) -> int:
    from tqdm import tqdm

    from roadvision.inference.predictor import Predictor
    from roadvision.inference.video import process_video

    predictor = Predictor.load(a.checkpoint, a.device, half=not a.full_precision)
    with tqdm(unit="frame", mininterval=2) as bar:

        def progress(done: int, total: int) -> None:
            bar.total = total or None
            bar.update(1)

        options = _render_options(a)
        stats = process_video(
            predictor, a.input, a.output, options, a.start_time, a.max_frames, progress
        )
    _print_json(stats)
    return 0


def cmd_benchmark(a) -> int:
    from roadvision.evaluation.benchmark import benchmark
    from roadvision.inference.predictor import Predictor

    predictor = Predictor.load(a.checkpoint, a.device, half=not a.full_precision)
    w, h = (int(v) for v in a.source_size.lower().split("x"))
    r = benchmark(predictor, a.checkpoint, (h, w), a.warmup, a.iterations, tuple(a.batch_sizes))
    name = f"benchmark_{predictor.device.type}.json"
    _write_json(r, Path(a.output) if a.output else _result_dir(a.checkpoint, name))
    print(f"{r['model']} {r['input_size']} {r['precision']} on {r['environment']['device_name']}")
    for k, v in r["latency"].items():
        print(f"  {k:<12} mean {v['mean_ms']:7.2f}  p95 {v['p95_ms']:7.2f} ms")
    print(f"  end-to-end   {r['fps_end_to_end']:.1f} FPS (no decode/render/encode)")
    for f in r["forward"]:
        print(f"  forward only, batch {f['batch_size']}: {f['images_per_s']:.1f} images/s")
    return 0


def cmd_export_onnx(a) -> int:
    from roadvision.inference.export import export_onnx

    out = Path(a.output) if a.output else _result_dir(a.checkpoint, "model.onnx")
    r = export_onnx(a.checkpoint, out, a.samples, a.iterations)
    _write_json(r, out.with_suffix(".json"))
    _print_json(r)
    return 0 if r["passed"] else 1


def cmd_report(a) -> int:
    from roadvision.evaluation.reports import build_report

    print(build_report(Path(a.outputs), Path(a.results), Path(a.readme)))
    return 0


def cmd_fetch_demo_model(a) -> int:
    from roadvision.models import comma

    print(f"{comma.REPO}@{comma.REVISION[:8]} ready in {comma.fetch()} (SHA-256 verified)")
    return 0


def cmd_app(a) -> int:
    from roadvision.ui.app import launch

    launch(a.checkpoint, a.device, a.port, a.open)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roadvision",
        description="Offline single-camera road-scene semantic segmentation.",
        epilog=DISCLAIMER,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, fn, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(
            name,
            help=text,
            description=text,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        p.set_defaults(fn=fn)
        return p

    def data_args(p) -> None:
        p.add_argument("--data-root", default="data/comma10k", help="comma10k checkout")
        p.add_argument(
            "--subsets",
            nargs="+",
            default=["imgs"],
            choices=["imgs", "imgs2"],
            help="exterior only",
        )

    def model_args(p) -> None:
        p.add_argument(
            "--checkpoint", required=True, help="best.pt path, or 'comma' for the reference model"
        )
        p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
        p.add_argument("--full-precision", action="store_true", help="disable bf16/fp16 autocast")

    def render_args(p) -> None:
        p.add_argument("--overlay-alpha", type=float, default=0.5)
        p.add_argument("--classes", type=_classes, default=None, help="e.g. 'road,lane markings'")
        p.add_argument("--display-confidence", action="store_true", help="render the heatmap")
        p.add_argument("--side-by-side", action="store_true")
        p.add_argument("--no-legend", action="store_true")
        p.add_argument("--no-metadata", action="store_true")
        p.add_argument("--scale", type=float, default=1.0, help="input resolution multiplier")

    p = add("validate-data", cmd_validate_data, "Check pairing, sizes, palette and class balance")
    data_args(p)
    p.add_argument("--report", default="outputs/data_validation.json")
    p.add_argument("--workers", type=int, default=8)

    p = add("repair-masks", cmd_repair_masks, "Write nearest-colour copies of off-palette masks")
    data_args(p)
    p.add_argument("--output", required=True, help="new directory for repaired copies")

    p = add("make-splits", cmd_make_splits, "Create a deterministic project split")
    data_args(p)
    p.add_argument("--output", default="splits/comma10k_v1")
    p.add_argument(
        "--strategy",
        choices=["device", "hash", "suffix9"],
        default="device",
        help="device: leakage-safe; hash: ungrouped fallback; suffix9: comma's '9.png' convention",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--max-eval-group", type=int, default=50, help="larger devices go to train")
    p.add_argument("--test-devices", nargs="*", default=[], help="device IDs pinned to test")
    p.add_argument("--overwrite", action="store_true")

    p = add("train", cmd_train, "Train from a YAML config")
    p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="e.g. train.epochs=3")
    p.add_argument("--resume", action="store_true", help="continue from last.pt")
    p.add_argument("--overwrite", action="store_true", help="replace an existing run")

    p = add("evaluate", cmd_evaluate, "Compute IoU metrics and galleries at native resolution")
    model_args(p)
    p.add_argument("--data-root", default="data/comma10k")
    p.add_argument("--split-dir", default="splits/comma10k_v1")
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--limit", type=int, default=None, help="first N images, for a quick check")
    p.add_argument("--output", default=None, help="default: next to the checkpoint's run")

    p = add("infer-image", cmd_infer_image, "Segment one image")
    model_args(p)
    render_args(p)
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="outputs/image_overlay.png")
    p.add_argument("--save-all", action="store_true", help="also write mask and confidence map")

    p = add("infer-video", cmd_infer_video, "Segment a prerecorded video to a browser-ready MP4")
    model_args(p)
    render_args(p)
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="outputs/video_overlay.mp4")
    p.add_argument("--start-time", type=float, default=0.0, help="seconds")
    p.add_argument("--max-frames", type=int, default=None)

    p = add("benchmark", cmd_benchmark, "Measure latency on this machine")
    model_args(p)
    p.add_argument("--source-size", default="1164x874", help="WxH of the synthetic frame")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    p.add_argument("--output", default=None)

    p = add("export-onnx", cmd_export_onnx, "Export to ONNX and verify it against PyTorch")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--samples", nargs="*", default=[], help="real images for the parity check")
    p.add_argument("--iterations", type=int, default=50)

    p = add("report", cmd_report, "Rebuild the README results from run artifacts")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--results", default="docs/results")
    p.add_argument("--readme", default="README.md")

    add("fetch-demo-model", cmd_fetch_demo_model, "Download comma.ai's MIT reference model (38 MB)")

    p = add("app", cmd_app, "Launch the local dashboard")
    p.add_argument("--checkpoint", default=None, help="checkpoint selected at startup")
    p.add_argument("--device", default="auto")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--open", action="store_true", help="open a browser window")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows defaults to a legacy code page
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (OSError, ValueError, RuntimeError) as exc:
        # Expected, explainable failures. Genuine bugs (TypeError, KeyError...) keep a traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 2
