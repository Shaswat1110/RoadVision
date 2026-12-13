# Dataset, training and evaluation

All commands run from the repo root in the project's virtual environment.

## Dataset preparation

Only the exterior images and masks are fetched: about 7 GB of download and 14 GB on disk.

```powershell
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/commaai/comma10k data/comma10k
git -C data/comma10k sparse-checkout set --no-cone '/*' '!/*/' '/imgs/' '/masks/'
git -C data/comma10k checkout master
python -m roadvision validate-data
```

(In Git Bash, first run `export MSYS_NO_PATHCONV=1`, or the patterns are rewritten as Windows paths.)

The split is committed in [splits/comma10k_v1](../splits/comma10k_v1/). It is a **project split**;
comma10k publishes no official one. To regenerate it:

```powershell
python -m roadvision make-splits --test-devices b0c9d2329ad1606b --overwrite
```

`--strategy suffix9` reproduces comma's historical convention of validating on `*9.png`.

## Train, evaluate, run

```powershell
# one-minute pipeline check, then a small experiment, then the full run
python -m roadvision train --config configs/smoke.yaml
python -m roadvision train --config configs/experiment_small.yaml
python -m roadvision train --config configs/segformer_b0.yaml      # add --resume to continue

$ckpt = "outputs/segformer_b0/checkpoints/best.pt"
python -m roadvision evaluate    --checkpoint $ckpt --split val
python -m roadvision infer-image --checkpoint $ckpt --input road.png --save-all
python -m roadvision infer-video --checkpoint $ckpt --input drive.mp4 --side-by-side
python -m roadvision benchmark   --checkpoint $ckpt
python -m roadvision export-onnx --checkpoint $ckpt
python -m roadvision app         --checkpoint $ckpt --open

python -m roadvision compare --a segformer_b0 --b deeplabv3plus   # needs both evaluated
python -m roadvision analyze-errors   # validation split, feeds the Error analysis page
python -m roadvision robustness       # synthetic corruptions
python -m roadvision profile          # resolutions, precisions, batches, runtimes, cold start
python -m roadvision report      # refresh the Results section from artifacts
```

Any config value can be overridden, e.g. `--set train.batch_size=8`. Tune on `val`; use `--split test`
only for final numbers.

**Low memory or Colab:** lower `train.micro_batch_size` (same effective batch, less memory), then
`data.height`/`data.width`. [notebooks/colab.ipynb](../notebooks/colab.ipynb) is a thin wrapper around
these commands; it has not been run on Colab yet.

## Reproducibility

Each run directory stores its resolved config, library versions, GPU, seed, git commit, the exact image
lists used, per-epoch metrics and full optimizer state. Seeds are fixed, but GPU kernels are not
forced to be deterministic, so repeated runs agree closely rather than bit for bit. A resumed run
also draws different augmentations than an uninterrupted one.

```powershell
pytest                          # synthetic data only, no downloads
ruff check .
cd frontend
npm run typecheck; npm run lint
npm test                        # components
npm run build; npm run e2e      # real browser, real API, synthetic images and untrained models
```

On Windows the browser tests use the installed Edge. Elsewhere, run `npx playwright install chromium` first.

## Classes

| ID | Class | Color | Notes |
|---|---|---|---|
| 0 | road | `#402020` | drivable surface |
| 1 | lane markings | `#ff0000` | excludes arrows and crosswalks |
| 2 | undrivable | `#808060` | everything else, including sky |
| 3 | movable | `#00ff66` | vehicles **and** people/animals, not just cars |
| 4 | my car | `#cc00ff` | the recording vehicle and anything attached to it |

The interior-camera set (`imgsd`) has a sixth class, `#00ccff`. It is rejected, never silently mixed in.

## The pipeline

```mermaid
flowchart LR
  A[Image or video] --> B[Decode, resize to aspect-matched input] --> C[Normalize + segmentation model] --> D[Logits, upsampled]
  D --> E[argmax: class map] --> H[Overlay, dashboard, MP4]
  D --> F[softmax: confidence, entropy] --> H
  E --> G[IoU, when ground truth exists]
```

```mermaid
flowchart LR
  A[comma10k] --> B[Validate pairs, sizes, palette] --> C[Device-grouped split manifest] --> D[Paired augmentation] --> E[SegFormer-B0 or DeepLabV3+] --> F[CE, optional Dice] --> G[Best checkpoint by val mIoU] --> H[Test evaluation, benchmark, report]
```
