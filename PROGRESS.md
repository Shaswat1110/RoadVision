# Progress

Last updated: 2026-12-14. Environment: Windows 11, RTX 5060 Laptop 8 GB, Python 3.12, torch 2.14.1+cu130.

## Done and tested
- Isolated `.venv`; CUDA and bf16 verified.
- comma10k exterior subset in `data/comma10k` (commit `6c205fe`): 9,888 pairs, validation clean.
- Device-grouped split `splits/comma10k_v1`: 7,895 train / 988 val / 1,005 test, no device overlap.
- comma.ai reference checkpoint downloaded, checksum verified, input scaling determined.
- Data, model, training, evaluation, image/video inference, benchmark, ONNX export, report, CLI.
- Dashboard: image and video modes exercised in a browser with real models.
- Small GPU experiment `segformer_b0_small` (1,000 images, 8 epochs): test mIoU 0.778.
- **Full run `segformer_b0`** (7,895 images, 20 epochs, about 30 minutes): val mIoU 0.842, test 0.846.
- **DeepLabV3+ run `deeplabv3plus`** (same protocol, about 32 minutes): val mIoU 0.842, test 0.843. Accuracy tie
  with SegFormer-B0; clearly faster on CPU. `compare` command added (paired device bootstrap).
- GPU and CPU benchmarks (median of three rounds). ONNX parity passed for both models. README, demo GIF and screenshot use the full model.
- **Full-stack app** (`ROADMAP.md`): FastAPI backend, React frontend with seven pages, SQLite history, video jobs.
  Used with the real models in a browser at desktop and phone sizes.
- `analyze-errors`, `robustness` and `profile` run in full; findings in `docs/ERROR_ANALYSIS.md`.
- Tests: Python, component and browser tests, including an accessibility scan of every page.

**Public demo**
- Static build that replays recorded API answers: `frontend/export_demo.py`, then `npm run build:demo`.
  Checked in a browser on desktop and phone sizes: no console errors, no API calls, no accessibility findings.
- Live at https://roadvision-lake.vercel.app; the same checks passed there. Code: https://github.com/Shaswat1110/RoadVision
- README shortened; long sections moved to `docs/TRAINING.md` and `docs/ARCHITECTURE.md`.

## Pending
1. Train at 768x576, then compare losses (plan in `docs/ERROR_ANALYSIS.md`). Needs approval. Tune on val only.
2. Several seeds per model, to settle the SegFormer/DeepLabV3+ tie (about 30 minutes per run).
3. Optional stretch: ACDC adverse-condition evaluation (registration and non-commercial licence).

## Implemented, not integration-tested
- `Dockerfile`, `compose.yaml`, `compose.gpu.yaml`: never built, because Docker is not installed here.
- GitHub Actions workflow: never run. It only starts by hand (`workflow_dispatch`).
- `notebooks/colab.ipynb`: not run on Colab; `REPO_URL` must be filled in.
- Out-of-memory retry: tested with a simulated error, not a real one.
- Apple MPS path: no hardware.

## Blockers
None.

## Resume
Nothing is half-finished. To run the app:
```powershell
.venv\Scripts\python.exe -m roadvision serve      # rebuild first with `npm run build` in frontend/ if it changed
```
To start an experiment, copy a config, give it a new `run_name`, then:
```powershell
.venv\Scripts\python.exe -m roadvision train --config configs/<new>.yaml     # add --resume if interrupted
.venv\Scripts\python.exe -m roadvision evaluate --checkpoint outputs/<run>/checkpoints/best.pt --split val
.venv\Scripts\python.exe -m roadvision compare --a <run> --b segformer_b0 --split val
.venv\Scripts\python.exe -m roadvision report
```
