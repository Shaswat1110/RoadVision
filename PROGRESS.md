# Progress

Last updated: 2026-12-13. Environment: Windows 11, RTX 5060 Laptop 8 GB, Python 3.12, torch 2.14.1+cu130.

## Done and tested
- Isolated `.venv`; CUDA and bf16 verified.
- comma10k exterior subset in `data/comma10k` (commit `6c205fe`): 9,888 pairs, validation clean.
- Device-grouped split `splits/comma10k_v1`: 7,895 train / 988 val / 1,005 test, no device overlap.
- comma.ai reference checkpoint downloaded, checksum verified, input scaling determined.
- Data, model, training, evaluation, image/video inference, benchmark, ONNX export, report, CLI.
- Dashboard: image and video modes exercised in a browser with real models.
- Small GPU experiment `segformer_b0_small` (1,000 images, 8 epochs): test mIoU 0.778.
- **Full run `segformer_b0`** (7,895 images, 20 epochs, about 30 minutes): val mIoU 0.842, test 0.846.
- GPU and CPU benchmarks. ONNX parity passed. README, demo GIF and screenshot use the full model.

## Pending
1. DeepLabV3+ comparison, same protocol. Needs user approval; duration not measured.
2. Lane-marking ablation (higher resolution vs. Dice or class weights). Tune on val only.
3. Optional stretch: ACDC adverse-condition evaluation (registration and non-commercial licence).

## Implemented, not integration-tested
- GitHub Actions workflow: not run, because there is no remote repository yet.
- `notebooks/colab.ipynb`: not run on Colab; `REPO_URL` must be filled in.
- Out-of-memory retry: tested with a simulated error, not a real one.
- DeepLabV3+: forward pass tested, never trained.
- Apple MPS path: no hardware.

## Blockers
None. There is no remote repository yet.

## Resume
```powershell
.venv\Scripts\python.exe -m roadvision train --config configs/deeplabv3plus.yaml
# interrupted? run the same command with --resume
$c = "outputs/deeplabv3plus/checkpoints/best.pt"
.venv\Scripts\python.exe -m roadvision evaluate --checkpoint $c --split val
.venv\Scripts\python.exe -m roadvision evaluate --checkpoint $c --split test
.venv\Scripts\python.exe -m roadvision benchmark --checkpoint $c --batch-sizes 1 8
.venv\Scripts\python.exe -m roadvision benchmark --checkpoint $c --device cpu --iterations 40
.venv\Scripts\python.exe -m roadvision export-onnx --checkpoint $c --samples <a few test images>
.venv\Scripts\python.exe -m roadvision report
```
