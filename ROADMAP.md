# Roadmap: full-stack RoadVision

Plan and checklist for turning the research repo into a local full-stack analysis platform.
`PROGRESS.md` says where work stands today; this file says what "done" means.

## Audit (2026-12-13)

Baseline: 49 tests pass, ruff clean.

**Reused as is**

| Component | Used for |
|---|---|
| `inference/predictor.py` `Predictor` | Every prediction in the API and analysis jobs |
| `inference/video.py` `process_video` | Video jobs. Its progress callback already gives per-frame progress, and raising from it already aborts ffmpeg and deletes the partial file, so cancellation needs no new pipeline |
| `evaluation/metrics.py` | Confusion, IoU, calibration, paired bootstrap |
| `outputs/*/…json` | Source for every metric the UI shows |
| `models/checkpoints.py` | Safe loading and model discovery |

**Weaknesses found**

| Weakness | Plan |
|---|---|
| Results exist only as PNGs and JSON; nothing can be explored | API and React app |
| Gradio keeps no history and blocks one request per inference | SQLite history, background jobs |
| ONNX models are exported but nothing can run them | ONNX adapter behind the same `Predictor` |
| No boundary metrics, no uncertainty analysis, no explanation for weak lane markings | `analyze-errors` command |
| Robustness never measured | `robustness` command (synthetic, labelled as such) |
| Benchmark covers one resolution and precision, no memory or cold start | `profile` command |

## Architecture

One Python process serves the API and the built frontend. One background thread runs video jobs.
SQLite stores history, files live in `outputs/app/`. No Redis, Celery or separate workers: there is one
user and one GPU, so a second worker would only compete for the same device.

## Phases

| # | Phase | Depends on | Acceptance criteria | Status |
|---|---|---|---|---|
| 1 | Audit and roadmap | - | Baseline recorded, this file exists | done |
| 2 | FastAPI backend | 1 | Typed endpoints, validation, limits, jobs, cancel, SQLite migrations, health, OpenAPI | done |
| 3 | Frontend foundation | 2 | Vite + React + TS + Tailwind, types generated from OpenAPI, shared components | done |
| 4 | Image analysis | 2, 3 | Display controls never rerun the model; downloads work | done |
| 5 | Video jobs | 2, 3 | Progress, cancel, synced original and result, API responsive during a job | done |
| 6 | Comparison and history | 4, 5 | Disagreement map, statistics shown with intervals, history survives a restart | done |
| 7 | Error analysis | 3 | Validation data only; boundary, uncertainty, lane, imbalance, robustness results | done |
| 8 | Testing and performance | 2-7 | Unit, API, component and browser tests; profile results from controlled runs | done |
| 9 | Containers and docs | 2-8 | Dockerfile, Compose, architecture and API docs, screenshots | done, but Docker files untested (Docker not installed) |
| 10 | Final audit | 1-9 | All checks pass, limitations listed | done |

## Next, all need approval

Training experiments are proposed in `docs/ERROR_ANALYSIS.md`. First choice: train at 768x576.

## Dependencies added

Python (venv only): `psutil`, `nvidia-ml-py`; FastAPI and uvicorn were already present through Gradio.
JavaScript (`frontend/node_modules` only): React, Vite, Tailwind, React Router, TanStack Query, Vitest, Playwright.

## Out of scope without approval

Full-scale training, git remote or push, GitHub Actions, Colab, Docker installation, paid services.
