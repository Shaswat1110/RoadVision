# Architecture

```mermaid
flowchart LR
  subgraph Browser
    UI[React app]
  end
  subgraph Process["One Python process on localhost"]
    API[FastAPI routes] --> S[AnalysisService]
    S --> Q[Job queue, one worker thread]
    S --> R[Model registry]
    Q --> V[process_video]
    V --> P[Predictor]
    R --> P
    API --> A[Artifacts reader]
  end
  UI -->|HTTP, polling| API
  S --> DB[(SQLite)]
  S --> F[(outputs/app files)]
  A --> J[(outputs/*.json)]
  CLI[roadvision CLI] --> P
  CLI -->|evaluate, analyze-errors, profile| J
  G[Gradio dashboard] --> P
```

The CLI measures, the API serves, the browser draws. The web app never computes a metric of its own: it
reads the JSON files the CLI wrote, so a number on screen can always be traced to a command.

## A video job

```mermaid
sequenceDiagram
  participant B as Browser
  participant A as API
  participant D as SQLite
  participant W as Worker thread
  B->>A: POST video
  A->>D: insert, status queued
  A-->>B: 202 and ID
  W->>D: queued to running
  loop every frame, stops if cancelled
    W->>W: decode, predict, draw, encode
    W->>D: save progress a few times a second
  end
  B->>A: GET status (polling)
  W->>D: running to completed, failed or cancelled
  B->>A: GET result.mp4, original.mp4
```

## Where things are

| Path | Responsibility |
|---|---|
| `src/roadvision/api/app.py` | Builds the app: middleware, routes, built frontend |
| `api/routes/` | HTTP only: parse, check, call the service |
| `api/service.py` | Runs analyses and stores results |
| `api/jobs.py` | Queue, worker thread, cancellation, restart recovery |
| `api/database.py` | SQLite schema, migrations, state changes |
| `api/registry.py` | Finds, loads and evicts models; the inference lock |
| `api/artifacts.py` | Read-only view of stored metrics |
| `api/middleware.py` | Upload limits, Origin check, request IDs |
| `evaluation/error_analysis.py`, `boundaries.py`, `robustness.py`, `profiling.py` | The new measurements |
| `inference/onnx_backend.py` | Lets `Predictor` run an ONNX export |
| `frontend/src/pages/` | One file per page |
| `frontend/src/components/` | Shared controls, viewers, charts |
| `frontend/src/lib/masks.ts` | Turns class IDs into pixels |

## Application decisions

| Decision | Reason | Cost |
|---|---|---|
| One process, one worker thread, no Redis or Celery | One user and one GPU: a second worker would only compete for it | Work does not spread over several machines |
| SQLite is the only job state | Status, history and recovery read the same row, so they cannot disagree | One writer at a time, which is enough here |
| State changes are conditional updates | `UPDATE ... WHERE status IN (...)` lets exactly one of "cancel" and "finish" win | None |
| Inference is serialized by one lock | Two models on the GPU at once would slow each other and falsify both latencies | An image waits at most one video frame |
| Send class IDs, colour them in the browser | Opacity, class toggles and views are instant and never rerun the model | The browser must decode PNGs without colour conversion |
| Polling instead of WebSockets | Works after a reload or restart with no connection state | Progress is up to a second late |
| `def` handlers, not `async def` | Inference blocks; FastAPI runs these in threads, so health checks keep answering | None at this scale |
| Types generated from OpenAPI | A changed field becomes a compile error, not a blank page | One command after an API change |
| Own SVG charts | Five simple forms, full control of accessibility, no large library | Anything fancier has to be written |
| Colour in the interface always means data | Class and model colours stay unambiguous on a neutral background | Less decoration |

## Model and data decisions

| Decision | Reason |
|---|---|
| Group splits by device | Frames from one car share windshield, bonnet and routes; random splits inflate scores |
| Devices with >50 frames go to train | Validation and test then cover 116 different devices each |
| Normalization inside the model | Cannot be forgotten or applied twice; ONNX export is self-contained |
| Upsample logits, not labels | SegFormer predicts at 1/4 scale; interpolating class IDs is meaningless |
| Aspect-matched input size | 16:9 video runs near 16:9 with the same pixel budget, with no squashing or bars |
| mIoU over pixel accuracy | Lane markings are 0.6% of pixels; a model that missed every one could still exceed 99% accuracy |
| Absent classes are NaN | A class with zero union has no defined IoU and is left out of the mean |

## Public demo

PyTorch, a GPU and background video jobs do not fit a static host, so the public demo runs no model.
`frontend/export_demo.py` starts the real API, records its answers and images for a few validation photos and
one clip, and writes them to `frontend/demo-data/` (not committed). `npm run build:demo` builds the same React
app with `VITE_DEMO=1`, which answers requests from those files (`src/api/demo.ts`). It hides uploads, delete
and the System page, and says on every page that the results are recorded. The normal build contains none of this.

## Security model

It is a local, single-user tool without a login. It listens on `127.0.0.1`. The Host check stops a
website from reaching it through a domain that resolves to this computer, and the Origin check stops
other websites from posting to it. Uploads are limited while they stream in and decoded before anything
is stored. Files are served by the names recorded in the database, never by a path from the request.

## Privacy

Nothing leaves the computer: no telemetry, no CDN, fonts included in the build. Results stay in
`outputs/app` until deleted on the History page. An uploaded video is removed after processing, but
the result includes a re-encoded copy of the processed frames for the side-by-side view.

## Adding things

- **A model:** put `best.pt` in `outputs/<run>/checkpoints/`. It appears without a restart.
- **A metric:** compute it in `evaluation/`, write it to JSON, read it in `api/artifacts.py`, draw it in `pages/`.
- **An endpoint:** add a schema and a route, run `python -m roadvision openapi`, then `npm run types`.
