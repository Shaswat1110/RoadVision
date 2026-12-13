# HTTP API

Start it with `python -m roadvision serve`. Interactive documentation is at <http://localhost:8000/api/docs>
and works offline. The schema is committed as [frontend/openapi.json](../frontend/openapi.json); the
TypeScript types are generated from it, and a test fails when it is out of date.

## Analyses

| Method and path | Purpose |
|---|---|
| `POST /api/analyses/image` | Segment one image. Answers when the result is stored. |
| `POST /api/analyses/comparison` | Run two models on one image and measure where they disagree. |
| `POST /api/analyses/video` | Queue a video job. Answers `202` at once. |
| `GET /api/analyses` | History. Filters: `q`, `kind`, `status`, `model`, `limit`, `offset`. |
| `GET /api/analyses/{id}` | Status, progress and results. Poll this for a video. |
| `POST /api/analyses/{id}/cancel` | Stop a queued or running job. A running job stops at its next frame. |
| `DELETE /api/analyses/{id}` | Delete a finished analysis and its files for good. |
| `GET /api/analyses/{id}/files/{name}` | One result file. Add `?download=true` to save it. |

Uploads are multipart forms. Image and comparison requests take either `image` (a file) or `sample` (the
name of a validation image, which is then also scored).

```powershell
curl.exe -F "image=@road.png" -F "model=deeplabv3plus" http://localhost:8000/api/analyses/image
curl.exe -F "video=@drive.mp4" -F "model=segformer_b0" -F "max_seconds=10" http://localhost:8000/api/analyses/video
curl.exe http://localhost:8000/api/analyses/<id>
```

Job states: `queued` → `running` → `completed`, `failed` or `cancelled`. Jobs that were active when the
server stopped are marked `failed` at the next start.

## Stored measurements (read-only)

| Path | Source |
|---|---|
| `GET /api/evaluation` | `evaluate`, `compare`, `benchmark`, `export-onnx`, `validate-data` |
| `GET /api/errors`, `GET /api/errors/images` | `analyze-errors` |
| `GET /api/robustness`, `GET /api/robustness/examples/{name}` | `robustness` |
| `GET /api/profile` | `profile` |
| `GET /api/dataset/val/{name}/{layer}` | Validation image, label, prediction, errors or uncertainty |
| `GET /api/samples`, `GET /api/samples/video` | Validation images and the comma2k19 clip |
| `GET /api/system` | Live hardware readings, loaded models, versions, limits |
| `GET /api/health`, `GET /api/health/ready` | Liveness, and readiness with checks |

A report that has not been produced yet gives a `404` that names the command to run.

## Errors

Every failure has the same shape. `request_id` also appears in the server log and the `X-Request-ID` header.

```json
{ "error": { "code": "same_model", "message": "Choose two different models.", "request_id": "..." } }
```

## Limits

| Setting | Default | Environment variable |
|---|---|---|
| Image upload | 25 MB | `ROADVISION_MAX_IMAGE_MB` |
| Image size | 25 megapixels | `ROADVISION_MAX_IMAGE_MEGAPIXELS` |
| Video upload | 500 MB | `ROADVISION_MAX_VIDEO_MB` |
| Video length | 300 s | `ROADVISION_MAX_VIDEO_SECONDS` |
| Waiting jobs | 10 | `ROADVISION_MAX_QUEUED_JOBS` |
| Results folder | `outputs/app` | `ROADVISION_STORAGE` |

There is no login. The server listens on `127.0.0.1` only, checks the `Host` header, and refuses changes
requested by other websites. Do not expose it to a network.
