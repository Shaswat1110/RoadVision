"""Records real API answers as static files for the public demo, which has no server or model.

Needs the trained models, the dataset and the analysis results. Run from the repo root:
    python frontend/export_demo.py
    cd frontend; npm run build:demo
"""

import json
import random
import re
import shutil
import tempfile
import time
from pathlib import Path
from urllib.parse import urlencode

from fastapi.testclient import TestClient

from roadvision.api.app import create_app
from roadvision.api.settings import Settings

OUT = Path("frontend/demo-data/demo")
MODELS = ["segformer_b0", "deeplabv3plus", "comma10k-segnet"]
PAIR = MODELS[:2]
VIDEO_SECONDS = 15
UNUSED = {"b_confidence_heatmap.png", "b_entropy.png", "b_confidence.png", "b_mask.png"}


def static(value):
    """Rewrites API addresses in an answer to the addresses of the recorded files."""
    if isinstance(value, dict):
        return {k: static(v) for k, v in value.items()}
    if isinstance(value, list):
        return [static(v) for v in value]
    if not isinstance(value, str) or not value.startswith("/api/"):
        return value
    if m := re.fullmatch(r"/api/dataset/val/([^/]+)/(\w+)(?:\?model=(.+))?", value):
        return f"/demo/val/{m[1]}/{'-'.join(filter(None, m.groups()[1:]))}.jpg"
    if m := re.fullmatch(r"/api/analyses/(\w+)/files/(.+)", value):
        return f"/demo/files/{m[1]}/{m[2]}"
    raise ValueError(f"No static address for {value}")


def main(storage: str) -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    with TestClient(create_app(Settings(storage=storage)), base_url="http://localhost") as api:

        def get(path: str, **params):
            # Added by hand, because `params=` would replace a query that is already in the path.
            joint = "&" if "?" in path else "?"
            r = api.get(f"{path}{joint}{urlencode(params)}")
            r.raise_for_status()
            return r

        def post(path: str, **kwargs) -> dict:
            r = api.post(path, **kwargs)
            r.raise_for_status()
            return r.json()

        def save(name: str, data) -> None:
            (OUT / name).write_text(json.dumps(static(data), separators=(",", ":")), "utf-8")

        def download(url: str, **params) -> None:
            target = Path("frontend/demo-data" + static(url))
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(get(url, **params).content)

        for name in ("evaluation", "errors", "robustness", "profile"):
            save(f"{name}.json", get(f"/api/{name}").json())
        for effect in get("/api/robustness").json()["corruptions"]:
            stem = effect.replace(" ", "_")
            (OUT / "robustness").mkdir(exist_ok=True)
            image = get(f"/api/robustness/examples/{stem}").content
            (OUT / f"robustness/{stem}.jpg").write_bytes(image)

        samples = get("/api/samples", seed=0, count=6).json()
        save("samples.json", samples)
        analyses = []
        clip = get("/api/samples/video").content
        job = post(
            "/api/analyses/video",
            data={"model": PAIR[0], "max_seconds": VIDEO_SECONDS},
            files={"video": ("comma2k19_example.mp4", clip)},
        )
        while job["status"] in ("queued", "running"):
            time.sleep(0.5)
            job = get(f"/api/analyses/{job['id']}").json()
        analyses.append(job)
        for sample in samples:
            download(sample["image_url"], width=640)
            form = {"sample": sample["name"]}
            for model in MODELS:
                analyses.append(post("/api/analyses/image", data=form | {"model": model}))
            pair = form | {"model_a": PAIR[0], "model_b": PAIR[1]}
            analyses.append(post("/api/analyses/comparison", data=pair))
        for a in analyses:
            if a["status"] != "completed":
                raise RuntimeError(a)
            files = a["result"]["files"]
            for name in UNUSED & files.keys():
                del files[name]
            for url in files.values():
                download(url)
        save("analyses.json", analyses[::-1])

        # A subset: every layer of all 988 images would be about 200 MB.
        names = set()
        ranked = {m: rows(get, m) for m in PAIR}
        for items in ranked.values():
            names |= {i["name"] for i in items[:15] + items[-10:]}
            lanes = [i for i in items if i["iou"]["lane markings"] is not None]
            names |= {i["name"] for i in sorted(lanes, key=lambda i: i["iou"]["lane markings"])[:8]}
        every = sorted(i["name"] for i in ranked[PAIR[0]])
        names |= set(random.Random(0).sample(every, 20))
        with_shares = json.loads(Path("outputs/analysis/val/images.json").read_text("utf-8"))
        shares = {r["name"]: r["truth_share"] for r in with_shares[PAIR[0]]}
        chosen = {
            m: [i | {"truth_share": shares[i["name"]]} for i in items if i["name"] in names]
            for m, items in ranked.items()
        }
        save("error-images.json", chosen)
        for items in chosen.values():
            for item in items:
                for url in item["urls"].values():
                    download(url, width=640)
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"{len(analyses)} analyses, {len(names)} error images, {size / 2**20:.0f} MB in {OUT}")


def rows(get, model: str) -> list[dict]:
    items, total = [], 1
    while len(items) < total:
        page = get("/api/errors/images", model=model, limit=48, offset=len(items)).json()
        items, total = items + page["items"], page["total"]
    return items


if __name__ == "__main__":
    # A separate store, so the recording does not show up in the local history.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        main(folder)
