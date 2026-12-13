"""HTTP behaviour against real files, a real database and an untrained model."""

import io
import time

import cv2
import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from roadvision.constants import CLASS_NAMES  # noqa: E402
from tests.conftest import frame_name, write_clip  # noqa: E402

SAMPLE = frame_name(1, 1).removesuffix(".png")


def picture(size=(96, 64), kind="PNG", **options) -> bytes:
    buffer = io.BytesIO()
    noise = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(noise).save(buffer, kind, **options)
    return buffer.getvalue()


def post_image(client, data=None, name="road.png", **form):
    files = {"image": (name, data or picture())}
    return client.post("/api/analyses/image", files=files, data={"model": "model_a"} | form)


def finish(client, id, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        row = client.get(f"/api/analyses/{id}").json()
        if row["status"] not in ("queued", "running"):
            return row
        time.sleep(0.05)
    pytest.fail("job did not finish")


def code(response) -> str:
    return response.json()["error"]["code"]


def test_image_analysis_is_stored_and_downloadable(client):
    r = post_image(client, name="C:\\photos\\road.png")
    assert r.status_code == 201, r.text
    row = r.json()
    out = row["result"]["outputs"][0]
    assert row["input_name"] == "road.png" and row["latency_ms"] == out["latency"]["total"] > 0
    assert list(out["class_share"]) == list(CLASS_NAMES)
    assert sum(out["class_share"].values()) == pytest.approx(1)
    assert out["score"] is None

    files = row["result"]["files"]
    ids = client.get(files["class_ids.png"])
    ids = cv2.imdecode(np.frombuffer(ids.content, np.uint8), cv2.IMREAD_UNCHANGED)
    assert ids.shape == (64, 96) and ids.max() < len(CLASS_NAMES)
    share = np.bincount(ids.ravel(), minlength=5) / ids.size
    assert share.tolist() == pytest.approx(list(out["class_share"].values()))
    head = client.get(files["overlay.png"], params={"download": True}).headers
    assert "road_overlay.png" in head["content-disposition"]
    assert client.get(f"/api/analyses/{row['id']}").json() == row


def test_exif_rotation_is_applied_and_metadata_dropped(client):
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    exif[0x010E] = "secret location"
    row = post_image(client, picture(kind="JPEG", exif=exif)).json()
    assert (row["result"]["width"], row["result"]["height"]) == (64, 96)
    assert b"secret" not in client.get(row["result"]["files"]["original.jpg"]).content


def test_labelled_sample_is_scored(client):
    r = client.post("/api/analyses/image", data={"model": "model_a", "sample": SAMPLE})
    assert r.status_code == 201, r.text
    assert 0 <= r.json()["result"]["outputs"][0]["score"]["miou"] <= 1
    assert "truth_ids.png" in r.json()["result"]["files"]
    r = client.post("/api/analyses/image", data={"model": "model_a", "sample": "../../secrets"})
    assert r.status_code == 404


def test_comparison_reports_disagreement(client):
    files = {"image": ("x.png", picture())}
    form = {"model_a": "model_a", "model_b": "model_b"}
    r = client.post("/api/analyses/comparison", files=files, data=form)
    assert r.status_code == 201, r.text
    result = r.json()["result"]
    assert [o["model"] for o in result["outputs"]] == ["model_a", "model_b"]
    a, b = (
        cv2.imdecode(
            np.frombuffer(client.get(result["files"][f]).content, np.uint8), cv2.IMREAD_UNCHANGED
        )
        for f in ("class_ids.png", "b_class_ids.png")
    )
    assert result["disagreement"]["share"] == pytest.approx((a != b).mean())
    same = client.post("/api/analyses/comparison", files=files, data=form | {"model_b": "model_a"})
    assert code(same) == "same_model"


@pytest.mark.parametrize(
    ("data", "status", "expected"),
    [
        (b"not an image", 415, "unreadable_image"),
        (picture()[:200], 415, "unreadable_image"),
        (picture(kind="GIF"), 415, "unsupported_image"),
        (picture((20, 20)), 422, "image_too_small"),
        (b"\0" * (1024 * 1024 + 5000), 413, "too_large"),
    ],
)
def test_bad_images_are_refused(client, data, status, expected):
    r = post_image(client, data)
    assert (r.status_code, code(r)) == (status, expected)
    assert r.json()["error"]["request_id"] == r.headers["x-request-id"]
    assert client.get("/api/analyses").json()["total"] == 0


def test_size_limit_holds_without_a_content_length(client):
    def chunks():
        yield b'--b\r\nContent-Disposition: form-data; name="image"; filename="x.png"\r\n\r\n'
        for _ in range(40):
            yield b"\0" * 65536

    head = {"content-type": "multipart/form-data; boundary=b"}
    r = client.post("/api/analyses/image", content=chunks(), headers=head)
    assert (r.status_code, code(r)) == (413, "too_large")


def test_invalid_requests_share_one_error_shape(client):
    assert code(post_image(client, model="nope")) == "model_unavailable"
    assert code(post_image(client, scale="9")) == "invalid_request"
    assert code(post_image(client, device="cuda")) == "device_unavailable"
    assert code(post_image(client, backend="onnxruntime")) == "model_unavailable"
    assert code(client.post("/api/analyses/image", data={"model": "model_a"})) == "invalid_request"
    assert code(client.get("/api/analyses/not-an-id")) == "not_found"
    assert code(client.get("/api/errors")) == "not_generated"
    assert client.delete("/api/analyses").status_code == 405


def test_files_outside_the_result_cannot_be_read(client):
    id = post_image(client).json()["id"]
    for name in ("..%2f..%2froadvision.db", "roadvision.db", "original.png"):
        assert client.get(f"/api/analyses/{id}/files/{name}").status_code == 404


def test_other_sites_cannot_use_the_api(client):
    evil = client.post("/api/analyses/x/cancel", headers={"origin": "http://evil.example"})
    assert (evil.status_code, code(evil)) == (403, "cross_site_request")
    own = client.post("/api/analyses/x/cancel", headers={"origin": "http://localhost"})
    assert own.status_code == 404
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400


def post_video(client, path, **form):
    with open(path, "rb") as f:
        return client.post(
            "/api/analyses/video",
            files={"video": (path.name, f)},
            data={"model": "model_a"} | form,
        )


def test_video_job_runs_to_completion(client, tmp_path):
    r = post_video(client, write_clip(tmp_path / "drive.mp4"), max_seconds=1)
    assert r.status_code == 202 and r.json()["status"] == "queued"
    row = finish(client, r.json()["id"])
    assert row["status"] == "completed", row["error"]
    assert row["frames_done"] == row["frames_total"] == row["result"]["video"]["frames"] == 10
    for name in ("original.mp4", "result.mp4"):
        head = {"range": "bytes=0-99"}
        part = client.get(row["result"]["files"][name], headers=head)
        assert part.status_code == 206 and len(part.content) == 100  # needed for seeking
    left = sorted(p.name for p in (client.root / f"outputs/app/files/{row['id']}").iterdir())
    assert left == ["original.mp4", "result.mp4"]


def test_video_cancel_and_delete(client, tmp_path):
    id = post_video(client, write_clip(tmp_path / "long.mp4", frames=300), max_seconds=30).json()[
        "id"
    ]
    folder = client.root / f"outputs/app/files/{id}"
    assert code(client.delete(f"/api/analyses/{id}")) == "still_active"
    assert client.get("/api/health").status_code == 200  # still responsive
    assert client.post(f"/api/analyses/{id}/cancel").status_code == 202
    assert finish(client, id)["status"] == "cancelled"
    assert not folder.exists()
    assert code(client.post(f"/api/analyses/{id}/cancel")) == "not_active"
    assert client.delete(f"/api/analyses/{id}").status_code == 204
    assert client.get(f"/api/analyses/{id}").status_code == 404


def test_bad_videos_are_refused(client, tmp_path):
    fake = tmp_path / "fake.mp4"
    fake.write_bytes(b"not a video")
    assert code(post_video(client, fake)) == "unreadable_video"
    assert code(post_video(client, fake.rename(tmp_path / "fake.exe"))) == "unsupported_video"
    clip = write_clip(tmp_path / "ok.mp4")
    assert code(post_video(client, clip, max_seconds=100000)) == "video_too_long"
    assert client.get("/api/analyses").json()["total"] == 0


def test_history_filters(client):
    post_image(client, name="night.png")
    post_image(client, name="day.png", model="model_b")
    page = client.get("/api/analyses", params={"q": "nig"}).json()
    assert page["total"] == 1 and page["items"][0]["input_name"] == "night.png"
    assert client.get("/api/analyses", params={"model": "model_b"}).json()["total"] == 1
    assert client.get("/api/analyses", params={"kind": "video"}).json()["total"] == 0


def test_health_system_and_evaluation(client):
    assert client.get("/api/health/ready").json()["status"] == "ok"
    info = client.get("/api/system").json()
    assert [m["id"] for m in info["models"]] == ["model_a", "model_b"]
    cards = client.get("/api/evaluation").json()["models"]
    # A model without evaluation files is listed with nulls, never with placeholder metrics.
    assert cards[0]["available"] and cards[0]["val"] is None and cards[0]["benchmarks"] == {}


def test_committed_schema_matches_the_server():
    """The TypeScript types are generated from this file, so a stale copy hides breaking changes."""
    import json
    from pathlib import Path

    from roadvision.api.app import create_app

    stored = json.loads(Path("frontend/openapi.json").read_text("utf-8"))
    assert stored == json.loads(json.dumps(create_app().openapi())), "Run `roadvision openapi`"


def test_robustness_examples_are_an_allow_list(client):
    folder = client.root / "outputs/analysis/robustness"
    folder.mkdir(parents=True)
    (folder / "motion_blur.jpg").write_bytes(b"jpeg")
    assert client.get("/api/robustness/examples/motion_blur").content == b"jpeg"
    assert client.get("/api/robustness/examples/..%2F..%2Fsecret").status_code == 404
    assert client.get("/api/robustness/examples/other").status_code == 404
