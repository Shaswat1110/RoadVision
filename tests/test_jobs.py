"""Job lifecycle with a fake workload, so each state change is controlled by the test."""

import threading
import time

import pytest

pytest.importorskip("fastapi")

from roadvision.api.database import Database  # noqa: E402
from roadvision.api.jobs import JobRunner  # noqa: E402


def wait_for(condition, seconds=5):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return
        time.sleep(0.01)
    pytest.fail("timed out")


@pytest.fixture
def setup(tmp_path):
    db, cleaned, runners = Database(tmp_path / "x.db"), [], []

    def make(work):
        runner = JobRunner(db, work, str, cleaned.append)
        runners.append(runner)
        return runner

    def add(id, status="queued"):
        db.insert(
            id=id,
            kind="video",
            status=status,
            models=["m"],
            backend="pytorch",
            input_name="v.mp4",
            params={},
        )

    yield db, make, add, cleaned
    for r in runners:
        r.stop()


def test_job_completes_with_progress(setup):
    db, make, add, cleaned = setup

    def work(job, progress):
        for i in range(3):
            progress(i + 1, 3)
        return {"latency_ms": 4.0}

    runner = make(work)
    runner.start()
    add("a")
    runner.submit("a")
    wait_for(lambda: db.get("a")["status"] == "completed")
    row = db.get("a")
    assert (row["frames_done"], row["frames_total"], row["latency_ms"]) == (3, 3, 4.0)
    assert row["started_at"] <= row["finished_at"] and not cleaned


def test_failure_is_recorded_and_the_worker_survives(setup):
    db, make, add, cleaned = setup

    def work(job, progress):
        if job["id"] == "bad":
            raise ValueError("broken file")
        return {}

    runner = make(work)
    runner.start()
    for id in ("bad", "good"):
        add(id)
        runner.submit(id)
    wait_for(lambda: db.get("good")["status"] == "completed")
    assert db.get("bad")["status"] == "failed" and db.get("bad")["error"] == "broken file"
    assert cleaned == ["bad"]


def test_cancel_running_and_queued_jobs(setup):
    db, make, add, cleaned = setup
    running, release = threading.Event(), threading.Event()

    def work(job, progress):
        running.set()
        release.wait(5)
        progress(1, 10)
        return {}

    runner = make(work)
    runner.start()
    for id in ("first", "second"):
        add(id)
        runner.submit(id)
    running.wait(5)
    assert runner.cancel("second") and db.get("second")["status"] == "cancelled"
    assert runner.cancel("first")
    release.set()
    wait_for(lambda: db.get("first")["status"] == "cancelled")
    assert sorted(cleaned) == ["first", "second"]
    assert not runner.cancel("first")


def test_unfinished_jobs_are_failed_on_restart(setup):
    db, make, add, _ = setup
    add("was_running", "running")
    add("was_queued", "queued")
    add("done", "completed")
    make(lambda *_: {}).start()
    for id in ("was_running", "was_queued"):
        assert db.get(id)["status"] == "failed" and "stopped" in db.get(id)["error"]
    assert db.get("done")["status"] == "completed"
