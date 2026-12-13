"""Background video jobs: one worker thread and a queue.

One worker because there is one GPU. A thread because PyTorch, OpenCV and the ffmpeg pipe release
the GIL during their work, so the event loop stays responsive. The queue holds only IDs; the
database is the source of truth for state.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable

from roadvision.api.database import ACTIVE, Database, now
from roadvision.api.logs import event

log = logging.getLogger("roadvision.jobs")
PROGRESS_INTERVAL = 0.4  # seconds between database writes


class JobCancelled(Exception):
    pass


Progress = Callable[[int, int], None]


class JobRunner:
    """`work(analysis, progress)` does the job and returns the final column values."""

    def __init__(
        self,
        db: Database,
        work: Callable[[dict, Progress], dict],
        describe_error: Callable[[Exception], str],
        cleanup: Callable[[str], None],
    ):
        self.db, self.work, self.describe_error, self.cleanup = db, work, describe_error, cleanup
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._cancel: set[str] = set()
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._recover()
        self._thread = threading.Thread(target=self._loop, name="roadvision-jobs", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 15) -> None:
        self._stopping.set()
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def submit(self, id: str) -> None:
        self._queue.put(id)

    def cancel(self, id: str) -> bool:
        """Queued jobs stop at once; a running one stops at its next frame."""
        if self.db.update(id, only_if=("queued",), status="cancelled", finished_at=now()):
            self.cleanup(id)
            return True
        job = self.db.get(id)
        if job and job["status"] == "running":
            self._cancel.add(id)
            return True
        return False

    def _recover(self) -> None:
        """Jobs left over from a crash cannot be resumed, so say so instead of showing 'running'."""
        for status in ACTIVE:
            for job in self.db.search(status=status, limit=1000)[0]:
                text = "The server stopped before this job finished."
                self.db.update(job["id"], status="failed", error=text, finished_at=now())
                self.cleanup(job["id"])

    def _loop(self) -> None:
        while not self._stopping.is_set():
            id = self._queue.get()
            if id is not None and not self._stopping.is_set():
                self._run(id)

    def _run(self, id: str) -> None:
        if not self.db.update(id, only_if=("queued",), status="running", started_at=now()):
            return  # cancelled or deleted while waiting
        job, last = self.db.get(id), 0.0
        event(log, "job started", job=id)

        def progress(done: int, total: int) -> None:
            nonlocal last
            if id in self._cancel or self._stopping.is_set():
                raise JobCancelled
            if done == total or time.monotonic() - last > PROGRESS_INTERVAL:
                last = time.monotonic()
                self.db.update(id, frames_done=done, frames_total=total)

        try:
            final = {"status": "completed", **self.work(job, progress)}
        except JobCancelled:
            stopped = self._stopping.is_set()
            text = "The server stopped before this job finished." if stopped else None
            final = {"status": "failed" if stopped else "cancelled", "error": text}
        except Exception as exc:  # the worker must outlive any single bad job
            log.exception("job failed", extra={"fields": {"job": id}})
            final = {"status": "failed", "error": self.describe_error(exc)}
        finally:
            self._cancel.discard(id)
        if final["status"] != "completed":
            self.cleanup(id)
        self.db.update(id, finished_at=now(), **final)
        event(log, "job finished", job=id, status=final["status"])
