"""SQLite persistence: one table, plain SQL, ordered migrations.

A connection per operation is cheap for SQLite and avoids sharing one between the event loop's
thread pool and the job thread. WAL mode lets the UI read history while a job writes progress.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

# Append only. `PRAGMA user_version` records how many have been applied.
MIGRATIONS = (
    """
    CREATE TABLE analyses (
        id              TEXT PRIMARY KEY,
        kind            TEXT NOT NULL CHECK (kind IN ('image', 'video', 'comparison')),
        status          TEXT NOT NULL CHECK (
            status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
        models          TEXT NOT NULL,
        backend         TEXT NOT NULL,
        input_name      TEXT NOT NULL,
        created_at      TEXT NOT NULL,
        started_at      TEXT,
        finished_at     TEXT,
        frames_done     INTEGER NOT NULL DEFAULT 0,
        frames_total    INTEGER NOT NULL DEFAULT 0,
        latency_ms      REAL,
        params          TEXT NOT NULL,
        result          TEXT,
        error           TEXT
    );
    CREATE INDEX analyses_created ON analyses (created_at DESC);
    """,
)
JSON_COLUMNS = ("models", "params", "result")
ACTIVE = ("queued", "running")


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            self._migrate(db)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commits on success, rolls back on error
                yield db
        finally:
            db.close()

    @staticmethod
    def _migrate(db: sqlite3.Connection) -> None:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version > len(MIGRATIONS):
            raise RuntimeError("The database was created by a newer version of RoadVision.")
        for number, script in enumerate(MIGRATIONS[version:], version + 1):
            db.executescript(f"BEGIN; {script}; PRAGMA user_version = {number}; COMMIT;")

    def version(self) -> int:
        with self.connect() as db:
            return db.execute("PRAGMA user_version").fetchone()[0]

    def insert(self, **values) -> None:
        values = {"created_at": now()} | values
        names = ", ".join(values)
        marks = ", ".join("?" * len(values))
        with self.connect() as db:
            db.execute(f"INSERT INTO analyses ({names}) VALUES ({marks})", _encode(values))

    def update(self, id: str, only_if: tuple[str, ...] | None = None, **values) -> bool:
        """Returns False when the row is gone or not in one of the `only_if` states.

        Doing the check inside the UPDATE makes state changes atomic: a job that is being
        cancelled and started at the same moment ends up in exactly one of the two states.
        """
        sets = ", ".join(f"{k} = ?" for k in values)
        sql, args = f"UPDATE analyses SET {sets} WHERE id = ?", [*_encode(values), id]
        if only_if:
            sql += f" AND status IN ({', '.join('?' * len(only_if))})"
            args += only_if
        with self.connect() as db:
            return db.execute(sql, args).rowcount == 1

    def get(self, id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM analyses WHERE id = ?", (id,)).fetchone()
        return _decode(row) if row else None

    def delete(self, id: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM analyses WHERE id = ?", (id,))

    def count(self, *statuses: str) -> int:
        marks = ", ".join("?" * len(statuses))
        with self.connect() as db:
            return db.execute(
                f"SELECT COUNT(*) FROM analyses WHERE status IN ({marks})", statuses
            ).fetchone()[0]

    def search(
        self,
        text: str | None = None,
        kind: str | None = None,
        status: str | None = None,
        model: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[dict], int]:
        where, args = ["1 = 1"], []
        for column, value in (("kind", kind), ("status", status)):
            if value:
                where.append(f"{column} = ?")
                args.append(value)
        if model:
            where.append("EXISTS (SELECT 1 FROM json_each(models) WHERE value = ?)")
            args.append(model)
        if text:
            escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            where.append("input_name LIKE ? ESCAPE '\\'")
            args.append(f"%{escaped}%")
        condition = " AND ".join(where)
        with self.connect() as db:
            total = db.execute(f"SELECT COUNT(*) FROM analyses WHERE {condition}", args)
            total = total.fetchone()[0]
            rows = db.execute(
                f"SELECT * FROM analyses WHERE {condition} "
                "ORDER BY created_at DESC, id LIMIT ? OFFSET ?",
                [*args, limit, offset],
            ).fetchall()
        return [_decode(r) for r in rows], total


def _encode(values: dict) -> list:
    return [json.dumps(v) if k in JSON_COLUMNS and v is not None else v for k, v in values.items()]


def _decode(row: sqlite3.Row) -> dict:
    out = dict(row)
    for k in JSON_COLUMNS:
        out[k] = json.loads(out[k]) if out[k] else None
    return out
