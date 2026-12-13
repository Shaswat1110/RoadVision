import sqlite3

import pytest

pytest.importorskip("fastapi")

from roadvision.api import database  # noqa: E402
from roadvision.api.database import Database  # noqa: E402


def add(db, id, **values):
    base = {
        "kind": "image",
        "status": "completed",
        "models": ["a"],
        "backend": "pytorch",
        "input_name": f"{id}.png",
        "params": {"scale": 1},
    }
    db.insert(id=id, **(base | values))


def test_rows_survive_reopening(tmp_path):
    add(Database(tmp_path / "x.db"), "one", result={"width": 3})
    row = Database(tmp_path / "x.db").get("one")
    assert row["models"] == ["a"] and row["result"] == {"width": 3} and row["params"]["scale"] == 1


def test_search_filters_and_pages(tmp_path):
    db = Database(tmp_path / "x.db")
    add(db, "one", input_name="night_100%.png", created_at="2026-01-01")
    add(db, "two", input_name="day.png", kind="comparison", models=["a", "b"], created_at="2026-02")
    add(db, "three", status="failed", created_at="2026-03")
    assert [r["id"] for r in db.search()[0]] == ["three", "two", "one"]
    assert [r["id"] for r in db.search(limit=1, offset=1)[0]] == ["two"]
    assert db.search(limit=1)[1] == 3
    assert [r["id"] for r in db.search(model="b")[0]] == ["two"]
    assert [r["id"] for r in db.search(status="failed")[0]] == ["three"]
    # Wildcards typed by the user are literal text.
    assert [r["id"] for r in db.search(text="100%")[0]] == ["one"]
    assert db.search(text="%y%")[1] == 0


def test_conditional_update_applies_once(tmp_path):
    db = Database(tmp_path / "x.db")
    add(db, "one", status="queued")
    assert db.update("one", only_if=("queued",), status="running")
    assert not db.update("one", only_if=("queued",), status="cancelled")
    assert db.get("one")["status"] == "running"


def test_migrations_run_once_and_refuse_newer_files(tmp_path, monkeypatch):
    path = tmp_path / "x.db"
    add(Database(path), "one")
    extra = "ALTER TABLE analyses ADD COLUMN note TEXT"
    monkeypatch.setattr(database, "MIGRATIONS", (*database.MIGRATIONS, extra))
    db = Database(path)
    assert db.version() == 2 and db.get("one")["note"] is None
    assert Database(path).version() == 2
    monkeypatch.setattr(database, "MIGRATIONS", database.MIGRATIONS[:1])
    with pytest.raises(RuntimeError, match="newer version"):
        Database(path)


def test_unknown_status_is_rejected(tmp_path):
    with pytest.raises(sqlite3.IntegrityError):
        add(Database(tmp_path / "x.db"), "one", status="exploded")
