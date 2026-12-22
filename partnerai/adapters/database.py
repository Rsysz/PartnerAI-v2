"""One SQLite file for each side. Every module owns its table, and nobody else writes to it."""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from ..core.contracts import Envelope
from ..core.endpoint import Stores
from ..core.records import Record
from ..core.tasks import Key, Task
from ..core.timers import Reminder
from ..core.turns import Said

VERSION = 1
SCHEMA = """
CREATE TABLE tasks (
    requester TEXT, task_id TEXT, skill_id TEXT, executor TEXT, inputs TEXT, state TEXT,
    created_at TEXT, changed_at TEXT, seq INTEGER, note TEXT, output TEXT, reason TEXT, saved TEXT,
    PRIMARY KEY (requester, task_id));
CREATE TABLE records (
    record_id TEXT PRIMARY KEY, kind TEXT, text TEXT, origin TEXT, created_at TEXT,
    changed_at TEXT, changed_by TEXT, due TEXT, withdrawn INTEGER, sharing TEXT, crossed INTEGER);
CREATE TABLE said (id INTEGER PRIMARY KEY, role TEXT, text TEXT, at TEXT, emotion TEXT);
CREATE TABLE reminders (reminder_id TEXT PRIMARY KEY, due TEXT, text TEXT);
CREATE TABLE outbox (message_id TEXT PRIMARY KEY, envelope TEXT);
CREATE TABLE seen (message_id TEXT PRIMARY KEY, until TEXT);
CREATE TABLE notes (name TEXT PRIMARY KEY, value TEXT);
"""


class Database:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, isolation_level=None)  # every statement is durable at once
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        found = self._db.execute("PRAGMA user_version").fetchone()[0]
        if found > VERSION:
            self._db.close()
            raise RuntimeError(f"{path} was written by a newer version of PartnerAI")
        if found == 0:
            self._db.executescript(f"BEGIN; {SCHEMA} PRAGMA user_version = {VERSION}; COMMIT;")
        self.tasks = Tasks(self._db)
        self.records = RecordTable(self._db)
        self.said = SaidTable(self._db)
        self.reminders = ReminderTable(self._db)
        self.outbox = OutboxTable(self._db)
        self.seen = SeenTable(self._db)
        self.notes = Notes(self._db)

    @property
    def stores(self) -> Stores:
        return Stores(self.tasks, self.records, self.outbox, self.seen)

    def close(self) -> None:
        self._db.close()


class _Table:
    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db

    def _rows(self, sql: str, *values: Any) -> list[sqlite3.Row]:
        return self._db.execute(sql, values).fetchall()

    def _write(self, verb: str, table: str, row: dict[str, Any]) -> bool:
        """The column names come from this file, never from a message."""
        columns, marks = ", ".join(row), ", ".join("?" * len(row))
        sql = f"INSERT OR {verb} INTO {table} ({columns}) VALUES ({marks})"
        return self._db.execute(sql, tuple(row.values())).rowcount == 1


class Tasks(_Table):
    def add(self, task: Task) -> bool:
        return self._write("IGNORE", "tasks", _task_row(task))

    def put(self, task: Task) -> None:
        self._write("REPLACE", "tasks", _task_row(task))

    def get(self, key: Key) -> Task | None:
        rows = self._rows("SELECT * FROM tasks WHERE requester = ? AND task_id = ?", *key)
        return _task(rows[0]) if rows else None

    def open(self) -> list[Task]:
        final = "('completed', 'failed', 'cancelled', 'uncertain')"
        return [
            _task(row)
            for row in self._rows(f"SELECT * FROM tasks WHERE state NOT IN {final} ORDER BY rowid")
        ]

    def latest(self, limit: int) -> list[Task]:
        rows = self._rows("SELECT * FROM tasks ORDER BY changed_at DESC LIMIT ?", limit)
        return [_task(row) for row in rows]


def _task_row(task: Task) -> dict[str, Any]:
    return {
        "requester": task.requester,
        "task_id": task.task_id,
        "skill_id": task.skill_id,
        "executor": task.executor,
        "inputs": json.dumps(task.inputs, ensure_ascii=False),
        "state": task.state,
        "created_at": task.created_at.isoformat(),
        "changed_at": task.changed_at.isoformat(),
        "seq": task.seq,
        "note": task.note,
        "output": json.dumps(task.output, ensure_ascii=False),
        "reason": task.reason,
        "saved": None if task.saved is None else json.dumps(task.saved, ensure_ascii=False),
    }


def _task(row: sqlite3.Row) -> Task:
    values = dict(row)
    for name in ("inputs", "output", "saved"):
        values[name] = json.loads(values[name]) if values[name] is not None else None
    return Task(**_with_times(values, "created_at", "changed_at"))


class RecordTable(_Table):
    def get(self, record_id: str) -> Record | None:
        rows = self._rows("SELECT * FROM records WHERE record_id = ?", record_id)
        return _record(rows[0]) if rows else None

    def put(self, record: Record) -> None:
        self._write("REPLACE", "records", _iso(vars(record)))

    def all(self) -> list[Record]:
        return [_record(row) for row in self._rows("SELECT * FROM records ORDER BY created_at")]


def _record(row: sqlite3.Row) -> Record:
    values = _with_times(dict(row), "created_at", "changed_at", "due")
    return Record(
        **{**values, "withdrawn": bool(row["withdrawn"]), "crossed": bool(row["crossed"])}
    )


class SaidTable(_Table):
    """The private conversation. Nothing here is ever sent anywhere."""

    def add(self, said: Said) -> int:
        self._write("ABORT", "said", _iso(vars(said)))
        return self.count()

    def amend(self, text: str) -> None:
        newest = "SELECT max(id) FROM said WHERE role = 'user'"
        self._db.execute(f"UPDATE said SET text = ? WHERE id = ({newest})", (text,))

    def recent(self, limit: int) -> list[Said]:
        rows = self._rows("SELECT * FROM said ORDER BY id DESC LIMIT ?", limit)
        return [self._said(row) for row in reversed(rows)]

    def after(self, lines: int) -> list[Said]:
        rows = self._rows("SELECT * FROM said ORDER BY id LIMIT -1 OFFSET ?", lines)
        return [self._said(row) for row in rows]

    def count(self) -> int:
        return int(self._rows("SELECT count(*) FROM said")[0][0])

    @staticmethod
    def _said(row: sqlite3.Row) -> Said:
        return Said(**_with_times({k: row[k] for k in ("role", "text", "at", "emotion")}, "at"))


class ReminderTable(_Table):
    def add(self, reminder: Reminder) -> None:
        self._write("REPLACE", "reminders", _iso(vars(reminder)))

    def remove(self, reminder_id: str) -> None:
        self._db.execute("DELETE FROM reminders WHERE reminder_id = ?", (reminder_id,))

    def all(self) -> list[Reminder]:
        rows = self._rows("SELECT * FROM reminders")
        found = [Reminder(**_with_times(dict(row), "due")) for row in rows]
        return sorted(found, key=lambda reminder: reminder.due)


class OutboxTable(_Table):
    def add(self, envelope: Envelope) -> None:
        row = {"message_id": envelope.message_id, "envelope": envelope.model_dump_json()}
        self._write("REPLACE", "outbox", row)

    def remove(self, message_id: str) -> None:
        self._db.execute("DELETE FROM outbox WHERE message_id = ?", (message_id,))

    def all(self) -> list[Envelope]:
        rows = self._rows("SELECT envelope FROM outbox ORDER BY rowid")
        return [Envelope.model_validate_json(row[0]) for row in rows]


class SeenTable(_Table):
    def has(self, message_id: str) -> bool:
        return bool(self._rows("SELECT 1 FROM seen WHERE message_id = ?", message_id))

    def add(self, message_id: str, until: datetime) -> None:
        self._write("REPLACE", "seen", {"message_id": message_id, "until": until.timestamp()})

    def prune(self, now: datetime) -> None:
        self._db.execute("DELETE FROM seen WHERE CAST(until AS REAL) < ?", (now.timestamp(),))


class Notes(_Table):
    """Small states that survive a restart, such as the habit of P4."""

    def load(self, name: str) -> dict[str, Any] | None:
        rows = self._rows("SELECT value FROM notes WHERE name = ?", name)
        return json.loads(rows[0][0]) if rows else None

    def save(self, name: str, value: dict[str, Any]) -> None:
        self._write("REPLACE", "notes", {"name": name, "value": json.dumps(value)})


def _iso(values: dict[str, Any]) -> dict[str, Any]:
    return {k: v.isoformat() if isinstance(v, datetime) else v for k, v in values.items()}


def _with_times(values: dict[str, Any], *names: str) -> dict[str, Any]:
    return {k: datetime.fromisoformat(v) if k in names and v else v for k, v in values.items()}
