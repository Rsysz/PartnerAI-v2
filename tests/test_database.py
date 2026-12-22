"""What is written comes back the same, also after a restart."""

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from partnerai.adapters.database import Database
from partnerai.core.contracts import Envelope, Spoke
from partnerai.core.records import Record
from partnerai.core.tasks import Task
from partnerai.core.timers import Reminder
from partnerai.core.turns import Said

NOW = datetime(2026, 12, 22, 10, 0, 0, 123456, tzinfo=timezone(timedelta(hours=8)))
TASK = Task(
    requester="muse",
    task_id="t-1",
    skill_id="game.play",
    executor="pc",
    inputs={"rounds": 1},
    state="running",
    created_at=NOW,
    changed_at=NOW,
    saved={"mark": "表"},
)


def test_everything_survives_a_restart(tmp_path):
    path = tmp_path / "deep" / "pc.db"
    record = Record("r-1", "todo", "買蛋糕", "pc", NOW, NOW, "pc", due=NOW, crossed=True)
    reminder = Reminder("m-1", NOW, "關火")
    said = [Said("user", "嗨", NOW), Said("assistant", "嗯？", NOW, "smug")]
    envelope = Envelope(
        message_id="e-1", sender="pc", sent_at=NOW, expires_at=NOW + timedelta(hours=1),
        body=Spoke(topic="late", side="pc", at=NOW),
    )  # fmt: skip
    db = Database(path)
    assert db.tasks.add(TASK) and not db.tasks.add(TASK)
    db.records.put(record)
    db.reminders.add(reminder)
    db.reminders.add(Reminder("m-0", NOW - timedelta(hours=1), "先響"))
    assert [db.said.add(s) for s in (Said("user", "早", NOW), said[1])] == [1, 2]
    db.said.amend("嗨")
    db.outbox.add(envelope)
    db.seen.add("e-9", NOW)
    db.notes.save("habit", {"every": 1200.0})
    db.close()
    db = Database(path)
    assert db.tasks.get(("muse", "t-1")) == TASK and db.tasks.open() == [TASK]
    assert db.tasks.get(("pc", "t-1")) is None, "the requester is part of the identity"
    assert db.records.get("r-1") == record and db.records.all() == [record]
    assert db.reminders.all()[1] == reminder and db.reminders.all()[0].text == "先響"
    assert db.said.recent(1) == said[1:] and db.said.recent(9) == said
    assert db.said.after(0) == said and db.said.after(1) == said[1:] and db.said.after(2) == []
    assert db.outbox.all() == [envelope]
    assert db.seen.has("e-9")
    db.seen.prune(NOW + timedelta(seconds=1))
    assert not db.seen.has("e-9")
    assert db.notes.load("habit") == {"every": 1200.0} and db.notes.load("other") is None
    db.close()


def test_a_newer_file_is_left_alone(tmp_path):
    path = tmp_path / "pc.db"
    Database(path).close()
    with sqlite3.connect(path) as raw:
        raw.execute("PRAGMA user_version = 99")
    raw.close()
    with pytest.raises(RuntimeError, match="newer"):
        Database(path)
