"""The Skill for MUSE: its text fits the program, and the package holds all that it needs."""

import json
import os
import re
import shlex
import subprocess
import sys
import tomllib
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from muse.pack import HOME, pack
from partnerai.adapters.database import Database
from partnerai.muse import Config, HandedIn, Muse, Reading, arguments, carry_out

SKILL = (HOME / "muse/SKILL.md").read_text(encoding="utf-8")
INSTALL = (HOME / "muse/INSTALL.md").read_text(encoding="utf-8")


def example(text, language):
    return re.search(rf"```{language}\n(.+?)```", text, re.DOTALL)[1]


def test_every_command_in_the_text_exists():
    stands_for = {"<id>": "r-1", "<英文代號>": "lunch", "<指令>": "sync"}
    used = set()
    for command in re.findall(r"`pa ([^`]+)`", SKILL):
        words = shlex.split(re.sub("<id>|<英文代號>|<指令>", lambda m: stands_for[m[0]], command))
        used.add(arguments().parse_args(["--data", "x", *words]).command)
    assert used == {
        "sync", "play", "say", "note", "change", "drop", "told", "answer", "calendar",
        "open", "search", "volume", "media", "status",
    }  # fmt: skip


async def test_each_pc_command_names_the_action_he_will_be_asked_about(tmp_path, clock):
    database = Database(tmp_path / "muse.db")
    ids = iter(range(100))
    muse = Muse(database, HandedIn(None), now=clock, new_id=lambda: f"m-{next(ids)}")
    parser = arguments()
    for command, question in (
        ("open Discord", "在電腦上打開「Discord」"),
        ('search "A B"', "在 Google 搜尋「A B」"),
        ("search 貓咪影片 --on youtube", "在 YouTube 搜尋「貓咪影片」"),
        ("volume 30", "把電腦音量調到 30"),
        ("volume mute", "把電腦靜音"),
        ("volume unmute", "解除電腦靜音"),
        ("volume up", "把電腦音量調高 15"),
        ("volume down", "把電腦音量調低 15"),
        ("media pause", "暫停正在播的音樂或影片"),
        ("media play", "繼續播放音樂或影片"),
        ("media next", "切到下一首或下一部影片"),
        ("media previous", "切到上一首或上一部影片"),
        ("media what", "查看電腦正在播放什麼"),
        ("status", "查看電腦的狀況"),
    ):
        args = parser.parse_args(["--data", "x", *shlex.split(command)])
        await carry_out(muse, args)
        assert muse.report()["running"][-1]["what"] == question
    await muse.close()
    database.close()


def test_every_part_of_the_report_is_explained(tmp_path):
    database = Database(tmp_path / "muse.db")
    muse = Muse(database, HandedIn(None), now=lambda: datetime.now(UTC), new_id=lambda: "m-1")
    table = SKILL.partition("## 看報告")[2].partition("## ")[0]
    assert set(re.findall(r"(?m)^\| `(\w+)`", table)) == set(muse.report())
    database.close()


def test_the_examples_are_valid():
    config = Config.model_validate(tomllib.loads(example(INSTALL, "toml")))
    assert config.pc and config.gate and config.proxy_port
    assert Reading.model_validate_json(example(SKILL, "json")).events[0].title == "週會"


def test_her_way_out_keeps_the_rest_of_the_proxys_address(monkeypatch):
    monkeypatch.delenv("http_proxy", raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://user:pass@10.0.0.1:3128")
    assert Config(proxy_port=3130).way_out() == "http://user:pass@10.0.0.1:3130"
    assert Config().way_out() is None
    monkeypatch.delenv("HTTP_PROXY")
    assert Config(proxy_port=3130).way_out() is None


@pytest.mark.integration
def test_the_package_works_on_its_own(tmp_path):
    pack(tmp_path / "skill.zip")
    folder = tmp_path / "skill"
    with zipfile.ZipFile(tmp_path / "skill.zip") as archive:
        assert not [name for name in archive.namelist() if name.startswith(("data", "tests"))]
        archive.extractall(folder)
    for text in ("SKILL.md", "INSTALL.md"):
        page = (folder / text).read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", page):
            assert (folder / target).exists(), target
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, "-m", "partnerai.muse", "--data", "data", "note", "todo", "買蛋糕"],
        cwd=folder, env=env, capture_output=True, timeout=60,
    )  # fmt: skip
    report = json.loads(done.stdout)
    assert (done.returncode, report["problems"]) == (0, []), done.stderr.decode()
    assert report["records"][0]["text"] == "買蛋糕" and Path(folder / "data/muse.db").exists()
