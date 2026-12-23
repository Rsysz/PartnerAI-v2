"""The Skill for MUSE: its text fits the program, and the package holds all that it needs."""

import asyncio
import json
import os
import re
import shlex
import subprocess
import sys
import tomllib
import zipfile
from datetime import UTC, datetime, timedelta

import pytest
from websockets.asyncio.server import serve

from muse.pack import HOME, pack
from partnerai.adapters import tailscale
from partnerai.adapters.database import Database
from partnerai.core.contracts import PROTOCOL, Envelope, dump
from partnerai.muse import Config, HandedIn, Muse, Reading, arguments, carry_out
from partnerai.skills.calendar import CalendarInputs
from tests.bench import Side
from tests.test_muse import Mac, listening, real_now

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


@pytest.mark.parametrize("setting", ["proxy_port = 65536", "pc = 'pc:0'", "gate = 'mac:65536'"])
def test_invalid_ports_are_caught_before_anything_is_sent(setting):
    with pytest.raises(ValueError):
        Config.model_validate(tomllib.loads(setting))


@pytest.fixture
def skill(tmp_path):
    package = tmp_path / "partnerai-skill.zip"
    pack(package)
    folder = tmp_path / "PartnerAI-v2"
    with zipfile.ZipFile(package) as archive:
        assert not [name for name in archive.namelist() if name.startswith(("data", "tests"))]
        archive.extractall(folder)
    for text in ("SKILL.md", "INSTALL.md"):
        page = (folder / text).read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", page):
            assert (folder / target).exists(), target
    (folder / "data").mkdir()
    return folder


@pytest.fixture
def pc(tmp_path):
    side = Side("pc", real_now, tmp_path)
    yield side
    side.db.close()


async def run(skill, *words, **env):
    """Only the extracted files, with a fresh interpreter and an ASCII console each time."""
    system = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "LANG")}
    done = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-m", "partnerai.muse", "--data", "data", *words],
        cwd=skill, capture_output=True, timeout=20,
        env={**system, "PYTHONIOENCODING": "ascii", "PYTHONNOUSERSITE": "1", **env},
    )  # fmt: skip
    assert done.stdout, done.stderr.decode(errors="replace")
    report = json.loads(done.stdout)
    assert done.returncode == int(bool(report["problems"]))
    return report


def configure(skill, address, extra=""):
    (skill / "data/config.toml").write_text(f'pc = "{address}"\n{extra}', encoding="utf-8")


@pytest.mark.integration
async def test_the_installed_skill_answers_the_pc_and_both_keep_the_same_notes(skill, pc):
    day = CalendarInputs(start=real_now(), end=real_now() + timedelta(days=1))
    pc.end.requests.start("calendar.lookup", day)
    todo = await pc.end.records.add("todo", "買蛋糕")
    await pc.end.records.add("milestone", "第一次見面")
    async with listening(pc.end) as address:
        configure(skill, address)
        first = await run(skill, "sync", HTTP_PROXY="http://127.0.0.1:1")
        assert (first["pc"], first["problems"]) == ("connected", [])
        assert {r["text"] for r in first["records"]} == {"買蛋糕", "第一次見面"}
        (wanted,) = first["read_calendar"]
        assert datetime.fromisoformat(wanted["start"]) == day.start
        event = {"title": "週會", "start": wanted["start"]}
        entries = skill / "data/entries.json"
        entries.write_text(json.dumps({**wanted, "events": [event]}, ensure_ascii=False), "utf-8")
        answer = await run(skill, "calendar", "data/entries.json")
        assert answer["read_calendar"] == [] and answer["problems"] == []
        assert pc.finished[0].output["events"][0]["title"] == "週會"
        await run(skill, "change", todo.record_id, "買草莓蛋糕")
        last = await run(skill, "note", "milestone", "第一次合作")
    assert (
        sorted(r["text"] for r in last["records"])
        == sorted(r.text for r in pc.end.records.live())
        == sorted(["買草莓蛋糕", "第一次見面", "第一次合作"])
    )


@pytest.mark.integration
async def test_losing_the_reply_does_not_play_a_second_game(skill, pc):
    async def cut_short(socket):
        await socket.send(dump(pc.end.hello()))
        await socket.recv()
        request = Envelope.model_validate_json(await socket.recv())
        pc.end.exchange.take(request)
        await pc.end.runner.rest()
        # Close before confirming the request or sending the result.

    async with serve(cut_short, "127.0.0.1", 0) as server:
        configure(skill, f"127.0.0.1:{server.sockets[0].getsockname()[1]}")
        lost = await run(skill, "play")
    assert lost["pc"] == "offline" and "中斷" in lost["problems"][0]
    async with listening(pc.end) as address:
        configure(skill, address)
        again = await run(skill, "sync")
    (result,) = again["ended"]
    assert result["id"] == lost["running"][0]["id"] and result["output"]["game"] == "井字棋"
    assert len(pc.asked) == len(pc.finished) == 1
    assert again["running"] == again["problems"] == []


@pytest.mark.integration
async def test_even_a_plain_sync_explains_a_refusal_or_a_different_version(skill, pc, monkeypatch):
    async def whois(*words):
        return json.dumps({"Node": {"Name": "another.tailnet."}})

    monkeypatch.setattr(tailscale, "_ask", whois)
    async with listening(
        pc.end, allowed=lambda ip: tailscale.is_device(ip, "muse"), notice=pc.notices.append
    ) as address:
        configure(skill, address)
        for _ in range(2):
            refused = await run(skill, "sync")
    assert refused["pc"] == "offline" and "muse_device" in refused["problems"][0]
    assert len(pc.notices) == 1 and "muse_device" in pc.notices[0]
    newer = pc.end.hello().model_copy(update={"protocol": PROTOCOL + 1})
    pc.end.hello = lambda: newer
    async with listening(pc.end) as address:
        configure(skill, address)
        different = await run(skill, "sync")
    assert different["pc"] == "offline" and "版本不同" in different["problems"][0]


@pytest.mark.integration
async def test_a_sleeping_pc_can_wait_but_a_broken_proxy_needs_attention(skill):
    mac = Mac(None)
    async with await asyncio.start_server(mac.serve, "127.0.0.1", 0) as server:
        gate = f"127.0.0.1:{server.sockets[0].getsockname()[1]}"
        configure(skill, "127.0.0.1:1", f'gate = "{gate}"')
        asleep = await run(skill, "note", "todo", "買蛋糕", HTTP_PROXY="http://127.0.0.1:1")
        (skill / "data/config.toml").unlink()
        lost = await run(skill, "sync")
    assert lost["pc"] == "offline" and "config.toml" in lost["problems"][0]
    assert mac.asked == [("GET", "/pc")]
    assert asleep["pc"] == "offline" and asleep["problems"] == []
    assert asleep["records"][0]["text"] == "買蛋糕"
    configure(skill, "127.0.0.1:1", "proxy_port = 3130")
    missing = await run(skill, "sync")
    assert "HTTP_PROXY" in missing["problems"][0]
    bad = await run(skill, "sync", HTTP_PROXY="http://secret:word@host:bad")
    assert "代理" in bad["problems"][0] and "secret" not in str(bad)


@pytest.mark.integration
async def test_the_way_out_is_the_proxy_for_the_mac_and_the_pc(skill, pc):
    """MUSE has no other way into the private network, whatever NO_PROXY says."""
    asked, answer = [], b"200 OK"

    async def pump(reader, writer):
        while data := await reader.read(4096):
            writer.write(data)
        writer.close()

    async def proxy(reader, writer):
        head = (await reader.readuntil(b"\r\n\r\n")).decode()
        method, target, _ = head.split(maxsplit=2)
        asked.append((method, target, "Basic dXNlcjpzZWNyZXQ=" in head))
        if method == "GET":
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 17\r\n\r\n{"state":"awake"}')
        else:
            writer.write(b"HTTP/1.1 " + answer + b"\r\n\r\n")
            if answer.startswith(b"200"):
                there = await asyncio.open_connection(*target.split(":"))
                await asyncio.gather(pump(reader, there[1]), pump(there[0], writer))
        await writer.drain()
        writer.close()

    env = {"http_proxy": "http://user:secret@127.0.0.1:3", "NO_PROXY": "*"}
    async with (
        listening(pc.end) as address,
        await asyncio.start_server(proxy, "127.0.0.1", 0) as server,
    ):
        port = server.sockets[0].getsockname()[1]
        configure(skill, address, f'gate = "127.0.0.1:1"\nproxy_port = {port}')
        there = await run(skill, "sync", **env)
        answer = b"502 Bad Gateway"
        asleep = await run(skill, "sync", **env)
        answer = b"403 Forbidden"
        barred = await run(skill, "sync", **env)
    assert asked == [("GET", "http://127.0.0.1:1/pc", True), ("CONNECT", address, True)] * 3
    assert (there["pc"], there["problems"]) == ("connected", [])
    assert (asleep["pc"], asleep["problems"]) == ("offline", []), "a PC that is off is no problem"
    assert "proxy_port" in barred["problems"][0] and "secret" not in str(barred)
