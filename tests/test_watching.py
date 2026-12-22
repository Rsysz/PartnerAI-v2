"""A program can outlive both the conversation and the agent."""

import asyncio
import logging
import os
import sys
import threading
import time
from datetime import UTC

import pytest

from partnerai.adapters.process import HIDDEN
from partnerai.adapters.programs import (
    CONTINUOUS,
    SYSTEM_REQUIRED,
    Process,
    WindowsPrograms,
    eligible,
    short_name,
)
from partnerai.adapters.windows import Windows
from partnerai.core.commands import explain
from partnerai.core.contracts import TaskCancel, TaskPause, TaskResume
from partnerai.skills.watching import WATCH, Program, WatchInputs, WatchWorker, choose, report
from tests.support import Desk, settle

SECOND = 1_000_000_000
BUILD = Program(name="npm build", key=12, started=0, tree=4)
VIDEO = Program(name="ffmpeg", key=15, started=SECOND, tree=5)
DOWNLOAD = Program(name="電影.mp4", key=r"C:\Downloads\電影.mp4.part", started=0)
FRONT = Program(name="blender", key=30, started=0)
TASK = {"requester": "pc", "task_id": "watch"}
INPUTS = WatchInputs(text="跑完叫我")


class PC:
    """The user can start something else while the agent is closed."""

    def __init__(self, clock, *programs):
        self.clock, self.start = clock, clock()
        self.found = programs
        self.live = {p.key: p.started for p in programs}
        """Which program has this ID at the moment."""
        self.held = set()
        self.done = asyncio.Event()
        self.code = 0

    def desk(self, journal=None):
        worker = WatchWorker(self)
        return Desk("pc", self.clock, journal=journal, workers={"program.watch": worker})

    async def candidates(self, *, front):
        return self.found, FRONT if front else None

    async def wait(self, program):
        if self.live.get(program.key) != program.started:
            return program.ended()
        self.held.add(program.key)
        try:
            await self.done.wait()
            elapsed = (self.clock() - self.start).total_seconds()
            return program.ended(int(elapsed * SECOND), self.code)
        finally:
            self.held.remove(program.key)


def test_a_watch_or_a_request_for_news_about_an_end_warrants_a_question():
    spoken = WATCH.spoken
    for text in (*spoken.asks, *spoken.mentions, "顧著下載", "記得跟我說有沒有跑完"):
        assert spoken.cue.search(text)
    assert not spoken.cue.search("二十分鐘後叫我")
    assert not spoken.cue.search("今天終於結束了")


def test_only_shell_jobs_and_the_ordinary_window_in_front_can_be_watched():
    processes = {
        1: Process(0, "explorer"),
        2: Process(1, "windowsterminal"),
        3: Process(2, "pwsh"),
        4: Process(3, "cmd"),
        5: Process(4, "python"),
        6: Process(3, "node"),
        7: Process(6, "electron"),
        8: Process(7, "python"),
        9: Process(8, "cmd"),
        10: Process(9, "helper"),
        11: Process(3, "conhost"),
        12: Process(1, "blender"),
    }
    for front in (1, 2, 3, 7, None):
        inside = front in (1, 2, 3)
        assert list(eligible(processes, agent=8, front=front)) == [(5, 3, inside)]
    assert list(eligible(processes, agent=8, front=12)) == [(5, 3, False), (12, None, True)]


def test_a_name_comes_before_the_window_then_the_only_choice_or_the_newest_in_a_tree():
    found = [BUILD, VIDEO, DOWNLOAD]
    assert choose("看著這個 FFMPEG", found, FRONT) == VIDEO
    assert choose("下載好了叫我", found, None) == DOWNLOAD
    assert choose("幫我看著這個程式", found, FRONT) == FRONT
    assert choose("跑完跟我說", [BUILD], None) == BUILD
    newer = VIDEO.model_copy(update={"tree": BUILD.tree})
    assert choose("跑完通知我", [newer, BUILD], None) == newer
    here = BUILD.model_copy(update={"inside": True})
    assert choose("幫我看著這個程式", [here, VIDEO], FRONT) == here, "not the editor around it"


async def test_she_says_what_she_found_instead_of_guessing(clock):
    several = [BUILD, VIDEO, DOWNLOAD, FRONT]
    for text, found in (("跑完叫我", []), ("跑完叫我", several), ("盯著 train.py", [BUILD])):
        desk = PC(clock, *found).desk()
        task = desk.runner.begin("program.watch", WatchInputs(text=text), "watch")
        await settle()
        failed = desk.journal.get(task.key)
        assert failed.state == "failed"
        why = explain(failed.reason)
        if found:
            assert all(p.name in why for p in found[:3]) and FRONT.name not in why
        else:
            assert "終端機" in why


@pytest.mark.parametrize(
    ("code", "seconds", "words"),
    [
        (0, 720, "npm build 跑完了，成功，花了 12 分鐘。"),
        (1, 180, "npm build 出錯了，代碼 1，跑了 3 分鐘。"),
        (None, 7500, "npm build 結束了，跑了 2 小時 5 分。成不成功我看不出來。"),
        (0xC000013A, 2400, "npm build 被關掉了，跑了 40 分鐘。"),
        (-1073741510, 12, "npm build 被關掉了，跑了 12 秒。"),
    ],
)
def test_the_report_says_how_long_it_ran_and_only_what_the_exit_code_tells(code, seconds, words):
    assert report(INPUTS, BUILD.ended(seconds * SECOND, code), UTC) == words


def test_a_download_is_only_called_complete_when_its_file_is_there():
    done, gone = (report(INPUTS, DOWNLOAD.ended(60 * SECOND, code), UTC) for code in (0, None))
    assert done == "電影.mp4 下載好了，跑了 1 分鐘。"
    assert "電影.mp4" in gone and "取消" in gone and "下載好了" not in gone
    assert "Downloads" not in gone


@pytest.mark.parametrize("after", ["running", "gone", "reused"])
async def test_a_restart_never_switches_to_another_program(clock, after):
    pc = PC(clock, BUILD)
    desk = pc.desk()
    task = desk.runner.begin("program.watch", INPUTS, "watch")
    await asyncio.sleep(10)
    await desk.runner.close()
    assert not pc.held
    pc.found = (VIDEO,)
    if after == "gone":
        del pc.live[BUILD.key]
    elif after == "reused":
        pc.live[BUILD.key] += 100
    await asyncio.sleep(20)
    again = pc.desk(desk.journal)
    await again.runner.recover()
    await settle()
    if after == "running":
        assert pc.held == {BUILD.key}
        pc.done.set()
        await again.runner.rest()
    done = again.journal.get(task.key)
    assert done.state == "completed" and done.output["name"] == BUILD.name
    if after == "running":
        assert done.output["code"] == 0 and done.output["seconds"] == 30
    else:
        assert done.output["code"] is None and done.output["seconds"] is None


async def test_what_ended_during_a_pause_is_reported_on_resume_with_its_real_duration(clock):
    pc = PC(clock, BUILD)
    desk = pc.desk()
    task = desk.runner.begin("program.watch", INPUTS, "watch")
    await asyncio.sleep(3)
    desk.runner.control(TaskPause(**TASK), "pc")
    await asyncio.sleep(5)
    pc.code = 7
    pc.done.set()
    await asyncio.sleep(3600)
    assert not pc.held and desk.journal.get(task.key).state == "paused"
    desk.runner.control(TaskResume(**TASK), "pc")
    await desk.runner.rest()
    assert desk.journal.get(task.key).output == BUILD.ended(8 * SECOND, 7).model_dump()


async def test_cancelling_only_stops_the_watch(clock):
    pc = PC(clock, BUILD)
    desk = pc.desk()
    task = desk.runner.begin("program.watch", INPUTS, "watch")
    await settle()
    assert pc.held == {BUILD.key}
    desk.runner.control(TaskCancel(**TASK), "pc")
    await desk.runner.rest()
    assert not pc.held
    assert desk.journal.get(task.key).state == "cancelled"


async def test_muse_needs_his_approval_and_only_the_short_name_can_leave_the_pc(clock, caplog):
    caplog.set_level(logging.DEBUG)
    args = [
        r"C:\private\train.py", "--password", "private", "-o", "private.txt",
        "--key=private", "/token", "private", "https://private/file.mp4", "private@example.com",
    ]  # fmt: skip
    name = short_name("python", args)
    assert name == "python train.py"
    assert short_name("npm", ["run", "build"]) == "npm build"
    assert short_name("node", [r"C:\npm\npm-cli.js", "run", "build"]) == "npm build"
    assert short_name("git", ["remote", "add", "private"]) == "git remote add"
    assert short_name("python", ["-u", "-X", "utf8", "train.py"]) == "python train.py"
    assert short_name("python", ["-m", "pytest", "-k", "private"]) == "python pytest"
    assert len(short_name("python", ["a" * 60 + ".py"])) == 50
    pc = PC(clock, Program(name=name, key=8, started=0))
    desk = pc.desk()
    desk.granted.clear()
    task = desk.runner.accept(desk.request("program.watch", text="看著 python"), "muse")
    await settle()
    assert desk.asked == [("muse", "program.watch", "在電腦上看著程式或下載「看著 python」")]
    assert name in desk.journal.get(task.key).note
    pc.done.set()
    await desk.runner.rest()
    assert desk.results()[0].output["name"] == name
    assert "private" not in str((desk.journal.rows, desk.changes, desk.sent, caplog.text))


@pytest.mark.integration
@pytest.mark.skipif(os.name != "nt", reason="needs Windows")
async def test_a_partial_download_never_keeps_the_pc_awake(tmp_path, monkeypatch):
    pc = WindowsPrograms(Windows(lambda: []), lambda: tmp_path, time.time_ns)
    monkeypatch.setattr(pc, "_snapshot", dict)
    power = []
    monkeypatch.setattr(pc._kernel, "SetThreadExecutionState", power.append)
    for name in ("one.zip.part", "two.mp4.crdownload", "three.opdownload", "four.zip"):
        (tmp_path / name).touch()
    (tmp_path / "folder.part").mkdir()
    found, _ = await pc.candidates(front=False)
    assert {p.name for p in found} == {"one.zip", "two.mp4", "three"}
    first, other = (choose(f"看著 {name}", found, None) for name in ("one.zip", "two.mp4"))
    first = Program.model_validate_json(first.model_dump_json())  # as after a restart
    waiting = [asyncio.create_task(pc.wait(program)) for program in (first, other)]
    await asyncio.sleep(0.1)
    (tmp_path / "one.zip.part").write_bytes(b"complete")
    (tmp_path / "one.zip.part").rename(tmp_path / "真正的名字.zip")
    (tmp_path / "two.mp4.crdownload").unlink()
    async with asyncio.timeout(5):
        done, gone = await asyncio.gather(*waiting)
    assert (done.name, done.code, done.download) == ("真正的名字.zip", 0, True)
    assert (gone.name, gone.code, gone.download) == ("two.mp4", None, True) and not power


@pytest.mark.integration
@pytest.mark.skipif(os.name != "nt", reason="needs Windows")
async def test_a_real_child_of_cmd_is_found_and_its_exit_code_survives(tmp_path, monkeypatch):
    script = tmp_path / "waiting.py"
    script.write_text("import sys\nsys.stdin.readline()\nsys.exit(17)\n", encoding="utf-8")
    shell = await asyncio.create_subprocess_exec(
        "cmd.exe", "/d", "/c", sys.executable, script.name, "--token", "private",
        cwd=tmp_path, stdin=asyncio.subprocess.PIPE, creationflags=HIDDEN,
    )  # fmt: skip
    pc = WindowsPrograms(Windows(lambda: []), lambda: tmp_path, time.time_ns)
    snapshot = pc._snapshot
    power, set_state = [], pc._kernel.SetThreadExecutionState

    def record(flags):
        power.append((threading.get_ident(), flags))
        return set_state(flags)

    def ours():
        """Only query command lines in this test's terminal."""
        return {pid: p for pid, p in snapshot().items() if shell.pid in (pid, p.parent)}

    monkeypatch.setattr(pc, "_snapshot", ours)
    monkeypatch.setattr(pc._kernel, "SetThreadExecutionState", record)
    try:
        await asyncio.sleep(5.5)
        before = time.perf_counter()
        programs, _ = await pc.candidates(front=False)
        print(f"Listing took {(time.perf_counter() - before) * 1000:.2f} ms")
        (program,) = programs
        assert program.name == "python waiting.py"
        reused = program.model_copy(update={"started": program.started - 100})
        async with asyncio.timeout(10):
            assert (await pc.wait(reused)).code is None
            watching = asyncio.create_task(pc.wait(program))
            another = asyncio.create_task(pc.wait(program))
            await asyncio.sleep(0)
            another.cancel()
            with pytest.raises(asyncio.CancelledError):
                await another
            thread = threading.get_ident()
            assert power == [(thread, CONTINUOUS | SYSTEM_REQUIRED)]
            shell.stdin.close()
            result = await watching
        assert result.code == 17 and result.seconds >= 5
        assert power[-1] == (thread, CONTINUOUS)
    finally:
        shell.stdin.close()
        await shell.wait()
