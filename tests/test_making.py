"""Making characters across pauses, cancellations and restarts."""

import asyncio
import textwrap
from datetime import UTC

import pytest

from partnerai.adapters.workshop import Workshop
from partnerai.core.commands import explain
from partnerai.core.contracts import TaskCancel, TaskPause, TaskResume
from partnerai.core.tasks import Refused
from partnerai.skills.making import MAKE, Made, MakeOutput, MakeWorker, report
from tests.support import Desk, settle

TASK = {"requester": "pc", "task_id": "make"}
COAT = Made(name="黑色外套", state="choose")


class Shop:
    def __init__(self, clock):
        self.clock = clock
        self.done = asyncio.Event()
        self.starts = 0
        self.busy = False
        self.made = [COAT]

    def desk(self, journal=None):
        workers = {"character.make": MakeWorker(self)}
        return Desk("pc", self.clock, journal=journal, workers=workers)

    async def make(self, batch, tell):
        if self.busy:
            raise Refused("already_making")
        self.busy = True
        self.starts += 1
        try:
            tell("黑色外套：畫圖")
            await self.done.wait()
            return self.made
        finally:
            self.busy = False


def test_only_a_request_to_make_something_needs_the_model(clock):
    spoken = MAKE.spoken
    for text in (*spoken.asks, "繼續做角色"):
        assert spoken.cue.search(text)
        assert spoken.inputs(text, clock.start).model_dump() == {}
    for text in (*spoken.mentions, "把外套脫掉", "不要做角色了"):
        assert not spoken.cue.search(text)


async def test_pausing_frees_the_pc_and_a_restart_continues_the_same_queue(clock):
    shop = Shop(clock)
    desk = shop.desk()
    task = desk.runner.begin("character.make", MAKE.inputs(), "make")
    await settle()
    assert desk.journal.get(task.key).note == "黑色外套：畫圖"
    desk.runner.control(TaskPause(**TASK), "pc")
    await asyncio.sleep(2)
    assert desk.journal.get(task.key).state == "paused" and not shop.busy
    desk.runner.control(TaskResume(**TASK), "pc")
    await asyncio.sleep(2 * 86400)
    assert shop.busy and shop.starts == 2
    await desk.runner.close()
    assert not shop.busy
    desk = shop.desk(desk.journal)
    await desk.runner.recover()
    await settle()
    assert shop.busy and shop.starts == 3
    shop.done.set()
    await desk.runner.rest()
    result = desk.journal.get(task.key)
    assert result.state == "completed" and MakeOutput.model_validate(result.output).made == [COAT]


async def test_only_one_maker_runs_and_cancelling_ends_it(clock):
    shop = Shop(clock)
    desk = shop.desk()
    task = desk.runner.begin("character.make", MAKE.inputs(), "make")
    await settle()
    other = desk.runner.begin("character.make", MAKE.inputs(), "again")
    await settle()
    assert desk.journal.get(other.key).reason == "already_making"
    desk.runner.control(TaskCancel(**TASK), "pc")
    await desk.runner.rest()
    assert not shop.busy and desk.journal.get(task.key).state == "cancelled"


async def test_a_remote_request_needs_approval_even_for_an_empty_queue(clock):
    shop = Shop(clock)
    shop.done.set()
    shop.made = []
    desk = shop.desk()
    desk.runner.accept(desk.request("character.make"), "muse")
    await desk.runner.rest()
    assert desk.asked == [("muse", "character.make", "把排好的角色和衣服做完")]
    (result,) = desk.results()
    assert result.reason == "nothing_to_make"
    assert explain(result.reason) == "沒有排好的角色或衣服"


def test_he_can_find_each_picture_and_see_what_is_stuck():
    person = Made(name="毛衣短裙", state="made", version="0123456789abcdef")
    failed = Made(name="大衣", state="stuck", problem="沒有拆出來")
    text = report(MAKE.inputs(), MakeOutput(made=[person, COAT, failed]), UTC)
    assert "data/library/reviews/0123456789abcdef" in text
    assert "approve 0123456789ab" in text and "publish 0123456789ab" in text
    assert "data/characters/黑色外套/choices.png" in text and 'pick "黑色外套"' in text
    assert "「大衣」卡住了：沒有拆出來。" in text


def workshop(folder, code):
    """A small stand-in for python -m partnerai.spine in a project of its own."""
    package = folder / "partnerai"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "spine.py").write_text(textwrap.dedent(code), encoding="utf-8")
    return Workshop(folder, folder / "資料")


@pytest.mark.integration
async def test_the_workshop_reads_long_lines_on_both_streams(tmp_path):
    shop = workshop(
        tmp_path,
        """
        import json, os, sys
        from pathlib import Path
        assert os.environ["PARTNERAI_BATCH"] == "pc:make"
        assert sys.argv[1:] == ["--data", str(Path.cwd() / "資料"), "run", "--report"]
        print("忙" * 100000, file=sys.stderr)
        print('{"note":"拆圖"}', flush=True)
        item = {"name": "黑色外套", "state": "choose"}
        print(json.dumps({"made": [item] * 3000}, ensure_ascii=False), flush=True)
        sys.stdin.read()
    """,
    )
    notes = []
    assert await shop.make("pc:make", notes.append) == [COAT] * 3000
    assert notes == ["拆圖"]


@pytest.mark.integration
async def test_a_missing_report_explains_the_failure(tmp_path):
    shop = workshop(
        tmp_path,
        """
        import sys
        print("x" * 100000, file=sys.stderr)
        print("編譯失敗", file=sys.stderr)
    """,
    )
    with pytest.raises(RuntimeError, match="編譯失敗"):
        await shop.make("pc:make", print)


@pytest.mark.integration
async def test_a_second_maker_is_a_refusal(tmp_path):
    shop = workshop(tmp_path, "raise SystemExit(3)")
    with pytest.raises(Refused, match="already_making"):
        await shop.make("pc:make", print)


@pytest.mark.integration
async def test_cancelling_tells_the_child_to_stop_and_ends_its_children_too(tmp_path):
    shop = workshop(
        tmp_path,
        """
        import sys, subprocess, time
        from pathlib import Path
        hold = "import time; lock = open('held', 'w'); print('ready', flush=True); time.sleep(30)"
        child = subprocess.Popen([sys.executable, "-c", hold], stdout=subprocess.PIPE)
        assert child.stdout.readline().strip() == b"ready"
        print('{"note":"開始"}', flush=True)
        sys.stdin.read()
        Path("stopped").touch()
        time.sleep(30)
    """,
    )
    started = asyncio.Event()
    work = asyncio.create_task(shop.make("pc:make", lambda text: started.set()))
    await asyncio.wait_for(started.wait(), 5)
    work.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(work, 6)
    assert (tmp_path / "stopped").is_file()
    (tmp_path / "held").unlink()  # Windows refuses while the grandchild holds it open.
