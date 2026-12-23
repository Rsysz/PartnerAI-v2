"""L1 · Does what the user asked for in words, and tells what came of it.

The conversation only gets sentences back. Reminders, records and tasks stay with their owners.
"""

import asyncio
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from pydantic import ValidationError

from . import intents, words
from .catalog import AnySkill, Catalog, Spoken
from .contracts import Side, TaskCancel, TaskPause, TaskResume
from .policy import Proposal
from .records import Records
from .tasks import Journal, Refused, Requests, Runner, Task
from .timers import Reminders

log = logging.getLogger(__name__)

REASONS = {
    "already_making": "已經有人在做了，會把排好的角色和衣服都做完",
    "approval_expired": "等不到你同意，所以沒有做",
    "calendar_denied": "手機那邊沒有行事曆的權限",
    "cancelled": "已經取消",
    "cannot_open": "這個我打不開，試試開始功能表裡的名字或完整網址",
    "catalog_mismatch": "兩邊的 PartnerAI 版本不同，要先更新",
    "declined": "你沒有同意，所以沒有做",
    "game_did_not_answer": "遊戲沒有回應，不確定那一步有沒有算",
    "game_unreachable": "連不上遊戲",
    "interrupted": "做到一半中斷了，不確定結果",
    "media_unavailable": "我連不上播放器",
    "model_unavailable": "模型現在不能用",
    "no_app": "我找不到這個程式，可以告訴我開始功能表上的名字嗎？",
    "no_legal_move": "一直選不出能下的步，先停了",
    "no_program": "終端機裡沒看到正在跑的程式，也沒看到正在下載的檔案",
    "not_collected": "手機那邊一直沒有來收，這次沒辦成",
    "nothing_to_make": "沒有排好的角色或衣服",
    "program_unavailable": "我看不到程式或下載的狀態",
    "speaker_unavailable": "我讀不到喇叭或耳機的音量",
    "status_unavailable": "我讀不到電腦現在的狀況",
    "time_limit": "花太久，先停了",
    "tool_did_not_answer": "電腦沒回應，我沒辦法確定結果",
    "which_media": "要我暫停、繼續播，還是換一首？",
    "which_open": "想開哪個程式、資料夾或網站？也可以給我 http 或 https 網址",
    "which_search": "你想搜尋什麼？",
    "which_volume": "電腦音量要調到多少？說 0 到 100 就好",
    "wrong_executor": "這件事不能在這裡做",
}
PERMISSIONS = {"calendar.read": "查看行事曆", "game.control": "操作遊戲"}


@dataclass(frozen=True)
class Deed:
    """What the program did for a sentence, so that the character says the same."""

    state: Literal["done", "found", "started", "failed"]
    what: str


def explain(reason: str | None) -> str:
    code, _, detail = (reason or "").partition(":")
    if code == "permission_missing":
        return f"還沒有「{PERMISSIONS.get(detail, detail)}」的權限"
    if code == "which_program":
        first = detail.partition("、")[0]
        return f"我看到的是 {detail}。說「看著 {first}」我就知道是哪一個"
    return REASONS.get(code, "沒有做成")


class Commands:
    def __init__(
        self,
        side: Side,
        catalog: Catalog,
        *,
        runner: Runner,
        requests: Requests,
        journal: Journal,
        reminders: Reminders,
        records: Records,
        linked: bool,
        local: Callable[[], datetime],
        new_id: Callable[[], str],
    ) -> None:
        """`linked` tells whether the other side can be reached at all. `local` is the user's own
        time, with its zone."""
        self._side = side
        self._catalog = catalog
        self._runner = runner
        self._requests = requests
        self._journal = journal
        self._reminders = reminders
        self._records = records
        self._linked = linked
        self._local = local
        self._new_id = new_id
        self._work: set[asyncio.Task[Any]] = set()

    # ── What a rule decides ──

    def direct(self, text: str) -> Deed | None:
        """Carry out a clear request at once."""
        done = self._carry_out(text)
        return Deed("done", done) if done else None

    def _carry_out(self, text: str) -> str | None:
        now = self._local()
        match intents.read(text, now):
            case intents.Remind(due, what):
                self._reminders.set(due, what)
                return f"已設提醒：{words.when(due, now)} {what}"
            case intents.DropReminders():
                count = self._reminders.cancel_all()
                return f"已取消 {count} 個提醒" if count else "現在沒有提醒"
            case intents.Note(kind, what, due):
                self._spawn(self._records.add(kind, what, due))
                if kind == "fact":
                    return f"已記住：{what}"
                return f"已記到待辦：{what}" + (f"（{words.when(due, now)}）" if due else "")
            case intents.Close(said):
                return self._close(said)
            case intents.Move(what, due):
                return self._move(what, due, now)
            case intents.Steer(action, skill_id):
                return self._steer(action, skill_id)
        return None

    def _todo(self, said: str) -> str | None:
        return intents.match({r.record_id: r.text for r in self._records.live("todo")}, said)

    def _close(self, said: str) -> str | None:
        found = self._todo(said)
        if found is None:
            return None
        text = next(r.text for r in self._records.live("todo") if r.record_id == found)
        self._records.withdraw(found)
        return f"已劃掉待辦：{text}"

    def _move(self, what: str, due: datetime, now: datetime) -> str | None:
        found = self._todo(what)
        if found is None:
            return None
        text = next(r.text for r in self._records.live("todo") if r.record_id == found)
        self._spawn(self._records.correct(found, text, due))
        return f"待辦「{text}」改到 {words.when(due, now)}"

    def _steer(self, action: str, skill_id: str) -> str | None:
        """Only while something runs here. Otherwise the sentence is plain conversation."""
        mine = [t for t in self._journal.open() if t.executor == self._side]
        if skill_id == "character.make" and action == "resume":
            mine = [t for t in mine if t.state == "paused"]
        task = next((t for t in reversed(mine) if t.skill_id == skill_id), None)
        if task is None:
            return None
        kind = {"pause": TaskPause, "resume": TaskResume, "cancel": TaskCancel}[action]
        self._runner.control(kind(requester=task.requester, task_id=task.task_id), self._side)
        if skill_id == "program.watch":
            return f"不再{task.note}" if task.note.startswith("看著") else "不看著了"
        if skill_id == "character.make":
            return {"pause": "暫停做角色", "resume": "繼續做角色", "cancel": "停止做角色"}[action]
        return {"pause": "遊戲暫停", "resume": "遊戲繼續", "cancel": "遊戲停止"}[action]

    # ── What the model decides ──

    def cues(self, text: str) -> dict[str, Spoken[Any, Any]]:
        """Skills that this sentence might mean. The model decides whether it really asks."""
        spoken = {s.skill_id: s.spoken for s in self._catalog if s.spoken}
        return {key: how for key, how in spoken.items() if how.cue.search(text)}

    async def start(self, skill_id: str, text: str) -> Deed:
        """Start the skill with exact inputs, which the program reads from the sentence."""
        skill = self._catalog.get(skill_id)
        if skill is None or skill.spoken is None:
            return Deed("failed", "這件事我還不會")
        try:
            inputs = skill.spoken.inputs(text, self._local())
            if skill.executor == self._side:
                task = self._runner.begin(skill_id, inputs, self._new_id())
                if quick := skill.spoken.reply(inputs):
                    ended = await self._runner.wait(task.key)
                    if ended.state != "completed":
                        return Deed("failed", explain(ended.reason))
                    return Deed(quick, self._facts(skill, ended))
            elif self._linked:
                self._requests.start(skill_id, inputs)
            else:
                return Deed("failed", "這要手機那邊的 MUSE 才能查，現在還沒接上")
        except ValidationError:
            return Deed("failed", "日期或數量看不懂，換個說法再試一次")
        except Refused as refusal:
            return Deed("failed", explain(str(refusal)))
        return Deed("started", skill.describe(inputs))

    # ── What came of it ──

    def outcome(self, task: Task) -> Proposal | None:
        """Tell the user about a finished task of their own, whenever it finishes."""
        skill = self._catalog.get(task.skill_id)
        if task.requester != self._side or not task.final or not skill or not skill.spoken:
            return None
        if task.reason == "cancelled" or (task.executor == self._side and skill.spoken.quick):
            return None
        what = skill.describe(skill.inputs.model_validate(task.inputs))
        if task.state == "completed":
            facts = self._facts(skill, task)
            return Proposal(kind="answer", topic=task.skill_id, text=facts, about=what)
        return Proposal(
            kind="answer", topic=task.skill_id, text=f"{what}：{explain(task.reason)}。"
        )

    def _facts(self, skill: AnySkill, task: Task) -> str:
        assert skill.spoken is not None
        inputs = skill.inputs.model_validate(task.inputs)
        zone = self._local().tzinfo
        try:
            output = skill.output.model_validate(task.output)
        except ValidationError:
            log.warning("unexpected output from %s", task.skill_id)
            return "收到的結果看不懂。"
        assert zone is not None
        return skill.spoken.report(inputs, output, zone)

    # ── Inside ──

    def _spawn(self, work: Coroutine[Any, Any, Any]) -> None:
        """Sharing may wait for the user's answer, and the conversation goes on meanwhile."""
        task = asyncio.create_task(work)
        self._work.add(task)
        task.add_done_callback(self._work.discard)

    async def close(self) -> None:
        for task in self._work:
            task.cancel()
        await asyncio.gather(*self._work, return_exceptions=True)
