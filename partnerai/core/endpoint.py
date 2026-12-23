import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Protocol

from .approvals import seal
from .catalog import Catalog
from .contracts import (
    PROTOCOL,
    ApprovalAnswer,
    ApprovalRequest,
    CrossSide,
    Hello,
    MemoryCorrection,
    MemoryEvent,
    MemoryWithdrawal,
    Presence,
    Side,
    Spoke,
    TaskProgress,
    TaskRequest,
    TaskResult,
)
from .exchange import Exchange, Outbox, Seen
from .presence import REPORT_STAYS_FRESH, Initiative
from .records import AskToShare, Records, RecordStore
from .tasks import Ask, Journal, Key, Requests, Runner, Task, Worker

log = logging.getLogger(__name__)

NEWS_LIFE = timedelta(hours=1)
RECORD_LIFE = timedelta(days=90)
SPOKE_LIFE = timedelta(hours=6)


class Mismatch(Exception):
    pass


@dataclass(frozen=True)
class Stores:
    journal: Journal
    records: RecordStore
    outbox: Outbox
    seen: Seen


class Questions(Protocol):
    def ask(self, question: ApprovalRequest) -> None: ...

    def answered(self, answer: ApprovalAnswer) -> None: ...


class Endpoint:
    def __init__(
        self,
        side: Side,
        catalog: Catalog,
        workers: Mapping[str, Worker[Any, Any]],
        stores: Stores,
        *,
        ask: Ask,
        share: AskToShare,
        questions: Questions,
        permissions: Callable[[], frozenset[str]],
        now: Callable[[], datetime],
        new_id: Callable[[], str],
        changed: Callable[[Task], None] = lambda task: None,
        remark: Callable[[Key, str, str], None] = lambda key, topic, text: None,
        notice: Callable[[str], None] = lambda text: None,
    ) -> None:
        self.side = side
        self.other: Side = "muse" if side == "pc" else "pc"
        self.catalog = catalog
        self._journal = stores.journal
        self._questions = questions
        self._now = now
        self._notice = notice
        self._told: set[str] = set()
        self._compared: tuple[str, str] | None = None
        self.exchange = Exchange(
            side,
            stores.outbox,
            stores.seen,
            deliver=self._deliver,
            expired=self._expired,
            life=self._life,
            now=now,
            new_id=new_id,
        )
        send = self.exchange.post
        self.runner = Runner(
            side,
            catalog,
            workers,
            stores.journal,
            send=send,
            ask=ask,
            permissions=permissions,
            now=now,
            changed=changed,
            remark=remark,
        )
        self.requests = Requests(
            side, catalog, stores.journal, send=send, now=now, new_id=new_id, changed=changed
        )
        self.records = Records(side, stores.records, send=send, ask=share, now=now, new_id=new_id)
        self.initiative = Initiative(side, now)

    async def start(self) -> None:
        self.exchange.tidy()
        await self.runner.recover()

    async def close(self) -> None:
        await self.runner.close()

    def hello(self) -> Hello:
        return Hello(
            side=self.side,
            protocol=PROTOCOL,
            catalog=self.catalog.version,
            records=self.records.digest(),
        )

    def greet(self, hello: Hello) -> None:
        if hello.side != self.other:
            raise Mismatch(f"連到的是 {hello.side}，請確認 {self.other} 的位址")
        if hello.protocol != PROTOCOL:
            raise Mismatch("兩邊的 PartnerAI 版本不同，更新後才能連線")
        if hello.catalog != self.catalog.version and hello.catalog not in self._told:
            self._told.add(hello.catalog)
            self._notice("MUSE 和電腦的技能清單不同，請用電腦上的新版壓縮檔更新 MUSE")
        self._compare(hello.records)

    def ask_about_open_tasks(self) -> None:
        waiting = {
            (e.body.requester, e.body.task_id)
            for e in self.exchange.waiting()
            if isinstance(e.body, TaskRequest)
        }
        for task in self.requests.open():
            if task.key in waiting:
                continue
            if task.seq == 0:
                self.exchange.post(self.requests.message(task))
            else:
                self.requests.control(task, "status")

    def _compare(self, theirs: str) -> None:
        mine = self.records.digest()
        on_the_way = any(
            isinstance(e.body, MemoryEvent | MemoryCorrection | MemoryWithdrawal)
            for e in self.exchange.waiting()
        )
        if mine == theirs or on_the_way or self._compared == (mine, theirs):
            return
        self._compared = (mine, theirs)
        log.info("the shared records differ, sending all of them again")
        self.records.send_all()

    def _deliver(self, body: CrossSide, sender: Side) -> None:
        match body:
            case TaskRequest():
                self.runner.accept(body, sender)
            case TaskProgress() | TaskResult():
                self.requests.receive(body, sender)
            case MemoryEvent() | MemoryCorrection() | MemoryWithdrawal():
                self.records.receive(body, sender)
            case Presence() | Spoke():
                self.initiative.heard(body)
            case ApprovalRequest():
                self._question(body, sender)
            case ApprovalAnswer():
                self._questions.answered(body)
            case _:
                self.runner.control(body, sender)

    def _question(self, body: ApprovalRequest, sender: Side) -> None:
        parts = (body.approval_id, body.asked_by, body.action, body.target, body.expires_at)
        if body.digest != seal(*parts):
            log.warning("refused a question from %s with a wrong digest", sender)
            return
        self._questions.ask(body)

    def _expired(self, body: CrossSide) -> None:
        if isinstance(body, TaskRequest):
            self.requests.undelivered(body)

    def _life(self, body: CrossSide) -> timedelta:
        match body:
            case TaskRequest():
                skill = self.catalog.get(body.skill_id)
                return skill.collect_within if skill else NEWS_LIFE
            case ApprovalRequest():
                return max(body.expires_at - self._now(), timedelta(0))
            case Presence():
                return REPORT_STAYS_FRESH
            case Spoke():
                return SPOKE_LIFE
            case TaskResult() | MemoryEvent() | MemoryCorrection() | MemoryWithdrawal():
                return RECORD_LIFE
            case _:
                return NEWS_LIFE
