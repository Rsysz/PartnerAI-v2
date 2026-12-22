"""X2 · Facts and experiences that both sides may know.

The later change wins on both sides, as in v1. A withdrawal keeps no text, so an old copy
that arrives afterwards cannot bring the content back.
"""

import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Literal, Protocol

from .contracts import (
    CORRECTABLE,
    SHARED_BY_RULE,
    CrossSide,
    MemoryCorrection,
    MemoryEvent,
    MemoryWithdrawal,
    RecordKind,
    Side,
)

Sharing = Literal["shared", "asking", "private"]


@dataclass(frozen=True)
class Record:
    record_id: str
    kind: RecordKind
    text: str
    origin: Side
    created_at: datetime
    changed_at: datetime
    changed_by: Side
    due: datetime | None = None
    withdrawn: bool = False
    sharing: Sharing = "private"
    """Of this version. `crossed` tells whether the other side holds any version."""
    crossed: bool = False

    @property
    def version(self) -> tuple[datetime, Side]:
        return self.changed_at, self.changed_by


class RecordStore(Protocol):
    def get(self, record_id: str) -> Record | None: ...

    def put(self, record: Record) -> None: ...

    def all(self) -> list[Record]:
        """Oldest first, withdrawn records included."""


AskToShare = Callable[[Record], Awaitable[bool]]


class Records:
    def __init__(
        self,
        side: Side,
        store: RecordStore,
        *,
        send: Callable[[CrossSide], None],
        ask: AskToShare,
        now: Callable[[], datetime],
        new_id: Callable[[], str],
    ) -> None:
        self._side = side
        self._store = store
        self._send = send
        self._ask = ask
        self._now = now
        self._new_id = new_id

    # ── This side ──

    async def add(self, kind: RecordKind, text: str, due: datetime | None = None) -> Record:
        now = self._now()
        record = Record(
            record_id=self._new_id(),
            kind=kind,
            text=text,
            origin=self._side,
            created_at=now,
            changed_at=now,
            changed_by=self._side,
            due=due,
        )
        self._store.put(record)
        return await self._share(record)

    async def correct(self, record_id: str, text: str, due: datetime | None = None) -> Record:
        record = self._live(record_id)
        if record.kind not in CORRECTABLE:
            raise ValueError(f"a {record.kind} is never changed, only withdrawn")
        record = replace(record, text=text, due=due, changed_at=self._now(), changed_by=self._side)
        self._store.put(record)
        return await self._share(record)

    def withdraw(self, record_id: str) -> None:
        """Remove the content here and there. Removing never needs a question."""
        self._remove(self._live(record_id))

    def live(self, *kinds: RecordKind) -> list[Record]:
        return [r for r in self._store.all() if not r.withdrawn and (not kinds or r.kind in kinds)]

    async def resume(self) -> None:
        """Ask again about records whose question was open when the program stopped."""
        for record in self.live():
            if record.sharing == "asking":
                await self._share(record)

    # ── The other side ──

    def receive(
        self, message: MemoryEvent | MemoryCorrection | MemoryWithdrawal, sender: Side
    ) -> bool:
        """Adopt a newer version. False means it was old, repeated or not allowed."""
        known = self._store.get(message.record_id)
        if known and known.version >= (message.changed_at, message.changed_by):
            return False
        if known and known.kind != message.kind:
            return False
        if isinstance(message, MemoryWithdrawal):
            base = known or Record(
                record_id=message.record_id,
                kind=message.kind,
                text="",
                origin=sender,
                created_at=message.changed_at,
                changed_at=message.changed_at,
                changed_by=message.changed_by,
            )
            record = replace(base, text="", due=None, withdrawn=True)
        elif isinstance(message, MemoryCorrection):
            if message.kind not in CORRECTABLE or known is None:
                return False
            record = replace(known, text=message.text, due=message.due, withdrawn=False)
        else:
            if known and not known.withdrawn and message.kind not in CORRECTABLE:
                return False
            record = Record(
                record_id=message.record_id,
                kind=message.kind,
                text=message.text,
                due=message.due,
                origin=message.origin,
                created_at=message.created_at,
                changed_at=message.changed_at,
                changed_by=message.changed_by,
            )
        self._store.put(
            replace(
                record,
                changed_at=message.changed_at,
                changed_by=message.changed_by,
                sharing="shared",
                crossed=True,
            )
        )
        return True

    # ── Repair ──

    def digest(self) -> str:
        """Equal on both sides when they show the same shared versions."""
        rows = sorted(
            [r.record_id, r.changed_at.timestamp(), r.changed_by]
            for r in self.live()
            if r.sharing == "shared"
        )
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()

    def send_all(self) -> None:
        """After a difference both sides send what they have. The merge is harmless."""
        for record in self._store.all():
            if record.crossed and record.sharing == "shared":
                self._send(self._message(record))

    # ── Inside ──

    def _live(self, record_id: str) -> Record:
        record = self._store.get(record_id)
        if record is None or record.withdrawn:
            raise KeyError(record_id)
        return record

    async def _share(self, record: Record) -> Record:
        """To-dos and milestones cross by rule. Anything else shows its exact text first."""
        if record.kind not in SHARED_BY_RULE:
            record = replace(record, sharing="asking")
            self._store.put(record)
            allowed = await self._ask(record)
            current = self._store.get(record.record_id)
            if current is None or current.version != record.version:
                return current or record  # changed while the question was open
            if not allowed:
                return self._keep_here(record)
        message = self._message(record, correction=record.crossed)
        record = replace(record, sharing="shared", crossed=True)
        self._store.put(record)
        self._send(message)
        return record

    def _keep_here(self, record: Record) -> Record:
        """A refused correction must not leave the outdated text on the other side."""
        if record.crossed:
            self._remove(record)
            record = replace(record, record_id=self._new_id(), crossed=False)
        record = replace(record, sharing="private")
        self._store.put(record)
        return record

    def _remove(self, record: Record) -> None:
        record = replace(
            record,
            text="",
            due=None,
            withdrawn=True,
            sharing="shared" if record.crossed else "private",
            changed_at=self._now(),
            changed_by=self._side,
        )
        self._store.put(record)
        if record.crossed:
            self._send(self._message(record))

    def _message(
        self, record: Record, correction: bool = False
    ) -> MemoryEvent | MemoryCorrection | MemoryWithdrawal:
        if record.withdrawn:
            return MemoryWithdrawal(
                record_id=record.record_id,
                kind=record.kind,
                changed_at=record.changed_at,
                changed_by=record.changed_by,
            )
        if correction:
            return MemoryCorrection(
                record_id=record.record_id,
                kind=record.kind,
                text=record.text,
                due=record.due,
                changed_at=record.changed_at,
                changed_by=record.changed_by,
            )
        return MemoryEvent(
            record_id=record.record_id,
            kind=record.kind,
            text=record.text,
            due=record.due,
            origin=record.origin,
            created_at=record.created_at,
            changed_at=record.changed_at,
            changed_by=record.changed_by,
        )
