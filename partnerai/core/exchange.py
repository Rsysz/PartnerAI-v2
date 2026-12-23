import asyncio
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Protocol

from .contracts import CrossSide, Envelope, Presence, Side, TaskProgress, TaskResult

log = logging.getLogger(__name__)

REMEMBER_IDS_LONGER_BY = timedelta(days=1)


class Outbox(Protocol):
    def add(self, envelope: Envelope) -> None: ...

    def remove(self, message_id: str) -> None: ...

    def all(self) -> list[Envelope]: ...


class Seen(Protocol):
    def has(self, message_id: str) -> bool: ...

    def add(self, message_id: str, until: datetime) -> None: ...

    def prune(self, now: datetime) -> None: ...


def _replaces(new: CrossSide, old: CrossSide) -> bool:
    if isinstance(new, Presence):
        return isinstance(old, Presence)
    if isinstance(new, TaskProgress | TaskResult) and isinstance(old, TaskProgress):
        return (new.requester, new.task_id) == (old.requester, old.task_id)
    return False


class Exchange:
    def __init__(
        self,
        side: Side,
        outbox: Outbox,
        seen: Seen,
        *,
        deliver: Callable[[CrossSide, Side], None],
        expired: Callable[[CrossSide], None],
        life: Callable[[CrossSide], timedelta],
        now: Callable[[], datetime],
        new_id: Callable[[], str],
    ) -> None:
        self._side = side
        self._outbox = outbox
        self._seen = seen
        self._deliver = deliver
        self._expired = expired
        self._life = life
        self._now = now
        self._new_id = new_id
        self._listeners: set[asyncio.Event] = set()
        self.arrivals = 0

    def post(self, body: CrossSide) -> None:
        now = self._now()
        for old in self._outbox.all():
            if _replaces(body, old.body):
                self._outbox.remove(old.message_id)
        self._outbox.add(
            Envelope(
                message_id=self._new_id(),
                sender=self._side,
                sent_at=now,
                expires_at=now + self._life(body),
                body=body,
            )
        )
        for event in self._listeners:
            event.set()

    def waiting(self) -> list[Envelope]:
        now, fresh = self._now(), []
        for envelope in self._outbox.all():
            if envelope.expires_at > now:
                fresh.append(envelope)
            else:
                self._outbox.remove(envelope.message_id)
                self._expired(envelope.body)
        return fresh

    def confirmed(self, message_id: str) -> None:
        self._outbox.remove(message_id)

    def take(self, envelope: Envelope) -> bool:
        if envelope.sender == self._side:
            log.warning("a message came back to its sender")
            return False
        self.arrivals += 1
        if self._seen.has(envelope.message_id):
            return True
        if envelope.expires_at > self._now():
            self._deliver(envelope.body, envelope.sender)
        self._seen.add(envelope.message_id, envelope.expires_at + REMEMBER_IDS_LONGER_BY)
        return True

    def tidy(self) -> None:
        self.waiting()
        self._seen.prune(self._now())

    @contextmanager
    def listening(self) -> Iterator[asyncio.Event]:
        event = asyncio.Event()
        self._listeners.add(event)
        try:
            yield event
        finally:
            self._listeners.discard(event)
