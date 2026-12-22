"""P5 · Exact times and outside events. No model is needed and nothing is read here."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

LONGEST_NAP = timedelta(seconds=30)
"""Look at the clock at least this often, because the PC may have slept in between."""


@dataclass(frozen=True)
class Reminder:
    reminder_id: str
    due: datetime
    text: str


class ReminderStore(Protocol):
    """Survives a restart. A reminder leaves the store only after it rang."""

    def add(self, reminder: Reminder) -> None: ...

    def remove(self, reminder_id: str) -> None: ...

    def all(self) -> list[Reminder]:
        """Earliest first."""


class Reminders:
    def __init__(
        self,
        store: ReminderStore,
        *,
        ring: Callable[[Reminder], Awaitable[None]],
        now: Callable[[], datetime],
        new_id: Callable[[], str],
    ) -> None:
        self._store = store
        self._ring = ring
        self._now = now
        self._new_id = new_id
        self._changed = asyncio.Event()

    def set(self, due: datetime, text: str) -> Reminder:
        reminder = Reminder(self._new_id(), due, text)
        self._store.add(reminder)
        self._changed.set()
        return reminder

    def cancel_all(self) -> int:
        reminders = self._store.all()
        for reminder in reminders:
            self._store.remove(reminder.reminder_id)
        self._changed.set()
        return len(reminders)

    def all(self) -> list[Reminder]:
        return self._store.all()

    async def run(self) -> None:
        while True:
            for reminder in self._store.all():
                if reminder.due <= self._now():
                    await self._ring(reminder)
                    self._store.remove(reminder.reminder_id)
            self._changed.clear()
            waiting = self._store.all()
            nap = min(waiting[0].due - self._now(), LONGEST_NAP) if waiting else LONGEST_NAP
            try:
                async with asyncio.timeout(max(nap.total_seconds(), 0)):
                    await self._changed.wait()
            except TimeoutError:
                pass
