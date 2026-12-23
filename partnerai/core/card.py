import asyncio
from collections.abc import Callable
from contextlib import suppress
from datetime import timedelta
from typing import Literal

from .models import Ability, Models, Priority, Unavailable

Answer = Literal["wait", "go", "give"]
GRANT_LIMIT_S = 0.3


class Card:
    name, slots, alive, keep = "card", 1, True, timedelta(0)
    abilities = frozenset({"card"})

    def __init__(self, memory: int) -> None:
        self.memory = memory

    async def load(self) -> None: ...

    async def unload(self) -> None: ...


CARD: Ability[Card] = Ability("card")


class Loan:
    def __init__(self, models: Models) -> None:
        self._models = models
        self._holding: asyncio.Task[None] | None = None
        self._granted = asyncio.Event()
        self._wanted: Callable[[], bool] = lambda: False

    async def want(self) -> Answer:
        if self._holding is None or self._holding.done():
            self._holding = asyncio.create_task(self._hold())
        with suppress(TimeoutError):
            async with asyncio.timeout(GRANT_LIMIT_S):
                await self._granted.wait()
        if not self._granted.is_set():
            return "wait"
        return "give" if self._wanted() else "go"

    async def free(self) -> None:
        if self._holding:
            self._holding.cancel()
            await asyncio.gather(self._holding, return_exceptions=True)

    async def _hold(self) -> None:
        try:
            with suppress(Unavailable):
                async with self._models.use(CARD, Priority.BACKGROUND, pausable=True) as lease:
                    self._wanted = lambda: lease.wanted
                    self._granted.set()
                    await self._models.until_closed()
        finally:
            self._granted.clear()
