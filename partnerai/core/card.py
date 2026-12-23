"""B5 · Lends the whole graphics card to the program that makes characters.

That program runs beside her for hours and needs all of the card. It asks again and again, also
while it works. So it soon hears that she needs the card herself, and then gives it back at once.
"""

import asyncio
from collections.abc import Callable
from contextlib import suppress
from datetime import timedelta
from typing import Literal

from .models import Ability, Models, Priority, Unavailable

Answer = Literal["wait", "go", "give"]
"""Not yet, work, or give it back now."""
PATIENCE = 0.3
"""A free card is granted in the first answer."""


class Card:
    """Takes the place of all models. The borrower itself loads and frees what it needs."""

    name, slots, alive, keep = "card", 1, True, timedelta(0)
    abilities = frozenset({"card"})

    def __init__(self, memory: int) -> None:
        self.memory = memory

    async def load(self) -> None: ...

    async def unload(self) -> None: ...


CARD: Ability[Card] = Ability("card")


class Loan:
    """What one borrower asks and hears."""

    def __init__(self, models: Models) -> None:
        self._models = models
        self._holding: asyncio.Task[None] | None = None
        self._granted = asyncio.Event()
        self._wanted: Callable[[], bool] = lambda: False

    async def want(self) -> Answer:
        """Ask for the card, or whether it may be kept."""
        if self._holding is None or self._holding.done():
            self._holding = asyncio.create_task(self._hold())
        with suppress(TimeoutError):
            async with asyncio.timeout(PATIENCE):
                await self._granted.wait()
        if not self._granted.is_set():
            return "wait"
        return "give" if self._wanted() else "go"

    async def free(self) -> None:
        """The borrower has cleared the card, or is gone and cannot use it any more."""
        if self._holding:
            self._holding.cancel()
            await asyncio.gather(self._holding, return_exceptions=True)

    async def _hold(self) -> None:
        try:
            with suppress(Unavailable):  # she is closing
                async with self._models.use(CARD, Priority.BACKGROUND, pausable=True) as lease:
                    self._wanted = lambda: lease.wanted
                    self._granted.set()
                    await self._models.until_closed()
        finally:
            self._granted.clear()
