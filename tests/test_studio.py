"""B5 · A real pipe, with only a pretend graphics card on either side."""

import asyncio
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from io import FileIO

import pytest

from partnerai.adapters.studio import Borrowed, door, lend
from partnerai.core.card import CARD, Card
from partnerai.core.models import Models, Priority


@asynccontextmanager
async def companion(name):
    models = Models([Card(100)], budget=100, now=lambda: datetime.now(UTC))
    server = asyncio.create_task(lend(models, name))
    try:
        await asyncio.sleep(0)
        yield models
    finally:
        server.cancel()
        with suppress(asyncio.CancelledError):
            await server
        await models.close()


@pytest.mark.integration
async def test_she_can_arrive_while_he_is_painting_and_leave_again(tmp_path):
    name = door(tmp_path)
    card = Borrowed(name)
    await asyncio.to_thread(card.take, lambda: None)
    async with companion(name) as models:
        assert not await asyncio.to_thread(card.wanted)
        assert models.loaded(CARD)
        models.step_back("game")
        assert await asyncio.to_thread(card.wanted)
        await asyncio.to_thread(card.give)
        models.step_back(None)
        await asyncio.to_thread(card.take, lambda: None)
    assert not await asyncio.to_thread(card.wanted)
    await asyncio.to_thread(card.give)


@pytest.mark.integration
async def test_the_borrower_disappears_without_returning_the_card(tmp_path):
    name = door(tmp_path)

    def borrow():
        with FileIO(name, "r+") as pipe:
            pipe.write(b"want\n")
            assert pipe.readline() == b"go\n"

    async with companion(name) as models:
        await asyncio.to_thread(borrow)
        assert models.loaded(CARD)
        async with asyncio.timeout(3), models.use(CARD, Priority.USER):
            pass
