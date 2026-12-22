"""Virtual time: a test that waits for an hour finishes at once, and always in the same order."""

import asyncio
import functools
import inspect
import selectors
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest

START = datetime(2026, 12, 22, 2, 0, tzinfo=UTC)  # 10:00 in Taipei


class _Jump(selectors.SelectSelector):
    """Instead of sleeping until the next timer, move the clock there."""

    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0

    def select(self, timeout=None):
        ready = super().select(0)
        if not ready:
            if timeout is None:
                raise RuntimeError("the test waits for something that never happens")
            self.now += max(timeout, 0)
        return ready


class VirtualLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        self._jump = _Jump()
        super().__init__(self._jump)

    def time(self) -> float:
        return self._jump.now


class Clock:
    """Wall-clock time that follows the event loop, so timers and dates always agree."""

    def __init__(self, start: datetime = START) -> None:
        self.start = start

    def __call__(self) -> datetime:
        return self.start + timedelta(seconds=asyncio.get_running_loop().time())


def virtual[**P](test: Callable[P, object]) -> Callable[P, None]:
    """Run an async test on virtual time and fail if it leaves a task behind."""

    @functools.wraps(test)
    def run(*args: P.args, **kwargs: P.kwargs) -> None:
        async def body() -> None:
            await test(*args, **kwargs)  # type: ignore[misc]
            left = asyncio.all_tasks() - {asyncio.current_task()}
            assert not left, f"tasks still running: {[t.get_coro() for t in left]}"

        with asyncio.Runner(loop_factory=VirtualLoop) as runner:
            runner.run(body())

    run.__signature__ = inspect.signature(test)  # type: ignore[attr-defined]
    return run


def pytest_pycollect_makeitem(collector, name, obj):
    """Every `async def test_…` in the quick tests runs on virtual time."""
    if name.startswith("test_") and inspect.iscoroutinefunction(obj):
        real = any(mark.name == "integration" for mark in getattr(obj, "pytestmark", []))
        wrapped = _real(obj) if real else virtual(obj)
        setattr(collector.obj, name, wrapped)
        return list(collector._genfunctions(name, wrapped))
    return None


def _real(test):
    @functools.wraps(test)
    def run(*args, **kwargs):
        asyncio.run(asyncio.wait_for(test(*args, **kwargs), 120))

    run.__signature__ = inspect.signature(test)
    return run


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def sides(clock, tmp_path):
    """The PC and MUSE, each with its own database file."""
    from tests.bench import Side

    pc, muse = Side("pc", clock, tmp_path), Side("muse", clock, tmp_path)
    yield pc, muse
    pc.db.close()
    muse.db.close()
