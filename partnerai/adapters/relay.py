"""T2 · Keeps messages for a side that is not running, in two branches of a private repository.

Each side writes one file on its own branch and only reads the other one.
"""

import asyncio
import logging
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from ..core.contracts import Box, complaint, dump
from ..core.endpoint import Endpoint, Mismatch
from .process import run

log = logging.getLogger(__name__)

FILE = "box.json"
ME = {
    "GIT_AUTHOR_NAME": "PartnerAI",
    "GIT_COMMITTER_NAME": "PartnerAI",
    "GIT_AUTHOR_EMAIL": "partnerai@localhost",
    "GIT_COMMITTER_EMAIL": "partnerai@localhost",
}
GATHER = 3
"""Seconds to collect more news. While T1 is open it delivers in this time, so nothing is pushed."""
LONGEST_REST = 600


class RelayError(OSError):
    """The repository cannot be used now. The message is safe to show."""


class Boxes(Protocol):
    async def own(self) -> str | None:
        """What this side wrote last, for example before a restart."""

    async def read(self) -> str | None:
        """The other side's box if it changed since the last look."""

    async def write(self, text: str) -> None: ...


class GitBoxes:
    """Uses a small repository of its own, so the project's working tree is never touched."""

    def __init__(self, folder: Path, remote: str, mine: str, theirs: str) -> None:
        self._folder = folder
        self._remote = remote
        self._mine = mine
        self._theirs = theirs
        self._lease: str | None = None
        self._read = ""

    async def own(self) -> str | None:
        await self._prepare()
        head = await self._fetch(self._mine, "refs/mine")
        text = await self._show(head) if head else None
        if head and text is None:
            raise RelayError(f"分支 {self._mine} 裡是別的內容（可能是舊版還在用），所以沒有動它")
        self._lease = head
        return text

    async def read(self) -> str | None:
        await self._prepare()
        head = await self._fetch(self._theirs, "refs/theirs")
        if not head or head == self._read:
            return None
        self._read = head
        return await self._show(head)

    async def write(self, text: str) -> None:
        """One commit without history. The lease notices anybody else who writes here."""
        if self._lease is None:
            await self.own()
        blob = await self._git("hash-object", "-w", "--stdin", data=text.encode())
        tree = await self._git("mktree", data=f"100644 blob {blob}\t{FILE}\n".encode())
        commit = await self._git("commit-tree", tree, "-m", "PartnerAI box", env=ME)
        branch = f"refs/heads/{self._mine}"
        await self._git(
            "push", "--quiet", f"--force-with-lease={branch}:{self._lease}",
            self._remote, f"{commit}:{branch}",
        )  # fmt: skip
        self._lease = commit

    async def _prepare(self) -> None:
        if not (self._folder / "HEAD").exists():
            self._folder.mkdir(parents=True, exist_ok=True)
            await self._git("init", "--quiet", "--bare")
            await self._git("config", "gc.pruneExpire", "now")

    async def _fetch(self, branch: str, ref: str) -> str:
        """The current commit of a branch, or nothing while the branch does not exist."""
        try:
            await self._git(
                "fetch", "--quiet", "--no-tags", "--depth", "1",
                self._remote, f"+refs/heads/{branch}:{ref}",
            )  # fmt: skip
        except RelayError as err:
            if "couldn't find remote ref" in str(err):
                return ""
            raise
        return await self._git("rev-parse", ref)

    async def _show(self, commit: str) -> str | None:
        names = await self._git("ls-tree", "--name-only", commit)
        return await self._git("show", f"{commit}:{FILE}") if FILE in names.split() else None

    async def _git(self, *args: str, data: bytes = b"", env: dict[str, str] | None = None) -> str:
        command = ["git", "-C", str(self._folder), *args]
        try:
            result = await run(command, data=data, env={"GIT_TERMINAL_PROMPT": "0", **(env or {})})
        except TimeoutError:
            raise RelayError(f"git {args[0]} 太久沒有回應") from None
        if result.code:  # an address may carry a token, which must not appear anywhere
            text = re.sub(r"//[^/@\s]*@", "//", result.err)[-300:]
            raise RelayError(text or f"git {args[0]} 失敗")
        return result.out.decode("utf-8", "replace").strip()


class Relay:
    def __init__(
        self,
        end: Endpoint,
        boxes: Boxes,
        *,
        now: Callable[[], datetime],
        direct: Callable[[], str | None] = lambda: None,
        gate: str | None = None,
        every: float = 30,
        notice: Callable[[str], None] = lambda text: None,
    ) -> None:
        self._end = end
        self._boxes = boxes
        self._now = now
        self._direct = direct
        self._gate = gate
        self._every = every
        self._notice = notice
        self._acks: list[str] = []
        self._written: Box | None = None
        self._started = False
        self.theirs: Box | None = None
        """The last box of the other side. MUSE finds the PC's address here."""

    async def round(self) -> bool:
        """Read the other box, then write this one if it changed. True when it was written."""
        if not self._started:
            self._written = _parse(await self._boxes.own())
            self._started = True
        text = await self._boxes.read()
        if text is not None:
            self._open(text)
        box = self._box()
        if self._written and _content(box) == _content(self._written):
            return False
        await self._boxes.write(dump(box))
        self._written = box
        return True

    async def run(self) -> None:
        """A failing network is normal, so it tries again later and says it once."""
        rest, told = self._every, ""
        with self._end.exchange.listening() as news:
            while True:
                news.clear()
                try:
                    await self.round()
                    rest, told = self._every, ""
                except (OSError, Mismatch) as err:
                    log.warning("relay: %s", err)
                    rest = min(rest * 2, LONGEST_REST)
                    if told != str(err) and not isinstance(err, TimeoutError):
                        told = str(err)
                        self._notice(f"中繼站：{err}")
                try:
                    async with asyncio.timeout(rest):
                        await news.wait()
                    await asyncio.sleep(GATHER)
                except TimeoutError:
                    pass

    def _open(self, text: str) -> None:
        box = _parse(text)
        if box is None:
            raise Mismatch("中繼站的內容看不懂，兩邊的版本可能不同")
        self._end.greet(box.hello)
        self.theirs = box
        for message_id in box.acks:
            self._end.exchange.confirmed(message_id)
        # An ID stays here until the other side has removed the message from its box.
        self._acks = [e.message_id for e in box.envelopes if self._end.exchange.take(e)]

    def _box(self) -> Box:
        return Box(
            hello=self._end.hello(),
            alive_at=self._now(),
            direct=self._direct(),
            gate=self._gate,
            envelopes=self._end.exchange.waiting(),
            acks=self._acks,
        )


def _parse(text: str | None) -> Box | None:
    if text is None:
        return None
    try:
        return Box.model_validate_json(text)
    except ValidationError as err:
        log.warning("unreadable box: %s", complaint(err))
        return None


def _content(box: Box) -> str:
    return box.model_dump_json(exclude={"alive_at"})
