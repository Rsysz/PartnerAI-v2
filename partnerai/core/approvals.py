"""The user's answer to one exact action. It counts once, for that action, until it expires."""

import asyncio
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from .contracts import ApprovalAnswer, ApprovalRequest, Side
from .tasks import Verdict


@dataclass(frozen=True)
class Device:
    """Where the user is right now, and how long an answer may take there."""

    life: timedelta
    show: Callable[[ApprovalRequest], None]
    close: Callable[[str], None] = lambda approval_id: None


def seal(approval_id: str, asked_by: Side, action: str, target: str, expires_at: datetime) -> str:
    """Bind the answer to exactly what the user read."""
    parts = [approval_id, asked_by, action, target, expires_at.isoformat()]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


class Approvals:
    """Shows one question at a time on the device in use."""

    def __init__(
        self,
        *,
        now: Callable[[], datetime],
        new_id: Callable[[], str],
        device: Callable[[], Device],
    ) -> None:
        self._now = now
        self._new_id = new_id
        self._device = device
        self._turn = asyncio.Lock()
        self._open: tuple[ApprovalRequest, asyncio.Future[bool]] | None = None

    async def ask(self, asked_by: Side, action: str, target: str) -> Verdict:
        async with self._turn:
            device = self._device()
            approval_id = self._new_id()
            expires_at = self._now() + device.life
            request = ApprovalRequest(
                approval_id=approval_id,
                asked_by=asked_by,
                action=action,
                target=target,
                digest=seal(approval_id, asked_by, action, target, expires_at),
                expires_at=expires_at,
            )
            answer: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
            self._open = (request, answer)
            try:
                device.show(request)
                async with asyncio.timeout(device.life.total_seconds()):
                    return "approved" if await answer else "declined"
            except TimeoutError:
                return "expired"
            finally:
                self._open = None
                device.close(approval_id)

    def answer(self, answer: ApprovalAnswer) -> bool:
        """False for a late, repeated or forged answer. It changes nothing then."""
        if self._open is None:
            return False
        request, future = self._open
        genuine = (answer.approval_id, answer.digest) == (request.approval_id, request.digest)
        if not genuine or future.done() or self._now() >= request.expires_at:
            return False
        future.set_result(answer.approved)
        return True

    @property
    def open(self) -> ApprovalRequest | None:
        """The question on screen, so a reloaded window can show it again."""
        return self._open[0] if self._open else None
