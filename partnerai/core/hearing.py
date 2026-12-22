"""B1 · What he said into the microphone, as words. They then take the way of typed text."""

import asyncio
import base64
import logging
import re
from collections.abc import Callable, Sequence
from typing import Literal

from .contracts import Recording, ToDesktop, Transcript
from .models import Models, Priority, Unavailable
from .speech import HEAR, Sound

log = logging.getLogger(__name__)

RATE = 16_000


class Hearing:
    def __init__(
        self,
        models: Models,
        *,
        names: Sequence[str],
        polish: Callable[[str], str],
        send: Callable[[ToDesktop], None],
    ) -> None:
        """`names` are the words that the model would not spell right by itself."""
        self._models = models
        self._names = names
        self._polish = polish
        self._send = send
        self._work: set[asyncio.Task[None]] = set()

    def take(self, message: Recording) -> None:
        task = asyncio.create_task(self._transcribe(message), name="hearing")
        self._work.add(task)
        task.add_done_callback(self._work.discard)

    async def close(self) -> None:
        for task in self._work:
            task.cancel()
        await asyncio.gather(*self._work, return_exceptions=True)

    async def _transcribe(self, message: Recording) -> None:
        text = ""
        problem: Literal["unavailable", "failed"] | None = None
        try:
            sound = Sound(base64.b64decode(message.audio, validate=True), RATE)
            async with self._models.use(HEAR, Priority.USER) as lease:
                text = self._polish(await lease.engine.hear(sound, self._names))
        except Unavailable as err:
            log.warning("nobody can listen: %s", err)
            problem = "unavailable"
        except (OSError, ValueError) as err:
            log.warning("hearing failed: %s", type(err).__name__)
            problem = "failed"
        if _letters(text) == _letters("".join(self._names)):
            text = ""  # it repeats the names when there are no words in the recording
        self._send(Transcript(recording_id=message.recording_id, text=text, problem=problem))


def _letters(text: str) -> str:
    return re.sub(r"\W", "", text)
