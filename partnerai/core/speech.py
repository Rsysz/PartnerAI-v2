"""B3 · Her voice.

She writes Chinese and speaks Japanese. Her first sentence is translated, spoken and sent while she
still writes the rest, and from then on one piece is always ready before the last one ends. The
words never depend on it: when something fails, she falls silent and the whole text shows.
"""

import asyncio
import base64
import logging
import re
from collections.abc import Callable, Coroutine, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from .contracts import AudioChunk, Emotion, ToDesktop
from .models import Ability, Models, Priority, Unavailable

log = logging.getLogger(__name__)

SAMPLE = 2  # bytes
ENOUGH = 8
"""Characters. A shorter opening such as 「哼。」 would stand alone, with a pause after it (v1)."""
FIRST, LATER = 24, 60
"""Characters of one piece in Japanese. The first is short, because she begins when it is ready.
A longer one than the second goes out of tune (v1)."""
PATIENCE = 5.0
"""Seconds that the desktop may be late before she gives up."""


@dataclass(frozen=True)
class Sound:
    """16-bit mono samples."""

    pcm: bytes
    rate: int

    @property
    def seconds(self) -> float:
        return len(self.pcm) / SAMPLE / self.rate


class Mouth(Protocol):
    """An engine that speaks Japanese in her voice."""

    async def say(self, text: str, style: str, seed: int) -> Sound:
        """`text` may begin with tags such as `[sigh][calm]`. `style` describes the acting.
        Raises OSError when nothing usable came out."""


class Ears(Protocol):
    """An engine that writes down what the user says."""

    async def hear(self, sound: Sound, names: Sequence[str]) -> str:
        """`names` helps with words that it would not spell right. Raises OSError on failure."""


SPEAK: Ability[Mouth] = Ability("speak")
HEAR: Ability[Ears] = Ability("hear")


@dataclass(frozen=True)
class Style:
    """How she says one whole reply. The same all the way, or she would sound like two people."""

    tones: str
    acting: str
    sound: str = ""
    """Such as a sigh, only once and before the first word."""

    def direct(self, said: str, *, first: bool) -> str:
        before = f"[{self.sound}]" if first and self.sound else ""
        return f"{before}[{self.tones}]{said}"


@dataclass(frozen=True)
class Scene:
    """What the acting depends on."""

    talked: Sequence[tuple[Literal["user", "assistant"], str]]
    """The conversation until now, oldest first."""
    emotion: Emotion


class Director(Protocol):
    """Prepares her words for the voice. Raises Unavailable without a model."""

    def ready(self) -> bool:
        """The model for it is loaded."""

    async def translate(
        self, lines: Sequence[str], before: Sequence[tuple[str, str]], priority: Priority
    ) -> list[str]:
        """The Japanese for each line, or an empty text for one that cannot be said. `before`
        is what she said just now, in both languages."""

    async def act(self, scene: Scene, line: str, priority: Priority) -> Style: ...


# ── What she says, and what the bubble shows meanwhile ──

GESTURE = re.compile(r"\*[^*\n]+\*")
UNFINISHED = re.compile(r"\*[^*]*$|[（(][^）)]*$")
"""A gesture that she still writes."""
SENTENCE = re.compile(
    r"(?:「[^」\n]*」?|『[^』\n]*』?|“[^”\n]*”?|[^。！？!?\n「『“])+(?:[。！？!?]+[」』）)”～~]*|\n|$)"
)
ENDED = re.compile(r"[。！？!?\n][」』）)”～~]*$")
HIDDEN = "\0"


@dataclass(frozen=True)
class Line:
    """One sentence. All `shown` of a reply together are its text."""

    shown: str
    """As she wrote it, with the gesture before it."""
    said: str

    @property
    def size(self) -> int:
        return len(re.findall(r"\w", self.said))


def lines(text: str, *, final: bool) -> list[Line]:
    """Every sentence with words. Until the text is `final`, only those that are finished."""
    spoken = GESTURE.sub(lambda found: HIDDEN * len(found[0]), text)
    if not final and (tail := UNFINISHED.search(spoken)):
        spoken = spoken[: tail.start()]
    rows: list[Line] = []
    begin = 0
    for sentence in SENTENCE.finditer(spoken):
        if not final and (sentence.end() == len(text) or not ENDED.search(sentence[0])):
            break
        said = " ".join(re.sub(rf"[{HIDDEN}*]", "", spoken[begin : sentence.end()]).split())
        if re.search(r"\w", said):
            rows.append(Line(text[begin : sentence.end()], said))
            begin = sentence.end()
    if final and rows:
        rows[-1] = Line(rows[-1].shown + text[begin:], rows[-1].said)
    return rows


def opening(rows: Sequence[Line]) -> Sequence[Line]:
    """The first sentences, as many as it takes to begin with. All of them may be too few."""
    size = 0
    for count, row in enumerate(rows, 1):
        size += row.size
        if size >= ENOUGH:
            return rows[:count]
    return rows


def _enough(rows: Sequence[Line]) -> bool:
    return sum(row.size for row in rows) >= ENOUGH


@dataclass(frozen=True)
class Piece:
    """What the voice gets at once, and what the bubble shows while it is heard."""

    said: str
    caption: str


def pieces(rows: Sequence[Line], japanese: Sequence[str], *, first: bool) -> list[Piece]:
    """Whole sentences together. One that cannot be said is only shown."""
    groups: list[tuple[str, list[Line]]] = [("", [])]
    for row, text in zip(rows, japanese, strict=True):
        said, shown = groups[-1]
        limit = FIRST if first and len(groups) == 1 else LATER
        if said and _enough(shown) and len(said) + len(text) > limit:
            said, shown = "", []
            groups.append((said, shown))
        groups[-1] = (said + text, [*shown, row])
    if len(groups) > 1 and not groups[-1][0]:
        _, rest = groups.pop()
        groups[-1] = (groups[-1][0], [*groups[-1][1], *rest])
    return [
        Piece(part, "".join(row.shown for row in shown).strip())
        for said, shown in groups
        if said
        for part in _short(said)
    ]


def _short(said: str) -> list[str]:
    """A single sentence that is too long is cut at a comma."""
    out = []
    while len(said) > LATER * 1.25 and (cut := said.rfind("、", LATER // 3, LATER)) > 0:
        out.append(said[:cut] + "。")
        said = said[cut + 1 :]
    return [*out, said]


# ── The desktop plays it ──


class Playback:
    """Gives the desktop one piece after the other, and waits for its answers. Raises OSError
    when it cannot play them or does not answer."""

    def __init__(
        self, turn_id: str, number: Callable[[], int], send: Callable[[ToDesktop], None]
    ) -> None:
        self._turn_id = turn_id
        self._number = number
        self._send = send
        self._last: int | None = None
        self._state: str | None = None
        self._length = self._until = 0.0
        """When everything that was sent has been heard, in the time of the event loop."""
        self._news = asyncio.Event()

    async def play(self, sound: Sound, caption: str) -> None:
        """Returns as soon as it is sent, which is when the piece before it begins to be heard.
        So only one piece waits at the desktop."""
        await self._reach("started")
        self._last, self._state = self._number(), None
        audio = base64.b64encode(sound.pcm).decode()
        self._send(
            AudioChunk(
                turn_id=self._turn_id, seq=self._last, audio=audio, rate=sound.rate, caption=caption
            )
        )
        self._length = sound.seconds
        self._until = max(self._until, asyncio.get_running_loop().time()) + sound.seconds

    async def end(self) -> None:
        """Until everything was heard."""
        await self._reach("finished")

    def heard(self, seq: int, state: Literal["started", "finished", "failed"]) -> None:
        if seq != self._last:
            return
        self._state = state
        if state == "started":
            self._until = asyncio.get_running_loop().time() + self._length
        self._news.set()

    async def _reach(self, state: Literal["started", "finished"]) -> None:
        while self._last is not None and self._state not in (state, "finished"):
            if self._state == "failed":
                raise OSError("the desktop cannot play her voice")
            self._news.clear()
            async with asyncio.timeout_at(self._until + PATIENCE):
                await self._news.wait()


# ── One turn ──


class Voice:
    """What all turns share."""

    def __init__(
        self,
        models: Models,
        director: Director,
        *,
        aloud: Callable[[], bool],
        notice: Callable[[str], None],
        new_seed: Callable[[], int],
    ) -> None:
        """`aloud` tells whether the user wants to hear her."""
        self._models = models
        self._director = director
        self.aloud = aloud
        self._notice = notice
        self.new_seed = new_seed
        self._broken = False

    @property
    def on(self) -> bool:
        """Never while another program needs the GPU."""
        return self.aloud() and not self._models.pressure and self._models.offers(SPEAK)

    def begin(
        self, playback: Playback, scene: Scene, priority: Priority, *, wait: bool
    ) -> "Speech | None":
        """With the first word. Without `wait` only if nothing has to be loaded, because a
        reminder rings now or never."""
        loaded = self._models.loaded(SPEAK) and self._director.ready()
        if not self.on or not (wait or loaded):
            return None
        self._models.prepare(SPEAK, priority)
        return Speech(self, self._director, playback, scene, priority, self.new_seed())

    async def say(
        self, text: str, acting: str, seed: int, priority: Priority, *, load: bool = True
    ) -> Sound:
        """Without `load` only while it is loaded anyway."""
        if not self.on:
            raise Unavailable("silent")
        async with self._models.use(SPEAK, priority, load=load) as lease:
            sound = await lease.engine.say(text, acting, seed)
        self._broken = False
        return sound

    def failed(self, problem: Exception) -> None:
        if not isinstance(problem, Unavailable | OSError):
            log.error("her voice stopped", exc_info=problem)
            return
        log.warning("her voice stopped: %s %s", type(problem).__name__, problem)
        if str(problem).startswith("load_failed") and not self._broken:
            self._broken = True  # once is enough until it works again
            self._notice("我的聲音沒有啟動成功，先用文字跟你說。細節在紀錄檔裡")


class Speech:
    """Her voice in one turn. It begins to work with the first finished sentence."""

    def __init__(
        self,
        voice: Voice,
        director: Director,
        playback: Playback,
        scene: Scene,
        priority: Priority,
        seed: int,
    ) -> None:
        self._playback = playback
        self._voice = voice
        self._director = director
        self._scene = scene
        self._priority = priority
        self._seed = seed
        """One seed for the whole reply keeps the voice the same."""
        self._text = ""
        self._final = False
        self._taken = 0
        self._news = asyncio.Event()
        self._silent = False
        self._work = asyncio.create_task(self._run(), name="speech")

    def write(self, text: str, *, final: bool) -> str | None:
        """The text so far. Returns what the bubble shows until she is heard, or None when it
        shows everything because she will not be heard."""
        self._text, self._final = text, final
        self._news.set()
        rows = lines(text, final=final)
        if self._silent or (final and not rows):
            return None
        first = opening(rows)
        return "".join(row.shown for row in first).strip() if final or _enough(first) else text

    async def end(self) -> bool:
        """Until she has said everything. False when she was not heard to the end."""
        await asyncio.wait({self._work})
        return not self._silent

    def hush(self) -> None:
        """The user does not want to hear her any more."""
        self._silent = True
        self._work.cancel()

    async def close(self) -> None:
        self._work.cancel()
        await asyncio.wait({self._work})

    async def _run(self) -> None:
        try:
            await self._perform()
        except Exception as problem:
            self._voice.failed(problem)
            with suppress(OSError):
                await self._playback.end()  # what was sent is still heard
            self._silent = True

    async def _perform(self) -> None:
        if not (rows := await self._passage()):
            return
        japanese, style = await _both(self._translate(rows, []), self._act(rows))
        first = True
        while rows:
            before = [(row.said, text) for row, text in zip(rows, japanese, strict=True) if text]
            for piece in pieces(rows, japanese, first=first):
                text = style.direct(piece.said, first=first)
                sound = await self._voice.say(text, style.acting, self._seed, self._priority)
                await self._playback.play(sound, piece.caption)
                first = False
            if rows := await self._passage():
                japanese = await self._translate(rows, before)
        if first:
            raise OSError("nothing of it could be said")
        await self._playback.end()

    async def _passage(self) -> list[Line]:
        """The finished sentences that she has not said yet, empty at the end of the text."""
        while True:
            self._news.clear()
            rows = lines(self._text, final=self._final)[self._taken :]
            if self._final or _enough(rows):
                self._taken += len(rows)
                return rows
            await self._news.wait()

    async def _translate(self, rows: Sequence[Line], before: list[tuple[str, str]]) -> list[str]:
        return await self._director.translate([row.said for row in rows], before, self._priority)

    async def _act(self, rows: Sequence[Line]) -> Style:
        line = "".join(row.shown for row in rows).strip()
        return await self._director.act(self._scene, line, self._priority)


async def _both[A, B](first: Coroutine[Any, Any, A], second: Coroutine[Any, Any, B]) -> tuple[A, B]:
    """Side by side. When one fails, the other stops too."""
    try:
        async with asyncio.TaskGroup() as group:
            one, two = group.create_task(first), group.create_task(second)
    except ExceptionGroup as errors:
        raise errors.exceptions[0] from None
    return one.result(), two.result()
