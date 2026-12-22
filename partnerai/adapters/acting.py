"""The prompts behind her voice: the Japanese for what she writes, and how she says it.

Every sentence is a field of its own, so each piece of sound is known to belong to its words. Of 24
replies 21 passed all checks this way, and 20 when the whole text was one field (22 December 2026).
"""

import json
import logging
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ..core.contracts import Emotion
from ..core.japanese import Rules, clean, problems, unusable
from ..core.models import Models, Priority
from ..core.speech import Scene, Style
from ..core.touch import Quip
from .llama import CHAT, Message, form

log = logging.getLogger(__name__)

TRIES = 3
NONE = "none"
LOUDNESS = ("ささやき", "小さめ", "普通", "大きめ", "叫び")
RECENT = 5  # lines of the conversation

Pair = tuple[str, str]


class Script(BaseModel):
    """`character/voice.toml`, which also explains the parts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    names: Sequence[str]
    he: str
    she: str
    translate: str
    examples: Sequence[Sequence[Pair]]
    act: str
    tones: Sequence[str]
    sounds: Sequence[str]
    emotions: Mapping[Emotion, Pair]
    touch: Mapping[str, Sequence[tuple[Emotion, str, str]]]
    terms: Mapping[str, str]
    must: Mapping[str, Sequence[str]]
    never: Mapping[str, str]
    instead: Mapping[str, str]

    @classmethod
    def read(cls, folder: Path) -> "Script":
        return cls.model_validate(
            tomllib.loads((folder / "voice.toml").read_text(encoding="utf-8")), strict=False
        )

    def quips(self) -> dict[str, list[Quip]]:
        return {
            gesture: [
                Quip(shown, said, emotion, Style(*self.emotions[emotion]))
                for emotion, shown, said in lines
            ]
            for gesture, lines in self.touch.items()
        }


class Acting:
    """Implements the director of B3 with the chat model."""

    def __init__(self, models: Models, script: Script) -> None:
        self._models = models
        self._script = script
        self._rules = Rules(must=script.must, never=script.never, instead=script.instead)

    def ready(self) -> bool:
        return self._models.loaded(CHAT)

    async def translate(
        self, lines: Sequence[str], before: Sequence[Pair], priority: Priority
    ) -> list[str]:
        """What a check finds goes back to the model once. A sentence that is still no Japanese
        gets one more try, and otherwise stays silent."""
        messages = self._conversation(lines, before)
        found: dict[int, str] = {}
        wrong = {n: [""] for n in range(1, len(lines) + 1)}
        for attempt in range(TRIES):
            schema = form(**{str(n): {"type": "string"} for n in wrong})
            async with self._models.use(CHAT, priority) as lease:
                answer = await lease.engine.write(
                    messages,
                    schema=schema,
                    max_tokens=100 + 4 * sum(map(len, lines)),
                    temperature=0.3 + 0.2 * attempt,
                )
            for number, text in json.loads(answer).items():
                n, line = int(number), lines[int(number) - 1]
                text = clean(text, line, self._rules)
                flaws = problems(line, text, self._rules)
                if not unusable(text) and (n not in found or len(flaws) <= len(wrong[n])):
                    found[n] = text
                wrong[n] = flaws
            wrong = {n: flaws for n, flaws in wrong.items() if flaws}
            if attempt and all(n in found for n in wrong):
                break
            if not wrong:
                break
            log.info("translation: %d of %d sentences again", len(wrong), len(lines))
            again = "\n".join(f"{n}. {'／'.join(flaws)}" for n, flaws in wrong.items())
            messages = [
                *messages,
                {"role": "assistant", "content": answer},
                {"role": "user", "content": f"直すところ：\n{again}\n直した番号だけを出力する。"},
            ]
        return [found.get(n, "") for n in range(1, len(lines) + 1)]

    async def act(self, scene: Scene, line: str, priority: Priority) -> Style:
        script = self._script
        talked = "\n".join(
            f"{script.he if who == 'user' else script.she}：{text}"
            for who, text in scene.talked[-RECENT:]
        )
        prompt = f"【会話】（*…* は動作）\n{talked}\n\n【演じる台詞】{line}"
        schema = form(
            feeling={"type": "string", "maxLength": 40},
            voice={"enum": list(LOUDNESS)},
            tones={
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "items": {"enum": list(script.tones)},
            },
            sound={"enum": [NONE, *script.sounds]},
        )
        async with self._models.use(CHAT, priority) as lease:
            answer = await lease.engine.write(
                [{"role": "system", "content": script.act}, {"role": "user", "content": prompt}],
                schema=schema,
                max_tokens=150,
                temperature=0.2,
            )
        try:
            plan = json.loads(answer)
        except ValueError:  # it was cut off
            tones, acting = script.emotions[scene.emotion]
            return Style(tones, acting)
        feeling, sound = plan["feeling"].strip("。 "), plan["sound"]
        return Style(
            tones=", ".join(dict.fromkeys(plan["tones"])),
            acting=f"{feeling}。そんな本音がにじむ話し方。声は{plan['voice']}。",
            sound="" if sound == NONE else sound,
        )

    def _conversation(self, lines: Sequence[str], before: Sequence[Pair]) -> list[Message]:
        """What she said just now is one more example, so the next sentences follow from it."""
        messages: list[Message] = [{"role": "system", "content": self._script.translate}]
        for example in (*self._script.examples, *([before] if before else [])):
            answer = {str(n): japanese for n, (_, japanese) in enumerate(example, 1)}
            messages += [
                {"role": "user", "content": _numbered([chinese for chinese, _ in example])},
                {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
            ]
        terms = self._terms("".join(lines))
        return [*messages, {"role": "user", "content": _numbered(lines) + terms}]

    def _terms(self, text: str) -> str:
        known = [word for word in self._script.terms if word in text]
        # 「桌面分身」 is there, so 「分身」 alone needs no hint
        known = [word for word in known if not any(word != w and word in w for w in known)]
        hint = "、".join(f"{word}＝{self._script.terms[word]}" for word in known)
        return f"\n（用語：{hint}）" if hint else ""


def _numbered(lines: Sequence[str]) -> str:
    rows = "\n".join(f"{n}. {line}" for n, line in enumerate(lines, 1))
    return f"次の台詞を日本語に書き直す：\n{rows}"
