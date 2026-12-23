import base64
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..validation import Document
from .painting import picture, png

Ask = Callable[[list[Document], Document], Awaitable[str]]

GOOD_FACE_POINTS = 7
HEAD_SHARE_OF_HEIGHT = 0.17
CHECK = """You check the face of an anime character illustration before it is cut into layers for a 2D rig.
The face must work when animated: eyes blink, mouth opens. Judge strictly.
Return JSON: front (face looks at the viewer, head not tilted or turned), eyes_open (both eyes open, irises visible),
eyes_match (both eyes the same size and shape, neither smeared, blurred, cut by hair or wrongly drawn),
clean (nose, mouth, eyebrows clearly drawn, no artifacts), score (0-10, mostly how normal the eyes look: same size, same color,
level, round irises, clean highlights; the other checks count less), why (one short sentence, Traditional Chinese)."""
COMPARE = """These are the eyes of the same anime character from {n} candidate illustrations, numbered 1 to {n}.
Pick the one whose eyes look most normal: both eyes the same size and shape, same iris color, level with each other,
round irises with clean pupils and highlights, nothing smeared or misdrawn. Return JSON: order (all numbers, best first),
why (one short sentence, Traditional Chinese, about the best one)."""


def _schema(**fields: Document) -> Document:
    return {"type": "object", "properties": fields, "required": list(fields)}


YES_NO, NUMBER, WORDS = {"type": "boolean"}, {"type": "integer"}, {"type": "string"}
FACE = _schema(
    front=YES_NO, eyes_open=YES_NO, eyes_match=YES_NO, clean=YES_NO, score=NUMBER, why=WORDS
)
ORDER = _schema(order={"type": "array", "items": NUMBER}, why=WORDS)


@dataclass(frozen=True)
class Score:
    good: bool
    points: int
    why: str
    rank: float = 0


async def judge(paintings: Sequence[Path], ask: Ask) -> list[Score]:
    scores = []
    for path in paintings:
        found = json.loads(await ask([_words(CHECK, "system"), _look(face(path))], FACE))
        checks = (found["front"], found["eyes_open"], found["eyes_match"], found["clean"])
        good = all(checks) and found["score"] >= GOOD_FACE_POINTS
        scores.append(Score(good, found["score"], found["why"]))
    left = [i for i, score in enumerate(scores) if score.good]
    if len(left) < 2:
        return scores
    total = dict.fromkeys(left, 0.0)
    for shown, extra in ((left, 0.1), (left[::-1], 0.0)):
        strips = eyes([paintings[i] for i in shown])
        question = _look(strips, COMPARE.format(n=len(shown)))
        found = json.loads(await ask([question], ORDER))
        order = [shown[n - 1] for n in dict.fromkeys(found["order"]) if 1 <= n <= len(shown)]
        order += [i for i in shown if i not in order]
        for place, i in enumerate(order):
            total[i] += place * (1 + extra)
    return [replace(s, rank=total[i]) if i in total else s for i, s in enumerate(scores)]


def face(painting: Path) -> Image.Image:
    image = picture(painting)
    ink = np.asarray(image).min(-1) < 235
    rows = np.flatnonzero(ink.any(1))
    top, side = int(rows[0]), int((rows[-1] - rows[0]) * HEAD_SHARE_OF_HEIGHT)
    columns = np.flatnonzero(ink[top : top + side].any(0))
    middle = int(columns[0] + columns[-1]) // 2
    crop = image.crop((middle - side // 2, top, middle + side // 2, top + side))
    return crop.resize((768, 768))


def eyes(paintings: Sequence[Path]) -> Image.Image:
    high = 270
    sheet = Image.new("RGB", (848, high * len(paintings)), "white")
    pen, font = ImageDraw.Draw(sheet), ImageFont.load_default(56)
    for n, painting in enumerate(paintings):
        sheet.paste(face(painting).crop((0, 230, 768, 230 + high)), (80, high * n))
        pen.text((18, high * n + 100), str(n + 1), fill="black", font=font)
    return sheet


def _words(text: str, role: str = "user") -> Document:
    return {"role": role, "content": text}


def _look(image: Image.Image, text: str = "check this face") -> dict[str, Any]:
    url = "data:image/png;base64," + base64.b64encode(png(image)).decode()
    shown = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}]
    return {"role": "user", "content": shown}
