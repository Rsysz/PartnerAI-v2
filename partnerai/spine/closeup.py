"""C2 · Shows the head at the size it was painted in.

rig-c knows her head only as the small copy in the figure. Its parts hang on the bones as plain
pictures, so each one is replaced by the large one from `close/` at the same place.
"""

from pathlib import Path

from PIL import Image
from pydantic import BaseModel, ConfigDict

from .shape import HAIR, SKIN
from .texture import hang, pack
from .weights import Document, _place

FOLDER = Path("close")
INDEX = FOLDER / "close.json"
CLOSE = 1280
"""Pixels of the square around the head."""
SHINE = "shine"
"""This layer adds its light to what lies below it."""
CHARTS = "shape"
"""The slot of the pictures with her depth. It never shows them. Their place in the skeleton tells
everybody which part of the head they describe."""


class Piece(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    slot: str
    left: int
    top: int


class Closeup(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    side: int
    box: tuple[int, int, int, int]
    """The square in the painting."""
    pieces: list[Piece]
    """From back to front."""
    square: tuple[float, float, float] | None = None
    """Middle and side of the pictures of her depth, in pixels of the large picture."""


def files(project: Path) -> list[Path]:
    """All that is used, relative to the project."""
    if not (project / INDEX).is_file():
        return []
    close = _read(project)
    names = [piece.name for piece in close.pieces] + [SKIN, HAIR] * (close.square is not None)
    return [INDEX, *(FOLDER / f"{name}.png" for name in names)]


def add(project: Path, skeleton: Document, stage: Path) -> None:
    """Changes the skeleton and the texture in `stage`."""
    if not (project / INDEX).is_file():
        return
    close = _read(project)
    with Image.open(project / "painting.png") as painting:
        canvas = painting.size
    scale = (close.box[2] - close.box[0]) / close.side
    places = _place(skeleton["bones"])
    bones = {bone["name"]: place for bone, place in zip(skeleton["bones"], places, strict=True)}
    slots = skeleton["slots"]
    skin = next(some for some in skeleton["skins"] if some["name"] == "default")["attachments"]
    pictures, last = {}, -1
    for piece in close.pieces:
        names = [slot["name"] for slot in slots]
        if piece.slot not in names:
            # rig-c leaves out what is tiny in the figure, like a brow behind the fringe.
            blend = {"blend": "additive"} if piece.slot == SHINE else {}
            slot = {"name": piece.slot, "bone": "head", "attachment": piece.name, **blend}
            slots.insert(last + 1, slot)
            names.insert(last + 1, piece.slot)
        last = names.index(piece.slot)
        with Image.open(project / FOLDER / f"{piece.name}.png") as image:
            art = pictures[piece.name] = image.convert("RGBA")
        middle = tuple(
            corner + scale * (start + size / 2)
            for corner, start, size in zip(
                close.box[:2], (piece.left, piece.top), art.size, strict=True
            )
        )
        place = bones[slots[last]["bone"]]
        item = hang(place, canvas, (middle[0], middle[1]), 0, art.size, scale)
        skin.setdefault(piece.slot, {})[piece.name] = {"path": piece.name, **item}
    if close.square:
        x, y, side = close.square
        slots.insert(0, {"name": CHARTS, "bone": "head"})
        for name in (SKIN, HAIR):
            with Image.open(project / FOLDER / f"{name}.png") as image:
                art = pictures[name] = image.convert("RGBA")
            at = close.box[0] + scale * x, close.box[1] + scale * y
            item = hang(bones["head"], canvas, at, 0, art.size, scale * side / art.width)
            skin.setdefault(CHARTS, {})[name] = {"path": name, **item}
    pack(pictures, stage)


def _read(project: Path) -> Closeup:
    return Closeup.model_validate_json((project / INDEX).read_text(encoding="utf-8"))
