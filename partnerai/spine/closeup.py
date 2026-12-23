from pathlib import Path

from PIL import Image
from pydantic import BaseModel, ConfigDict

from .shape import HAIR, SKIN
from .texture import add_pictures, attachment_on
from .weights import Document, _place

FOLDER = Path("close")
INDEX = FOLDER / "close.json"
HEAD_PIXELS = 1280
SHINE = "shine"
INVISIBLE = "ffffff00"
DEPTH_SLOT = "shape"
SIDE_HAIR = {"hair_front_l": -1, "hair_front_r": 1}


class Piece(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    slot: str
    left: int
    top: int
    finer: int = 1


class Closeup(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    side: int
    box: tuple[int, int, int, int]
    pieces: list[Piece]
    square: tuple[float, float, float] | None = None


def files(project: Path) -> list[Path]:
    if not (project / INDEX).is_file():
        return []
    close = _read(project)
    names = [piece.name for piece in close.pieces] + [SKIN, HAIR] * (close.square is not None)
    return [INDEX, *(FOLDER / f"{name}.png" for name in names)]


def add(project: Path, skeleton: Document, stage: Path) -> None:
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
            look = _look_of_a_new_slot(piece.slot)
            slot = {"name": piece.slot, "bone": "head", "attachment": piece.name, **look}
            slots.insert(last + 1, slot)
            names.insert(last + 1, piece.slot)
        last = names.index(piece.slot)
        with Image.open(project / FOLDER / f"{piece.name}.png") as image:
            art = pictures[piece.name] = image.convert("RGBA")
        middle = tuple(
            corner + scale * (start + size / 2 / piece.finer)
            for corner, start, size in zip(
                close.box[:2], (piece.left, piece.top), art.size, strict=True
            )
        )
        place = bones[slots[last]["bone"]]
        size = scale / piece.finer
        item = attachment_on(place, canvas, (middle[0], middle[1]), 0, art.size, size)
        skin.setdefault(piece.slot, {})[piece.name] = {"path": piece.name, **item}
    if close.square:
        x, y, side = close.square
        slots.insert(0, {"name": DEPTH_SLOT, "bone": "head"})
        for name in (SKIN, HAIR):
            with Image.open(project / FOLDER / f"{name}.png") as image:
                art = pictures[name] = image.convert("RGBA")
            at = close.box[0] + scale * x, close.box[1] + scale * y
            item = attachment_on(bones["head"], canvas, at, 0, art.size, scale * side / art.width)
            skin.setdefault(DEPTH_SLOT, {})[name] = {"path": name, **item}
    add_pictures(pictures, stage)


def _look_of_a_new_slot(name: str) -> Document:
    if name == SHINE:
        return {"blend": "additive"}
    return {"color": INVISIBLE} if name in SIDE_HAIR else {}


def _read(project: Path) -> Closeup:
    return Closeup.model_validate_json((project / INDEX).read_text(encoding="utf-8"))
