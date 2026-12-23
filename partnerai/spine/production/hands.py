"""C1 and C2 · Paint her hand in another shape and join it to her own wrist.

rig-c leaves an open hand. Fingers of a flat picture can bend a little, but not into a fist. So
her right hand is painted again in a picture of its own, turned until the forearm points up,
because the image model knows hands best that way. The left hand is its mirror image.
"""

import math
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..build import PACKED, read
from ..extras import EXTRAS, Extras, Piece
from ..weights import Placed, _place
from .pieces import exchange


class Shape(NamedTuple):
    words: str
    high: float = 1.0
    """Room above the wrist, of what an open hand needs. In more, a short one is painted twice."""
    lean: float = 0.0
    """Degrees that the forearm leans outward in the picture. A thumb up needs that to be known."""
    pose: str = "raised hand"
    avoid: str = "back of hand"
    guide: str = ""
    """A picture of her right hand to paint over, for what the model rarely paints by itself."""

    @property
    def strength(self) -> float:
        return GUIDED if self.guide else 1.0


SHAPES = {
    "fist": Shape("(raised fist:1.3), clenched hand, front view of fist, fingers curled into palm, "
                  "thumb across fingers", high=0.8),
    "peace": Shape("(v:1.2), peace sign, palm of hand, two fingers up, index finger, "
                   "middle finger, thumb folded in front of palm"),
    "point": Shape("index finger raised, pointing up, palm facing viewer, three fingers folded, "
                   "thumb folded"),
    "thumb": Shape("(thumbs up:1.3), thumb raised, closed fist, fingers curled into palm",
                   high=0.72, lean=30),
    "ok": Shape("ok sign, circle made with thumb and index finger, three fingers extended, "
                "palm facing viewer"),
    "back": Shape("(back of hand:1.3), dorsal hand, fingernails, knuckles, relaxed hand, "
                  "slender fingers", lean=170, pose="arm hanging down", avoid="palm",
                  guide="back.png"),
}  # fmt: skip
"""The gestures in `book.py` know these."""
GUIDED = 0.55
"""How much of the guide is painted anew. From 0.7 on the model turns the hand around."""
CLOSE = 1024
"""Pixels of the picture, as SDXL knows best."""
AROUND = 1.43
"""One side of the picture in forearms."""
AHEAD = 0.32
"""From the wrist to the middle of the picture in forearms."""
WHITE = 250
"""Between the fingers. Light on the skin is a little darker."""
Field = NDArray[np.float64]
Mask = NDArray[np.uint8]


class View(NamedTuple):
    """The square around her right hand, with the forearm upright."""

    x: float
    y: float
    side: float
    turn: float
    """Degrees that the painting was turned by, counterclockwise."""

    @property
    def zoom(self) -> float:
        return CLOSE / self.side

    @property
    def wrist(self) -> int:
        """The row of the joint."""
        return round(CLOSE / 2 + AHEAD / AROUND * CLOSE)

    def show(self, image: Image.Image, ground: tuple[int, ...]) -> Image.Image:
        c, s = math.cos(math.radians(self.turn)), math.sin(math.radians(self.turn))
        k = 1 / self.zoom
        # For each pixel of the picture, where it comes from in the painting.
        x, y = self.back(0, 0)
        way = (k * c, -k * s, x, k * s, k * c, y)
        return image.transform(
            (CLOSE, CLOSE), Image.Transform.AFFINE, way, Image.Resampling.BICUBIC, fillcolor=ground
        )

    def back(self, x: float, y: float) -> tuple[float, float]:
        """From the picture to the painting."""
        c, s = math.cos(math.radians(self.turn)), math.sin(math.radians(self.turn))
        dx, dy = (x - CLOSE / 2) / self.zoom, (y - CLOSE / 2) / self.zoom
        return self.x + c * dx - s * dy, self.y + s * dx + c * dy

    def into(self, x: float, y: float) -> tuple[float, float]:
        """From the painting to the picture."""
        c, s = math.cos(math.radians(self.turn)), math.sin(math.radians(self.turn))
        dx, dy = (x - self.x) * self.zoom, (y - self.y) * self.zoom
        return CLOSE / 2 + c * dx + s * dy, CLOSE / 2 - s * dx + c * dy


def _bones(person: Path) -> dict[str, Placed]:
    path = person / PACKED / "skeleton.json"
    if not path.exists():
        raise ValueError(f"「{person.name}」還沒編譯過，先把角色做完")
    bones = read(path)["bones"]
    places = dict(zip((bone["name"] for bone in bones), _place(bones), strict=True))
    if not {"sleeve_r1", "sleeve_r2", "sleeve_l2"} <= places.keys():
        raise ValueError(f"「{person.name}」的手臂沒有手腕，不能換手勢")
    return places


def view(person: Path) -> View:
    places = _bones(person)
    with Image.open(person / "painting.png") as painting:
        wide, high = painting.size
    elbow, wrist = (
        np.array([places[name].x + wide / 2, high - places[name].y])
        for name in ("sleeve_r1", "sleeve_r2")
    )
    forearm = float(np.linalg.norm(wrist - elbow))
    ahead = (wrist - elbow) / forearm
    x, y = wrist + ahead * AHEAD * forearm
    # From "up" to the forearm, clockwise on the screen.
    return View(x, y, AROUND * forearm, math.degrees(math.atan2(ahead[0], -ahead[1])))


def scene(person: Path, shape: Shape) -> tuple[Image.Image, Image.Image]:
    """The picture to paint into, and where. The guide stands upright on the same wrist."""
    seen = view(person)
    leaning = seen._replace(turn=seen.turn + shape.lean)
    with Image.open(person / "painting.png") as painting:
        base = leaning.show(painting.convert("RGB"), (255, 255, 255))

    def area(high: float) -> Image.Image:
        mask, top = Image.new("L", base.size), round(seen.wrist - (seen.wrist - 24) * high)
        mask.paste(255, (CLOSE // 2 - 270, top, CLOSE // 2 + 270, seen.wrist + 6))
        return mask.rotate(shape.lean, Image.Resampling.BICUBIC)

    base.paste((255, 255, 255), mask=area(1))  # no fingertips above a fist
    if shape.guide:
        with Image.open(Path(__file__).parent / shape.guide) as image:
            guide = image.convert("RGBA").rotate(shape.lean, Image.Resampling.BICUBIC)
        base.paste(guide, mask=guide)
    return base, area(shape.high)


def _own(person: Path, seen: View) -> Field:
    """Her open hand as rig-c cut it off, in the same picture."""
    part = next(p for p in read(person / "out/parts.json")["parts"] if p["name"] == "hand_r")
    with Image.open(person / "painting.png") as painting:
        whole = Image.new("RGBA", painting.size)
    with Image.open(person / "out/parts/hand_r.png") as image:
        whole.paste(image.convert("RGBA"), (part["x"], part["y"]))
    return np.asarray(seen.show(whole, (0, 0, 0, 0))).astype(float)


def _solid(image: NDArray[np.uint8]) -> Mask:
    """All that is not the white around it, without specks and pale places on the skin."""
    least = image.min(2)
    dark = (least < 236).astype(np.uint8)
    mask = np.asarray(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), np.uint8)
    count, label, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return mask
    mask = (label == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    count, label, stats, _ = cv2.connectedComponentsWithStats(1 - mask)
    for i in range(1, count):
        pale = stats[i, cv2.CC_STAT_AREA] < 4000 and least[label == i].mean() < WHITE
        if pale or stats[i, cv2.CC_STAT_AREA] < 40:
            mask[label == i] = 1
    return np.asarray(cv2.erode(mask, np.ones((3, 3), np.uint8)), np.uint8) * 255


def _span(alpha: NDArray[np.generic], row: int) -> tuple[int, int] | None:
    xs = np.flatnonzero(alpha[row] > 128)
    return (int(xs[0]), int(xs[-1])) if xs.size else None


def _tone(colour: Field, skin: Field, hers: Field) -> Field:
    """Her own light: the usual tone becomes hers, and the brightest places are no whiter."""
    out = np.empty_like(colour)
    for i in range(3):
        (light, top), (usual, most) = (np.percentile(s[:, i], (50, 98)) for s in (skin, hers))
        top, most = max(top, light + 1), max(usual, min(most, top * usual / light))
        above = max(most, 255 - (255 - most) / 2)
        out[..., i] = np.interp(colour[..., i], (0, light, top, 256), (0, usual, most, above))
    return out


def join(person: Path, shape: Shape, painted: Image.Image) -> Image.Image:
    """The painted hand on her own wrist: as wide, in the same colour, with a soft transition.
    Empty when nothing that fits was painted there."""
    seen = view(person)
    wrist, own = seen.wrist, _own(person, seen)
    upright = painted.convert("RGB").rotate(
        -shape.lean, Image.Resampling.BICUBIC, fillcolor=(255, 255, 255)
    )
    new = np.asarray(upright)
    solid = _solid(new)
    # The painted wrist is the narrowest place just above the real one.
    spans = {row: span for row in range(wrist - 80, wrist - 12) if (span := _span(solid, row))}
    joint = _span(own[..., 3], wrist)
    nothing = Image.new("RGBA", painted.size)
    if not spans or joint is None:
        return nothing
    start = min(spans, key=lambda row: (spans[row][1] - spans[row][0], -row))
    left, right = spans[start]
    k = (joint[1] - joint[0]) / max(1, right - left)
    if not 0.5 < k < 2:
        return nothing
    way = np.array(
        [[k, 0, (joint[0] + joint[1] - k * (left + right)) / 2], [0, k, wrist + 4 - k * start]]
    )
    solid[start + 2 :] = 0
    size = (CLOSE, CLOSE)
    colour = cv2.warpAffine(
        new, way, size, flags=cv2.INTER_AREA, borderValue=(255, 255, 255)
    ).astype(float)
    alpha = cv2.warpAffine(cv2.GaussianBlur(solid, (3, 3), 0), way, size).astype(float)
    colour = _tone(colour, colour[alpha > 220], own[..., :3][own[..., 3] > 220])
    rows = np.arange(float(CLOSE))[:, None]
    down = np.clip((rows - (wrist - 52)) / 50, 0, 1)
    down = down * down * (3 - 2 * down)
    below = own[..., 3] * (rows > wrist - 56)
    both = np.maximum(alpha * (rows < wrist + 3), below * (rows > wrist - 8))
    share = np.where(alpha < 60, 1, np.where(below < 60, 0, down))
    share = cv2.GaussianBlur(share, (0, 0), 3)[..., None]
    mixed = colour * (1 - share) + own[..., :3] * share
    out = np.dstack([mixed, cv2.GaussianBlur(both, (0, 0), 1.2)])
    return Image.fromarray(np.rint(out).clip(0, 255).astype(np.uint8))


def wear(person: Path, order: Path, shape: str) -> None:
    """The shape for both hands. One of the same name is replaced."""
    with Image.open(order / "painting.png") as image:
        _put(person, image.convert("RGBA"), shape)


def borrow(person: Path, other: Path) -> list[str]:
    """All shapes of another body, joined to this wrist. She has the same hands in other clothes,
    and a good hand is rare enough to be used again."""
    nothing = {"canvas": (1, 1), "pieces": []}
    extras = Extras.model_validate(read(other / EXTRAS, otherwise=nothing))
    seen, ready = view(other), []
    for piece in extras.pieces:
        if not piece.shape or piece.side != "r":
            continue
        upright = seen._replace(turn=-(piece.turn or 0))
        x, y = upright.into(*piece.at)
        with Image.open((other / EXTRAS).with_name(f"{piece.name}.png")) as image:
            size = round(image.width * seen.zoom), round(image.height * seen.zoom)
            hand = image.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
        ground = Image.new("RGBA", (CLOSE, CLOSE), "white")
        ground.paste(hand, (round(x - size[0] / 2), round(y - size[1] / 2)), hand)
        ready.append((piece.shape, join(person, Shape(""), ground)))
    if not ready:
        raise ValueError(f"「{other.name}」沒有手勢圖")
    for shape, hand in ready:
        _put(person, hand, shape)
    return [shape for shape, _ in ready]


def _put(person: Path, hand: Image.Image, shape: str) -> None:
    box = Image.fromarray((np.asarray(hand)[..., 3] > 8).astype(np.uint8) * 255).getbbox()
    if box is None:
        raise ValueError("這張沒有畫出手，請換一張，或排一次同樣的工作再畫四張")
    seen, places = view(person), _bones(person)
    with Image.open(person / "painting.png") as painting:
        wide, high = painting.size
    left, top, right, bottom = box[0] - 6, box[1] - 6, box[2] + 6, box[3] + 6
    cut = hand.crop((left, top, right, bottom))
    small = cut.resize(
        (round(cut.width / seen.zoom), round(cut.height / seen.zoom)), Image.Resampling.LANCZOS
    )
    x, y = seen.back((left + right) / 2, (top + bottom) / 2)
    mine, other = places["sleeve_r2"], places["sleeve_l2"]
    # The same place on the other forearm, seen in a mirror.
    along, beside = mine.inside(x - wide / 2, high - y)
    mirrored = other.outside(along, -beside)
    turn = math.remainder(other.degrees + seen.turn + mine.degrees - 180, 360)
    pieces = [
        (Piece(name=f"{shape}_r", shape=shape, side="r", at=_at(x, y), turn=round(-seen.turn, 3)),
         small),
        (Piece(name=f"{shape}_l", shape=shape, side="l", turn=round(turn, 3),
               at=_at(mirrored[0] + wide / 2, high - mirrored[1])),
         small.transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
    ]  # fmt: skip
    exchange(person, (wide, high), lambda piece: piece.shape == shape, pieces)


def _at(x: float, y: float) -> tuple[float, float]:
    return round(float(x), 2), round(float(y), 2)
