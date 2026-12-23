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
    lean: float = 0.0
    pose: str = "raised hand"
    avoid: str = "back of hand"
    guide: str = ""

    @property
    def strength(self) -> float:
        return REPAINTED_OVER_A_GUIDE if self.guide else 1.0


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
REPAINTED_OVER_A_GUIDE = 0.55
PICTURE_PIXELS = 1024
PICTURE_IN_FOREARMS = 1.43
MIDDLE_PAST_THE_WRIST = 0.32
BACKGROUND_FROM = 250
Field = NDArray[np.float64]
Mask = NDArray[np.uint8]


class View(NamedTuple):
    x: float
    y: float
    side: float
    turn: float

    @property
    def zoom(self) -> float:
        return PICTURE_PIXELS / self.side

    @property
    def wrist(self) -> int:
        return round(
            PICTURE_PIXELS / 2 + MIDDLE_PAST_THE_WRIST / PICTURE_IN_FOREARMS * PICTURE_PIXELS
        )

    def cut_from(self, image: Image.Image, ground: tuple[int, ...]) -> Image.Image:
        c, s = math.cos(math.radians(self.turn)), math.sin(math.radians(self.turn))
        k = 1 / self.zoom
        x, y = self.to_painting(0, 0)
        way = (k * c, -k * s, x, k * s, k * c, y)
        return image.transform(
            (PICTURE_PIXELS, PICTURE_PIXELS),
            Image.Transform.AFFINE,
            way,
            Image.Resampling.BICUBIC,
            fillcolor=ground,
        )

    def to_painting(self, x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(math.radians(self.turn)), math.sin(math.radians(self.turn))
        dx, dy = (x - PICTURE_PIXELS / 2) / self.zoom, (y - PICTURE_PIXELS / 2) / self.zoom
        return self.x + c * dx - s * dy, self.y + s * dx + c * dy

    def to_picture(self, x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(math.radians(self.turn)), math.sin(math.radians(self.turn))
        dx, dy = (x - self.x) * self.zoom, (y - self.y) * self.zoom
        return PICTURE_PIXELS / 2 + c * dx + s * dy, PICTURE_PIXELS / 2 - s * dx + c * dy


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
    x, y = wrist + ahead * MIDDLE_PAST_THE_WRIST * forearm
    return View(x, y, PICTURE_IN_FOREARMS * forearm, math.degrees(math.atan2(ahead[0], -ahead[1])))


def scene(person: Path, shape: Shape) -> tuple[Image.Image, Image.Image]:
    seen = view(person)
    leaning = seen._replace(turn=seen.turn + shape.lean)
    with Image.open(person / "painting.png") as painting:
        base = leaning.cut_from(painting.convert("RGB"), (255, 255, 255))

    def area(high: float) -> Image.Image:
        mask, top = Image.new("L", base.size), round(seen.wrist - (seen.wrist - 24) * high)
        mask.paste(255, (PICTURE_PIXELS // 2 - 270, top, PICTURE_PIXELS // 2 + 270, seen.wrist + 6))
        return mask.rotate(shape.lean, Image.Resampling.BICUBIC)

    base.paste((255, 255, 255), mask=area(1))
    if shape.guide:
        with Image.open(Path(__file__).parent / shape.guide) as image:
            guide = image.convert("RGBA").rotate(shape.lean, Image.Resampling.BICUBIC)
        base.paste(guide, mask=guide)
    return base, area(shape.high)


def _own_open_hand(person: Path, seen: View) -> Field:
    part = next(p for p in read(person / "out/parts.json")["parts"] if p["name"] == "hand_r")
    with Image.open(person / "painting.png") as painting:
        whole = Image.new("RGBA", painting.size)
    with Image.open(person / "out/parts/hand_r.png") as image:
        whole.paste(image.convert("RGBA"), (part["x"], part["y"]))
    return np.asarray(seen.cut_from(whole, (0, 0, 0, 0))).astype(float)


def _solid_hand(image: NDArray[np.uint8]) -> Mask:
    least = image.min(2)
    dark = (least < 236).astype(np.uint8)
    mask = np.asarray(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), np.uint8)
    count, label, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return mask
    mask = (label == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    count, label, stats, _ = cv2.connectedComponentsWithStats(1 - mask)
    for i in range(1, count):
        pale = stats[i, cv2.CC_STAT_AREA] < 4000 and least[label == i].mean() < BACKGROUND_FROM
        if pale or stats[i, cv2.CC_STAT_AREA] < 40:
            mask[label == i] = 1
    return np.asarray(cv2.erode(mask, np.ones((3, 3), np.uint8)), np.uint8) * 255


def _span(alpha: NDArray[np.generic], row: int) -> tuple[int, int] | None:
    xs = np.flatnonzero(alpha[row] > 128)
    return (int(xs[0]), int(xs[-1])) if xs.size else None


def _in_her_light(colour: Field, skin: Field, hers: Field) -> Field:
    out = np.empty_like(colour)
    for i in range(3):
        (light, top), (usual, most) = (np.percentile(s[:, i], (50, 98)) for s in (skin, hers))
        top, most = max(top, light + 1), max(usual, min(most, top * usual / light))
        above = max(most, 255 - (255 - most) / 2)
        out[..., i] = np.interp(colour[..., i], (0, light, top, 256), (0, usual, most, above))
    return out


def join_to_wrist(person: Path, shape: Shape, painted: Image.Image) -> Image.Image:
    seen = view(person)
    wrist, own = seen.wrist, _own_open_hand(person, seen)
    upright = painted.convert("RGB").rotate(
        -shape.lean, Image.Resampling.BICUBIC, fillcolor=(255, 255, 255)
    )
    new = np.asarray(upright)
    solid = _solid_hand(new)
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
    size = (PICTURE_PIXELS, PICTURE_PIXELS)
    colour = cv2.warpAffine(
        new, way, size, flags=cv2.INTER_AREA, borderValue=(255, 255, 255)
    ).astype(float)
    alpha = cv2.warpAffine(cv2.GaussianBlur(solid, (3, 3), 0), way, size).astype(float)
    colour = _in_her_light(colour, colour[alpha > 220], own[..., :3][own[..., 3] > 220])
    rows = np.arange(float(PICTURE_PIXELS))[:, None]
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
    with Image.open(order / "painting.png") as image:
        _put(person, image.convert("RGBA"), shape)


def borrow_shapes(person: Path, other: Path) -> list[str]:
    nothing = {"canvas": (1, 1), "pieces": []}
    extras = Extras.model_validate(read(other / EXTRAS, otherwise=nothing))
    seen, ready = view(other), []
    for piece in extras.pieces:
        if not piece.shape or piece.side != "r":
            continue
        upright = seen._replace(turn=-(piece.turn or 0))
        x, y = upright.to_picture(*piece.at)
        with Image.open((other / EXTRAS).with_name(f"{piece.name}.png")) as image:
            size = round(image.width * seen.zoom), round(image.height * seen.zoom)
            hand = image.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
        ground = Image.new("RGBA", (PICTURE_PIXELS, PICTURE_PIXELS), "white")
        ground.paste(hand, (round(x - size[0] / 2), round(y - size[1] / 2)), hand)
        ready.append((piece.shape, join_to_wrist(person, Shape(""), ground)))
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
    x, y = seen.to_painting((left + right) / 2, (top + bottom) / 2)
    mine, other = places["sleeve_r2"], places["sleeve_l2"]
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
