from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..build import PACKED, read
from ..extras import Piece
from . import layers
from .painting import picture
from .pieces import exchange
from .restore import Field, Mask, Pixels, cut_out

SET = "barefoot"
OUTLINE_OF_HER_RIGHT_FOOT = (
    (-1.0, -0.2), (-1.0, 0.0), (-0.86, 0.16), (-0.77, 0.32), (-0.9, 0.44), (-0.66, 0.52),
    (-1.02, 0.67), (-1.35, 0.83), (-1.28, 0.925), (-0.85, 0.97), (0.1, 0.99), (0.9, 0.98),
    (1.2, 0.94), (1.2, 0.83), (0.94, 0.68), (0.7, 0.52), (0.93, 0.41), (0.78, 0.32), (0.86, 0.16),
    (1.0, 0.0), (1.0, -0.2),
)  # fmt: skip
ROUNDER_BY = 0.05
JOINED_ABOVE_THE_SHOE = 0.3, 0.12
PAINTED_FROM_ABOVE_THE_SHOE = 0.08
CLEAN_LEG_ABOVE_THE_SHOE = 0.03
ROOM_AROUND = 0.12
SKETCH_FINENESS = 4
INK = 14, 10, 12
SIDES = "r", "l"


class Leg(NamedTuple):
    side: str
    left: int
    right: int
    shoe: int
    floor: int
    inner_edge: int

    @property
    def shoe_height(self) -> int:
        return self.floor - self.shoe

    @property
    def middle(self) -> float:
        return (self.left + self.right) / 2

    @property
    def box(self) -> tuple[int, int, int, int]:
        top = self.shoe - round((JOINED_ABOVE_THE_SHOE[0] + ROOM_AROUND) * self.shoe_height)
        size = self.floor + round(ROOM_AROUND * self.shoe_height) - top
        left = round(self.middle - size / 2)
        return left, top, left + size, top + size

    def share_of_the_foot(self) -> Field:
        first, row, last, below = self.box
        rows, across = np.arange(row, below, dtype=np.float32), np.arange(first, last)
        far, near = (self.shoe - n * self.shoe_height for n in JOINED_ABOVE_THE_SHOE)
        way = np.clip((rows - far) / (near - far), 0, 1)
        hers = across < self.inner_edge if self.side == "r" else across >= self.inner_edge
        share: Field = (way * way * (3 - 2 * way))[:, None] * hers
        return share


def legs(person: Path) -> list[Leg]:
    with Image.open(person / "painting.png") as image:
        size = image.size
    seen = layers.visible_parts(person, size, read(person / "config.json")["assemble"]["plan"])
    shoes, stockings = seen("shoes"), seen("legwear")
    halves = {"r": slice(0, size[0] // 2), "l": slice(size[0] // 2, None)}
    found = []
    for side in SIDES:
        half = halves[side]
        rows = np.flatnonzero(shoes[:, half].any(1))
        if not rows.size:
            raise ValueError(f"「{person.name}」沒有鞋子可以脫")
        shoe, floor = int(rows[0]), int(rows[-1])
        clean = shoe - max(1, round(CLEAN_LEG_ABOVE_THE_SHOE * (floor - shoe)))
        across = np.flatnonzero(stockings[clean, half]) + (half.start or 0)
        if not across.size:
            raise ValueError(f"「{person.name}」的鞋子上面看不到小腿，沒辦法接上腳")
        found.append(Leg(side, int(across[0]), int(across[-1]), shoe, floor, 0))
    between = round((found[0].right + found[1].left) / 2)
    return [leg._replace(inner_edge=between) for leg in found]


def box(person: Path) -> tuple[int, int, int, int]:
    boxes = np.array([leg.box for leg in legs(person)])
    left, top = boxes[:, :2].min(0)
    right, bottom = boxes[:, 2:].max(0)
    lower = (right - left) - (bottom - top)
    return int(left), int(top - lower), int(right), int(bottom)


def paint_over(
    person: Path, paint: Callable[[Image.Image, Image.Image], Image.Image]
) -> Image.Image:
    base = picture(person / "painting.png")
    for leg in legs(person):
        crop = base.crop(leg.box)
        sketch, area = _sketch(crop, leg)
        if leg.side == "l":
            sketch, area = (_mirrored(image) for image in (sketch, area))
        made = paint(sketch, area).convert("RGB")
        if leg.side == "l":
            made = _mirrored(made)
        blend = Image.fromarray(np.rint(leg.share_of_the_foot() * 255).astype(np.uint8))
        base.paste(Image.composite(made, crop, blend), leg.box[:2])
    return base


def _mirrored(image: Image.Image) -> Image.Image:
    return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def _sketch(crop: Image.Image, leg: Leg) -> tuple[Image.Image, Image.Image]:
    left, top = leg.box[:2]
    shape, colours = _outline(crop.size, leg), np.array(crop)
    clean = leg.shoe - top - max(1, round(CLEAN_LEG_ABOVE_THE_SHOE * leg.shoe_height))
    above = colours[clean, leg.left - left : leg.right - left + 1].astype(np.float64)
    colours[clean:] = 255
    for row in range(clean, crop.height):
        across = np.flatnonzero(shape[row])
        at = np.linspace(0, len(above) - 1, len(across))
        colours[row, across] = np.stack(
            [np.interp(at, np.arange(len(above)), above[:, i]) for i in range(3)], 1
        )
    edge = shape & (cv2.erode(shape.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
    edge[: leg.shoe - top] = False
    colours[edge] = INK
    area, margin = Image.new("L", crop.size), round(ROOM_AROUND * leg.shoe_height / 2)
    start = leg.shoe - top - round(PAINTED_FROM_ABOVE_THE_SHOE * leg.shoe_height)
    area.paste(255, (margin, start, crop.width - margin, crop.height - margin // 2))
    return Image.fromarray(colours), area


def _outline(size: tuple[int, int], leg: Leg) -> Mask:
    left, top = leg.box[:2]
    half = (leg.right - leg.left + 1) / 2
    outward = 1 if leg.side == "r" else -1
    corners = [
        (
            (leg.middle + 0.5 - left + outward * x * half) * SKETCH_FINENESS,
            (leg.shoe - top + y * leg.shoe_height) * SKETCH_FINENESS,
        )
        for x, y in OUTLINE_OF_HER_RIGHT_FOOT
    ]
    large = Image.new("L", (size[0] * SKETCH_FINENESS, size[1] * SKETCH_FINENESS))
    ImageDraw.Draw(large).polygon(corners, fill=255)
    soft = cv2.GaussianBlur(
        np.asarray(large), (0, 0), ROUNDER_BY * leg.shoe_height * SKETCH_FINENESS / 4
    )
    return np.asarray(Image.fromarray(soft).resize(size, Image.Resampling.BOX)) > 127


def wear(person: Path, order: Path, alias: str) -> None:
    with Image.open(order / "painting.png") as image:
        painting: Pixels = np.asarray(image.convert("RGB"))[..., ::-1].copy()
    slots = read(person / PACKED / "skeleton.json")["slots"]
    bones = {slot["name"]: slot["bone"] for slot in slots}
    new = []
    for leg in legs(person):
        slot = f"foot_{leg.side}"
        if slot not in bones:
            raise ValueError(f"「{person.name}」的骨架沒有分開的腳，不能脫鞋子")
        foot, (x, y) = _cut(painting, leg)
        at = x + foot.width / 2, y + foot.height / 2
        new.append(
            (Piece(name=slot, at=at, slot=slot, bone=bones[slot], over=slot, set=alias), foot)
        )
    size = painting.shape[1], painting.shape[0]
    exchange(person, size, lambda piece: not piece.shape and piece.set == alias, new)


def _cut(painting: Pixels, leg: Leg) -> tuple[Image.Image, tuple[int, int]]:
    left, top, right, bottom = leg.box
    view = painting[top:bottom, left:right]
    nothing = np.zeros(view.shape[:2], np.bool_)
    alpha, colour, _ = cut_out(view, nothing, nothing)
    alpha = alpha * leg.share_of_the_foot()
    foot = np.dstack((colour[..., ::-1], alpha * 255))
    image = Image.fromarray(np.rint(foot).clip(0, 255).astype(np.uint8))
    bounds = Image.fromarray((alpha > 0.03).astype(np.uint8) * 255).getbbox()
    if bounds is None or bounds[3] < leg.shoe - top + leg.shoe_height / 2:
        raise ValueError("這張沒有畫出腳，請換一張，或排一次同樣的工作再畫四張")
    return image.crop(bounds), (left + bounds[0], top + bounds[1])
