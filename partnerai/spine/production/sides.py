from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from ..closeup import SHINE
from ..head import Face
from ..shape import AXIS_BELOW_EYES, HAIR, SKIN, SQUARE_SIDE, Frame, Shape
from . import depth
from .depth import Art, Field, Picture

FINER = 2
WHITE = 255
GRID = 4
STEPS_TO_FIND_THE_ORIGIN = 25
MOST_POINTS_AT_ONCE = 30000
STRETCHED_FROM = 1.22
BESIDE_THE_MIDDLE = 40
SOFT_RIM = 7
LARGEST_LOCK = 60
STRONGER_LINES = 1.15
BRIGHTEST_LOCK, WARMEST_LOCK = 6, 1.5
BLUE_LOCKS_BELOW_EYES = 40
FAINTEST_BLUE, DEEPEST_BLUE = -4, -24
VIOLET_IN_THE_BLUE = 0.6


@dataclass(frozen=True)
class Side:
    seen: Picture
    mask: Picture
    hair: Field


class TurnedHead:
    def __init__(self, layers: Mapping[str, Art], charts: Mapping[str, Picture]) -> None:
        self._layers = layers
        x, y, side = depth.chart_square(layers)
        self._unit = side / SQUARE_SIDE
        self._eyes = x, y - AXIS_BELOW_EYES * self._unit
        frame = Frame(np.array(self._eyes), self._unit, np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        eyes = [_points(layers[f"iris_{side}"][1]).mean(0) for side in "rl"]
        face = Face(eyes, _points(layers["face"][1]), _points(layers["hair_front"][1]))
        self._shape = Shape.measured(face, charts[SKIN][..., 0], charts[HAIR][..., 0], frame)

    def side(self, yaw: float, painting: Field) -> Side:
        size = painting.shape[0]
        head = np.maximum(self._layers["hair_front"][1], self._layers["face"][1]) > 0.03
        around = cv2.dilate(head.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        seen = np.where(around[..., None], np.float32(WHITE), painting)
        for name, (colour, alpha) in self._layers.items():
            if name == SHINE:
                continue
            origin = self._origin(_family(name), yaw, size)
            mine = _sampled(alpha, origin)[..., None]
            seen = seen * (1 - mine) + _sampled(colour, origin) * mine
        origin = self._origin("hair_front", yaw, size)
        hair = _sampled(self._layers["hair_front"][1], origin)
        shown = np.rint(np.clip(seen, 0, 255)).astype(np.uint8)
        return Side(shown, self._stretched(yaw, origin, hair), hair)

    def at_rest(self, yaw: float, side: Side, painted: Picture) -> Picture:
        size = painted.shape[0]
        colour = self._new_locks_in_the_old_colours(side, painted)
        shown = side.mask / np.float32(255) * _soft(_eroded(side.hair > 0.9, 7), 3)
        rest = _grid(size * FINER, 1 / FINER, 0.5 / FINER - 0.5)
        turned = rest + _sampled(self._ways("hair_front", yaw, size), rest)
        own = cv2.resize(
            self._layers["hair_front"][1], None, fx=FINER, fy=FINER, interpolation=cv2.INTER_CUBIC
        )
        near = (rest[..., 0] - self._eyes[0]) * yaw < 0
        alpha = np.clip(_sampled(shown, turned) * own * near, 0, 1) * 255
        made = np.clip(np.dstack([_sampled(colour, turned), alpha]), 0, 255)
        return np.asarray(np.rint(made), np.uint8)

    def _new_locks_in_the_old_colours(self, side: Side, painted: Picture) -> Field:
        inside = (side.hair > 0.9).astype(np.float32)
        old, new = _lab(side.seen), _lab(painted)
        calm = _soft_within(old, inside, LARGEST_LOCK)
        more = (new - _soft_within(new, inside, LARGEST_LOCK)) * STRONGER_LINES
        light, green_red, blue_yellow = cv2.split(more)
        light = np.where(light > 0, BRIGHTEST_LOCK * np.tanh(light / BRIGHTEST_LOCK), light)
        rows = (np.arange(len(light), dtype=np.float32)[:, None] - self._eyes[1]) / self._unit
        low = np.clip(rows / BLUE_LOCKS_BELOW_EYES, 0, 1)
        blue = np.maximum(blue_yellow, FAINTEST_BLUE + (DEEPEST_BLUE - FAINTEST_BLUE) * low)
        red = np.minimum(green_red, WARMEST_LOCK)
        red = np.where(blue < FAINTEST_BLUE, -VIOLET_IN_THE_BLUE * blue, red)
        odd = _soft(cv2.dilate(_skin_or_sky(new).astype(np.uint8), np.ones((9, 9))), 4)[..., None]
        locks = np.dstack([light, red, np.minimum(blue, WARMEST_LOCK)])
        return _paint(calm + locks * (1 - odd) + (old - calm) * odd)

    def _stretched(self, yaw: float, origin: Field, hair: Field) -> Picture:
        step = np.gradient(origin[..., 0], axis=1)
        across = (np.arange(hair.shape[1]) - self._eyes[0]) * -np.sign(yaw)
        wide = (hair > 0.5) & (step < 1 / STRETCHED_FROM)
        wide &= across > BESIDE_THE_MIDDLE * self._unit
        whole = cv2.morphologyEx(wide.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25)))
        return np.rint(_soft(whole * (hair > 0.3) * 255.0, SOFT_RIM)).astype(np.uint8)

    def _ways(self, family: str, yaw: float, size: int) -> Field:
        step = 2 * GRID
        at = _grid(size // step + 2, step)
        some = at.reshape(-1, 2).astype(float)
        way = np.concatenate(
            [
                self._shape.move(family, *self._shape.frame.seat(part), yaw, 0)
                for part in np.array_split(some, len(some) // MOST_POINTS_AT_ONCE + 1)
            ]
        )
        return _sampled(way.reshape(at.shape), _grid(size, 1 / step))

    def _origin(self, family: str, yaw: float, size: int) -> Field:
        ways, goal = self._ways(family, yaw, size), _grid(size // GRID + 1, GRID)
        at = goal
        for _ in range(STEPS_TO_FIND_THE_ORIGIN):
            at = ((at + goal - _sampled(ways, at)) / 2).astype(np.float32)
        return _sampled(at, _grid(size, 1 / GRID))


def oddness(side: Side, painted: Picture) -> float:
    inside = side.mask > 128
    return float(_skin_or_sky(_lab(painted))[inside].mean())


def least_odd(side: Side, tries: Sequence[Picture]) -> Picture:
    return min(tries, key=lambda painted: oddness(side, painted))


def _family(part: str) -> str:
    return part if part.startswith("hair") else part.split("_")[0]


def _points(alpha: Field) -> NDArray[np.float64]:
    return np.argwhere(alpha > 0.5)[:, ::-1].astype(float)


def _grid(count: int, step: float = 1, start: float = 0) -> Field:
    line = np.arange(count, dtype=np.float32) * np.float32(step) + np.float32(start)
    return np.dstack(np.meshgrid(line, line))


def _sampled(some: NDArray[np.floating[Any]], at: Field) -> Field:
    return cast(Field, cv2.remap(
        some.astype(np.float32), at[..., 0], at[..., 1], cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ))  # fmt: skip


def _soft(some: NDArray[np.generic], sigma: float) -> Field:
    return cast(Field, cv2.GaussianBlur(some.astype(np.float32), (0, 0), sigma))


def _soft_within(some: Field, inside: Field, sigma: float) -> Field:
    share = _soft(inside, sigma) + np.float32(1e-3)
    return _soft(some * inside[..., None], sigma) / share[..., None]


def _eroded(mask: NDArray[np.bool_], by: int) -> Picture:
    return cast(Picture, cv2.erode(mask.astype(np.uint8), np.ones((by, by), np.uint8)))


def _lab(picture: Picture) -> Field:
    return cast(Field, cv2.cvtColor(picture.astype(np.float32) / 255, cv2.COLOR_BGR2LAB))


def _paint(lab: Field) -> Field:
    return cast(Field, np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR), 0, 1) * 255)


def _skin_or_sky(lab: Field) -> NDArray[np.bool_]:
    light, green_red, blue_yellow = cv2.split(lab)
    skin = (light > 40) & (green_red > 3) & (blue_yellow > 3)
    return np.asarray(skin | (light > 75))
