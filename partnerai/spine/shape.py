"""C2 · How deep the painted head is, and where each of its points goes when she turns or nods.

She stays a flat painting. Every point of it only knows how far it lies in front of the axis of the
head, and a turn moves it as if the head were solid. The depths are measured on the painting itself
(`production/depth.py`) and lie on her texture as two pictures, one for the skin and one for the
hair in front. The desktop reads the same pictures for the light. A person without them gets the
usual form of a head.

Units: the chin lies TALL below the line of the eyes. x goes to the right of the viewer and y down
from the middle between the eyes, z towards the viewer from the axis.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from .head import Array, Face, ease, smooth

Chart = NDArray[np.uint8]
Depth = Callable[[Array, Array], Array]

TALL = 311.5
AXIS = 171.5
"""The head turns about a point this far below the eyes."""
SIDE = 1440
"""The pictures show a square of this size with the axis in its middle."""
LOW, HIGH = -300, 500
"""Depths that black and white stand for in their blue channel."""
SKIN, HAIR = "shape_skin", "shape_hair"
FAR = 2600
"""From the axis to the eye of the viewer."""

EYE = 230
"""Depth of the eyes at their middle, WIDE beside the nose. They lie on a slight slope."""
WIDE, SLOPE = 136, 0.35
LIFT = {"brow": 12}
EAR = 20
NECK = 60
"""Depth of the neck in the middle. It is round, and half as wide as ROUND."""
ROUND, BENT = 130, 70
NAPE, BULGE, BACK = -66, -36, 390
"""Depth of the hair behind the neck at its sides, how much more the middle has, and half its
width."""
FOLLOW = {"neck": 0.55, "shine": 0.42}
"""Share of the turn of what does not go all the way. The shine on the hair belongs to the light."""

HEIGHTS = (0.3, 0.45, 0.6, 0.7, 0.8, 0.88, 0.94, 0.985, 1.02)
JAW = (1.05, 0.95, 0.845, 0.757, 0.565, 0.373, 0.215, 0.075, 0.0)
"""How far the outline of the near side lies from the nose after a turn by 25 degrees, between eyes
and chin. Measured on the official figures. A flat painting does not show how far back the jaw
goes, so without this she would lose it and the chin would sink into the neck."""


@dataclass(frozen=True)
class Frame:
    """Where these units lie in the world of the skeleton, which has y up."""

    middle: Array
    unit: float
    axis: Array
    down: Array

    @classmethod
    def of(cls, face: Face) -> "Frame":
        middle = face.place(np.zeros(1), np.zeros(1))[0]
        return cls(middle, face.chin * face.wide / TALL, face.axis, face.down)

    @classmethod
    def around(cls, corners: Array) -> "Frame":
        """From the upper left, upper right and lower right corner of the square."""
        a, b, c = corners[:3]
        side = float(np.hypot(*(b - a)))
        axis, down = (b - a) / side, (c - b) / side
        return cls((a + c) / 2 - down * AXIS * side / SIDE, side / SIDE, axis, down)

    def seat(self, at: Array) -> tuple[Array, Array]:
        rel = (at - self.middle) / self.unit
        return rel @ self.axis, rel @ self.down

    def place(self, x: Array, y: Array) -> Array:
        """The world position of a point. The opposite of `seat`."""
        return self.middle + self.out(x, y)

    def out(self, x: Array, y: Array) -> Array:
        """A displacement in the world."""
        return np.asarray(self.unit * (x[:, None] * self.axis + y[:, None] * self.down))


class Shape:
    def __init__(self, face: Face, skin: Depth, hair: Depth, frame: Frame) -> None:
        self.frame, self.skin, self.hair = frame, skin, hair
        self._outline = face
        self._scale = frame.unit / face.wide
        self._heights = np.arange(-1.5, 1.2, 0.02) * TALL
        self._jaw = self._corner(self._heights)

    @classmethod
    def guess(cls, face: Face) -> "Shape":
        """Without a measurement: what the heads that were measured have in common."""

        def across(x: Array, wide: Array | float) -> Array:
            return np.asarray(1 - np.clip(np.abs(x) / wide, 0, 1) ** 2)

        def skin(x: Array, y: Array) -> Array:
            t = y / TALL
            tall = (-1.2, -0.8, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0)
            middle = np.interp(t, tall, (209, 245, 262, 266, 280, 296, 308, 312, 310))
            nose = 63 * np.exp(-((x / 34) ** 2) - ((t - 0.28) / 0.14) ** 2)
            return np.asarray(middle + nose - 75 * (1 - across(x, 240)))

        def hair(x: Array, y: Array) -> Array:
            front = np.interp(y / TALL, (-1.2, -0.9, 0.0, 0.3, 1.0), (194, 250, 289, 350, 335))
            return np.asarray(80 + (front - 80) * across(x, 370))

        return cls(face, skin, hair, Frame.of(face))

    @classmethod
    def read(cls, face: Face, skin: Chart, hair: Chart, frame: Frame) -> "Shape":
        """From the blue channels of the two pictures."""
        return cls(face, _chart(skin), _chart(hair), frame)

    def depth(self, family: str, x: Array, y: Array) -> Array:
        if family in ("eyewhite", "iris", "lash", "brow"):
            return EYE - SLOPE * (np.abs(x) - WIDE) + LIFT.get(family, 0)
        if family in ("ear", "earwear"):
            return np.full(len(x), float(EAR))
        if family == "neck":
            return NECK - BENT * np.clip(np.abs(x) / ROUND, 0, 1.3) ** 2
        if family == "hair_back":
            return NAPE + BULGE * (1 - np.clip(x / BACK, -1, 1) ** 2)
        return self.hair(x, y) if family in ("hair_front", "shine", "headwear") else self.skin(x, y)

    def move(self, family: str, x: Array, y: Array, yaw: float, pitch: float) -> Array:
        """World displacement for degrees to the right of the viewer and upwards."""
        much = FOLLOW.get(family, 1.0)
        a, b = np.radians(yaw * much), np.radians(pitch * much)
        z = self.depth(family, x, y)
        # The far side keeps its measured depth, and so does everything when she nods.
        near = self.near(x, y) * np.clip(-np.sign(yaw) * x / 4, 0, 1) if family == "face" else 0.0
        down = y - AXIS
        deep = z * np.cos(b) + down * np.sin(b) * 0.35
        far = deep * np.cos(a) - x * np.sin(a)
        grow = (FAR - z) / (FAR - far)
        across = (x * np.cos(a) + (deep + near) * np.sin(a)) * grow
        low = (down * np.cos(b) - z * np.sin(b)) * grow
        return self.frame.out(across - x, low - down)

    def near(self, x: Array, y: Array) -> Array:
        """How much deeper the skin lies on the side that turns towards the viewer."""
        half = np.maximum(self._half(y), 52)
        share = ease((np.abs(x) / half - 0.12) / 0.8)
        jaw = np.interp(y, self._heights, self._jaw) * share
        beside = np.full(len(x), 50.0)  # the nose itself does not count
        middle = np.maximum(self.skin(beside, y), self.skin(-beside, y))
        fall = np.minimum(self.skin(x, y) - middle, 0) / 1.3
        eye = np.exp(-((((np.abs(x) - 140) / 95) ** 2 + ((y - 8) / 75) ** 2) ** 2))
        brow = 1.9 * fall * np.clip(-fall / 60, 0, 1.2) * (1 - eye)
        low = ease((y / TALL - 0.22) / 0.25)
        return np.asarray(brow * (1 - low) + 0.86 * jaw * low)

    def _half(self, y: Array) -> Array:
        return self._outline.rows(y * self._scale)[1] / self._scale

    def _corner(self, y: Array) -> Array:
        """How much deeper the outline itself has to lie."""
        half, turned = self._half(y), np.radians(25)
        there = EYE - (np.interp(y / TALL, HEIGHTS, JAW) * TALL - half * np.cos(turned)) / np.sin(
            turned
        )
        return smooth(np.minimum(there - self.skin(half * 0.96, y), 0), 1.2)


def _chart(picture: Chart) -> Depth:
    side = picture.shape[0]
    chart = cv2.GaussianBlur(picture.astype(np.float32), (0, 0), 1.5)
    chart = LOW + chart / 255 * (HIGH - LOW)

    def ask(x: Array, y: Array) -> Array:
        across, down = (
            ((some / SIDE + 0.5) * side - 0.5).astype(np.float32).reshape(-1, 1)
            for some in (x, y - AXIS)
        )
        found = cv2.remap(chart, across, down, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return np.asarray(found, float)[:, 0]

    return ask
