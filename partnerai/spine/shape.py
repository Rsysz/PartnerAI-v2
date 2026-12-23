from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from .head import Array, Face, ease, smooth

Chart = NDArray[np.uint8]
Depth = Callable[[Array, Array], Array]

EYES_TO_CHIN = 311.5
AXIS_BELOW_EYES = 171.5
SQUARE_SIDE = 1440
DEPTH_OF_BLACK, DEPTH_OF_WHITE = -300, 500
SKIN, HAIR = "shape_skin", "shape_hair"
VIEWER_DISTANCE = 2600

EYE_DEPTH = 230
EYE_BESIDE_NOSE, EYE_SLOPE = 136, 0.35
LIES_AHEAD_BY = {"brow": 12}
EAR_DEPTH = 20
NECK_DEPTH = 60
NECK_ROUNDS_OVER, NECK_ROUNDS_BY = 130, 70
BACK_HAIR_DEPTH, BACK_HAIR_BULGE, BACK_HAIR_HALF_WIDTH = -66, -36, 390
BACK_HAIR_MEETS_THE_FRONT = 250, 360
SHARE_OF_THE_TURN = {"neck": 0.55, "shine": 0.42}

JAW_HEIGHTS = (0.3, 0.45, 0.6, 0.7, 0.8, 0.88, 0.94, 0.985, 1.02)
JAW_AFTER_25_DEGREES = (1.05, 0.95, 0.845, 0.757, 0.565, 0.373, 0.215, 0.075, 0.0)


@dataclass(frozen=True)
class Frame:
    middle: Array
    unit: float
    axis: Array
    down: Array

    @classmethod
    def of(cls, face: Face) -> "Frame":
        middle = face.place(np.zeros(1), np.zeros(1))[0]
        return cls(middle, face.chin * face.wide / EYES_TO_CHIN, face.axis, face.down)

    @classmethod
    def around(cls, corners: Array) -> "Frame":
        a, b, c = corners[:3]
        side = float(np.hypot(*(b - a)))
        axis, down = (b - a) / side, (c - b) / side
        return cls(
            (a + c) / 2 - down * AXIS_BELOW_EYES * side / SQUARE_SIDE,
            side / SQUARE_SIDE,
            axis,
            down,
        )

    def seat(self, at: Array) -> tuple[Array, Array]:
        rel = (at - self.middle) / self.unit
        return rel @ self.axis, rel @ self.down

    def place(self, x: Array, y: Array) -> Array:
        return self.middle + self.displacement(x, y)

    def displacement(self, x: Array, y: Array) -> Array:
        return np.asarray(self.unit * (x[:, None] * self.axis + y[:, None] * self.down))


class Shape:
    def __init__(self, face: Face, skin: Depth, hair: Depth, frame: Frame) -> None:
        self.frame, self.skin, self.hair = frame, skin, hair
        self._outline = face
        self._scale = frame.unit / face.wide
        self._heights = np.arange(-1.5, 1.2, 0.02) * EYES_TO_CHIN
        self._jaw = self._jaw_corner(self._heights)

    @classmethod
    def without_measurement(cls, face: Face) -> "Shape":
        def across(x: Array, wide: Array | float) -> Array:
            return np.asarray(1 - np.clip(np.abs(x) / wide, 0, 1) ** 2)

        def skin(x: Array, y: Array) -> Array:
            t = y / EYES_TO_CHIN
            tall = (-1.2, -0.8, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0)
            middle = np.interp(t, tall, (209, 245, 262, 266, 280, 296, 308, 312, 310))
            nose = 63 * np.exp(-((x / 34) ** 2) - ((t - 0.28) / 0.14) ** 2)
            return np.asarray(middle + nose - 75 * (1 - across(x, 240)))

        def hair(x: Array, y: Array) -> Array:
            front = np.interp(
                y / EYES_TO_CHIN, (-1.2, -0.9, 0.0, 0.3, 1.0), (194, 250, 289, 350, 335)
            )
            return np.asarray(80 + (front - 80) * across(x, 370))

        return cls(face, skin, hair, Frame.of(face))

    @classmethod
    def measured(cls, face: Face, skin: Chart, hair: Chart, frame: Frame) -> "Shape":
        return cls(face, _chart(skin), _chart(hair), frame)

    def depth(self, family: str, x: Array, y: Array) -> Array:
        if family in ("eyewhite", "iris", "lash", "brow"):
            return (
                EYE_DEPTH - EYE_SLOPE * (np.abs(x) - EYE_BESIDE_NOSE) + LIES_AHEAD_BY.get(family, 0)
            )
        if family in ("ear", "earwear"):
            return np.full(len(x), float(EAR_DEPTH))
        if family == "neck":
            return NECK_DEPTH - NECK_ROUNDS_BY * np.clip(np.abs(x) / NECK_ROUNDS_OVER, 0, 1.3) ** 2
        if family == "hair_back":
            return self._back_hair(x, y)
        return self.hair(x, y) if family in ("hair_front", "shine", "headwear") else self.skin(x, y)

    def _back_hair(self, x: Array, y: Array) -> Array:
        behind = BACK_HAIR_DEPTH + BACK_HAIR_BULGE * (
            1 - np.clip(x / BACK_HAIR_HALF_WIDTH, -1, 1) ** 2
        )
        inner, rim = BACK_HAIR_MEETS_THE_FRONT
        return behind + (self.hair(x, y) - behind) * ease((np.abs(x) - inner) / (rim - inner))

    def move(self, family: str, x: Array, y: Array, yaw: float, pitch: float) -> Array:
        much = SHARE_OF_THE_TURN.get(family, 1.0)
        a, b = np.radians(yaw * much), np.radians(pitch * much)
        z = self.depth(family, x, y)
        near = (
            self.nearer_side_depth(x, y) * np.clip(-np.sign(yaw) * x / 4, 0, 1)
            if family == "face"
            else 0.0
        )
        down = y - AXIS_BELOW_EYES
        deep = z * np.cos(b) + down * np.sin(b) * 0.35
        far = deep * np.cos(a) - x * np.sin(a)
        grow = (VIEWER_DISTANCE - z) / (VIEWER_DISTANCE - far)
        across = (x * np.cos(a) + (deep + near) * np.sin(a)) * grow
        low = (down * np.cos(b) - z * np.sin(b)) * grow
        return self.frame.displacement(across - x, low - down)

    def nearer_side_depth(self, x: Array, y: Array) -> Array:
        half = np.maximum(self._half_width(y), 52)
        share = ease((np.abs(x) / half - 0.12) / 0.8)
        jaw = np.interp(y, self._heights, self._jaw) * share
        beside = np.full(len(x), 50.0)
        middle = np.maximum(self.skin(beside, y), self.skin(-beside, y))
        fall = np.minimum(self.skin(x, y) - middle, 0) / 1.3
        eye = np.exp(-((((np.abs(x) - 140) / 95) ** 2 + ((y - 8) / 75) ** 2) ** 2))
        brow = 1.9 * fall * np.clip(-fall / 60, 0, 1.2) * (1 - eye)
        low = ease((y / EYES_TO_CHIN - 0.22) / 0.25)
        return np.asarray(brow * (1 - low) + 0.86 * jaw * low)

    def _half_width(self, y: Array) -> Array:
        return self._outline.middle_and_half_width(y * self._scale)[1] / self._scale

    def _jaw_corner(self, y: Array) -> Array:
        half, turned = self._half_width(y), np.radians(25)
        there = EYE_DEPTH - (
            np.interp(y / EYES_TO_CHIN, JAW_HEIGHTS, JAW_AFTER_25_DEGREES) * EYES_TO_CHIN
            - half * np.cos(turned)
        ) / np.sin(turned)
        return smooth(np.minimum(there - self.skin(half * 0.96, y), 0), 1.2)


def _chart(picture: Chart) -> Depth:
    side = picture.shape[0]
    chart = cv2.GaussianBlur(picture.astype(np.float32), (0, 0), 1.5)
    chart = DEPTH_OF_BLACK + chart / 255 * (DEPTH_OF_WHITE - DEPTH_OF_BLACK)

    def ask(x: Array, y: Array) -> Array:
        across, down = (
            ((some / SQUARE_SIDE + 0.5) * side - 0.5).astype(np.float32).reshape(-1, 1)
            for some in (x, y - AXIS_BELOW_EYES)
        )
        found = cv2.remap(chart, across, down, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return np.asarray(found, float)[:, 0]

    return ask
