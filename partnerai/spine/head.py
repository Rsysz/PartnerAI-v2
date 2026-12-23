import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

ROW = 0.02
DRAWN_LINE_SHARE = 0.06
HAIR_MEASURED_DOWN_TO = 0.3


def smooth(line: Array, sigma: float) -> Array:
    some = line.astype(np.float32)[:, None]
    soft = cv2.GaussianBlur(some, (1, 0), sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    return np.asarray(soft, float)[:, 0]


def ease(x: Array) -> Array:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


@dataclass(frozen=True)
class Outline:
    top: float
    left: Array
    right: Array

    @classmethod
    def trace(cls, u: Array, v: Array, top: float, low: float) -> "Outline":
        rows = max(2, math.ceil((low - top) / ROW)) + 1
        row = ((v - top) / ROW).round().astype(int)
        keep = (row >= 0) & (row < rows)
        left, right = np.full(rows, np.inf), np.full(rows, -np.inf)
        np.minimum.at(left, row[keep], u[keep])
        np.maximum.at(right, row[keep], u[keep])
        seen, along = np.isfinite(left), np.arange(rows)
        left, right = (np.interp(along, along[seen], side[seen]) for side in (left, right))
        return cls(top, left, right)

    def smooth(self, sigma: float) -> "Outline":
        return Outline(self.top, smooth(self.left, sigma), smooth(self.right, sigma))

    def at(self, v: Array) -> tuple[Array, Array]:
        row, along = (v - self.top) / ROW, np.arange(len(self.left))
        return np.interp(row, along, self.left), np.interp(row, along, self.right)


class Face:
    def __init__(self, eyes: list[Array], face: Array, hair: Array | None = None) -> None:
        right, left = eyes
        self.middle = (right + left) / 2
        self.axis: Array = (left - right) / np.hypot(*(left - right))
        self.down: Array = np.array([self.axis[1], -self.axis[0]])
        rel = face - self.middle
        across, down = rel @ self.axis, rel @ self.down
        level = np.abs(down) < 0.25 * np.hypot(*(left - right))
        self.wide = float(np.ptp(across[level]) / 2)
        self.shift = float((across[level].min() + across[level].max()) / 2 / self.wide)
        self.chin = float(down.max() / self.wide)

        edge = Outline.trace(*self.seat(face), 0, self.chin)
        self.mid = smooth((edge.left + edge.right) / 2, 3)
        half = np.minimum.accumulate(np.clip((edge.right - edge.left) / 2, 0.08, 1))
        self.half = smooth(half, 3)

        u, v = self.seat(face if hair is None else np.concatenate([face, hair]))
        crown = min(-1.0, float(v.min()))
        self.hair = Outline.trace(u, v, crown, float(v.max())).smooth(8)

    def seat(self, at: Array) -> tuple[Array, Array]:
        rel = (at - self.middle) / self.wide
        return rel @ self.axis - self.shift, rel @ self.down

    def place(self, u: Array, v: Array) -> Array:
        some = (u + self.shift)[:, None] * self.axis + v[:, None] * self.down
        return np.asarray(self.middle + self.wide * some)

    def middle_and_half_width(self, v: Array) -> tuple[Array, Array]:
        at, along = v / ROW, np.arange(len(self.half))
        return np.interp(at, along, self.mid), np.interp(at, along, self.half)
