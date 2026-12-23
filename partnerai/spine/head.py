"""C2 · The shape of a head, and where its painted points go when it turns or nods.

The head is a solid that turns about the neck. The front of the face lies far from that axis and
goes a long way, the ears lie close to it and go half as far. So the face gets narrower, the skin
between the near eye and the ear opens up and the far side gathers. Only two things differ from a
real rotation. The far side never folds, because the painting has nothing to show behind it, and
the drawn outlines keep their thickness.

Units are half face widths. u runs along the line of the eyes, v down the face, z to the viewer from
the axis of the neck.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Seam = Callable[[Array], NDArray[np.float32]]

GRID = 0.02
"""Distance between two rows of an outline."""
FULL = 35
"""Degrees of a full turn."""
TALL = (-1.4, -0.4, 0.0, 0.35, 0.6, 1.0)
FRONT = (0.5, 1.2, 1.24, 1.32, 1.3, 1.16)
"""How far the middle of the face stands out. Heights are shares of the way from eyes to chin."""
EAR = 0.42
"""The same at the ears, where the side of the face begins."""
ROUND = 2.5
"""2 is a circle. More makes the face flatter in front and steeper at the sides."""
LEAST = 0.5
"""A full turn does not squeeze the far side below this. A painted eye needs some of its width."""
NOSE = 0.14
NOD = 0.7
"""A nod happens partly in the neck, so the face moves less than a turn would suggest."""
LINE = 0.06
"""Share of a half row that holds the drawn outline, which keeps its thickness."""
FRINGE = 0.14
"""The fringe hangs in front of the forehead."""
RIM = 0.05
"""Depth of the hair at its silhouette."""
CHEEK = 0.3
"""The hair is measured down to here, in half face widths below the eyes."""
CROWN = 0.35
"""Depth of the top of the head, which lies a little in front of the neck."""
FORWARD = 0.2
"""The middle of the skull lies this far in front of the axis of the neck."""
FAR = 0.4
"""The hair on the far side hangs flat, so its silhouette gives way."""
BEHIND = -0.5
"""The hair at the back of the neck."""
GATHER = 0.36
"""Like LEAST, for hair."""
FLOAT = {"brow": 0.03, "mouth": 0.03, "lash": 0.02, "iris": -0.02}
"""Facial features sit above the skin, with the iris slightly recessed."""


def _smooth(line: Array, sigma: float) -> Array:
    some = line.astype(np.float32)[:, None]
    soft = cv2.GaussianBlur(some, (1, 0), sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    return np.asarray(soft, float)[:, 0]


def ease(x: Array) -> Array:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


@dataclass(frozen=True)
class Outline:
    """Left and right edge of a shape at every height from `top` on."""

    top: float
    left: Array
    right: Array

    @classmethod
    def trace(cls, u: Array, v: Array, top: float, low: float) -> "Outline":
        rows = max(2, math.ceil((low - top) / GRID)) + 1
        row = ((v - top) / GRID).round().astype(int)
        keep = (row >= 0) & (row < rows)
        left, right = np.full(rows, np.inf), np.full(rows, -np.inf)
        np.minimum.at(left, row[keep], u[keep])
        np.maximum.at(right, row[keep], u[keep])
        seen, along = np.isfinite(left), np.arange(rows)
        left, right = (np.interp(along, along[seen], side[seen]) for side in (left, right))
        return cls(top, left, right)

    def smooth(self, sigma: float) -> "Outline":
        return Outline(self.top, _smooth(self.left, sigma), _smooth(self.right, sigma))

    def at(self, v: Array) -> tuple[Array, Array]:
        row, along = (v - self.top) / GRID, np.arange(len(self.left))
        return np.interp(row, along, self.left), np.interp(row, along, self.right)


class Face:
    """Level the eyes and measure from their midpoint in half face widths, with v down."""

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
        self.mid = _smooth((edge.left + edge.right) / 2, 3)
        # A jaw only gets narrower. Loose strands and collars must not widen it again.
        half = np.minimum.accumulate(np.clip((edge.right - edge.left) / 2, 0.08, 1))
        self.half = _smooth(half, 3)

        u, v = self.seat(face if hair is None else np.concatenate([face, hair]))
        self.crown = min(-1.0, float(v.min()))
        self.hair = Outline.trace(u, v, self.crown, float(v.max())).smooth(8)

    def seat(self, at: Array) -> tuple[Array, Array]:
        rel = (at - self.middle) / self.wide
        return rel @ self.axis - self.shift, rel @ self.down

    def place(self, u: Array, v: Array) -> Array:
        """The world position of a point on the face. The opposite of `seat`."""
        some = (u + self.shift)[:, None] * self.axis + v[:, None] * self.down
        return np.asarray(self.middle + self.wide * some)

    def rows(self, v: Array) -> tuple[Array, Array]:
        """Middle and half width of the face."""
        at, along = v / GRID, np.arange(len(self.half))
        return np.interp(at, along, self.mid), np.interp(at, along, self.half)

    def front(self, v: Array) -> Array:
        """Depth of the middle of the face."""
        return np.interp(v / self.chin, TALL, FRONT)

    def side(self, v: Array) -> Array:
        """Depth of its outline, which comes forward from the ear to the chin."""
        front, tall = self.front(v), v / self.chin
        jaw = ease((tall - 0.45) / 0.55)
        return np.minimum(EAR + (front - EAR) * jaw, front)

    def _nose(self, u: Array, v: Array) -> Array:
        return NOSE * np.exp(-((u / 0.2) ** 2) - ((v - 0.42 * self.chin) / 0.24) ** 2)

    def turn(self, u: Array, v: Array, yaw: float) -> Array:
        """How far the skin moves sideways. Beyond its outline it moves with the outline."""
        mid, half = self.rows(v)
        front, side = self.front(v), self.side(v)
        t = np.linspace(-1, 1, 161)
        deep = side[:, None] + (front - side)[:, None] * (1 - np.abs(t) ** ROUND) ** (1 / ROUND)
        across = mid[:, None] + half[:, None] * t
        moved = _turned(across, deep, yaw, LEAST, np.abs(t) > 1 - LINE)
        at = np.clip((u - mid) / half, -1, 1)
        return _pick(at, t, moved - across)

    def _roof(self, v: Array) -> Array:
        """Depth of the hair above the middle of the face. It falls off towards the crown."""
        high = np.clip(v / self.crown, 0, 1)
        front = float(self.front(np.zeros(1))[0]) + FRINGE
        return CROWN + (front - CROWN) * (1 - high**2) ** 0.8

    def _side(self, u: Array, v: Array) -> Array:
        """From -1 to 1 across the hair. Single locks below the cheeks hang from there."""
        left, right = self.hair.at(np.minimum(v, CHEEK))
        return np.clip((2 * u - left - right) / np.maximum(right - left, 0.1), -1, 1)

    def _dome(self, u: Array, v: Array) -> Array:
        """Depth of the hair in front, over the middle of the face and out to the silhouette."""
        rim = np.minimum(RIM + (CROWN - RIM) * np.clip(v / self.crown, 0, 1) ** 2, CROWN)
        return rim + (self._roof(v) - rim) * (1 - self._side(u, v) ** 2) ** 1.4

    def _hair(self, u: Array, v: Array, yaw: float) -> Array:
        """How far hair in front and beside the face moves sideways."""
        x = np.linspace(-2.6, 2.6, 209)
        at = np.broadcast_to(x, (len(v), len(x)))
        deep = self._dome(at.T, v).T
        way = _turned(at, deep, yaw, GATHER) - x
        # A skull is as deep as it is wide. So its silhouette keeps the width while all that is
        # drawn on it goes around, and behind the near ear more hair comes into view.
        side, s = self._side(at.T, v).T, math.sin(math.radians(yaw))
        much = np.where(side * yaw < 0, 1, FAR) * ease((np.abs(side) - 0.45) / 0.55)
        return _pick(np.clip(u, -2.6, 2.6), x, way + (FORWARD * s - way) * much)

    def _behind(self, u: Array, v: Array, yaw: float) -> Array:
        """The hair at the back goes the other way, and its silhouette goes with the rest."""
        side = self._side(u, v)
        left, right = self.hair.at(np.minimum(v, CHEEK))
        rim = self._hair(np.where(side < 0, left, right), v, yaw)
        return rim * side**2 + BEHIND * math.sin(math.radians(yaw)) * (1 - side**2)

    def move(self, family: str, u: Array, v: Array, yaw: float, pitch: float, seam: Array) -> Array:
        """World displacement. `seam` says how much of the hair in front holds the hair behind."""
        s = math.sin(math.radians(yaw))
        c, n = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
        if family.startswith("hair") or family == "headwear":
            across = self._hair(u, v, yaw)
            z = self._dome(u, v)
            keep = 0.5 * np.clip(z, 0, 1)
            if family == "hair_back":
                across = seam * across + (1 - seam) * self._behind(u, v, yaw)
                z = seam * z
        elif family in ("ear", "earwear"):
            # The near ear stays at the cheek. The far one slips behind it.
            mid, half = self.rows(v)
            away = u * (math.cos(math.radians(yaw)) - 1) + EAR * s
            across = np.where(u * yaw < 0, self.turn(mid + half * np.sign(u), v, yaw), away)
            z, keep = np.full(len(u), 0.3), np.full(len(u), 0.5)
        elif family == "neck":
            # Only the part below the jaw goes along, and nothing at the collar.
            much = 1 - ease((v - 0.55 * self.chin) / (0.6 * self.chin))
            across, z, keep = 0.3 * s * much, np.zeros(len(u)), np.zeros(len(u))
        else:
            over = self._nose(u, v) + FLOAT.get(family, 0)
            # The same depth across a row, because a nod must not slant the eyes.
            across, z = self.turn(u, v, yaw) + over * s, self.front(v) + over
            keep = np.full(len(u), 0.8)
            tall, side = v / self.chin, u - self.rows(v)[0]
            if n < 0:
                # The underside of the chin comes into view, so the chin stays and gets rounder.
                z = z * (1 - 0.6 * ease((tall - 0.4) / 0.6))
                jaw = ease((tall - 0.45) / 0.35) * ease((1 - tall) / 0.15)
                across = across - 0.45 * n * jaw * side
            else:
                across = across - 0.2 * n * ease(tall / 0.6) * ease((1.15 - tall) / 0.3) * side
        down = NOD * z * n + (v - 0.3) * (c - 1) * keep
        return np.asarray(self.wide * (across[:, None] * self.axis + down[:, None] * self.down))


def _turned(
    across: Array, deep: Array, yaw: float, least: float, stiff: NDArray[np.bool_] | None = None
) -> Array:
    """Where the points of a cross section go. `across` rises evenly along the last axis."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    some = across * c + deep * s
    step = np.diff(across, axis=-1)
    floor = 1 - (1 - least) * min(abs(s) / math.sin(math.radians(FULL)), 1)
    grow = np.clip(np.diff(some, axis=-1) / step, floor, 3)
    if stiff is not None:
        grow = np.where(stiff[1:] & stiff[:-1], 1, grow)
    middle = some.shape[-1] // 2
    way = np.concatenate([np.zeros((len(some), 1)), np.cumsum(grow * step, axis=-1)], axis=-1)
    return np.asarray(some[:, [middle]] + way - way[:, [middle]])


def _pick(at: Array, spots: Array, rows: Array) -> Array:
    """One value from every row, between two evenly spaced spots."""
    k = (at - spots[0]) / (spots[1] - spots[0])
    low = np.clip(k.astype(int), 0, len(spots) - 2)
    row, part = np.arange(len(at)), k - low
    return np.asarray(rows[row, low] * (1 - part) + rows[row, low + 1] * part)
