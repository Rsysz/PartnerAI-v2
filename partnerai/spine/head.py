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
CHEEKS = (0.42, 0.5, 0.6, 0.62, 0.68, 1.16)
"""The same for the outline on the far side, at the heights of TALL. It runs over the brow, the
cheekbone and the corner of the mouth, which lie further in front than the ear, to the chin."""
CORNER = 0.16
"""The same at the corner of the jaw. It lies behind the ear, so on the near side the jaw runs from
there to the chin in a long slope, and the chin stands out."""
SLIM = 0.5
"""Width that a full turn leaves of the far eye. The skin around it gets narrower than that."""
INSIDE = 0.02
"""Room between the far eye and the outline of the cheek on a full turn."""
LINE = 0.06
"""Share of a half row that holds the drawn outline. The mesh gives it a strip of its own."""
NOSE = 0.14
NOD = 0.7
"""A nod happens partly in the neck, so the face moves less than a turn would suggest."""
FRINGE = 0.14
"""The fringe hangs in front of the forehead."""
RIM = 0.05
"""Depth of the hair at its silhouette."""
CHEEK = 0.3
"""The hair is measured down to here, in half face widths below the eyes."""
CROWN = 0.35
"""Depth of the top of the head, which lies a little in front of the neck."""
OCCIPUT = 0.34
"""The middle of all the hair lies this far behind the axis of the neck, so its silhouette goes
against the turn."""
TOP = 0.05
"""The same at the crown."""
BEHIND = -0.5
"""The hair at the back of the neck."""
HIDE = 0.4
"""How far a turn draws the far ear in behind the cheek."""
CLEAR = 0.05
"""On a full turn the lock on the far side leaves this much room beside the cheek."""
TEMPLE = (-0.75, -0.25)
"""Between these heights the locks beside the face part from the fringe."""
EYES = ("eyewhite", "iris", "lash", "brow")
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

    def __init__(
        self,
        eyes: list[Array],
        face: Array,
        hair: Array | None = None,
        front: Array | None = None,
    ) -> None:
        right, left = eyes
        self.middle = (right + left) / 2
        self.axis: Array = (left - right) / np.hypot(*(left - right))
        self.down: Array = np.array([self.axis[1], -self.axis[0]])
        rel = face - self.middle
        across, down = rel @ self.axis, rel @ self.down
        level = np.abs(down) < 0.25 * np.hypot(*(left - right))
        self.wide = float(np.ptp(across[level]) / 2)
        self.apart = float(np.hypot(*(left - right)) / 2 / self.wide)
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
        self.locks = self._locks(*self.seat(front)) if front is not None else None

    def _locks(self, u: Array, v: Array) -> tuple[float, float] | None:
        """Inner edges of the hair that hangs in front of the cheeks, left and right."""
        beside = (v > 0.05) & (v < 0.45) & (np.abs(u) > 0.6) & (np.abs(u) < 1.2)
        row, side = (v[beside] / GRID).astype(int), np.abs(u[beside])
        found = []
        for some in (u[beside] < 0, u[beside] > 0):
            inner = [side[some & (row == k)].min() for k in np.unique(row[some])]
            if len(inner) < 10:
                return None
            found.append(float(np.median(inner)))
        return -found[0], found[1]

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

    def side(self, v: Array, near: bool) -> Array:
        """Depth of its outline, which comes forward from the ear to the chin."""
        front, tall = self.front(v), v / self.chin
        if not near:
            return np.minimum(np.interp(tall, TALL, CHEEKS), front)
        ear = EAR + (CORNER - EAR) * ease((tall - 0.1) / 0.4)
        return np.minimum(ear + (front - ear) * ease((tall - 0.5) / 0.5), front)

    def _nose(self, u: Array, v: Array) -> Array:
        return NOSE * np.exp(-((u / 0.2) ** 2) - ((v - 0.42 * self.chin) / 0.24) ** 2)

    def turn(self, u: Array, v: Array, yaw: float) -> Array:
        """How far the skin moves sideways. Beyond its outline it moves with the outline.

        The middle and both outlines go where a solid head takes them. In between, the far side
        gathers towards its outline and the near side opens, and neither ever folds.
        """
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        mid, half = self.rows(v)
        ends = [mid * c + side * half * c + self.side(v, side * s <= 0) * s for side in (-1, 1)]
        at = np.clip(u, mid - half, mid + half)
        return _bend(at, mid, half, mid * c + self.front(v) * s, ends, yaw, 4) - at

    def eye(self, u: Array, yaw: float) -> Array:
        """How far an eye and its brow move sideways. They keep their shape and only get narrower.

        The far eye lies on the bend of the head, right beside the outline of the cheek.
        """
        much = min(abs(math.sin(math.radians(yaw)) / math.sin(math.radians(FULL))), 1)
        out = np.zeros(len(u))
        for side in (-1, 1):
            some = u * side > 0
            level = np.zeros(1)
            if side * yaw > 0:
                corner = side * (self.rows(level)[1] - INSIDE)
                live = corner + self.turn(corner, level, yaw)
                out[some] = live + (u[some] - corner) * (1 - (1 - SLIM) * much) - u[some]
            else:
                out[some] = self.turn(np.full(1, self.apart * side), level, yaw)
        return out

    def _roof(self, v: Array) -> Array:
        """Depth of the hair above the middle of the face. It is round up to the crown, where front
        and back meet and everything moves as one."""
        high = np.clip(v / self.crown, 0, 1)
        front = float(self.front(np.zeros(1))[0]) + FRINGE
        return (front + TOP) * (1 - high**2) ** 0.5 - TOP

    def _side(self, u: Array, v: Array) -> Array:
        """From -1 to 1 across the hair. Single locks below the cheeks hang from there."""
        left, right = self.hair.at(np.minimum(v, CHEEK))
        return np.clip((2 * u - left - right) / np.maximum(right - left, 0.1), -1, 1)

    def _dome(self, u: Array, v: Array) -> Array:
        """The same for a nod, over the middle of the face and out to the silhouette. The crown
        does not go up and down like the back of the head, or a bow would stretch its parting."""
        high = np.clip(v / self.crown, 0, 1)
        front = float(self.front(np.zeros(1))[0]) + FRINGE
        roof = CROWN + (front - CROWN) * (1 - high**2) ** 0.8
        rim = np.minimum(RIM + (CROWN - RIM) * high**2, CROWN)
        return rim + (roof - rim) * (1 - self._side(u, v) ** 2) ** 1.4

    def _cap(self, u: Array, v: Array, yaw: float) -> Array:
        """How far hair in front and beside the face moves sideways.

        A head is longer than it is wide, and most of its hair hangs behind the axis. So while the
        front goes round, the silhouette goes the other way: it closes in on the far cheek, and on
        the near side the back of the head comes into view.
        """
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        left, right = self.hair.at(np.minimum(v, CHEEK))
        mid, half = (left + right) / 2, np.maximum((right - left) / 2, 0.05)
        high = np.clip(v / self.crown, 0, 1)
        back = (OCCIPUT + (TOP - OCCIPUT) * high**2) * s
        ends = [left - back, right - back]
        # Loose locks outside of the silhouette go with it.
        at = np.clip(u, left, right)
        return _bend(at, mid, half, mid * c + self._roof(v) * s, ends, yaw, 2.2) - at

    def _hair(self, u: Array, v: Array, yaw: float) -> Array:
        """The same with the locks beside the face, which make room for the outline of the cheek.

        From the front they cover it. The near one goes on doing so. The far one ends up behind
        the cheek, or the face would be cut off in a straight line and lose its shape.
        """
        moved = self._cap(u, v, yaw)
        if self.locks is None or not yaw:
            return moved
        much = min(abs(math.sin(math.radians(yaw)) / math.sin(math.radians(FULL))), 1)
        level = np.clip(v, 0, CHEEK)
        mid, half = self.rows(level)
        for side, inner, rim in zip((-1, 1), self.locks, self.hair.at(level), strict=True):
            cheek = mid + half * side
            rest = (inner - cheek) * side
            gap = rest + (CLEAR - rest) * much if side * yaw > 0 else rest
            live = cheek + self.turn(cheek, level, yaw) + gap * side
            push = live - inner - self._cap(np.full(len(v), inner), v, yaw)
            end = rim + self._cap(rim, v, yaw)
            t = (u - inner) / np.where(np.abs(rim - inner) < 0.05, 0.05 * side, rim - inner)
            lock = np.where(t > 1, moved, live + (end - live) * t - u)
            there = np.where(t > 0, lock, moved + push * _towards(u, inner))
            moved = np.where(u * side > 0, moved + (there - moved) * _parted(v), moved)
        return moved

    def _nodding(self, u: Array, v: Array, n: float) -> Array:
        """How far a nod moves the locks sideways. The face goes up behind them, and the narrower
        part of it that arrives beside them would leave a gap."""
        out = np.zeros(len(u))
        if self.locks is None:
            return out
        level = np.clip(v, 0, CHEEK)
        push = self.rows(level - NOD * self.front(level) * n)[1] - self.rows(level)[1]
        for side, inner, rim in zip((-1, 1), self.locks, self.hair.at(level), strict=True):
            t = np.clip(
                (u - inner) / np.where(rim * side > inner * side + 0.05, rim - inner, 0.05 * side),
                0,
                1,
            )
            some = push * side * np.where(t > 0, 1 - t, _towards(u, inner))
            out = np.where(u * side > 0, some, out)
        return out * _parted(v)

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
            across = self._hair(u, v, yaw) + self._nodding(u, v, n)
            z = self._dome(u, v)
            keep = 0.5 * np.clip(z, 0, 1)
            if family == "hair_back":
                across = seam * across + (1 - seam) * self._behind(u, v, yaw)
                z = seam * z
        elif family in ("ear", "earwear"):
            # The near ear stays at the cheek. The far one slips behind it.
            mid, half = self.rows(v)
            away = u * (math.cos(math.radians(yaw)) - 1) + EAR * s
            hidden = self.turn(mid + half * np.sign(u), v, yaw) - HIDE * s
            across = np.where(u * yaw > 0, hidden, away)
            z, keep = np.full(len(u), 0.3), np.full(len(u), 0.5)
        elif family == "neck":
            # Only the part below the jaw goes along, and nothing at the collar.
            much = 1 - ease((v - 0.55 * self.chin) / (0.6 * self.chin))
            across, z, keep = 0.3 * s * much, np.zeros(len(u)), np.zeros(len(u))
        else:
            over = self._nose(u, v) + FLOAT.get(family, 0)
            # The same depth across a row, because a nod must not slant the eyes.
            way = self.eye(u, yaw) if family in EYES else self.turn(u, v, yaw)
            across, z = way + over * s, self.front(v) + over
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


def _parted(v: Array) -> Array:
    """0 where the hair is one piece, and 1 where the locks beside the face hang free."""
    return ease((v - TEMPLE[0]) / (TEMPLE[1] - TEMPLE[0]))


def _towards(u: Array, inner: float) -> Array:
    """How much the fringe goes with the inner edge of the lock beside it."""
    return ease((u * np.sign(inner) - 0.3) / (abs(inner) - 0.3))


def _bend(
    at: Array, mid: Array, half: Array, middle: Array, ends: list[Array], yaw: float, late: float
) -> Array:
    """Where the points of a row go whose middle and ends are known. In between, the far side
    gathers towards its end and the near side opens, and neither ever folds. A higher `late` opens
    it closer to the end and leaves the drawing in the middle alone."""
    t = np.clip((at - mid) / half, -1, 1)
    share = np.maximum(np.where(t < 0, middle - ends[0], ends[1] - middle) / half, 0.12)
    c, t, side = math.cos(math.radians(yaw)), np.abs(t), np.sign(t)
    gather = 1 - (1 - t) ** np.maximum(c / share, 1)
    steep = np.minimum(c / share, 1)
    spread = steep * t + (1 - steep) * t**late
    return np.asarray(middle + side * np.where(share < c, gather, spread) * share * half)
