"""C2 · How her eyes close.

The upper lashes come down as one line, the lower lid rises a little to meet them, and white and
iris end up behind the lashes. The line they meet on is almost straight. If it follows the lower
lid instead, a closed eye looks hollow. The crease above lies on the lid and not on its edge. It
goes its own shorter way and gets flatter, as on the official figures.

Units are those of `shape.py`, with y down.
"""

import numpy as np

from .head import Array, ease
from .mesh import Mesh, Sheet
from .shape import Frame

STEP = 2
"""The lines are measured in columns of this width."""
OUTER, INNER = 0.6, 0.42
"""Height of both corners of the closed eye, as shares of the way from the upper lid down."""
SAG = 6
"""How far its middle hangs below its corners."""
CORNER = 46
"""Beside the white the lids come to rest within this distance."""
THIN = 0.36
"""The band of lashes loses this share of its thickness, measured over its lower THICK."""
THICK = 20
CREASE = (34, 0.62, 9)
"""The crease comes to rest near this height above the closed line, takes this share of its way
there, and lies this much lower in all."""
GAP = (10, 34)
"""Between these distances above the edge of the lashes, bare skin parts them from the crease."""
JOIN = (12, 38)
"""Within this distance of the outer end of the white, crease and lashes become one again."""
COVER = 9
"""White and iris reach this far behind the lashes."""
UNDER = 6.5
CELL = 3
"""Of the mesh of the lashes, in rig units."""


class Eye:
    def __init__(self, frame: Frame, white: Sheet, lash: Sheet) -> None:
        self.frame = frame
        (x, y), (lx, ly) = (frame.seat(sheet.points()) for sheet in (white, lash))
        first = int(np.floor(x.min() / STEP))
        columns = np.floor(x / STEP).astype(int) - first
        size = int(columns.max()) + 1
        top, low = np.full(size, np.inf), np.full(size, -np.inf)
        np.minimum.at(top, columns, y)
        np.maximum.at(low, columns, y)
        seen, middle = np.isfinite(top), np.full(size, -np.inf)
        middle[seen] = (top[seen] + low[seen]) / 2
        edge, at = np.full(size, -np.inf), np.floor(lx / STEP).astype(int) - first
        keep = (at >= 0) & (at < size)
        keep[keep] = ly[keep] <= middle[at[keep]] + 3
        np.maximum.at(edge, at[keep], ly[keep])
        self.x: Array = (np.arange(size, dtype=np.float64) + first + 0.5) * STEP
        self.edge = curve(np.where(np.isfinite(edge), edge, top))
        self.low = np.maximum(curve(low), self.edge)
        ends, side = [0, -1], np.abs(self.x[[0, -1]])
        part = np.where(side == side.max(), OUTER, INNER)
        corner = self.edge[ends] + part * (self.low - self.edge)[ends]
        along = np.linspace(-1, 1, size)
        line = np.interp(along, [-1, 1], corner) + SAG * (1 - along**2)
        self.shut: Array = np.clip(line, self.edge, self.low)
        self._outer = float(side.max())
        self._gap = self._bare(lash)

    def _bare(self, lash: Sheet) -> float:
        """How far above the edge of the lashes there is least of them."""
        far = np.arange(*GAP)
        inside = np.abs(self.x) < self._outer - JOIN[1]
        x, edge = self.x[inside], self.edge[inside]
        drawn = [lash.share(self.frame.place(x, edge - some)) for some in far]
        least = far[np.array(drawn) <= min(drawn) + 0.02]
        return float(np.median(least))

    def _lines(self, x: Array) -> tuple[Array, Array, Array, Array]:
        """Edge of the upper lashes, lower lid, line on which both meet, distance beside the eye."""
        edge, low, shut = (np.interp(x, self.x, line) for line in (self.edge, self.low, self.shut))
        return edge, low, shut, np.maximum(self.x[0] - x, x - self.x[-1])

    def lay(self, mesh: Mesh) -> Array:
        """Lay the mesh of the lashes along the lid, with a cut below the crease. Returns how much
        each point belongs to the crease."""
        frame = self.frame
        x, y = frame.seat(mesh.at)
        cell = CELL / frame.unit
        across = np.linspace(x.min(), x.max(), max(2, round(np.ptp(x) / cell)) + 1)
        cut = np.clip(self._lines(across)[0] - self._gap, y.min() + 1, y.max() - 1)
        above = max(1, round(float(cut.mean() - y.min()) / cell))
        below = max(2, round(float(y.max() - cut.mean()) / cell))
        rows = [y.min() + (cut - y.min()) * k / above for k in range(above + 1)]
        rows += [cut + (y.max() - cut) * k / below for k in range(below + 1)]
        at = np.stack([frame.place(across, row) for row in rows])
        mesh.lay(at, cut=above)
        on = ease((self._outer - JOIN[0] - np.abs(across)) / (JOIN[1] - JOIN[0]))
        return np.concatenate([np.tile(on, above + 1), np.zeros((below + 1) * len(across))])

    def lashes(self, at: Array, crease: Array, much: float) -> Array:
        """World displacement as the lids close from 0 to 1."""
        x, y = self.frame.seat(at)
        edge, low, shut, beside = self._lines(x)
        still = 1 - ease(beside / CORNER)
        fall, rise = (shut - edge) * still * much, (low - shut) * still * much
        lower = np.clip((y - edge) / np.maximum(low - edge, 1), 0, 1)
        band = fall + np.minimum(edge - y, THICK) * THIN * still * much
        high, share, all_ = CREASE
        fold = ((shut - high - y) * share + all_) * much
        down = np.where(y <= edge, band + (fold - band) * crease, fall * (1 - lower) - rise * lower)
        return self.frame.out(0 * x, down)

    def ball(self, at: Array, much: float) -> Array:
        """The same for white and iris. What the lids cover gathers behind their edges."""
        x, y = self.frame.seat(at)
        edge, low, shut, beside = self._lines(x)
        still = 1 - ease(beside / (CORNER / 2))
        roof = edge - COVER
        lid = roof + (COVER - 2 + (shut - edge) * still) * much
        floor = low + (shut - UNDER - low) * much
        shut_now, meet = lid > floor, (lid + floor) / 2
        seen = np.where(shut_now, meet, np.clip(y, lid, np.maximum(lid, floor)))
        beyond = np.minimum(y - roof, 0) + np.maximum(y - low, 0)
        return self.frame.out(0 * x, seen + beyond * (1 - much) - y)


def curve(line: Array) -> Array:
    """The simple curve that a lid follows. Single lashes stick out of it."""
    x = np.linspace(-1, 1, len(line))
    known = np.isfinite(line)
    if known.sum() < 8:
        return np.full(len(line), line[known].mean() if known.any() else 0.0)
    for _ in range(3):
        fit = np.polyval(np.polyfit(x[known], line[known], 3), x)
        off = np.abs(line - fit, where=np.isfinite(line), out=np.full(len(line), np.inf))
        known = off <= max(3.0, 2 * float(np.median(off[np.isfinite(off)])))
    return np.asarray(fit)
