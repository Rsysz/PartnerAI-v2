import numpy as np

from .head import Array, ease
from .mesh import Mesh, Sheet
from .shape import Frame

STEP = 2
OUTER, INNER = 0.6, 0.42
SAG = 6
CORNER = 46
THIN = 0.36
THICK = 20
CREASE = (34, 0.62, 9)
GAP = (10, 34)
JOIN = (12, 38)
COVER = 9
UNDER = 6.5
CELL = 3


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
        far = np.arange(*GAP)
        inside = np.abs(self.x) < self._outer - JOIN[1]
        x, edge = self.x[inside], self.edge[inside]
        drawn = [lash.share(self.frame.place(x, edge - some)) for some in far]
        least = far[np.array(drawn) <= min(drawn) + 0.02]
        return float(np.median(least))

    def _lines(self, x: Array) -> tuple[Array, Array, Array, Array]:
        edge, low, shut = (np.interp(x, self.x, line) for line in (self.edge, self.low, self.shut))
        return edge, low, shut, np.maximum(self.x[0] - x, x - self.x[-1])

    def lay(self, mesh: Mesh) -> Array:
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
    x = np.linspace(-1, 1, len(line))
    known = np.isfinite(line)
    if known.sum() < 8:
        return np.full(len(line), line[known].mean() if known.any() else 0.0)
    for _ in range(3):
        fit = np.polyval(np.polyfit(x[known], line[known], 3), x)
        off = np.abs(line - fit, where=np.isfinite(line), out=np.full(len(line), np.inf))
        known = off <= max(3.0, 2 * float(np.median(off[np.isfinite(off)])))
    return np.asarray(fit)
