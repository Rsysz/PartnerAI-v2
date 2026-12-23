"""C2 · Meshes and their pictures, in the coordinates of the skeleton."""

import math
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .head import CHEEK, LINE, Face
from .weights import Document, Placed

Array = NDArray[np.float64]
Mask = NDArray[np.uint8]
Triangle = tuple[int, int, int]
Weights = dict[int, float]
Coarse = Callable[[Array, Array], NDArray[np.bool_]]
"""Which edges need another point, given the places of their ends."""

EDGE = 4  # Rig units beyond the outline of the face that still belong to it.


def turning(angle: float) -> Array:
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[c, -s], [s, c]])


def xy(place: Placed) -> tuple[float, float]:
    return place.x, place.y


def _edges(t: Triangle) -> Iterator[tuple[int, int]]:
    return zip(t, t[1:] + t[:1], strict=True)


def _cells(rows: int, columns: int) -> list[Triangle]:
    """Two triangles for every cell of a grid."""
    wide = columns + 1
    return [
        t
        for row in range(rows)
        for k in range(row * wide, row * wide + columns)
        for t in ((k, k + 1, k + wide + 1), (k, k + wide + 1, k + wide))
    ]


class Mesh:
    """An attachment in world coordinates (y up), with UVs, triangles and bone weights."""

    def __init__(self, item: Document, bone: int, places: list[Placed]) -> None:
        self.triangles: list[Triangle]
        self.weights: list[Weights]
        self.item, self.bone, self.places = item, bone, places
        if item.get("type", "region") == "region":
            w, h = item["width"], item["height"]
            corner = np.array(
                [[-w / 2, h / 2], [w / 2, h / 2], [w / 2, -h / 2], [-w / 2, -h / 2]]
            ) * [item.get("scaleX", 1), item.get("scaleY", 1)]
            middle = [item.get("x", 0), item.get("y", 0)]
            local = corner @ turning(item.get("rotation", 0)).T + middle
            self.uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
            self.triangles = [(0, 1, 2), (0, 2, 3)]
            self.weights = [{bone: 1.0}] * 4
            self.at = self.out(bone, local)
            return
        self.uvs = np.array(item["uvs"], float).reshape(-1, 2)
        self.triangles = [tuple(t) for t in np.array(item["triangles"]).reshape(-1, 3).tolist()]
        data = item["vertices"]
        if len(data) == len(item["uvs"]):
            self.weights = [{bone: 1.0}] * len(self.uvs)
            self.at = self.out(bone, np.array(data, float).reshape(-1, 2))
            return
        self.weights, at, i = [], [], 0
        while i < len(data):
            some = [data[k : k + 4] for k in range(i + 1, i + 1 + 4 * int(data[i]), 4)]
            self.weights.append({int(b): w for b, _, _, w in some})
            at.append(sum(w * self.out(int(b), np.array([x, y])) for b, x, y, w in some))
            i += 1 + 4 * int(data[i])
        self.at = np.array(at)

    def out(self, bone: int, local: Array) -> Array:
        place = self.places[bone]
        return local @ turning(place.degrees).T + [place.x, place.y]

    def grid(self, cell: float) -> None:
        """Divide a region into cells."""
        w, h = self.item["width"], self.item["height"]
        nx, ny = max(1, round(w / cell)), max(1, round(h / cell))
        u, v = (
            a.ravel() for a in np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1))
        )
        a, b, _, d = self.at
        self.at = a + u[:, None] * (b - a) + v[:, None] * (d - a)
        self.uvs, self.weights = np.stack([u, v], 1), [self.weights[0]] * len(u)
        self.triangles = _cells(ny, nx)

    def follow(self, face: Face, cell: float) -> None:
        """Lay the columns along the outline of the face, so that its line stays smooth."""
        wide, edge = face.wide, EDGE / face.wide
        _, v = face.seat(self.at)
        low = face.chin + edge
        rows = np.linspace(v.min(), low, max(2, round((low - v.min()) * wide / cell)) + 1)
        inner = np.linspace(-1 + LINE, 1 - LINE, max(2, round(2 * wide / cell)) + 1)
        t = np.r_[-1, -1, inner, 1, 1]
        out = np.r_[-edge, np.zeros(len(t) - 2), edge]
        mid, half = (some[:, None] for some in face.rows(rows))
        self._lay(face, rows, mid + t * half + out)

    def drape(self, face: Face, cell: float) -> None:
        """The same along the outline of the hair, or the crown gets waves when she turns."""
        u, v = face.seat(self.at)
        rows = np.linspace(v.min(), v.max(), max(2, round(np.ptp(v) * face.wide / cell)) + 1)
        left, right = face.hair.at(np.minimum(rows, CHEEK))
        t = np.linspace(0, 1, max(2, round(float((right - left).max()) * face.wide / cell)) + 1)
        across = left[:, None] + t * (right - left)[:, None]
        # Loose locks hang outside of it, up to the edges of the picture.
        edges = np.minimum(u.min(), left), np.maximum(u.max(), right)
        self._lay(face, rows, np.c_[edges[0], across, edges[1]])

    def _lay(self, face: Face, rows: Array, across: Array) -> None:
        """A grid with these columns in every row."""
        at = face.place(across.ravel(), np.repeat(rows, across.shape[1]))
        self.lay(at.reshape(*across.shape, 2))

    def lay(self, grid: Array, cut: int | None = None) -> None:
        """Rows and columns of world positions, on the same picture. Below the row `cut` the mesh
        is parted. The next row lies at the same place and may go another way."""
        high, wide = grid.shape[:2]
        at = grid.reshape(-1, 2)
        flat, *_ = np.linalg.lstsq(np.c_[self.at, np.ones(len(self.at))], self.uvs, rcond=None)
        back, *_ = np.linalg.lstsq(np.c_[self.uvs, np.ones(len(self.uvs))], self.at, rcond=None)
        self.uvs = np.clip(np.c_[at, np.ones(len(at))] @ flat, 0, 1)
        self.at = np.c_[self.uvs, np.ones(len(at))] @ back
        self.weights = [self.weights[0]] * len(at)
        cells = _cells(high - 1, wide - 1)
        self.triangles = [t for t in cells if cut is None or min(t) // wide != cut]

    def split(self, longest: float, coarse: Coarse | None = None) -> None:
        """Bisect long edges, and those that are too `coarse`. Averaging both ends preserves the
        setup pose."""
        at, uvs, weights = list(self.at), list(self.uvs), list(self.weights)
        for _ in range(4):
            edges = sorted({(min(e), max(e)) for t in self.triangles for e in _edges(t)})
            ends = np.array(at)[np.array(edges)]
            cut = np.hypot(*(ends[:, 0] - ends[:, 1]).T) > longest
            if coarse:
                cut |= coarse(ends[:, 0], ends[:, 1])
            middle: dict[tuple[int, int], int] = {}
            for a, b in (edges[i] for i in np.flatnonzero(cut)):
                middle[a, b] = len(at)
                at.append((at[a] + at[b]) / 2)
                uvs.append((uvs[a] + uvs[b]) / 2)
                left, right = weights[a], weights[b]
                weights.append(
                    {k: (left.get(k, 0) + right.get(k, 0)) / 2 for k in {**left, **right}}
                )
            if not middle:
                break
            made: list[Triangle] = []
            for t in self.triangles:
                cut = [middle.get((min(a, b), max(a, b))) for a, b in _edges(t)]
                (a, b, c), (ab, bc, ca) = t, cut
                if ab is not None and bc is not None and ca is not None:
                    made += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
                elif cut.count(None) == 3:
                    made.append(t)
                else:
                    ring = [p for pair in zip(t, cut, strict=True) for p in pair if p is not None]
                    # Fan out from a midpoint to avoid flat triangles.
                    start = ring.index(next(p for p in cut if p is not None))
                    ring = ring[start:] + ring[:start]
                    made += [(ring[0], ring[k], ring[k + 1]) for k in range(1, len(ring) - 1)]
            self.triangles = made
        self.at, self.uvs, self.weights = np.array(at), np.array(uvs), weights

    def json(self) -> Document:
        """Convert back to a Spine mesh."""
        item = {k: v for k, v in self.item.items() if k in ("path", "color", "width", "height")}
        local = {
            b: (self.at - xy(self.places[b])) @ turning(self.places[b].degrees)
            for b in {b for some in self.weights for b in some}
        }
        rows: list[float | np.float64]
        if all(list(some) == [self.bone] for some in self.weights):
            rows = list(local[self.bone].ravel())
        else:
            rows = []
            for i, some in enumerate(self.weights):
                rows.append(len(some))
                for b, w in some.items():
                    rows.extend((b, *local[b][i], w))
        return {
            "type": "mesh",
            **item,
            "uvs": [round(float(v), 5) for v in self.uvs.ravel()],
            "triangles": [int(i) for t in self.triangles for i in t],
            "vertices": [v if isinstance(v, int) else round(float(v), 5) for v in rows],
            "hull": len(np.unique(self.rim())),
        }

    def rim(self) -> list[tuple[int, int]]:
        """Only one triangle uses each boundary edge."""
        seen: dict[tuple[int, int], int] = {}
        for t in self.triangles:
            for a, b in _edges(t):
                key = min(a, b), max(a, b)
                seen[key] = seen.get(key, 0) + 1
        return [key for key, count in seen.items() if count == 1]

    def near(self, z: Array) -> None:
        """Draw nearer triangles last so they cover farther ones where the mesh overlaps itself."""
        self.triangles.sort(key=lambda t: z[list(t)].sum())

    def deform(self, move: Array) -> Array:
        """Convert world displacements to local displacements for each influencing bone."""
        if all(list(some) == [self.bone] for some in self.weights):
            return move @ turning(self.places[self.bone].degrees)
        turned = {
            b: move @ turning(self.places[b].degrees)
            for b in {b for some in self.weights for b in some}
        }
        return np.array([turned[b][i] for i, some in enumerate(self.weights) for b in some])


class Sheet:
    """An atlas region whose coverage can be queried in world coordinates."""

    def __init__(self, picture: Mask, mesh: Mesh) -> None:
        h, w = picture.shape
        # Other pictures may be packed into the gaps of this one.
        own = np.zeros((h, w), np.uint8)
        for t in mesh.triangles:
            cv2.fillConvexPoly(own, (mesh.uvs[list(t)] * [w, h] - 0.5).round().astype(np.int32), 1)
        self.solid = (picture > 128) & (own > 0)
        self.map: Array
        self.back: Array
        self.map, *_ = np.linalg.lstsq(
            np.c_[mesh.at, np.ones(len(mesh.at))], mesh.uvs * [w, h] - 0.5, rcond=None
        )
        self.back, *_ = np.linalg.lstsq(
            np.c_[mesh.uvs * [w, h] - 0.5, np.ones(len(mesh.uvs))], mesh.at, rcond=None
        )

    def share(self, at: Array) -> float:
        """How many of these world positions are opaque."""
        x, y = (np.c_[at, np.ones(len(at))] @ self.map).round().astype(int).T
        high, wide = self.solid.shape
        inside = (x >= 0) & (x < wide) & (y >= 0) & (y < high)
        return float(self.solid[y[inside], x[inside]].sum() / max(len(at), 1))

    def points(self) -> Array:
        """World positions of opaque pixels."""
        ys, xs = np.nonzero(self.solid)
        pixels: Array = np.c_[xs, ys, np.ones(len(xs))]
        return pixels @ self.back


def pictures(atlas: str, picture: Path, channel: str = "A") -> dict[str, Mask]:
    """One channel of each region. The atlas has one page."""
    with Image.open(picture) as image:
        page = np.asarray(image.convert("RGBA").getchannel(channel))
    found: dict[str, dict[str, list[str]]] = {}
    name = ""
    for line in atlas.strip().splitlines()[1:]:
        if ":" not in line:
            name = line.strip()
            found[name] = {}
        elif name:
            key, value = line.split(":", 1)
            found[name][key.strip()] = [part.strip() for part in value.split(",")]
    cut = {}
    for name, some in found.items():
        x, y, w, h = map(int, some["bounds"])
        turned = some.get("rotate", ["0"])[0] in ("90", "true")
        art = page[y : y + (w if turned else h), x : x + (h if turned else w)]
        art = np.rot90(art, -1) if turned else art
        left, low, wide, high = map(int, some.get("offsets", [0, 0, w, h]))
        whole = np.zeros((high, wide), np.uint8)
        whole[high - low - h : high - low, left : left + w] = art
        cut[name] = whole
    return cut
