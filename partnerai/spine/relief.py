"""C2 · Give flat artwork depth with Spine 4.3 slider constraints.

The face centre projects beyond the sides and the chest beyond the waist. Moving those
points farther makes the drawing appear to turn. A coat sits a little farther forward
than the top beneath it so the two shift apart. Subdivide rigid head rectangles and
sparse meshes first so they can bend.

Everything lives in the skeleton and works in any 4.3 player. Move head_aim to turn
or nod, body_aim to twist or lean, gaze_aim to look around and lids_aim down to blink
by lowering the upper lids instead of squashing the eyes.
"""

import math
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .weights import Document, Placed, _place

Array = NDArray[np.float64]
Mask = NDArray[np.uint8]
Profile = NDArray[np.float32]
Triangle = tuple[int, int, int]
Weights = dict[int, float]
Part = tuple[str, str]
Motion = Callable[[Array, Array, float], tuple[Array, Array]]

ANGLES = {
    "head_x": (-30, 30),
    "head_y": (-24, 28),
    "body_x": (-20, 20),
    "body_y": (-9, 42),
    "gaze_x": (-0.055, 0.055),
    "gaze_y": (-0.03, 0.03),
    "lids": (0, 1),
}
"""Degrees, except gaze in half face widths and lids as a fraction closed."""
AIM = 100  # Distance from the origin at full travel.
KEYS = 8  # Fewer linear intervals make a turn look jerky.
CELL = 24  # Head grid in rig units, roughly source pixels.
FINE = 45  # Bisect longer body edges.
TINY = 5  # Eye grid.
FAR = 8000  # Camera distance. The head grows a little as a bow brings it closer.
SKULL = 0.8
"""Head offset in front of the neck in half face widths. It drops well below the shoulders."""
HEAD = (
    "hair_back", "ear", "face", "eyewhite", "mouth", "iris", "lash", "brow", "hair_front",
    "headwear", "earwear",
)  # fmt: skip
TORSO = ("neck", "topwear", "bottomwear", "upperarm")
"""Includes layers such as coat_topwear. Only the shoulder follows the torso on an upper arm."""
EYES = ("eyewhite", "iris", "lash")
FLOAT = {"brow": 0.03, "mouth": 0.03, "lash": 0.02, "iris": -0.02}
"""Facial features sit above the skin, with the iris slightly recessed."""


def _turn(angle: float) -> Array:
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[c, -s], [s, c]])


def _xy(place: Placed) -> tuple[float, float]:
    return place.x, place.y


def _edges(t: Triangle) -> Iterator[tuple[int, int]]:
    return zip(t, t[1:] + t[:1], strict=True)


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
            local = corner @ _turn(item.get("rotation", 0)).T + [item.get("x", 0), item.get("y", 0)]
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
        return local @ _turn(place.degrees).T + [place.x, place.y]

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
        self.triangles = [
            t
            for r in range(ny)
            for c in range(nx)
            for k in [r * (nx + 1) + c]
            for t in ((k, k + 1, k + nx + 2), (k, k + nx + 2, k + nx + 1))
        ]

    def split(self, longest: float) -> None:
        """Bisect long edges. Averaging both ends preserves the setup pose."""
        at, uvs, weights = list(self.at), list(self.uvs), list(self.weights)
        for _ in range(4):
            middle: dict[tuple[int, int], int] = {}
            for t in self.triangles:
                for a, b in _edges(t):
                    key = min(a, b), max(a, b)
                    if key not in middle and np.hypot(*(at[a] - at[b])) > longest:
                        middle[key] = len(at)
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
            b: (self.at - _xy(self.places[b])) @ _turn(self.places[b].degrees)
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
            return move @ _turn(self.places[self.bone].degrees)
        turned = {
            b: move @ _turn(self.places[b].degrees)
            for b in {b for some in self.weights for b in some}
        }
        return np.array([turned[b][i] for i, some in enumerate(self.weights) for b in some])


class Sheet:
    """An atlas region whose coverage can be queried in world coordinates."""

    def __init__(self, picture: Mask, mesh: Mesh) -> None:
        self.solid = picture > 128
        h, w = self.solid.shape
        self.map: Array
        self.back: Array
        self.map, *_ = np.linalg.lstsq(
            np.c_[mesh.at, np.ones(len(mesh.at))], mesh.uvs * [w, h] - 0.5, rcond=None
        )
        self.back, *_ = np.linalg.lstsq(
            np.c_[mesh.uvs * [w, h] - 0.5, np.ones(len(mesh.uvs))], mesh.at, rcond=None
        )

    def points(self) -> Array:
        """World positions of opaque pixels."""
        ys, xs = np.nonzero(self.solid)
        pixels: Array = np.c_[xs, ys, np.ones(len(xs))]
        return pixels @ self.back


def pictures(atlas: str, picture: Path) -> dict[str, Mask]:
    """Alpha channel of each region. The atlas has one page."""
    with Image.open(picture) as image:
        page = np.asarray(image.convert("RGBA").getchannel("A"))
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


class Face:
    """Level the eyes and measure from their midpoint in half face widths, with v down."""

    def __init__(self, eyes: list[Array], face: Array) -> None:
        right, left = eyes
        self.middle = (right + left) / 2
        self.axis: Array = (left - right) / np.hypot(*(left - right))
        self.down: Array = np.array([self.axis[1], -self.axis[0]])
        rel = face - self.middle
        level = np.abs(rel @ self.down) < 0.25 * np.hypot(*(left - right))
        self.wide: np.float64 = np.ptp((rel @ self.axis)[level]) / 2
        self.shift = (
            float(np.mean([(rel @ self.axis)[level].min(), (rel @ self.axis)[level].max()]))
            / self.wide
        )
        self.chin = float((rel @ self.down).max() / self.wide)

    def seat(self, at: Array) -> tuple[Array, Array]:
        rel = (at - self.middle) / self.wide
        return rel @ self.axis - self.shift, rel @ self.down

    def dome(self, u: Array, v: Array) -> Array:
        """Depth peaks at the centre, reaches zero at the rim and extends farther at the chin."""
        across = 1 - (u / 1.35) ** 2
        down = (v + 0.25) / np.where(v > -0.25, 1.05 + 0.95 * self.chin, 1.45)
        return 0.95 * np.clip(across - down**2, 0, 1)

    def skin(self, u: Array, v: Array) -> Array:
        nose = 0.16 * np.exp(-((u / 0.2) ** 2) - ((v - 0.42 * self.chin) / 0.24) ** 2)
        return self.dome(u, v) - 0.12 + nose

    def move(self, u: Array, v: Array, z: Array, yaw: float, pitch: float) -> Array:
        """Keep the outline from shrinking inward. There is no art for the newly exposed side."""
        keep = 0.5 * np.clip(z, 0, 1)
        across = z * math.sin(math.radians(yaw)) + u * (math.cos(math.radians(yaw)) - 1) * keep
        down = (
            z * math.sin(math.radians(pitch))
            + (v - 0.15) * (math.cos(math.radians(pitch)) - 1) * keep
        )
        return self.wide * (across[:, None] * self.axis + down[:, None] * self.down)


class Body:
    """An elliptical torso with extra depth at the chest."""

    def __init__(
        self, hip: Array, chest: Array, apexes: list[Array], radius: float, outline: Array
    ) -> None:
        self.hip, self.chest, self.apexes, self.radius = hip, chest, apexes, radius
        self.rows, self.half = self.sides(outline)

    def sides(self, at: Array) -> tuple[int, Profile]:
        """Smooth the half width from the body centreline across neighbouring heights."""

        low, high = int(at[:, 1].min()), int(at[:, 1].max()) + 1
        half = np.zeros(high - low, np.float32)
        np.maximum.at(
            half,
            (at[:, 1] - low).astype(int).clip(0, len(half) - 1),
            np.abs(at[:, 0] - self.hip[0]),
        )
        smooth = cv2.GaussianBlur(
            cv2.erode(cv2.dilate(half[:, None], np.ones((41, 1))), np.ones((41, 1))),
            (1, 0),
            14,
            sigmaY=14,
            borderType=cv2.BORDER_REPLICATE,
        )
        return low, np.maximum(cast(Profile, smooth)[:, 0], 20)

    def depth(self, at: Array, rows: int, half: Profile, lift: float = 0.0) -> Array:
        """Distance from the torso axis, using the garment's own outline."""

        def wide(low: int, some: Profile) -> Array:
            return np.interp(at[:, 1], low + np.arange(len(some)), some)

        side: Array = np.clip(np.abs(at[:, 0] - self.hip[0]) / wide(rows, half), 0, 1)
        deep = 0.6 * wide(self.rows, self.half) * (1 - side**2)
        for apex in self.apexes:
            far = ((at - apex) ** 2).sum(1) / (0.75 * self.radius) ** 2
            deep = deep + 0.35 * self.radius * np.exp(-far)
        return deep + lift * (1 - side**4)

    def twist(self, at: Array, z: Array, yaw: float) -> tuple[Array, Array]:
        """Turn less below the waist and fully above the chest. The nearer arm grows."""
        rise = np.clip((at[:, 1] - self.hip[1]) / (self.chest[1] - self.hip[1]), 0, 1)
        turn = np.radians(yaw) * (0.3 + 0.7 * rise * rise * (3 - 2 * rise))
        move = np.zeros_like(at)
        side = at[:, 0] - self.hip[0]
        move[:, 0] = z * np.sin(turn) + 0.6 * side * (np.cos(turn) - 1)
        return move, 1 - side * np.sin(turn) / 2000

    def bend(self, at: Array, z: Array, pitch: float) -> tuple[Array, Array]:
        """Bend at the hip. Higher points drop farther and grow as they approach the camera."""
        # Zero pitch would give 0/0.
        soft, a = 90.0, math.radians(pitch) or 1e-6
        s = np.maximum(at[:, 1] - self.hip[1], 0)
        # Bend gradually at the waist and keep the rest straight.
        k = np.minimum(s, soft)
        angle = a * k / soft
        up = soft / a * np.sin(angle) + (s - k) * math.cos(a)
        out = soft / a * (1 - np.cos(angle)) + (s - k) * math.sin(a)
        up, out = up - z * np.sin(angle), out + z * (np.cos(angle) - 1)
        grow = FAR / (FAR - out)
        move = np.zeros_like(at)
        move[:, 0] = (at[:, 0] - self.hip[0]) * (grow - 1)
        move[:, 1] = up * grow - s
        return move, grow


class Eye:
    """The upper lashes stop at the lower edge of the white. Tuck the covered iris and white
    under them. Units follow the rig and v points down.
    """

    BAND = 4  # Half the thickness of the lash line.

    def __init__(self, face: Face, white: Sheet, lash: Sheet) -> None:
        self.face = face
        (x, v), (lx, lv) = (self.seat(sheet.points()) for sheet in (white, lash))
        self.left = int(np.floor(x.min()))
        size, cols = int(np.ceil(np.ptp(x))) + 1, (x - self.left).round().astype(int)
        top, low = np.full(size, np.inf), np.full(size, -np.inf)
        np.minimum.at(top, cols, v)
        np.maximum.at(low, cols, v)
        seen, middle = np.isfinite(top), np.full(size, -np.inf)
        middle[seen] = (top[seen] + low[seen]) / 2
        edge, at = np.full(size, -np.inf), (lx - self.left).round().astype(int)
        keep = (at >= 0) & (at < size)
        keep[keep] = lv[keep] <= middle[at[keep]] + 2
        # Lowest upper lash pixel above the eye's midline.
        np.maximum.at(edge, at[keep], lv[keep])
        seen, along = np.isfinite(edge), np.arange(size)
        edge = np.interp(along, along[seen], edge[seen]) if seen.any() else top
        fall = np.clip(low - edge, 0, None) * np.clip(
            np.minimum(along, along[::-1]) / 6 + 0.2, 0, 1
        )

        def soft(line: Array) -> Profile:
            blurred = cv2.GaussianBlur(
                line.astype(np.float32)[:, None],
                (1, 0),
                2.5,
                sigmaY=2.5,
                borderType=cv2.BORDER_REPLICATE,
            )
            return cast(Profile, blurred)[:, 0]

        self.edge, self.fall = soft(edge), soft(fall)

    def seat(self, at: Array) -> tuple[Array, Array]:
        u, v = self.face.seat(at)
        return u * self.face.wide, v * self.face.wide

    def close(self, at: Array, much: float, lash: bool) -> Array:
        """World displacement as the upper lid closes from zero to one."""
        x, v = self.seat(at)
        spot = np.arange(len(self.edge)) + self.left
        edge = np.interp(x, spot, self.edge)
        fall = np.interp(x, spot, self.fall, left=0, right=0)
        # Move the upper lashes fully, higher creases less and lower lashes not at all.
        down: Array
        if lash:
            part = np.where(
                v <= edge,
                np.clip(1 - (edge - v - 3 * self.BAND) / 14, 0, 1),
                np.clip(1 - (v - edge) / np.maximum(fall, 1), 0, 1),
            )
            down = fall * much * part
        else:
            down = np.maximum(v, edge - self.BAND + fall * much) - np.maximum(v, edge - self.BAND)
        return down[:, None] * self.face.down


def _angles(name: str) -> list[tuple[float, float]]:
    """Time and angle with the setup pose at the middle key."""
    low, high = ANGLES[name]
    half = KEYS // 2
    return [
        (round(0.5 + 0.5 * k / half, 4), (high if k > 0 else -low) * k / half)
        for k in range(-half, half + 1)
    ]


def _family(slot: str, names: tuple[str, ...]) -> str | None:
    return next(
        (
            name
            for name in names
            if slot == name or slot.startswith(f"{name}_") or slot.endswith(f"_{name}")
        ),
        None,
    )


def _meshes(
    skin: Document,
    slots: dict[str, Document],
    index: dict[str, int],
    places: list[Placed],
    art: dict[str, Mask],
) -> tuple[dict[Part, Mesh], dict[Part, Sheet]]:
    """Map the artwork before subdividing the underlying mesh."""
    meshes: dict[Part, Mesh] = {}
    sheets: dict[Part, Sheet] = {}
    for slot, some in skin.items():
        head, torso = _family(slot, HEAD), _family(slot, TORSO)
        if not head and not torso:
            continue
        for name, item in some.items():
            mesh = Mesh(item, index[slots[slot]["bone"]], places)
            sheets[slot, name] = Sheet(art[item.get("path", name)], mesh)
            if item.get("type", "region") == "region":
                mesh.grid(TINY if head in EYES else CELL if head else FINE)
            else:
                mesh.split(CELL * 1.5 if head else FINE)
            meshes[slot, name] = mesh
    return meshes, sheets


def has_face(skeleton: Document) -> bool:
    """Depth and gestures need a head, eyes and a body to work with."""
    names = {bone["name"] for bone in skeleton["bones"]}
    slots = {slot["name"] for slot in skeleton.get("slots", [])}
    return {"head", "chest", "hip", "eye_r", "eye_l"} <= names and {"face", "topwear"} <= slots


def relief(skeleton: Document, art: dict[str, Mask], bust: Document | None = None) -> None:
    """Add depth controls and replace head regions in place, on a rig with a face."""
    names = [bone["name"] for bone in skeleton["bones"]]
    index = {name: i for i, name in enumerate(names)}
    slots = {slot["name"]: slot for slot in skeleton.get("slots", [])}
    places = _place(skeleton["bones"])
    skin = next(s for s in skeleton["skins"] if s["name"] == "default")["attachments"]
    meshes, sheets = _meshes(skin, slots, index, places, art)

    def base(slot: str) -> Part:
        return slot, slots[slot]["attachment"]

    face = Face(
        [np.array(_xy(places[index[f"eye_{side}"]])) for side in "rl"],
        sheets[base("face")].points(),
    )
    outline = np.concatenate(
        [sheets[base(slot)].points() for slot in ("topwear", "bottomwear") if slot in slots]
    )
    hip, chest = (np.array(_xy(places[index[name]])) for name in ("hip", "chest"))
    apexes = [np.array(_xy(places[index[name]])) for name in ("boob_r", "boob_l") if name in index]
    body = Body(hip, chest, apexes, (bust or {}).get("radius", 0) or 1, outline)

    front = sheets[base("hair_front")] if "hair_front" in slots else None
    edge = _contact(front, sheets, base("hair_back")) if front and "hair_back" in slots else None
    joints = Joints(skeleton["bones"], places, {"head": SKULL * face.wide})
    eyes = _eyes(face, sheets)
    order = list(slots)
    clips: dict[str, Document] = {
        name: {"bones": {}, "attachments": {"default": {}}} for name in ANGLES
    }
    for (slot, name), mesh in meshes.items():
        family = _family(slot, HEAD)
        if family:
            u, v = face.seat(mesh.at)
            z = (
                face.dome(u, v)
                if family.startswith("hair") or family == "headwear"
                else face.skin(u, v) + FLOAT.get(family, 0)
            )
            if family == "earwear":  # it hangs from the ear and keeps its form
                z = np.full(len(z), z[mesh.at[:, 1].argmax()])
            # The seam follows the front hair. The back of the head moves the opposite way.
            if family == "hair_back":
                near = np.exp(-edge(mesh.at) / 40) if edge else 0
                z = z * near - 0.35 * (1 - near)
            moves = {
                "head_x": partial(_head, face, u, v, z, 1, 0),
                "head_y": partial(_head, face, u, v, z, 0, 1),
            }
        else:
            sides = body.sides(sheets[slot, name].points())
            lift = 8.0 * (order.index(slot) > order.index("topwear"))
            z = body.depth(mesh.at, *sides, lift=lift)
            much: float | Array = 1
            if _family(slot, ("upperarm",)):
                z, much = np.zeros(len(z)), _cap(mesh.at, np.array(_xy(places[mesh.bone])))
            held = joints.held(mesh.weights)
            moves = {
                clip: partial(_rest, way, mesh.at, z, joints, held, much)
                for clip, way in (("body_x", body.twist), ("body_y", body.bend))
            }
        # Sort as in a bow so the chest covers the waist.
        mesh.near(z if family else z + 0.6 * mesh.at[:, 1])
        skin[slot][name] = mesh.json()
        for clip, move in moves.items():
            steps = [(time, move(angle)) for time, angle in _angles(clip)]
            _key(clips[clip], mesh, slot, name, steps)
        if family in EYES and (
            eye := eyes.get((slot[-1], name.split(family)[0])) or eyes.get((slot[-1], ""))
        ):
            steps = [
                (k / KEYS, eye.close(mesh.at, k / KEYS, family == "lash")) for k in range(KEYS + 1)
            ]
            _key(clips["lids"], mesh, slot, name, steps)
        if family == "iris":
            for clip, way in (("gaze_x", face.axis), ("gaze_y", face.down)):
                steps = [
                    (time, np.tile(way * far * face.wide, (len(z), 1)))
                    for time, far in _angles(clip)
                ]
                _key(clips[clip], mesh, slot, name, steps)

    clips["body_x"]["bones"] = joints.keys("body_x", body.twist)
    clips["body_y"]["bones"] = joints.keys("body_y", body.bend)
    # A nod also brings the whole head down and forward a little.
    nod = [
        {"time": time, "x": 0, "y": round(-0.35 * face.wide * math.sin(math.radians(angle)), 3)}
        for time, angle in _angles("head_y")
    ]
    clips["head_y"]["bones"] = {"head": {"translate": nod}}
    _controls(skeleton, names[0], clips)


def _controls(skeleton: Document, root: str, clips: dict[str, Document]) -> None:
    """Connect each active clip to a control bone through a slider."""
    clips = {
        name: clip
        for name, clip in clips.items()
        if clip["bones"] or clip["attachments"]["default"]
    }
    skeleton.setdefault("animations", {}).update(clips)
    skeleton["bones"] += [
        {"name": name, "parent": root} for name in dict.fromkeys(_aim(clip)[0] for clip in clips)
    ]
    # Run before IK and physics so limbs and hair follow the turned body.
    skeleton["constraints"] = [
        {
            "type": "slider",
            "name": clip,
            "animation": clip,
            "additive": True,
            "bone": bone,
            "property": axis,
            "local": True,
            "to": middle,
            "scale": scale / AIM,
        }
        for clip in clips
        for bone, axis, middle, scale in [_aim(clip)]
    ] + skeleton.get("constraints", [])


def _aim(clip: str) -> tuple[str, str, float, float]:
    """Control bone, axis, time at rest and time per full stroke. Positive y runs backward."""
    if clip == "lids":
        return "lids_aim", "y", 0, -1
    return f"{clip[:-2]}_aim", clip[-1], 0.5, 0.5 if clip[-1] == "x" else -0.5


def _key(
    clip: Document, mesh: Mesh, slot: str, name: str, moves: list[tuple[float, Array]]
) -> None:
    """Write displacements as a deform track, skipping stationary attachments."""
    keys = []
    for time, move in moves:
        flat = np.round(mesh.deform(move), 2).ravel()
        keys.append(
            {"time": time}
            | ({"vertices": [float(n) for n in flat]} if np.abs(flat).max() > 0.02 else {})
        )
    if any("vertices" in key for key in keys):
        clip["attachments"]["default"].setdefault(slot, {})[name] = {"deform": keys}


def _eyes(face: Face, sheets: dict[Part, Sheet]) -> dict[Part, Eye]:
    """Index by side and expression. Eyes drawn closed lack whites and need no blink."""
    found = {}
    for (slot, name), white in sheets.items():
        if _family(slot, HEAD) != "eyewhite" or white.solid.sum() < 60:
            continue
        side, mood = slot[-1], name.split("eyewhite")[0]
        lash = sheets.get((f"lash_{side}", f"{mood}lash_{side}")) or sheets.get(
            (f"lash_{side}", f"lash_{side}")
        )
        if lash:
            found[side, mood] = Eye(face, white, lash)
    return found


def _head(
    face: Face, u: Array, v: Array, z: Array, yaw: float, pitch: float, angle: float
) -> Array:
    return face.move(u, v, z, yaw * angle, pitch * angle)


def _rest(
    way: Motion,
    at: Array,
    z: Array,
    joints: "Joints",
    held: Array,
    much: float | Array,
    angle: float,
) -> Array:
    """Subtract movement already supplied by the bones."""
    return (way(at, z, angle)[0] - held @ way(joints.at, joints.deep, angle)[0]) * much


def _cap(at: Array, joint: Array) -> Array:
    """Blend into the shoulder above the joint and leave the arm rigid below it."""
    x: Array = np.clip((at[:, 1] - joint[1]) / max(0.8 * (at[:, 1].max() - joint[1]), 1), 0, 1)
    return (x * x * (3 - 2 * x))[:, None]


class Joints:
    """Bones that move and scale with the torso. Depth is measured forward from its axis."""

    NAMES = ("chest", "neck", "head", "sleeve_r0", "sleeve_l0")

    def __init__(self, bones: list[Document], places: list[Placed], deep: dict[str, float]) -> None:
        index = {bone["name"]: i for i, bone in enumerate(bones)}
        self.names = [name for name in self.NAMES if name in index]
        self.at = np.array([_xy(places[index[name]]) for name in self.names])
        self.deep = np.array([deep.get(name, 0.0) for name in self.names])
        # Each bone follows its nearest moving ancestor.
        self.holder: list[int | None] = []
        for bone in bones:
            name, above = bone["name"], bone.get("parent")
            if name in self.names:
                self.holder.append(self.names.index(name))
            else:
                self.holder.append(self.holder[index[above]] if above else None)
        parents = [index[bones[index[name]]["parent"]] for name in self.names]
        self.above, self.turned = (
            [self.holder[i] for i in parents],
            [_turn(places[i].degrees) for i in parents],
        )

    def held(self, weights: list[Weights]) -> Array:
        """Share of each vertex carried by each moving joint."""
        out = np.zeros((len(weights), len(self.names)))
        for i, some in enumerate(weights):
            for bone, w in some.items():
                if self.holder[bone] is not None:
                    out[i, self.holder[bone]] += w
        return out

    def keys(self, clip: str, way: Motion) -> Document:
        """Use parent-relative motion. Meshes handle torso scale, bones scale the head and arms."""
        rows: dict[str, dict[str, list[Document]]] = {
            name: {"translate": [], "scale": []} for name in self.names
        }
        for time, angle in _angles(clip):
            move, grow = way(self.at, self.deep, angle)
            for i, name in enumerate(self.names):
                x, y = (
                    move[i] - (0 if self.above[i] is None else move[self.above[i]])
                ) @ self.turned[i]
                size = 1 if name in ("chest", "neck") else round(float(grow[i]), 4)
                rows[name]["translate"].append(
                    {"time": time, "x": round(float(x), 3), "y": round(float(y), 3)}
                )
                rows[name]["scale"].append({"time": time, "x": size, "y": size})
        moved = {
            name: {
                kind: keys
                for kind, keys in some.items()
                if any(abs(key[axis] - (kind == "scale")) > 1e-3 for key in keys for axis in "xy")
            }
            for name, some in rows.items()
        }
        return {name: some for name, some in moved.items() if some}


def _contact(front: Sheet, sheets: dict[Part, Sheet], back: Part) -> Callable[[Array], Profile]:
    """Distance in world space from back hair to its seam with the front hair."""

    points = sheets[back].points()
    left, low = points.min(0) - 40
    wide, high = (np.ptp(points, 0) + 80).astype(int) + 1

    def draw(sheet: Sheet) -> Mask:
        canvas = np.zeros((high, wide), np.uint8)
        x, y = (sheet.points() - [left, low]).astype(int).T
        keep = (x >= 0) & (x < wide) & (y >= 0) & (y < high)
        canvas[y[keep], x[keep]] = 1
        return cast(Mask, cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))

    far = cv2.distanceTransform(1 - draw(front), cv2.DIST_L2, 5)

    def ask(at: Array) -> Profile:
        x, y = (at - [left, low]).astype(int).T
        return cast(Profile, far[y.clip(0, high - 1), x.clip(0, wide - 1)])

    return ask


def height(skeleton: Document) -> float:
    """Standing height between the extremes of the worn artwork."""
    index = {bone["name"]: i for i, bone in enumerate(skeleton["bones"])}
    skin = next(some for some in skeleton["skins"] if some["name"] == "default")["attachments"]
    places = _place(skeleton["bones"])
    worn = [
        (slot, skin.get(slot["name"], {}).get(slot.get("attachment"))) for slot in skeleton["slots"]
    ]
    high = [
        Mesh(item, index[slot["bone"]], places).at[:, 1]
        for slot, item in worn
        if item and item.get("type", "region") in ("region", "mesh")
    ]
    return float(max(some.max() for some in high) - min(some.min() for some in high))
