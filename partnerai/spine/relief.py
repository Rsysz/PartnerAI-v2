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
from collections.abc import Callable
from functools import partial
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from .hair import DRIVE, hang
from .head import Face, ease
from .mesh import Array, Mask, Mesh, Sheet, Weights, turning, xy
from .nose import Nose
from .weights import Document, Placed, _place

Profile = NDArray[np.float32]
Part = tuple[str, str]
Motion = Callable[[Array, Array, float], tuple[Array, Array]]

ANGLES = {
    "head_x": (-35, 35),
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
CELL = 16  # Head grid in rig units, roughly source pixels.
SKIN = 12  # The face needs a finer grid to keep the line of the jaw.
FINE = 45  # Bisect longer body edges.
TINY = 5  # Eye grid.
FAR = 8000  # Camera distance. The head grows a little as a bow brings it closer.
SKULL = 0.8
"""Head offset in front of the neck in half face widths. It drops well below the shoulders."""
HEAD = (
    "hair_back", "ear", "face", "nose", "eyewhite", "mouth", "iris", "lash", "brow", "hair_front",
    "headwear", "earwear",
)  # fmt: skip
TORSO = ("neck", "topwear", "bottomwear", "upperarm")
"""Includes layers such as coat_topwear. Only the shoulder follows the torso on an upper arm."""
EYES = ("eyewhite", "iris", "lash")
SKINS = ("mouth", "brow", "ear")
LEAN = 2.0
"""Degrees that the head leans back on a full turn, so that the line of the eyes drops towards the
viewer. A head that turns exactly level looks like a turntable."""
LOWERED = 0.25
"""How far the lids come down when she looks down. Otherwise she would seem to glare."""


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
    """Both lids meet on one smooth line close to the lower one. The upper lashes come down to it,
    the lower ones rise a little, and the iris and the white end up behind the lashes. Units follow
    the rig and v points down.
    """

    BAND = 4  # Half the thickness of the lash line.
    MEET = 0.35
    """Height of the corners of the closed eye between the ends of both lids."""
    SAG = 0.92
    """How far the closed eye hangs towards the lower lid. A straight line would be a squint."""
    CREASE = 0.35
    """How far the fold above the lashes comes down, as a share of their longest way. It keeps its
    own curve, because it lies on the lid and not on its edge."""
    CORNER = 8  # Beside the white the lids come to rest within this length.

    def __init__(self, face: Face, white: Sheet, lash: Sheet) -> None:
        self.face = face
        (x, v), (lx, lv) = (self.seat(sheet.points()) for sheet in (white, lash))
        self.left = int(np.floor(x.min()))
        size, cols = int(np.ceil(x.max())) - self.left + 1, (x - self.left).round().astype(int)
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
        self.spot = np.arange(size) + self.left
        self.edge = _curve(np.where(np.isfinite(edge), edge, top))
        self.low = np.maximum(_curve(low), self.edge)
        x = np.linspace(-1, 1, size)
        ends = self.edge[[0, -1]] + self.MEET * (self.low - self.edge)[[0, -1]]
        level = np.interp(x, [-1, 1], ends)
        belly = np.abs(x) < 0.6
        sag = float(np.min(((self.low - level) / (1 - x**2 + 1e-9))[belly]))
        self.shut = np.clip(level + self.SAG * sag * (1 - x**2), self.edge, self.low)

    def seat(self, at: Array) -> tuple[Array, Array]:
        u, v = self.face.seat(at)
        return u * self.face.wide, v * self.face.wide

    def close(self, at: Array, much: float, lash: bool) -> Array:
        """World displacement as the lids close from zero to one."""
        x, v = self.seat(at)
        edge, low, shut = (
            np.interp(x, self.spot, line) for line in (self.edge, self.low, self.shut)
        )
        beside = np.maximum(self.spot[0] - x, x - self.spot[-1])
        still = 1 - ease(beside / self.CORNER)
        fall, rise = (shut - edge) * still * much, (low - shut) * still * much
        down: Array
        if lash:
            lid = ease((edge - v - 2.5 * self.BAND) / 12)
            most = float((self.shut - self.edge).max())
            fold = self.CREASE * most * much * (1 - ease(beside / (3 * self.CORNER)))
            lower = np.clip((v - edge) / np.maximum(low - edge, 1), 0, 1)
            down = np.where(
                v <= edge, fall + (fold - fall) * lid, fall * (1 - lower) - rise * lower
            )
        else:
            roof = edge - self.BAND
            floor = low + (shut - 0.6 * self.BAND - low) * much
            seen = np.minimum(v, floor) if much else v
            down = np.maximum(seen, roof + fall) - v
            down = np.where(v < roof, fall, down)
        return down[:, None] * self.face.down


def _curve(line: Array) -> Array:
    """The simple curve that a lid follows. Single lashes stick out of it."""
    x = np.linspace(-1, 1, len(line))
    known = np.isfinite(line)
    if known.sum() < 8:
        return np.full(len(line), line[known].mean() if known.any() else 0.0)
    for _ in range(3):
        fit = np.polyval(np.polyfit(x[known], line[known], 3), x)
        off = np.abs(line - fit, where=np.isfinite(line), out=np.full(len(line), np.inf))
        known = off <= max(1.5, 2 * float(np.median(off[np.isfinite(off)])))
    return np.asarray(fit)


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
    """Everything on the head and the torso, with its artwork."""
    meshes: dict[Part, Mesh] = {}
    sheets: dict[Part, Sheet] = {}
    for slot, some in skin.items():
        head, torso = _family(slot, HEAD), _family(slot, TORSO)
        if not head and not torso:
            continue
        for name, item in some.items():
            mesh = meshes[slot, name] = Mesh(item, index[slots[slot]["bone"]], places)
            sheets[slot, name] = Sheet(art[item.get("path", name)], mesh)
    return meshes, sheets


def _divide(meshes: dict[Part, Mesh], face: Face) -> dict[Part, Nose]:
    """Make everything fine enough to bend, and fold the nose."""
    noses = {}
    for (slot, name), mesh in meshes.items():
        head = _family(slot, HEAD)
        if head == "nose":
            noses[slot, name] = Nose(mesh, face)
        elif mesh.item.get("type", "region") != "region":
            mesh.split(CELL if head else FINE)
        elif head == "face":
            mesh.follow(face, SKIN)
        elif head in ("hair_front", "hair_back"):
            mesh.drape(face, SKIN)
        else:
            mesh.grid(TINY if head in EYES else SKIN if head in SKINS else CELL if head else FINE)
    return noses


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

    drawn = [sheets[base(slot)].points() for slot in ("hair_front", "hair_back") if slot in slots]
    face = Face(
        [np.array(xy(places[index[f"eye_{side}"]])) for side in "rl"],
        sheets[base("face")].points(),
        np.concatenate(drawn) if drawn else None,
        sheets[base("hair_front")].points() if "hair_front" in slots else None,
    )
    noses = _divide(meshes, face)
    hair = hang(skeleton, meshes, places, face)
    outline = np.concatenate(
        [sheets[base(slot)].points() for slot in ("topwear", "bottomwear") if slot in slots]
    )
    hip, chest = (np.array(xy(places[index[name]])) for name in ("hip", "chest"))
    apexes = [np.array(xy(places[index[name]])) for name in ("boob_r", "boob_l") if name in index]
    body = Body(hip, chest, apexes, (bust or {}).get("radius", 0) or 1, outline)

    _ears_back(skeleton["slots"])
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
            if family == "earwear":  # it hangs from the ear and keeps its form
                u, v = (np.full(len(u), some[mesh.at[:, 1].argmax()]) for some in (u, v))
            # The seam follows the front hair. The back of the head moves the opposite way.
            seam: Array = np.ones(len(u))
            if family == "hair_back":
                seam = np.exp(-edge(mesh.at) / 60).astype(float) if edge else 0 * seam
            z = face.front(v)
            moves: dict[str, Callable[[float], Array]] = {
                "head_x": partial(_head, face, family, u, v, seam, 1, 0),
                "head_y": partial(_head, face, family, u, v, seam, 0, 1),
            }
            if family == "nose":
                moves["head_x"] = noses[slot, name].move
        else:
            sides = body.sides(sheets[slot, name].points())
            lift = 8.0 * (order.index(slot) > order.index("topwear"))
            z = body.depth(mesh.at, *sides, lift=lift)
            much: float | Array = 1
            if _family(slot, ("upperarm",)):
                z, much = np.zeros(len(z)), _cap(mesh.at, np.array(xy(places[mesh.bone])))
            held = joints.held(mesh.weights)
            moves = {
                clip: partial(_rest, way, mesh.at, z, joints, held, much)
                for clip, way in (("body_x", body.twist), ("body_y", body.bend))
            }
            if slot == "neck":
                u, v = face.seat(mesh.at)
                moves["head_x"] = partial(_head, face, slot, u, v, np.ones(len(u)), 1, 0)
        eye = None
        if family in EYES:
            eye = eyes.get((slot[-1], name.split(family)[0])) or eyes.get((slot[-1], ""))
        # Sort as in a bow so the chest covers the waist.
        mesh.near(z if family else z + 0.6 * mesh.at[:, 1])
        skin[slot][name] = mesh.json()
        for clip, move in moves.items():
            steps = [(time, move(angle)) for time, angle in _angles(clip)]
            if clip == "head_x" and (slot, name) in hair.held:
                held = hair.held[slot, name][:, None] * face.axis * face.wide
                steps = [(time, some - held * _drive(time)) for time, some in steps]
            if clip == "head_y" and eye:
                lash = family == "lash"
                steps = [
                    (time, some + eye.close(mesh.at, LOWERED * max(0, 2 * time - 1), lash))
                    for time, some in steps
                ]
            _key(clips[clip], mesh, slot, name, steps)
        if eye:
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
    lean = [
        {"time": time, "value": round(LEAN * angle / ANGLES["head_x"][1], 3)}
        for time, angle in _angles("head_x")
    ]
    clips["head_x"]["bones"]["head"] = {"rotate": lean}
    for bone, degrees in hair.roots.items():
        x, y = face.axis * face.wide @ turning(degrees)
        carried = [
            {"time": time, "x": round(x * _drive(time), 3), "y": round(y * _drive(time), 3)}
            for time, _ in _angles("head_x")
        ]
        clips["head_x"]["bones"][bone] = {"translate": carried}
    _controls(skeleton, names[0], clips)


def _drive(time: float) -> float:
    """How far the roots of the hair go at this time of a turn, in half face widths."""
    return DRIVE * math.sin(math.radians(ANGLES["head_x"][1] * (2 * time - 1)))


def _ears_back(slots: list[Document]) -> None:
    """An ear in front of the cheek would cover the face as she turns that way."""
    names = [slot["name"] for slot in slots]
    face = names.index("face")
    late = [s for s in slots[face:] if s["name"] in ("ear_r", "ear_l")]
    sides = {ear["name"][-1] for ear in late}
    late += [s for s in slots[face:] if s["name"] in {f"earwear_{side}" for side in sides}]
    rest = [slot for slot in slots if slot not in late]
    slots[:] = [*rest[:face], *late, *rest[face:]]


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
    face: Face, family: str, u: Array, v: Array, seam: Array, yaw: float, pitch: float, angle: float
) -> Array:
    return face.move(family, u, v, yaw * angle, pitch * angle, seam)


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
        self.at = np.array([xy(places[index[name]]) for name in self.names])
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
            [turning(places[i].degrees) for i in parents],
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
    far = cv2.GaussianBlur(far, (0, 0), 20)  # or the outline of the front hair would show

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
