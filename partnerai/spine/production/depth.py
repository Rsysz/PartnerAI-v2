"""C1 · How deep the painted head is.

Two models look at her: Depth Anything 3 for the depth and Lotus for the direction in which each
bit of the surface points. Shown everything at once, they take face and hair for one flat board. So
they see the bare head first, and then the head with its hair, each on even grey.

What they say has no scale. The scales here make her profile, the fall of the cheeks and the slope
of the eyes agree with the official figures. The result is two pictures of the same square, one for
the skin and one for the hair in front: red and green are the direction, blue is the depth.
Units are those of `spine/shape.py`.
"""

from collections.abc import Mapping
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from ..head import ease, smooth
from ..shape import AXIS, EYE, HAIR, HIGH, LOW, SIDE, SKIN, SLOPE, TALL, WIDE

Field = NDArray[np.float32]
Picture = NDArray[np.uint8]
Art = tuple[Field, Field]

PIXELS = 720
"""Side of the finished pictures."""
GREY = 128
SPREAD = {SKIN: 22.7, HAIR: 35.4}
"""How much the depth varies on the face and on the hair. A model stretches every picture to the
full range, so without this the background would decide how deep a face is."""
BARE = (
    "neck", "ear_r", "ear_l", "face", "mouth", "eyewhite_r", "eyewhite_l", "iris_r", "iris_l",
    "lash_r", "lash_l", "brow_r", "brow_l",
)  # fmt: skip
WHOLE = ("hair_back", *BARE, "hair_front")
"""What each run shows, from back to front."""

TILT = 0.174
"""A model takes a bowed head for one that stands upright. This much per unit straightens it."""
FORTH, ASIDE, OVER = 2.75, 1.3, 2.6
"""Scale of the profile, of the fall to both sides, and of the hair."""
NOSE, CHIN = 45, 30
"""Height of the tip of the nose, and of the bump that rounds the chin."""


def visible(layers: Mapping[str, Art]) -> bool:
    """Whether there is a face to measure, with both eyes open."""
    return {"face", "iris_r", "iris_l", "hair_front"} <= layers.keys()


def subjects(layers: Mapping[str, Art]) -> dict[str, Picture]:
    """What the models look at, in BGR."""
    shown = {}
    for name, parts in ((SKIN, BARE), (HAIR, WHOLE)):
        made = np.full((*next(iter(layers.values()))[1].shape, 3), GREY, np.float32)
        for part in parts:
            if part in layers:
                colour, alpha = layers[part]
                made = made + (colour - made) * alpha[..., None]
        shown[name] = np.clip(made, 0, 255).astype(np.uint8)
    return shown


def square(layers: Mapping[str, Art]) -> tuple[float, float, float]:
    """Middle and side of the square of the pictures, in pixels of the head."""
    eyes = [np.argwhere(layers[f"iris_{side}"][1] > 0.5).mean(0) for side in "rl"]
    y, x = (eyes[0] + eyes[1]) / 2
    chin = float(np.nonzero((layers["face"][1] > 0.5).any(1))[0].max()) + 0.5
    unit = (chin - y) / TALL
    return float(x), float(y + AXIS * unit), float(SIDE * unit)


def charts(
    layers: Mapping[str, Art], depths: Mapping[str, Picture], normals: Mapping[str, Picture]
) -> dict[str, Picture]:
    """The finished pictures in BGR. `depths` are bright where something is near."""
    x, y, side = square(layers)
    height, width = layers["face"][1].shape

    def seen(picture: NDArray[np.generic], soft: float = 0) -> Field:
        """The square, however large the model made its picture."""
        some = np.asarray(picture, np.float32)
        high, wide = some.shape[:2]
        across, down = side / SIDE * wide / width, side / SIDE * high / height
        left, top = (x - side / 2) * wide / width, (y - side / 2) * high / height
        if soft:
            some = cv2.GaussianBlur(some, (0, 0), soft * across)
        way = np.array([[across, 0, left], [0, down, top]], np.float32)
        return cast(Field, cv2.warpAffine(
            some, way, (SIDE, SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        ))  # fmt: skip

    face, hair = (seen(layers[part][1]) > 0.5 for part in ("face", "hair_front"))

    def raw(name: str, mask: NDArray[np.bool_]) -> Field:
        some = seen(np.atleast_3d(depths[name])[..., 0], 3)  # the model saves grey as colour
        return _even(_filled(some * (SPREAD[name] / max(float(some[mask].std()), 1)), mask))

    skin = _skin(raw(SKIN, face))
    front = _hair(raw(HAIR, hair), skin, face, hair)
    made = {}
    for name, depth in ((SKIN, skin), (HAIR, front)):
        way = _directions(seen(normals[name]))
        if name == SKIN:  # the light sees only a hint of the nose, as in a drawing
            much = 0.97 * _bump(0, 61.5, 95, 110, 4)[..., None]
            way = way * (1 - much) + _blur(way, 48) * much
            way /= np.linalg.norm(way, axis=2, keepdims=True)
        made[name] = _encoded(way, depth)
    return made


def _grid() -> tuple[Field, Field]:
    at = np.arange(SIDE, dtype=np.float32) + 0.5 - SIDE / 2
    return at[None], at[:, None] + AXIS


def _bump(x: float, y: float, wide: float, high: float, steep: float = 2) -> Field:
    across, down = _grid()
    return np.exp(-(((across - x) / wide) ** 2) - np.abs((down - y) / high) ** steep)


def _blur(some: Field, sigma: float) -> Field:
    return cast(Field, cv2.GaussianBlur(some, (0, 0), sigma))


def _filled(depth: Field, mask: NDArray[np.bool_]) -> Field:
    """Beyond its outline a part goes on as it was at the edge."""
    inside = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    _, label = cv2.distanceTransformWithLabels(
        (~inside).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    edge = np.zeros(int(label.max()) + 1, np.float32)
    edge[label[inside]] = depth[inside]
    return _blur(np.where(inside, depth, edge[label]).astype(np.float32), 6)


def _even(depth: Field) -> Field:
    """The same on both sides of the middle."""
    return cast(Field, (depth + depth[:, ::-1]) / 2)


def _row(y: float) -> int:
    return round(y - AXIS + SIDE / 2)


def _column(x: float) -> int:
    return round(x + SIDE / 2)


def _skin(raw: Field) -> Field:
    x, y = _grid()
    middle = raw[:, [_column(0)]]
    eyes = raw[_row(-6) : _row(6), [_column(-WIDE), _column(WIDE)]].mean()
    profile = (middle - eyes + y * TILT) * FORTH
    brow = _row(-60)  # the models let the forehead come forward, below a fringe that hides it
    knots = (-588, -528, -388, -258, -60), (-190, -120, 10, 50, float(profile[brow, 0]))
    profile[:brow] = np.interp(y[:brow], *knots)
    profile = smooth(profile[:, 0].astype(float), 12)[:, None]
    depth = profile + (raw - middle) * ASIDE
    depth += EYE - depth[_row(0), _column(WIDE)] + NOSE * _bump(0, 87.5, 34, 44)
    # Around each eye the skin is a gentle slope, so that lids, mole and eye keep together.
    near = np.exp(-((((np.abs(x) - 140) / 95) ** 2 + ((y - 8) / 75) ** 2) ** 2))
    depth += (EYE - SLOPE * (np.abs(x) - WIDE) - depth) * near
    return (depth + CHIN * _bump(0, 0.98 * TALL, 75, 48)).astype(np.float32)


def _hair(raw: Field, skin: Field, face: NDArray[np.bool_], hair: NDArray[np.bool_]) -> Field:
    y = _grid()[1]
    fringe = raw[_row(-88), _column(0)]
    depth = (raw - fringe + (y + 88.5) * TILT * 0.55) * OVER
    depth = depth + skin[_row(-108), _column(0)] + 22
    # What is painted over the face also lies in front of it.
    around = cv2.dilate(face.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    floor = _blur(np.where(around, skin + 26, -400).astype(np.float32), 1)
    low = ease((y.astype(float) + 188.5) / 120)
    depth = (depth + (np.maximum(depth, floor) - depth) * low).astype(np.float32)
    # The outline gets a calm depth, or its strands would move apart.
    inside = cv2.distanceTransform(hair.astype(np.uint8), cv2.DIST_L2, 5)
    rim = np.clip(1 - inside / 70, 0, 1)
    return (_blur(depth, 8) * (1 - rim) + _blur(depth, 22) * rim).astype(np.float32)


def _directions(normals: Field) -> Field:
    """x to the right, y up, z towards the viewer. The light in her painting comes from one side,
    and the model takes a little of it for form. So the coarse form is the same on both sides."""
    way = normals[..., ::-1] / 127.5 - 1
    way = way * np.array([-1, 1, 1], np.float32)
    coarse = _blur(way, 24)
    mirrored = coarse[:, ::-1] * np.array([-1, 1, 1], np.float32)
    way = way + (mirrored - coarse) / 2
    way[..., 2] = np.maximum(way[..., 2], 0.05)
    return cast(Field, way / np.linalg.norm(way, axis=2, keepdims=True))


def _encoded(way: Field, depth: Field) -> Picture:
    blue = (depth - LOW) / (HIGH - LOW) * 255
    made = np.dstack([blue, (way[..., 1] + 1) * 127.5, (way[..., 0] + 1) * 127.5])
    made = cv2.resize(made, (PIXELS, PIXELS), interpolation=cv2.INTER_AREA)
    # Between two shades of blue lie three units. Noise hides the steps from the light.
    noise = np.random.default_rng(1).random((PIXELS, PIXELS, 3)) - 0.5
    return np.clip(np.rint(made + noise), 0, 255).astype(np.uint8)
