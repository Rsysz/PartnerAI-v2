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
GREY = 128
SPREAD = {SKIN: 22.7, HAIR: 35.4}
BARE = (
    "neck", "ear_r", "ear_l", "face", "mouth", "eyewhite_r", "eyewhite_l", "iris_r", "iris_l",
    "lash_r", "lash_l", "brow_r", "brow_l",
)  # fmt: skip
WHOLE = ("hair_back", *BARE, "hair_front")

TILT = 0.174
FORTH, ASIDE, OVER = 2.75, 1.3, 2.6
NOSE, CHIN = 45, 30


def visible(layers: Mapping[str, Art]) -> bool:
    return {"face", "iris_r", "iris_l", "hair_front"} <= layers.keys()


def subjects(layers: Mapping[str, Art]) -> dict[str, Picture]:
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
    eyes = [np.argwhere(layers[f"iris_{side}"][1] > 0.5).mean(0) for side in "rl"]
    y, x = (eyes[0] + eyes[1]) / 2
    chin = float(np.nonzero((layers["face"][1] > 0.5).any(1))[0].max()) + 0.5
    unit = (chin - y) / TALL
    return float(x), float(y + AXIS * unit), float(SIDE * unit)


def charts(
    layers: Mapping[str, Art], depths: Mapping[str, Picture], normals: Mapping[str, Picture]
) -> dict[str, Picture]:
    x, y, side = square(layers)
    height, width = layers["face"][1].shape

    def seen(picture: NDArray[np.generic], soft: float = 0) -> Field:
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
        some = seen(np.atleast_3d(depths[name])[..., 0], 3)
        return _even(_filled(some * (SPREAD[name] / max(float(some[mask].std()), 1)), mask))

    skin = _skin(raw(SKIN, face))
    front = _hair(raw(HAIR, hair), skin, face, hair)
    made = {}
    for name, depth in ((SKIN, skin), (HAIR, front)):
        way = _directions(seen(normals[name]))
        if name == SKIN:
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
    inside = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    _, label = cv2.distanceTransformWithLabels(
        (~inside).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    edge = np.zeros(int(label.max()) + 1, np.float32)
    edge[label[inside]] = depth[inside]
    return _blur(np.where(inside, depth, edge[label]).astype(np.float32), 6)


def _even(depth: Field) -> Field:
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
    brow = _row(-60)
    knots = (-588, -528, -388, -258, -60), (-190, -120, 10, 50, float(profile[brow, 0]))
    profile[:brow] = np.interp(y[:brow], *knots)
    profile = smooth(profile[:, 0].astype(float), 12)[:, None]
    depth = profile + (raw - middle) * ASIDE
    depth += EYE - depth[_row(0), _column(WIDE)] + NOSE * _bump(0, 87.5, 34, 44)
    near = np.exp(-((((np.abs(x) - 140) / 95) ** 2 + ((y - 8) / 75) ** 2) ** 2))
    depth += (EYE - SLOPE * (np.abs(x) - WIDE) - depth) * near
    return (depth + CHIN * _bump(0, 0.98 * TALL, 75, 48)).astype(np.float32)


def _hair(raw: Field, skin: Field, face: NDArray[np.bool_], hair: NDArray[np.bool_]) -> Field:
    y = _grid()[1]
    fringe = raw[_row(-88), _column(0)]
    depth = (raw - fringe + (y + 88.5) * TILT * 0.55) * OVER
    depth = depth + skin[_row(-108), _column(0)] + 22
    around = cv2.dilate(face.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    floor = _blur(np.where(around, skin + 26, -400).astype(np.float32), 1)
    low = ease((y.astype(float) + 188.5) / 120)
    depth = (depth + (np.maximum(depth, floor) - depth) * low).astype(np.float32)
    inside = cv2.distanceTransform(hair.astype(np.uint8), cv2.DIST_L2, 5)
    rim = np.clip(1 - inside / 70, 0, 1)
    return (_blur(depth, 8) * (1 - rim) + _blur(depth, 22) * rim).astype(np.float32)


def _directions(normals: Field) -> Field:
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
    noise = np.random.default_rng(1).random((PIXELS, PIXELS, 3)) - 0.5
    return np.clip(np.rint(made + noise), 0, 255).astype(np.uint8)
