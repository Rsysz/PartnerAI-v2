from collections.abc import Mapping
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from ..head import ease, smooth
from ..shape import (
    AXIS_BELOW_EYES,
    DEPTH_OF_BLACK,
    DEPTH_OF_WHITE,
    EYE_BESIDE_NOSE,
    EYE_DEPTH,
    EYE_SLOPE,
    EYES_TO_CHIN,
    HAIR,
    SKIN,
    SQUARE_SIDE,
)

Field = NDArray[np.float32]
Picture = NDArray[np.uint8]
Art = tuple[Field, Field]

CHART_PIXELS = 720
GREY = 128
DEPTH_SPREAD = {SKIN: 22.7, HAIR: 35.4}
BARE_HEAD = (
    "neck", "ear_r", "ear_l", "face", "mouth", "eyewhite_r", "eyewhite_l", "iris_r", "iris_l",
    "lash_r", "lash_l", "brow_r", "brow_l",
)  # fmt: skip
HEAD_WITH_HAIR = ("hair_back", *BARE_HEAD, "hair_front")

STRAIGHTEN_PER_UNIT = 0.174
PROFILE_SCALE, SIDES_SCALE, HAIR_SCALE = 2.75, 1.3, 2.6
NOSE_HEIGHT, CHIN_HEIGHT = 45, 30


def has_open_face(layers: Mapping[str, Art]) -> bool:
    return {"face", "iris_r", "iris_l", "hair_front"} <= layers.keys()


def pictures_to_measure(layers: Mapping[str, Art]) -> dict[str, Picture]:
    shown = {}
    for name, parts in ((SKIN, BARE_HEAD), (HAIR, HEAD_WITH_HAIR)):
        made = np.full((*next(iter(layers.values()))[1].shape, 3), GREY, np.float32)
        for part in parts:
            if part in layers:
                colour, alpha = layers[part]
                made = made + (colour - made) * alpha[..., None]
        shown[name] = np.clip(made, 0, 255).astype(np.uint8)
    return shown


def chart_square(layers: Mapping[str, Art]) -> tuple[float, float, float]:
    eyes = [np.argwhere(layers[f"iris_{side}"][1] > 0.5).mean(0) for side in "rl"]
    y, x = (eyes[0] + eyes[1]) / 2
    chin = float(np.nonzero((layers["face"][1] > 0.5).any(1))[0].max()) + 0.5
    unit = (chin - y) / EYES_TO_CHIN
    return float(x), float(y + AXIS_BELOW_EYES * unit), float(SQUARE_SIDE * unit)


def charts(
    layers: Mapping[str, Art], depths: Mapping[str, Picture], normals: Mapping[str, Picture]
) -> dict[str, Picture]:
    x, y, side = chart_square(layers)
    height, width = layers["face"][1].shape

    def seen(picture: NDArray[np.generic], soft: float = 0) -> Field:
        some = np.asarray(picture, np.float32)
        high, wide = some.shape[:2]
        across, down = side / SQUARE_SIDE * wide / width, side / SQUARE_SIDE * high / height
        left, top = (x - side / 2) * wide / width, (y - side / 2) * high / height
        if soft:
            some = cv2.GaussianBlur(some, (0, 0), soft * across)
        way = np.array([[across, 0, left], [0, down, top]], np.float32)
        return cast(Field, cv2.warpAffine(
            some, way, (SQUARE_SIDE, SQUARE_SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        ))  # fmt: skip

    face, hair = (seen(layers[part][1]) > 0.5 for part in ("face", "hair_front"))

    def raw(name: str, mask: NDArray[np.bool_]) -> Field:
        some = seen(np.atleast_3d(depths[name])[..., 0], 3)
        return _symmetrical(
            _continued_outside(some * (DEPTH_SPREAD[name] / max(float(some[mask].std()), 1)), mask)
        )

    skin = _skin_depth(raw(SKIN, face))
    front = _hair_depth(raw(HAIR, hair), skin, face, hair)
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
    at = np.arange(SQUARE_SIDE, dtype=np.float32) + 0.5 - SQUARE_SIDE / 2
    return at[None], at[:, None] + AXIS_BELOW_EYES


def _bump(x: float, y: float, wide: float, high: float, steep: float = 2) -> Field:
    across, down = _grid()
    return np.exp(-(((across - x) / wide) ** 2) - np.abs((down - y) / high) ** steep)


def _blur(some: Field, sigma: float) -> Field:
    return cast(Field, cv2.GaussianBlur(some, (0, 0), sigma))


def _continued_outside(depth: Field, mask: NDArray[np.bool_]) -> Field:
    inside = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    _, label = cv2.distanceTransformWithLabels(
        (~inside).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    edge = np.zeros(int(label.max()) + 1, np.float32)
    edge[label[inside]] = depth[inside]
    return _blur(np.where(inside, depth, edge[label]).astype(np.float32), 6)


def _symmetrical(depth: Field) -> Field:
    return cast(Field, (depth + depth[:, ::-1]) / 2)


def _row(y: float) -> int:
    return round(y - AXIS_BELOW_EYES + SQUARE_SIDE / 2)


def _column(x: float) -> int:
    return round(x + SQUARE_SIDE / 2)


def _skin_depth(raw: Field) -> Field:
    x, y = _grid()
    middle = raw[:, [_column(0)]]
    eyes = raw[_row(-6) : _row(6), [_column(-EYE_BESIDE_NOSE), _column(EYE_BESIDE_NOSE)]].mean()
    profile = (middle - eyes + y * STRAIGHTEN_PER_UNIT) * PROFILE_SCALE
    brow = _row(-60)
    knots = (-588, -528, -388, -258, -60), (-190, -120, 10, 50, float(profile[brow, 0]))
    profile[:brow] = np.interp(y[:brow], *knots)
    profile = smooth(profile[:, 0].astype(float), 12)[:, None]
    depth = profile + (raw - middle) * SIDES_SCALE
    depth += (
        EYE_DEPTH - depth[_row(0), _column(EYE_BESIDE_NOSE)] + NOSE_HEIGHT * _bump(0, 87.5, 34, 44)
    )
    near = np.exp(-((((np.abs(x) - 140) / 95) ** 2 + ((y - 8) / 75) ** 2) ** 2))
    depth += (EYE_DEPTH - EYE_SLOPE * (np.abs(x) - EYE_BESIDE_NOSE) - depth) * near
    return (depth + CHIN_HEIGHT * _bump(0, 0.98 * EYES_TO_CHIN, 75, 48)).astype(np.float32)


def _hair_depth(raw: Field, skin: Field, face: NDArray[np.bool_], hair: NDArray[np.bool_]) -> Field:
    y = _grid()[1]
    fringe = raw[_row(-88), _column(0)]
    depth = (raw - fringe + (y + 88.5) * STRAIGHTEN_PER_UNIT * 0.55) * HAIR_SCALE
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
    blue = (depth - DEPTH_OF_BLACK) / (DEPTH_OF_WHITE - DEPTH_OF_BLACK) * 255
    made = np.dstack([blue, (way[..., 1] + 1) * 127.5, (way[..., 0] + 1) * 127.5])
    made = cv2.resize(made, (CHART_PIXELS, CHART_PIXELS), interpolation=cv2.INTER_AREA)
    noise = np.random.default_rng(1).random((CHART_PIXELS, CHART_PIXELS, 3)) - 0.5
    return np.clip(np.rint(made + noise), 0, 255).astype(np.uint8)
