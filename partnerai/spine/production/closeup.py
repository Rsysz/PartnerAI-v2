import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from ..closeup import HEAD_PIXELS, SHINE, Closeup, Piece
from ..head import ease
from ..shape import AXIS_BELOW_EYES, SQUARE_SIDE
from . import depth, shine, sides
from .layers import FACE_PARTS
from .restore import cut_out, read, spread

Field = NDArray[np.float32]
Mask = NDArray[np.bool_]
Art = tuple[Field, Field]

BACK_TO_FRONT = (
    "hair_back", "neck", "topwear", "neckwear", "ear_r", "ear_l", "face", "mouth",
    "eyewhite_r", "eyewhite_l", "iris_r", "iris_l", "lash_r", "lash_l", "brow_r", "brow_l",
    "hair_front", SHINE,
)  # fmt: skip
DRAWN_ON_THE_FACE = ("mouth", "lash_r", "lash_l")
CLOTHES_BESIDE_THE_HEAD = ("topwear", "neckwear")
TAGS = {
    "hair_back": "back hair", "hair_front": "front hair", "neck": "neck", "topwear": "topwear",
    "neckwear": "neckwear", "face": "face", "mouth": "mouth",
    **{f"{part}_{side}": f"{tag}-{side}" for side in "rl" for part, tag in (
        ("ear", "ears"), ("eyewhite", "eyewhite"), ("iris", "irides"), ("lash", "eyelash"),
        ("brow", "eyebrow"))},
}  # fmt: skip
TINTED_WITHIN = 10
OUTLINE_WITHIN = 12
SEAM = 5
DARKEST_AT = 90
DARKEST = 0.45
NECK_LONGER_BY = 0.13
EMPTY_BELOW = 40
FAINT_STAYS_WITHIN = 12
LOCK_PIXELS = 1500
EYE_LINE_WIDTH = 5
SOLID_ABOVE = 0.8
TOO_TRANSPARENT_BELOW = 0.3
NEVER_BLUSHES = 60, 200, 290
NOSE_AREA = 78, 46, 50
DRAWN_LINE_CONTRAST = 0.25
SKIN_CONTRAST = 0.03, 0.08
PAINTED_SHADOW = 10
UNDER_THE_LOCKS = 14
ENDS_ABOVE_THE_TIPS = 40
WITHOUT_CORNERS = 35


def layers(folder: Path) -> dict[str, Art]:
    meta = json.loads((folder / "layers.json").read_text(encoding="utf-8"))
    places = {one["name"]: (one["left"], one["top"]) for one in meta["layers"]}
    found: dict[str, Art] = {}
    for part, tag in TAGS.items():
        art = read(folder / "parts" / f"{tag}.png") if tag in places else None
        if (
            art is None
            or art.ndim != 3
            or art.shape[2] != 4
            or (art[..., 3] > 128).sum() < EMPTY_BELOW
        ):
            continue
        left, top = places[tag]
        whole = np.zeros((meta["height"], meta["width"], 4), np.float32)
        high, wide = whole[top:, left:].shape[:2]
        some = art[:high, :wide]
        whole[top : top + some.shape[0], left : left + some.shape[1]] = some
        found[part] = whole[..., :3], _without_dust(cast(Field, whole[..., 3] / np.float32(255)))
    return found


def _without_dust(alpha: Field) -> Field:
    near = cv2.dilate((alpha > TOO_TRANSPARENT_BELOW).astype(np.uint8), _disc(FAINT_STAYS_WITHIN))
    return cast(
        Field, alpha * cv2.morphologyEx(near, cv2.MORPH_OPEN, _disc(FAINT_STAYS_WITHIN + 1))
    )


def clean_layers(picture: Field, raw: Mapping[str, Art]) -> dict[str, Art]:
    order = [name for name in BACK_TO_FRONT if name in raw]
    alpha = {name: raw[name][1] for name in order}
    colour = {name: raw[name][0] for name in order}
    if "hair_front" in raw:
        colour["hair_front"], alpha["hair_front"] = _all_hair(picture, colour, alpha)
    shows, bare = {}, np.ones(picture.shape[:2], np.float32)
    for name in reversed(order):
        shows[name] = bare
        bare = bare * (1 - alpha[name])
    made: dict[str, Art] = {}
    below = np.full(picture.shape, 255, np.float32)
    for name in order:
        art, mine = _painting_where_bare(name, picture, colour[name], below, alpha, shows[name])
        if name == "face":
            eyes = [alpha[eye] for eye in ("iris_r", "iris_l") if eye in alpha]
            brow = int(np.nonzero(np.max(eyes, axis=0) > 0.5)[0].min()) if eyes else 0
            art = _even_skin(art, alpha[name], shows[name], mine, brow)
        elif name == "neck":
            art = _even_skin(art, alpha[name], shows[name], mine)
        elif name == "hair_back":
            art = _darker_behind(art, mine)
        if name not in CLOTHES_BESIDE_THE_HEAD:
            made[name] = art, alpha[name]
        below = below + (art - below) * alpha[name][..., None]
    if {"hair_back", "hair_front"} <= made.keys():
        made["hair_back"] = _reaching_under_the_locks(made["hair_back"], made["hair_front"][1])
    if "neck" in made and "face" in made:
        made["neck"] = _longer_neck(_as_light_as_face(made["neck"], made["face"]), made["neck"][1])
    for part in {*DRAWN_ON_THE_FACE} & made.keys() if "face" in made else ():
        made[part] = _only_ink(*made[part], made["face"][0])
    for side in "rl":
        if {f"eyewhite_{side}", f"iris_{side}"} <= made.keys():
            pair = made[f"eyewhite_{side}"], made[f"iris_{side}"]
            made[f"eyewhite_{side}"], made[f"iris_{side}"] = shine.clear_eye(*pair)
    if depth.has_open_face(made):
        x, y, size = depth.chart_square(made)
        unit = size / SQUARE_SIDE
        middle = x, y - AXIS_BELOW_EYES * unit
        made["hair_front"], made[SHINE] = shine.off_the_hair(made["hair_front"], middle, unit)
    return {name: made[name] for name in BACK_TO_FRONT if name in made}


def match_usual_face(other: Mapping[str, Art], usual: Mapping[str, Art]) -> dict[str, Art]:
    if not depth.has_open_face(usual) or "face" not in other:
        return dict(other)
    x, y, side = depth.chart_square(usual)
    unit = side / SQUARE_SIDE
    down, across = np.mgrid[: usual["face"][1].shape[0], : usual["face"][1].shape[1]]
    across, down = (across - x) / unit, (down - y) / unit + AXIS_BELOW_EYES
    (art, alpha), (same, solid) = other["face"], usual["face"]
    chin = (
        (np.abs(across) < NEVER_BLUSHES[0]) & (down > NEVER_BLUSHES[1]) & (down < NEVER_BLUSHES[2])
    )
    chin &= (alpha > 0.97) & (solid > 0.97)
    if chin.sum() < EMPTY_BELOW:
        return dict(other)
    tone = np.median(same[chin], axis=0) / np.maximum(np.median(art[chin], axis=0), 1)
    made = {
        name: (np.clip(some * tone, 0, 255).astype(np.float32), its)
        for name, (some, its) in other.items()
        if name in ("face", *DRAWN_ON_THE_FACE)
    }
    art = made["face"][0]
    far = np.hypot(across / NOSE_AREA[1], (down - NOSE_AREA[0]) / NOSE_AREA[2])
    around = far > 1
    share = _soft((far < 1.15) * 1.0, 4 * unit)[..., None]

    def bare(some: Field) -> Field:
        return _soft(spread(some, around), 12 * unit)

    nosed = bare(art) + same - bare(same)
    art = np.clip(art + (nosed - art) * share, 0, 255).astype(np.float32)
    return {**other, **made, "face": (art, alpha)}


def _painting_where_bare(
    name: str, picture: Field, art: Field, below: Field, alpha: Mapping[str, Field], bare: Field
) -> tuple[Field, Mask]:
    own = alpha[name]
    if name.startswith("eyewhite"):
        inside = cv2.distanceTransform((own > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        sure = bare * own > 0.95
        some = np.where(sure[..., None], picture, art)
        return spread(some, sure | (inside > EYE_LINE_WIDTH)), sure
    if name.startswith(("lash", "brow", "mouth")):
        sure = (bare > 0.97) & (own > TOO_TRANSPARENT_BELOW)
        lift = np.maximum(own, TOO_TRANSPARENT_BELOW)[..., None]
        line = np.clip((picture - below * (1 - lift)) / lift, 0, 255)
        some = np.where(sure[..., None], line, art).astype(np.float32)
        return spread(some, sure | ((own > TOO_TRANSPARENT_BELOW) & (bare < 0.97))), sure
    held = bare * own
    if name == "hair_front":
        held = held * ~_near(alpha, ("brow_r", "brow_l"), 5)
    sure = cv2.erode(held, np.ones((3, 3), np.uint8)) > 0.97
    share = _soft(sure * 1.0, 1.2) * sure
    some = art + (picture - art) * share[..., None]
    return spread(some.astype(np.float32), own > SOLID_ABOVE), sure


def _all_hair(
    picture: Field, colour: Mapping[str, Field], alpha: Mapping[str, Field]
) -> tuple[Field, Field]:
    held = np.max(list(alpha.values()), axis=0)
    hairy = np.maximum(alpha["hair_front"], alpha.get("hair_back", 0)) > 0.5
    ground, ink, _ = cut_out(np.clip(picture, 0, 255).astype(np.uint8), held > 0.5, hairy)
    lost = (held < 0.5) & (ground > 0.02)
    count, label, stats, _ = cv2.connectedComponentsWithStats(lost.astype(np.uint8), connectivity=8)
    others = [some for name, some in alpha.items() if not name.startswith("hair")]
    beside = _far(hairy) < _far(np.max(others, axis=0) > 0.5) if others else lost
    mine = label[lost & beside].astype(np.int64)
    hangs = np.bincount(mine, minlength=count) > 0.5 * stats[:, cv2.CC_STAT_AREA]
    hangs &= stats[:, cv2.CC_STAT_AREA] >= LOCK_PIXELS
    lost &= hangs[label]
    seam = cv2.dilate(lost.astype(np.uint8), np.ones((2 * SEAM + 1,) * 2, np.uint8)) > 0
    seam &= hairy
    share = np.where(lost | seam, ground, 0).astype(np.float32)
    both = np.maximum(alpha["hair_front"], share)
    takes = (lost | seam)[..., None]
    return np.where(takes, ink, colour["hair_front"]).astype(np.float32), both.astype(np.float32)


def _even_skin(art: Field, alpha: Field, bare: Field, sure: Mask, brow: int | None = None) -> Field:
    covered = cv2.dilate((bare < 0.9).astype(np.uint8), _disc(TINTED_WITHIN)) > 0
    inside = cv2.distanceTransform((alpha > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    known = sure & ~covered & (inside > OUTLINE_WITHIN)
    if known.sum() < EMPTY_BELOW:
        return art
    if brow is None:
        flat = np.broadcast_to(np.median(art[known], axis=0), art.shape).astype(np.float32)
        known = np.zeros_like(known)
    else:
        light = _soft(art.max(-1) * 0.3 + art.min(-1) * 0.7, 3)
        known[:brow] &= light[:brow] > np.median(light[known]) - PAINTED_SHADOW
        flat = _soft(spread(art, known), 14)
    share = _soft(known * 1.0, 4) * known
    body = (alpha > 0.5).astype(np.float32)
    around = (
        _soft(art * body[..., None], OUTLINE_WITHIN)
        / np.maximum(_soft(body, OUTLINE_WITHIN), 1e-3)[..., None]
    )
    line = np.clip(art / np.maximum(around, 1), 0, 1)
    edge = np.clip(1 - inside / OUTLINE_WITHIN, 0, 1)[..., None]
    drawn = flat * (1 - edge * (1 - line))
    seen = _soft((sure & ~covered) * 1.0, 2) * (brow is not None)
    share = np.maximum(share, seen * (inside <= OUTLINE_WITHIN))
    return (drawn + (art - drawn) * share[..., None]).astype(np.float32)


def _darker_behind(art: Field, sure: Mask) -> Field:
    if sure.sum() < EMPTY_BELOW:
        return art
    far = cv2.distanceTransform((~sure).astype(np.uint8), cv2.DIST_L2, 5)
    flat = _soft(spread(art, sure), 6)
    dim = 1 - (1 - DARKEST) * np.clip(far / DARKEST_AT, 0, 1)
    share = _soft(sure * 1.0, 2) * sure
    behind = flat * dim[..., None]
    return (behind + (art - behind) * share[..., None]).astype(np.float32)


def _reaching_under_the_locks(back: Art, front: Field) -> Art:
    colour, alpha = back
    brush = _disc(UNDER_THE_LOCKS)
    locks = cv2.morphologyEx((front > 0.97).astype(np.uint8), cv2.MORPH_OPEN, brush)
    hidden = np.maximum(cv2.erode(locks, brush), alpha > 0.5)
    old = np.argwhere(alpha > 0.5)
    middle, half = (old[:, 1].min() + old[:, 1].max()) / 2, np.ptp(old[:, 1]) / 2
    down, across = np.mgrid[: alpha.shape[0], : alpha.shape[1]]
    beyond = np.maximum(np.abs(across - middle) - half, 0)
    hidden[down > old[:, 0].max() - ENDS_ABOVE_THE_TIPS - beyond] = 0
    hidden = cv2.morphologyEx(hidden, cv2.MORPH_OPEN, _disc(WITHOUT_CORNERS))
    known = alpha > SOLID_ABOVE
    wider = np.where(known[..., None], colour, _soft(spread(colour, known), 3))
    return wider.astype(np.float32), np.maximum(alpha, _soft(hidden * 1.0, 2))


def _as_light_as_face(neck: Art, face: Art) -> Field:
    tones = [
        np.median(some[0][cv2.erode(some[1], _disc(OUTLINE_WITHIN)) > 0.97], axis=0)
        for some in (neck, face)
    ]
    if any(np.isnan(tone).any() for tone in tones):
        return neck[0]
    return np.clip(neck[0] * (tones[1] / np.maximum(tones[0], 1)), 0, 255).astype(np.float32)


def _only_ink(art: Field, alpha: Field, skin: Field) -> Art:
    away = art - skin
    much = (np.abs(away) / np.maximum(skin, 1)).max(-1)
    away = away * ease((much - SKIN_CONTRAST[0]) / (SKIN_CONTRAST[1] - SKIN_CONTRAST[0]))[..., None]
    share = np.clip((np.abs(away) / np.maximum(skin, 1)).max(-1) / DRAWN_LINE_CONTRAST, 0, 1)
    ink = skin + away / np.maximum(share, 1e-3)[..., None]
    return np.clip(ink, 0, 255).astype(np.float32), (alpha * share).astype(np.float32)


def _near(alpha: Mapping[str, Field], names: Sequence[str], far: int) -> Mask:
    some = [alpha[name] for name in names if name in alpha]
    if not some:
        return np.zeros(next(iter(alpha.values())).shape, bool)
    return cv2.dilate((np.max(some, axis=0) > 0.02).astype(np.uint8), _disc(far)) > 0


def _far(mask: Mask) -> Field:
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)


def _soft(art: NDArray[np.floating[Any]], sigma: float) -> Field:
    return cast(Field, cv2.GaussianBlur(art.astype(np.float32), (0, 0), sigma))


def _longer_neck(colour: Field, alpha: Field) -> Art:
    rows = np.flatnonzero((alpha > 0.9).any(1))
    if not len(rows):
        return colour, alpha
    first = int(rows[0]) + SEAM
    colour, alpha, start = (
        colour.copy(),
        alpha.copy(),
        max(0, first - round(NECK_LONGER_BY * len(alpha))),
    )
    colour[start:first], alpha[start:first] = colour[first], alpha[first]
    return colour, alpha


def _disc(radius: int) -> NDArray[np.uint8]:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2).astype(np.uint8)


def without_scraps(
    layer: Path, corner: Sequence[int], raw: Field, box: Sequence[int], line: int
) -> None:
    art = read(layer)
    assert art is not None
    side = box[2] - box[0]
    small = cv2.resize(raw, (side, side), interpolation=cv2.INTER_AREA)
    worn = cv2.dilate((small > 0.3).astype(np.uint8), _disc(1)) > 0
    left, top = corner
    ys, xs = np.mgrid[top : top + art.shape[0], left : left + art.shape[1]]
    inside = (ys >= box[1]) & (ys < min(line, box[3])) & (xs >= box[0]) & (xs < box[2])
    seen = worn[np.clip(ys - box[1], 0, side - 1), np.clip(xs - box[0], 0, side - 1)]
    art[inside & ~seen] = 0
    cv2.imencode(".png", art)[1].tofile(str(layer))


def save(
    folder: Path,
    sets: Mapping[str, Mapping[str, Art]],
    box: Sequence[int],
    charts: Mapping[str, depth.Picture] | None = None,
    beside: Mapping[str, depth.Picture] | None = None,
) -> None:
    pieces = []
    side = HEAD_PIXELS
    for feeling, made in sets.items():
        for part, (colour, alpha) in made.items():
            if feeling and part not in FACE_PARTS:
                continue
            side = alpha.shape[0]
            name = f"{feeling}_{part}" if feeling else part
            art = np.rint(np.clip(np.dstack([colour, alpha * 255]), 0, 255)).astype(np.uint8)
            pieces.append(_piece(folder, name, part, art))
            if name == "hair_front":
                pieces += [
                    _piece(folder, slot, slot, some, sides.FINER)
                    for slot, some in (beside or {}).items()
                ]
    square = None
    if charts:
        square = depth.chart_square(sets[""])
        for name, picture in charts.items():
            cv2.imencode(".png", picture)[1].tofile(str(folder / f"{name}.png"))
    about = Closeup(side=side, box=(box[0], box[1], box[2], box[3]), pieces=pieces, square=square)
    (folder / "close.json").write_text(about.model_dump_json(indent=1), encoding="utf-8")


def _piece(folder: Path, name: str, slot: str, art: depth.Picture, finer: int = 1) -> Piece:
    rows, columns = np.nonzero(art[..., 3] > 2)
    top, left = (max(0, int(some.min()) - 2 * finer) // finer for some in (rows, columns))
    view = art[top * finer : rows.max() + 3 * finer, left * finer : columns.max() + 3 * finer]
    cv2.imencode(".png", view)[1].tofile(str(folder / f"{name}.png"))
    return Piece(name=name, slot=slot, left=left, top=top, finer=finer)


def read_layer(path: Path) -> depth.Picture:
    art = read(path)
    assert art is not None
    return art


def read_picture(path: Path) -> Field:
    return read_layer(path)[..., :3].astype(np.float32)
