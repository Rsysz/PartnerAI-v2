"""C1 · Clean the large layers of the head, so that the skeleton can show them as they are.

See-through splits the large picture of the head well. Its layers add up to that picture, with soft
edges and with art below what covers it. Four things are wrong with them:

- It paints the shadow of the fringe on the forehead and that of the chin on the neck. Those have
  to move with the head, so the light of the desktop draws them, and the skin here is even.
- It forgets the outermost hair.
- The hidden part of the hair behind the neck is pale and flat.
- Where a layer shows, the painting itself is sharper.

    close/close.json        side of the picture, its square in the painting, and the pieces
    close/<name>.png        each piece, cut out
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from ..closeup import CLOSE, Closeup, Piece
from ..nose import HIGH
from . import nose
from .layers import FACE_PARTS
from .restore import matte, read, spread

Field = NDArray[np.float32]
Mask = NDArray[np.bool_]
Art = tuple[Field, Field]
"""BGR colour and alpha from 0 to 1, as large as the picture of the head."""

ORDER = (
    "hair_back", "neck", "topwear", "neckwear", "ear_r", "ear_l", "face", "nose", "mouth",
    "eyewhite_r", "eyewhite_l", "iris_r", "iris_l", "lash_r", "lash_l", "brow_r", "brow_l",
    "hair_front",
)  # fmt: skip
"""From back to front."""
CLOTHES = ("topwear", "neckwear")
"""These only say what they cover. The figure has better ones."""
TAGS = {
    "hair_back": "back hair", "hair_front": "front hair", "neck": "neck", "topwear": "topwear",
    "neckwear": "neckwear", "face": "face", "mouth": "mouth",
    **{f"{part}_{side}": f"{tag}-{side}" for side in "rl" for part, tag in (
        ("ear", "ears"), ("eyewhite", "eyewhite"), ("iris", "irides"), ("lash", "eyelash"),
        ("brow", "eyebrow"))},
}  # fmt: skip
NEAR = 10
"""Skin this close to what covers it may be tinted."""
RIM = 12
"""Width along the edge of the skin in which its drawn outline stays."""
SEAM = 5
DEEP = 90
"""Hair this far behind what shows is dark."""
DARK = 0.45
LONGER = 0.13
"""How far the neck goes on behind the face, as a share of the picture."""
LEAST = 40
"""A layer with fewer solid pixels than this is empty."""
STRAND = 1500
"""Pixels of a forgotten lock."""
WHITE = 5
"""Width of the line that See-through draws around the white of an eye."""
FULL = 0.8
"""The rim of a layer takes its colour from where it is more solid than this."""
THIN = 0.3
"""Of a layer more transparent than this the painting says too little."""
SHADE = 10
"""Skin this much darker than the rest of the face lies in a painted shadow."""


def layers(folder: Path) -> dict[str, Art]:
    """A run of See-through on the picture of the head, by the names of the skeleton."""
    meta = json.loads((folder / "layers.json").read_text(encoding="utf-8"))
    places = {one["name"]: (one["left"], one["top"]) for one in meta["layers"]}
    found: dict[str, Art] = {}
    for part, tag in TAGS.items():
        art = read(folder / "parts" / f"{tag}.png") if tag in places else None
        if art is None or art.ndim != 3 or art.shape[2] != 4 or (art[..., 3] > 128).sum() < LEAST:
            continue
        left, top = places[tag]
        whole = np.zeros((meta["height"], meta["width"], 4), np.float32)
        high, wide = whole[top:, left:].shape[:2]
        some = art[:high, :wide]
        whole[top : top + some.shape[0], left : left + some.shape[1]] = some
        found[part] = whole[..., :3], cast(Field, whole[..., 3] / np.float32(255))
    return found


def clean(picture: Field, raw: Mapping[str, Art]) -> dict[str, Art]:
    """The same layers without what is wrong with them. The clothes are left out."""
    order = [name for name in ORDER if name in raw]
    alpha = {name: raw[name][1] for name in order}
    colour = {name: raw[name][0] for name in order}
    if "hair_front" in raw:
        colour["hair_front"], alpha["hair_front"] = _all_hair(picture, colour, alpha)
    shows, bare = {}, np.ones(picture.shape[:2], np.float32)
    for name in reversed(order):
        shows[name] = bare  # the share of the light that nothing in front takes away
        bare = bare * (1 - alpha[name])
    made: dict[str, Art] = {}
    below = np.full(picture.shape, 255, np.float32)
    for name in order:
        art, mine = _seen(name, picture, colour[name], below, alpha, shows[name])
        if name == "face":
            eyes = [alpha[eye] for eye in ("iris_r", "iris_l") if eye in alpha]
            brow = int(np.nonzero(np.max(eyes, axis=0) > 0.5)[0].min()) if eyes else 0
            art = _even(art, alpha[name], shows[name], mine, brow)
        elif name == "neck":
            art = _even(art, alpha[name], shows[name], mine)
        elif name == "hair_back":
            art = _deep(art, mine)
        if name not in CLOTHES:
            made[name] = art, alpha[name]
        below = below + (art - below) * alpha[name][..., None]
    if "neck" in made and "face" in made:
        made["neck"] = _longer(_as_light(made["neck"], made["face"]), made["neck"][1])
    if {"face", "mouth", "iris_r", "iris_l"} <= made.keys():
        made["nose"] = _nose(
            *made["face"], *(made[part][1] for part in ("iris_r", "iris_l", "mouth"))
        )
    return {name: made[name] for name in ORDER if name in made}


def _nose(skin: Field, face: Field, right: Field, left: Field, mouth: Field) -> Art:
    """The side of the nose, drawn at its place. Nothing in the picture of the head shows it."""
    eyes = [_middle(right), _middle(left)]
    level = round((eyes[0][1] + eyes[1][1]) / 2)
    unit = np.count_nonzero(face[level] > 0.5) / 2
    x, y = nose.find(skin, eyes[0], eyes[1], _middle(mouth)[1])
    around = skin[
        round(y - 0.3 * unit) : round(y + 0.2 * unit), round(x - unit / 4) : round(x + unit / 4)
    ]
    art, alpha = nose.draw(np.median(around.reshape(-1, 3), axis=0), unit)
    left_, top = round(x - alpha.shape[1] / 2), round(y + HIGH[0] * unit)
    whole = np.full(skin.shape, np.median(around.reshape(-1, 3), axis=0), np.float32)
    solid = np.zeros(face.shape, np.float32)
    view = slice(top, top + alpha.shape[0]), slice(left_, left_ + alpha.shape[1])
    whole[view], solid[view] = art, alpha
    return whole, solid


def _middle(alpha: Field) -> tuple[float, float]:
    ys, xs = np.nonzero(alpha > 0.5)
    return float(xs.mean()), float(ys.mean())


def _seen(
    name: str, picture: Field, art: Field, below: Field, alpha: Mapping[str, Field], bare: Field
) -> tuple[Field, Mask]:
    """The layer with the painting where nothing covers it, and where that is."""
    own = alpha[name]
    if name.startswith("eyewhite"):
        # Its rim is a drawn line in the layer, and skin in the painting.
        inside = cv2.distanceTransform((own > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        sure = bare * own > 0.95
        some = np.where(sure[..., None], picture, art)
        return spread(some, sure | (inside > WHITE)), sure
    if name.startswith(("lash", "brow", "mouth")):
        # Fine lines are half transparent. What lies below them has to be taken out.
        sure = (bare > 0.97) & (own > THIN)
        lift = np.maximum(own, THIN)[..., None]
        line = np.clip((picture - below * (1 - lift)) / lift, 0, 255)
        some = np.where(sure[..., None], line, art).astype(np.float32)
        return spread(some, sure | ((own > THIN) & (bare < 0.97))), sure
    held = bare * own
    if name == "hair_front":  # the painter lets the brows show through the fringe
        held = held * ~_near(alpha, ("brow_r", "brow_l"), 5)
    sure = cv2.erode(held, np.ones((3, 3), np.uint8)) > 0.97
    share = _soft(sure * 1.0, 1.2) * sure
    some = art + (picture - art) * share[..., None]
    # The rim gets its colour from further in, or a pale line stays around the layer.
    return spread(some.astype(np.float32), own > FULL), sure


def _all_hair(
    picture: Field, colour: Mapping[str, Field], alpha: Mapping[str, Field]
) -> tuple[Field, Field]:
    """The hair in front with all that no layer has. Outside it ends as softly as the painting."""
    held = np.max(list(alpha.values()), axis=0)
    hairy = np.maximum(alpha["hair_front"], alpha.get("hair_back", 0)) > 0.5
    ground, ink, _ = matte(np.clip(picture, 0, 255).astype(np.uint8), held > 0.5, hairy)
    lost = (held < 0.5) & (ground > 0.02)
    # Only whole locks. The other layers miss no more than a thin line along their edge.
    count, label, stats, _ = cv2.connectedComponentsWithStats(lost.astype(np.uint8), connectivity=8)
    others = [some for name, some in alpha.items() if not name.startswith("hair")]
    beside = _far(hairy) < _far(np.max(others, axis=0) > 0.5) if others else lost
    mine = label[lost & beside].astype(np.int64)
    hangs = np.bincount(mine, minlength=count) > 0.5 * stats[:, cv2.CC_STAT_AREA]
    hangs &= stats[:, cv2.CC_STAT_AREA] >= STRAND
    lost &= hangs[label]
    seam = cv2.dilate(lost.astype(np.uint8), np.ones((2 * SEAM + 1,) * 2, np.uint8)) > 0
    seam &= hairy
    share = np.where(lost | seam, ground, 0).astype(np.float32)
    both = np.maximum(alpha["hair_front"], share)
    takes = (lost | seam)[..., None]
    return np.where(takes, ink, colour["hair_front"]).astype(np.float32), both.astype(np.float32)


def _even(art: Field, alpha: Field, bare: Field, sure: Mask, brow: int | None = None) -> Field:
    """Skin without the shadows of what lies in front of it. The outline stays. Above the row
    `brow` everything darker than the rest is shadow. A neck has no such row and gets one colour.
    """
    covered = cv2.dilate((bare < 0.9).astype(np.uint8), _disc(NEAR)) > 0
    inside = cv2.distanceTransform((alpha > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    known = sure & ~covered & (inside > RIM)
    if known.sum() < LEAST:
        return art
    if brow is None:
        flat = np.broadcast_to(np.median(art[known], axis=0), art.shape).astype(np.float32)
        known = np.zeros_like(known)
    else:
        light = _soft(art.max(-1) * 0.3 + art.min(-1) * 0.7, 3)
        known[:brow] &= light[:brow] > np.median(light[known]) - SHADE
        flat = _soft(spread(art, known), 14)
    share = _soft(known * 1.0, 4) * known
    # A line is darker than the skin a few pixels further in.
    body = (alpha > 0.5).astype(np.float32)
    around = _soft(art * body[..., None], RIM) / np.maximum(_soft(body, RIM), 1e-3)[..., None]
    line = np.clip(art / np.maximum(around, 1), 0, 1)
    edge = np.clip(1 - inside / RIM, 0, 1)[..., None]
    drawn = flat * (1 - edge * (1 - line))
    # Where the edge itself shows, it is right already.
    seen = _soft((sure & ~covered) * 1.0, 2) * (brow is not None)
    share = np.maximum(share, seen * (inside <= RIM))
    return (drawn + (art - drawn) * share[..., None]).astype(np.float32)


def _deep(art: Field, sure: Mask) -> Field:
    """Hair behind the neck. It continues what shows and gets darker."""
    if sure.sum() < LEAST:
        return art
    far = cv2.distanceTransform((~sure).astype(np.uint8), cv2.DIST_L2, 5)
    flat = _soft(spread(art, sure), 6)
    dim = 1 - (1 - DARK) * np.clip(far / DEEP, 0, 1)
    share = _soft(sure * 1.0, 2) * sure
    behind = flat * dim[..., None]
    return (behind + (art - behind) * share[..., None]).astype(np.float32)


def _as_light(neck: Art, face: Art) -> Field:
    """The colour of the face on the neck. A painter makes it darker, and the light does so too."""
    tones = [
        np.median(some[0][cv2.erode(some[1], _disc(RIM)) > 0.97], axis=0) for some in (neck, face)
    ]
    if any(np.isnan(tone).any() for tone in tones):
        return neck[0]
    return np.clip(neck[0] * (tones[1] / np.maximum(tones[0], 1)), 0, 255).astype(np.float32)


def _near(alpha: Mapping[str, Field], names: Sequence[str], far: int) -> Mask:
    """Where one of these layers is, and `far` pixels around it."""
    some = [alpha[name] for name in names if name in alpha]
    if not some:
        return np.zeros(next(iter(alpha.values())).shape, bool)
    return cv2.dilate((np.max(some, axis=0) > 0.02).astype(np.uint8), _disc(far)) > 0


def _far(mask: Mask) -> Field:
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)


def _soft(art: NDArray[np.floating[Any]], sigma: float) -> Field:
    return cast(Field, cv2.GaussianBlur(art.astype(np.float32), (0, 0), sigma))


def _longer(colour: Field, alpha: Field) -> Art:
    """The neck goes on behind the jaw. As she turns, its upper corners would show."""
    rows = np.flatnonzero((alpha > 0.9).any(1))
    if not len(rows):
        return colour, alpha
    first = int(rows[0]) + SEAM
    colour, alpha, start = colour.copy(), alpha.copy(), max(0, first - round(LONGER * len(alpha)))
    colour[start:first], alpha[start:first] = colour[first], alpha[first]
    return colour, alpha


def _disc(radius: int) -> NDArray[np.uint8]:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2).astype(np.uint8)


def without_scraps(
    layer: Path, corner: Sequence[int], raw: Field, box: Sequence[int], line: int
) -> None:
    """Clothes of the figure, with their upper left `corner`, lose what the run on the head does
    not see as clothes. Bits of the outline of hair and neck stick to the collar. Below the row
    `line` the shoulders keep theirs."""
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


def save(folder: Path, sets: Mapping[str, Mapping[str, Art]], box: Sequence[int]) -> None:
    """The usual face has the name "". Of the others only the parts that change are used."""
    pieces = []
    side = CLOSE
    for feeling, made in sets.items():
        for part, (colour, alpha) in made.items():
            if feeling and part not in FACE_PARTS:
                continue
            side = alpha.shape[0]
            rows, columns = np.nonzero(alpha > 0.01)
            top, left = max(0, int(rows.min()) - 2), max(0, int(columns.min()) - 2)
            view = slice(top, rows.max() + 3), slice(left, columns.max() + 3)
            name = f"{feeling}_{part}" if feeling else part
            art = np.dstack([colour, alpha * 255])[view]
            _, data = cv2.imencode(".png", np.rint(np.clip(art, 0, 255)).astype(np.uint8))
            (folder / f"{name}.png").write_bytes(data.tobytes())
            pieces.append(Piece(name=name, slot=part, left=left, top=top))
    about = Closeup(side=side, box=(box[0], box[1], box[2], box[3]), pieces=pieces)
    (folder / "close.json").write_text(about.model_dump_json(indent=1), encoding="utf-8")


def read_picture(path: Path) -> Field:
    art = read(path)
    assert art is not None
    return art[..., :3].astype(np.float32)
