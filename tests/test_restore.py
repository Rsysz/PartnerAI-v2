"""C2 · Check the composite and what small painted parts reveal when they move apart."""

import json
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from partnerai.spine.production.layers import single
from partnerai.spine.production.restore import (
    Discs,
    Labels,
    Layer,
    Mask,
    Part,
    Pixels,
    _skin,
    _touching,
    _without_spurs,
    correct,
    flat,
    read_run,
    restore,
    save_run,
)

Colour = tuple[int, int, int]
Shape = tuple[Mask, Colour]

SIZE = 240
INK, CREAM, BLUE = (30, 20, 30), (170, 205, 230), (190, 120, 60)  # BGR
NAVY, SKIN, HAIR = (90, 50, 40), (200, 215, 245), (40, 30, 35)
ORDER = ["handwear_r", "topwear"]


def box(left: int, top: int, right: int, bottom: int) -> Mask:
    mask = np.zeros((SIZE, SIZE), bool)
    mask[top:bottom, left:right] = True
    return mask


def paint(*shapes: Shape, line: int = 3) -> Pixels:
    """Paint outlined shapes from back to front on white."""
    art = np.full((SIZE, SIZE, 3), 255, np.uint8)
    for mask, colour in shapes:
        art[mask] = INK
        art[cv2.erode(mask.astype(np.uint8), np.ones((2 * line + 1,) * 2, np.uint8)) > 0] = colour
    return art


def layer(mask: Mask, art: NDArray[np.integer[Any]]) -> Layer:
    """A See-through layer in read_run coordinates."""
    return (slice(0, SIZE), slice(0, SIZE)), art.astype(np.float32), mask.astype(np.float32) * 255


def whole(part: Part) -> Pixels:
    """Place one restored part on the full canvas."""
    left, top, art = part
    out = np.zeros((SIZE, SIZE, 4), np.uint8)
    out[top : top + art.shape[0], left : left + art.shape[1]] = art
    return out


def sleeve(
    drawn: int = 150, fold: bool = True, shift: int = 2, discs: Discs | None = None
) -> tuple[dict[str, Part], Labels, Pixels]:
    """The top mask misses shift pixels of outline. The sleeve extends to drawn
    under the top, with a hidden fold and a lighter colour than the painting."""
    arm, body = box(20, 100, 150, 140), box(110, 60, 210, 200)
    painting = paint((arm, BLUE), (body, CREAM))
    own = np.clip(paint((arm, BLUE)).astype(int) + 12, 0, 255)
    if fold:
        own[103:137, 134:140] = NAVY
    parts, owner = restore(
        painting,
        ORDER,
        {
            "handwear_r": layer(arm & box(0, 0, drawn, SIZE), own),
            "topwear": layer(box(110 + shift, 60, 210, 200), painting),
        },
        discs=discs,
    )
    return parts, owner, painting


def test_the_parts_add_up_to_the_painting() -> None:
    parts, owner, painting = sleeve()
    back, _ = flat(parts, ORDER, owner.shape)
    assert np.abs(back - painting).max() <= 10


def test_the_outline_goes_with_the_part_in_front() -> None:
    parts, owner, _ = sleeve()
    arm, body = whole(parts["handwear_r"]), whole(parts["topwear"])
    assert (owner[104:136, 110:113] == 1).all()
    # No line stays on the sleeve.
    assert arm[120, 104:112, 2].min() > 50
    assert body[120, 111, :3].max() < 60


def test_what_was_hidden_is_what_the_model_drew() -> None:
    parts, _, _ = sleeve()
    arm = whole(parts["handwear_r"])
    # Keep the fold.
    assert np.abs(arm[120, 136, :3].astype(int) - NAVY).max() < 20
    # Match the original blue.
    assert np.abs(arm[120, 128, :3].astype(int) - BLUE).max() < 5
    assert arm[120, 145, 3] == 255
    # Stay inside the painted outline.
    assert not (arm[:97, 112:, 3].any() or arm[143:, 112:, 3].any() or arm[:, 152:, 3].any())


def test_a_seam_without_hidden_art_gets_a_strip_underneath() -> None:
    parts, _, _ = sleeve(drawn=112)
    arm = whole(parts["handwear_r"])
    assert (arm[108:132, 113:125, 3] == 255).all()
    assert np.abs(arm[120, 113:125, :3].astype(int) - BLUE).max() < 12
    assert not arm[:, 142:, 3].any()


def test_a_joint_is_filled_only_where_nothing_was_drawn() -> None:
    disc = {"handwear_r": [(130, 120, 30)]}
    parts, _, _ = sleeve(discs=disc)
    arm = whole(parts["handwear_r"])
    # The sleeve cap is complete, so it needs no disc.
    assert not arm[:97, 112:, 3].any()
    parts, _, _ = sleeve(drawn=112, discs=disc)
    arm = whole(parts["handwear_r"])
    assert arm[100, 130, 3] and arm[140, 130, 3]


def test_a_sleeve_cap_drawn_past_the_joint_gets_no_disc() -> None:
    parts, _, _ = sleeve(drawn=134, discs={"handwear_r": [(130, 120, 30)]})
    assert not whole(parts["handwear_r"])[:97, 112:, 3].any()


def test_hidden_cloth_hanging_by_a_point_is_dropped() -> None:
    seen, hidden = np.zeros((2, 80, 80), bool)
    seen[20:60, 10:40] = True
    hidden[25:55, 40:52] = True
    spur = np.fromfunction(lambda y, x: (x - 52 >= abs(y - 40)) & (x < 60), (80, 80))
    kept = _without_spurs(hidden | spur, seen)
    assert kept[29:51, 40:52].all()
    assert not kept[:, 56:].any()


def test_hair_and_face_do_not_get_a_deep_strip() -> None:
    back, face = box(40, 40, 200, 200), box(70, 70, 170, 230)
    painting = paint((back, HAIR), (face, SKIN))
    parts, _ = restore(
        painting,
        ["hair_back", "face"],
        {"hair_back": layer(back & ~face, painting), "face": layer(face, painting)},
    )
    hair = whole(parts["hair_back"])
    assert hair[120, 71, 3]
    # Motion reveals the true edge of the hair.
    assert not hair[76:200, 76:164, 3].any()


def test_nothing_is_hidden_inside_the_boots() -> None:
    leg, boot = box(90, 20, 150, 200), box(80, 140, 160, 220)
    painting = paint((leg, NAVY), (boot, CREAM))
    layers = {"legwear": layer(leg, paint((leg, NAVY))), "shoes": layer(boot, painting)}
    parts, _ = restore(painting, ["legwear", "shoes"], layers)
    assert not whole(parts["legwear"])[146:, :, 3].any()


def skirt(reach: int, *more: Shape) -> tuple[Pixels, Labels]:
    """The hem ends at y=125 but the mask extends to reach."""
    top, skirt = box(60, 40, 180, 125), box(50, 110, 190, 220)
    painting = paint((skirt, NAVY), (top, CREAM), *more)
    parts, owner = restore(
        painting,
        ["bottomwear", "topwear"],
        {
            "bottomwear": layer(skirt & ~box(60, 40, 180, reach), painting),
            "topwear": layer(box(60, 40, 180, reach) & (top | skirt), painting),
        },
    )
    return whole(parts["topwear"]), owner


def test_a_strip_of_the_skirt_goes_back_to_the_skirt() -> None:
    top, owner = skirt(reach=148)
    assert (owner[126:148, 66:174] == 0).all()
    # Cut at the outline and keep it with the top.
    assert (owner[60:125, 66:174] == 1).all()
    assert not top[127:, 66:174, 3].any()


def test_a_corner_in_the_colour_of_the_other_part_stays() -> None:
    """Only a short edge of the matching coat collar touches the sleeve."""
    arm, body = box(20, 60, 112, 200), box(110, 60, 210, 200)
    corner = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(corner, [np.array([(113, 80), (140, 95), (140, 150), (113, 88)])], 1)
    painting = paint((arm, BLUE), (body, CREAM), (corner > 0, BLUE), line=1)
    _, owner = restore(
        painting,
        ORDER,
        {"handwear_r": layer(arm & ~body, painting), "topwear": layer(body, painting)},
    )
    assert (owner[corner > 0] == 1).mean() > 0.95


def test_no_white_is_left_around_dark_hair() -> None:
    big = np.full((4 * SIZE, 4 * SIZE, 3), 255, np.uint8)
    cv2.circle(big, (480, 480), 320, HAIR, -1)
    # A gap between locks, closed at both ends.
    cv2.line(big, (480, 200), (480, 420), (255, 255, 255), 12)
    painting = cast(Pixels, cv2.resize(big, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    hair = (painting.min(-1) < 200) | box(115, 45, 125, 110)
    parts, _ = restore(painting, ["hair_back"], {"hair_back": layer(hair, painting)})
    art = whole(parts["hair_back"]).astype(np.float32)
    on_black = art[..., :3] * art[..., 3:] / 255
    assert on_black.max() < 90
    assert art[52:104, 119, 3].max() < 60
    back, _ = flat(parts, ["hair_back"], painting.shape[:2])
    assert np.abs(back - painting).mean() < 1


def test_the_chin_line_stays_with_the_face() -> None:
    """A slanted, blended chin line extends past the mask. Moving the face
    must leave no broken shadow on the neck."""
    shade, big = (110, 130, 175), np.full((4 * SIZE, 4 * SIZE, 3), 255, np.uint8)
    big[300:900, 360:620] = shade
    chin = np.array([(200, 100), (760, 100), (760, 400), (500, 640), (200, 380)])
    cv2.fillPoly(big, [chin], SKIN)
    cv2.polylines(big, [chin], True, (60, 60, 100), 9)
    painting = cast(Pixels, cv2.resize(big, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    inside = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(inside, [chin // 4], 1)
    neck = box(90, 75, 155, 225)
    layers = {
        "neck": layer(neck & (inside == 0), painting),
        "face": layer(cv2.erode(inside, np.ones((3, 3), np.uint8)) > 0, painting),
    }
    parts, _ = restore(painting, ["neck", "face"], layers)
    skin = whole(parts["neck"])[100:175, 95:150].astype(int)
    left = np.abs(skin[..., :3] - shade).max(-1) * (skin[..., 3] > 0) >= 30
    # Allow a few pixels at the rounded tip of the chin.
    assert left.sum() <= 3


def test_a_ragged_mask_does_not_leave_a_ragged_edge() -> None:
    arm, body, ragged = box(20, 100, 150, 180), box(110, 60, 210, 200), box(110, 60, 210, 200)
    for y in range(100, 180):
        ragged[y, 110 : 110 + (y * 7) % 5] = False
    painting = np.full((SIZE, SIZE, 3), 255, np.uint8)
    # Two dark garments with no line between them.
    painting[arm], painting[body] = NAVY, (100, 58, 46)
    _, owner = restore(
        painting,
        ORDER,
        {"handwear_r": layer(arm & ~ragged, painting), "topwear": layer(ragged, painting)},
    )
    edge = (owner[108:172, 100:125] == 0).sum(1)
    assert edge.max() - edge.min() <= 2


def test_dark_strands_do_not_move_the_border_between_front_and_back_hair() -> None:
    back, front = box(40, 40, 200, 200), box(80, 40, 200, 150)
    painting = paint((back, (70, 60, 65)))
    # A dark strand runs beside the front hair where an outline might be.
    painting[50:190, 77:80] = HAIR
    _, owner = restore(
        painting,
        ["hair_back", "hair_front"],
        {"hair_back": layer(back & ~front, painting), "hair_front": layer(front, painting)},
    )
    assert (owner[60:140, 80:190] == 1).all() and (owner[60:140, 45:80] == 0).all()


def test_a_hole_in_the_front_hair_is_filled() -> None:
    """A missed patch is invisible until the head turns and the front hair moves."""
    back, front, hole = box(40, 40, 200, 200), box(80, 40, 200, 150), box(130, 90, 141, 101)
    painting = paint((back, HAIR))
    layers = {
        "hair_back": layer((back & ~front) | hole, painting),
        "hair_front": layer(front & ~hole, painting),
    }
    _, owner = restore(painting, ["hair_back", "hair_front"], layers)
    assert (owner[hole] == 1).all()


def head(left: int) -> tuple[Labels, Mask, Mask, NDArray[np.intp]]:
    """Back hair fills the left side of a round head. Its mask also takes
    the whole rim and a lock on the far right."""
    ys, xs = np.mgrid[:SIZE, :SIZE]
    around = [
        ((xs - 120) / (80 - thin)) ** 2 + ((ys - 130) / (100 - thin)) ** 2 <= 1 for thin in (0, 8)
    ]
    # A white gap separates the strand from the head except at both ends.
    strand, seam = box(196, 90, 214, 160), box(202, 96, 208, 154)
    front, hair = around[1] & (xs > left), around[0] | strand
    painting = np.full((SIZE, SIZE, 3), 255, np.uint8)
    painting[hair & ~seam] = HAIR
    _, owner = restore(
        painting,
        ["hair_back", "hair_front"],
        {"hair_back": layer(hair & ~front, painting), "hair_front": layer(front, painting)},
    )
    return owner, around[0] & ~front, strand & ~seam & (xs > 209), xs


def test_the_outline_of_the_hair_changes_layers_only_at_the_crown() -> None:
    """A turn separates the layers by a dozen pixels. Switching along the rim
    would cut a notch or break a lock. Only the side rooted in back hair stays there."""
    # The main back hair can reach the crown.
    for left in (78, 119):
        owner, rim, strand, xs = head(left)
        assert (owner[rim & (xs > 122)] == 1).all() and (owner[strand] == 1).all(), left
        assert (owner[rim & (xs < 118)] == 0).all(), left


def test_hair_behind_the_front_hair_does_not_show_beside_it() -> None:
    """Even near visible back hair, the hidden part must recede from the right edge
    or a turn will expose a strip beside the front hair."""
    back, lock = box(40, 40, 200, 200), box(150, 40, 200, 200)
    painting = paint((back, HAIR))
    parts, _ = restore(
        painting,
        ["hair_back", "hair_front"],
        {"hair_back": layer(back, painting), "hair_front": layer(lock, painting)},
    )
    hidden = whole(parts["hair_back"])[..., 3]
    assert (hidden[100:140, 150:180] == 255).all()
    assert not hidden[100:140, 185:].any()
    # At the crown, back hair forms the silhouette and should continue along it.
    assert (hidden[41:43, 150:170] == 255).all()


def eye() -> tuple[dict[str, Part], list[str], Pixels]:
    """Lashes carry some eyelid in the fringe's shadow. Only three pixels
    of lower lid cover the iris."""
    face, white, lashes, lid = (
        box(40, 40, 200, 200),
        box(90, 104, 150, 130),
        box(84, 92, 156, 104),
        box(90, 130, 150, 133),
    )
    shadow, lid_skin = tuple(0.7 * np.array(SKIN)), box(76, 80, 164, 104)
    painting = paint((face, SKIN))
    for mask, colour in ((lid_skin, shadow), (white, BLUE), (lashes, INK), (lid, (120, 110, 170))):
        painting[mask] = colour
    order = ["face", "iris_r", "lash_r"]

    plain = np.full_like(painting, SKIN)
    parts, _ = restore(
        painting,
        order,
        {
            "face": layer(face, np.where(face[..., None], plain, painting)),
            "iris_r": layer(white, painting),
            "lash_r": layer(lid_skin | lashes | lid, painting),
        },
    )
    return parts, order, painting


def test_the_skin_around_the_lashes_only_darkens_what_is_behind() -> None:
    """As the eye slides over hair or ears, the eyelid must leave no bright skin patch."""
    parts, order, painting = eye()
    lash = whole(parts["lash_r"])
    band = lash[82:90, 80:160].astype(float)
    assert (band[..., :3] * band[..., 3:] / 255).max() < 60
    # The lashes themselves stay solid.
    assert lash[95:101, 92:148, 3].min() > 200
    # Keep the lid opaque so a moving iris cannot show through.
    assert lash[130:132, 95:145, 3].min() == 255
    assert np.abs(flat(parts, order, (SIZE, SIZE))[0] - painting).max() < 11


def test_nothing_is_guessed_for_the_lashes_below_the_fringe() -> None:
    """A closing lid would pull it down from there."""
    face, lashes, fringe = box(40, 40, 200, 200), box(84, 92, 156, 110), box(40, 40, 200, 100)
    painting = paint((face, SKIN))
    painting[lashes], painting[fringe] = INK, HAIR
    skin = np.full_like(painting, SKIN)
    lines = {"face": layer(face, skin), "hair_front": layer(fringe, painting)}
    order = ["face", "lash_r", "hair_front"]
    for known in (100, 96):  # the row where See-through ends the lashes
        mask = lashes & box(0, known, SIZE, SIZE)
        parts, _ = restore(painting, order, lines | {"lash_r": layer(mask, painting)})
        rows = np.flatnonzero(whole(parts["lash_r"])[..., 3].any(1))
        assert rows[0] == known and rows[-1] == 109


def test_the_eyeball_stays_inside_the_lower_lid() -> None:
    """Extra iris wider than the lid would show below it during motion."""
    parts, _, _ = eye()
    iris = whole(parts["iris_r"])
    # Thick lashes allow padding.
    assert iris[101:104, 95:145, 3].all()
    assert not iris[132:, :, 3].any()


def test_a_bright_strand_leaves_no_dot_of_face_in_the_hair() -> None:
    """The mask mistakes a highlight for skin. Reclaiming the darker lower strand
    must also remove the last dot of face above."""
    face, hair, strand = box(50, 60, 190, 220), box(40, 30, 200, 130), box(118, 112, 120, 130)
    painting = paint((face, SKIN), (hair, HAIR))
    painting[strand], painting[strand & box(0, 122, SIZE, SIZE)] = (
        SKIN,
        0.4 * np.array(SKIN) + 0.6 * np.array(HAIR),
    )
    layers = {
        "face": layer((face & ~hair) | strand, painting),
        "hair_front": layer(hair & ~strand, painting),
    }
    _, owner = restore(painting, ["face", "hair_front"], layers)
    assert (owner[strand] == 1).all()


def test_a_slanted_line_holds_what_is_behind_it() -> None:
    """Matching colours must not leak through a one-pixel diagonal outline."""
    ys, xs = np.mgrid[:SIZE, :SIZE]
    assert not _touching(xs + ys != 220, xs + ys == 0)[(xs + ys > 220)].any()
    back, front = box(20, 20, 220, 220), box(20, 20, 220, 220) & (xs + ys <= 220)
    painting = paint((back, BLUE), (front, CREAM))
    painting[(xs + ys <= 220) & (xs + ys > 215) & box(40, 40, 180, 180)] = BLUE
    painting[(xs + ys == 220) & back] = INK
    _, owner = restore(
        painting,
        ORDER,
        {"handwear_r": layer(back & ~front, painting), "topwear": layer(front, painting)},
    )
    assert (owner[(xs + ys <= 220) & (xs + ys > 214) & box(60, 60, 160, 160)] == 1).all()


def test_the_cloth_behind_a_line_stays_solid() -> None:
    """Same-colour cloth inside a one-pixel outline only looks like the background."""
    arm, body = box(20, 100, 150, 180), box(110, 60, 210, 200)
    painting = paint((arm, NAVY), (body, NAVY), line=1)
    parts, _ = restore(
        painting,
        ORDER,
        {"handwear_r": layer(arm & ~body, painting), "topwear": layer(body, painting)},
    )
    assert (whole(parts["topwear"])[106:174, 110:116, 3] == 255).all()


def test_the_blurred_pixel_beside_a_line_goes_with_the_line() -> None:
    arm, body = box(20, 100, 150, 180), box(110, 60, 210, 200)
    painting = paint((arm, SKIN), (body, NAVY))
    painting[106:174, 109] = 0.7 * np.array(SKIN) + 0.3 * np.array(INK)
    parts, _ = restore(
        painting,
        ORDER,
        {"handwear_r": layer(arm & ~body, painting), "topwear": layer(body, painting)},
    )
    assert np.abs(whole(parts["handwear_r"])[110:170, 104:112, :3].astype(int) - SKIN).max() < 12


def test_soft_edges_add_up_where_three_parts_meet() -> None:
    big = np.full((4 * SIZE, 4 * SIZE, 3), 255, np.uint8)
    big[160:800, 160:800], big[480:800, 160:800] = SKIN, BLUE
    cv2.circle(big, (480, 480), 200, CREAM, -1)
    cv2.circle(big, (480, 480), 200, INK, 9)
    painting = cast(Pixels, cv2.resize(big, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    ys, xs = np.mgrid[:SIZE, :SIZE]
    disc = (xs - 119.6) ** 2 + (ys - 119.6) ** 2 < 51**2
    order, low = ["legwear", "bottomwear", "topwear"], box(40, 120, 200, 200)
    parts, owner = restore(
        painting,
        order,
        {
            "legwear": layer(box(40, 40, 200, 200) & ~low & ~disc, painting),
            "bottomwear": layer(low & ~disc, painting),
            "topwear": layer(disc, painting),
        },
    )
    back, _ = flat(parts, order, owner.shape)
    assert np.abs(back - painting)[46:194, 46:194].max() <= 10


def test_a_fold_is_not_left_floating_on_the_part_behind() -> None:
    """Return all ten pixels of sleeve taken by the top mask, including the fold."""
    arm, body = box(20, 90, 150, 170), box(110, 60, 210, 200)
    painting = paint((arm, BLUE), (body, CREAM))
    painting[118:142, 103:105] = INK
    _, owner = restore(
        painting,
        ORDER,
        {
            "handwear_r": layer(arm & box(0, 0, 100, SIZE), painting),
            "topwear": layer(body | box(100, 96, 110, 164), painting),
        },
    )
    assert (owner[100:160, 98:106] == 0).all()


def test_what_is_hidden_keeps_away_from_the_outline() -> None:
    arm, body = box(20, 100, 206, 140), box(110, 60, 210, 200)
    painting = paint((arm, BLUE), (body, CREAM))
    parts, _ = restore(
        painting,
        ORDER,
        {"handwear_r": layer(arm, paint((arm, BLUE))), "topwear": layer(body, painting)},
    )
    hidden = whole(parts["handwear_r"])
    assert (hidden[106:134, 112:180, 3] == 255).all()
    # The sleeve tip would show on the other side when the top moves.
    assert not hidden[:, 197:, 3].any()


def test_a_strand_in_the_collar_mask_goes_back_to_the_hair() -> None:
    hair, strand, collar = box(60, 40, 180, 104), box(64, 100, 68, 130), box(80, 100, 160, 200)
    painting = paint((hair, HAIR), (collar, CREAM))
    painting[strand] = HAIR
    _, owner = restore(
        painting,
        ["hair_back", "topwear"],
        {
            "hair_back": layer(hair & ~collar, painting),
            "topwear": layer(collar | (box(64, 104, 80, 130) & (painting.min(-1) < 200)), painting),
        },
    )
    assert (owner[106:128, 65:67] == 0).all()
    # The collar keeps its own outline against white.
    assert (owner[106:190, 80:83] == 1).all()


def test_a_part_with_hardly_anything_left_is_merged_away() -> None:
    top, chain = box(60, 40, 180, 200), box(100, 90, 106, 97)
    painting = paint((top, CREAM))
    painting[chain] = BLUE
    parts, owner = restore(
        painting,
        ["neckwear", "topwear"],
        {"neckwear": layer(chain, painting), "topwear": layer(top & ~chain, painting)},
    )
    assert list(parts) == ["topwear"]
    assert (owner[chain] == 1).all()


def test_the_waistband_goes_straight_up_under_the_top() -> None:
    """The hem rises with the chest and hangs lower at the sides. The waistband
    must reach high with a level top and stay within the waist."""
    top, skirt = (
        box(50, 40, 190, 125) | box(80, 40, 104, 137) | box(136, 40, 160, 137),
        box(90, 110, 150, 220),
    )
    painting = paint((skirt, NAVY), (top, CREAM))
    parts, _ = restore(
        painting,
        ["bottomwear", "topwear"],
        {"bottomwear": layer(skirt & ~top, painting), "topwear": layer(top, painting)},
    )
    band = whole(parts["bottomwear"])
    assert (band[83:125, 92:148, 3] == 255).all()
    # Widen higher up so a slight tilt still covers the corners.
    assert band[100:130, 84, 3].all() and band[100:130, 155, 3].all()
    # Avoid a bulge when the hem lifts.
    assert not (band[134:, 50:86, 3].any() or band[134:, 154:190, 3].any())
    assert not (band[:, 50:82, 3].any() or band[:, 158:190, 3].any())
    assert np.abs(band[90:122, 95:145, :3].astype(int) - NAVY).max() < 15


def test_the_shadow_under_a_hem_goes_on_under_the_cloth() -> None:
    leg, skirt, shadow, dark = (
        box(80, 100, 160, 230),
        box(50, 40, 190, 120),
        box(83, 120, 157, 129),
        (90, 100, 130),
    )
    painting = paint((leg, SKIN))
    painting[shadow] = dark
    painting[skirt] = paint((skirt, NAVY))[skirt]
    parts, _ = restore(
        painting,
        ["legwear", "bottomwear"],
        {"legwear": layer(leg, paint((leg, SKIN))), "bottomwear": layer(skirt, painting)},
    )
    assert np.abs(whole(parts["legwear"])[115:120, 95:145, :3].astype(int) - dark).max() < 40


def test_a_bright_rim_does_not_light_up_everything_behind() -> None:
    """A local correction for a reflection must not brighten the back of the head."""
    back, face = box(30, 30, 210, 210), box(80, 60, 160, 230)
    painting = paint((back, HAIR), (face, SKIN))
    painting[60:200, 66:80] = (110, 100, 105)
    parts, _ = restore(
        painting,
        ["hair_back", "face"],
        {"hair_back": layer(back, paint((back, HAIR))), "face": layer(face, painting)},
    )
    assert np.abs(whole(parts["hair_back"])[80:180, 115:140, :3].astype(int) - HAIR).max() < 15


def test_a_garment_brings_what_would_be_missing_under_it() -> None:
    """The top tucked into the long skirt is shorter than the original.
    The strip at the waist must change with the skirt."""
    top, skirt, bare = box(60, 40, 180, 110), box(50, 108, 190, 230), box(60, 95, 180, 110)
    painting = paint((top, CREAM), (skirt, NAVY))
    layers = {"topwear": layer(top & ~skirt, painting), "bottomwear": layer(skirt, painting)}
    order = ["topwear", "bottomwear"]
    _, plain = restore(painting, order, layers)
    _, worn = restore(painting, order, layers, worn=("bottomwear",), bare=bare)
    assert (plain[95:104, 66:174] == 0).all()
    assert (worn[95:104, 66:174] == 1).all()
    assert (worn[50:94, 66:174] == 0).all()


@pytest.mark.parametrize("square", [False, True])
def test_a_run_keeps_its_place(tmp_path: Path, square: bool) -> None:
    art = np.zeros((20, 30, 4), np.uint8)
    art[4:16, 5:25] = (*BLUE, 255)

    folder = tmp_path / str(square)
    save_run(folder, {"topwear": (40, 60, art)}, {"topwear": "topwear"}, (100, 160), b"", square)
    meta = json.loads((folder / "layers.json").read_text(encoding="utf-8"))
    assert (meta["width"], meta["height"]) == ((160, 160) if square else (100, 160))
    view, colour, alpha = read_run(folder, (100, 160))["topwear"]
    seen = np.zeros((160, 100), bool)
    seen[view] = alpha > 128
    assert seen[64:76, 45:65].all()
    assert int(seen.sum()) == 240
    assert np.abs(colour[alpha > 128] - BLUE).max() < 1


def test_both_runs_of_a_painting_are_used(tmp_path: Path) -> None:
    """The full run pads to a square. Only head parts use the enlarged crop,
    even when the runs share tags."""
    size, head_box = (120, 200), [30, 20, 90, 80]
    head, body = np.zeros((200, 120), bool), np.zeros((200, 120), bool)
    head[24:76, 34:86], body[70:190, 20:100] = True, True
    painting = np.full((200, 120, 3), 255, np.uint8)
    painting[body], painting[head] = NAVY, SKIN
    tmp_path.joinpath("full/parts").mkdir(parents=True)
    tmp_path.joinpath("head/parts").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "painting.png"), painting)

    def run(
        folder: str, name: str, mask: Mask, colour: Colour, grid: int, k: int, shift: int
    ) -> None:
        wide = (
            cv2.resize(mask.astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST) > 0
        )
        ys, xs = np.nonzero(wide)
        art = np.dstack([np.full((*wide.shape, 3), colour, np.uint8), wide.astype(np.uint8) * 255])[
            ys.min() : ys.max() + 1, xs.min() : xs.max() + 1
        ]
        cv2.imwrite(str(tmp_path / folder / "parts" / f"{name}.png"), art)
        info = {"name": name, "left": int(xs.min()) + shift, "top": int(ys.min())}
        meta = {"width": grid, "height": grid, "layers": [info]}
        (tmp_path / folder / "layers.json").write_text(json.dumps(meta))

    run("full", "topwear", body, NAVY, 400, 2, 80)
    run("head", "face", head[20:80, 30:90], SKIN, 240, 4, 0)
    correct(
        tmp_path / "painting.png",
        tmp_path / "clean",
        [["topwear", "full", "topwear"], ["face", "head", "face"]],
        tmp_path / "full",
        tmp_path / "head",
        head_box,
    )
    found = read_run(tmp_path / "clean", size)
    # See-through lists the front first.
    assert list(found) == ["face", "topwear"]
    view, _, alpha = found["face"]
    seen = np.zeros((200, 120), bool)
    seen[view] = alpha > 128
    assert (seen ^ head).sum() < 60


def test_a_sleeve_is_lined_up_with_her_own_arm_at_the_elbow(tmp_path: Path) -> None:
    """The coat sleeve sits eight pixels too far right. Centre the elbow on her arm,
    keep the shoulder and palm fixed and move the reference painting for rig-c."""
    arm, coat, body = box(100, 20, 130, 220), box(103, 20, 143, 220), box(150, 20, 200, 220)
    plan = [["handwear_r", "full", "handwear-r"], ["topwear", "full", "topwear"]]
    for name, sleeve in (("own", arm), ("coat", coat)):
        painting = paint((sleeve, BLUE), (body, CREAM))
        cv2.imwrite(str(tmp_path / f"{name}.png"), painting)
        parts = {
            part: (0, 0, np.dstack([painting, mask.astype(np.uint8) * 255]))
            for part, mask in (("handwear_r", sleeve), ("topwear", body))
        }
        save_run(tmp_path / name, parts, {part: tag for part, _, tag in plan}, (SIZE, SIZE), b"")
    joints = {"handwear_r": [[115 / SIZE, y / SIZE] for y in (30, 120, 210)]}

    def middle(folder: Path, y: int) -> float:
        row = np.flatnonzero(whole_tag(folder, "handwear-r")[y] > 128)
        return float((row[0] + row[-1]) / 2)

    # Leave an arm alone if the swap doesn't use it.
    for worn, elbow in ((["handwear_r"], 114.5), (["topwear"], 122.5)):
        out = tmp_path / f"clean{elbow}"
        correct(
            tmp_path / "coat.png",
            out,
            plan,
            tmp_path / "coat",
            base=tmp_path / "own",
            worn=worn,
            arms=joints,
        )
        assert middle(out, 120) == pytest.approx(elbow, abs=1, rel=0)
        for y in (32, 208):
            assert middle(out, y) == pytest.approx(122.5, abs=0.6, rel=0)
        assert (out / "painting.png").exists() == (worn == ["handwear_r"])
    moved = cv2.imread(str(tmp_path / "clean114.5/painting.png"))
    assert moved is not None
    assert np.abs(moved[118:122, 100:129].astype(int) - BLUE).max() < 10
    assert moved[118:122, 137:147].min() > 245


def whole_tag(folder: Path, tag: str) -> NDArray[np.float64]:
    """Lay the saved layer's alpha over the full canvas."""
    view, _, alpha = read_run(folder, (SIZE, SIZE))[tag]
    out = np.zeros((SIZE, SIZE))
    out[view] = alpha
    return out


def test_the_compiler_sees_one_run_of_the_corrected_layers(tmp_path: Path) -> None:
    where = tmp_path / "set"
    for folder, tags in (
        ("layers/clean", ["face", "neck", "topwear"]),
        ("alt/wink/layers/clean", ["neck"]),
    ):
        (where / folder).mkdir(parents=True)
        (where / folder / "layers.json").write_text(
            json.dumps({"width": 64, "height": 96, "layers": [{"name": tag} for tag in tags]})
        )
    cfg = {
        "seethrough": {"head_box": [1, 2, 3, 4], "resolution": 1280, "seed": 7},
        "assemble": {
            "plan": [
                ["hair_back", "head", "back hair"],
                ["neck", "head", "neck"],
                ["topwear", "full", "topwear"],
                ["face", "head", "face"],
            ],
            "extend_below_crop": ["neck"],
            "alternates": [
                {"name": "wink", "source": "alt/wink/painting.png", "parts": ["face", "neck"]}
            ],
        },
    }
    (where / "alt/wink/layers/clean/painting.png").touch()
    # After a sleeve moves, compare against the shifted painting.
    assert (
        single(where, cfg)["assemble"]["alternates"][0]["source"]
        == "alt/wink/layers/clean/painting.png"
    )
    (where / "alt/wink/layers/clean/painting.png").unlink()
    made = single(where, cfg)
    assert made["seethrough"] == {"resolution": 96, "seed": 7}
    # Omit missing layers.
    assert made["assemble"]["plan"] == [
        ["neck", "full", "neck"],
        ["topwear", "full", "topwear"],
        ["face", "full", "face"],
    ]
    assert made["assemble"]["extend_below_crop"] == []
    assert made["assemble"]["alternates"] == [
        {
            "name": "wink",
            "source": "alt/wink/painting.png",
            "full": "alt/wink/layers/clean",
            "head": "alt/wink/layers/clean",
            "head_box": [1, 2, 3, 4],
            "parts": ["neck"],
            "hides": ["face"],
        }
    ]


def test_the_face_ends_at_the_chin_and_the_line_of_a_lock_belongs_to_the_hair() -> None:
    order = ["hair_back", "neck", "topwear", "face"]
    owner = np.full((40, 40), 0, np.int16)
    owner[:, 10:30] = 1
    owner[:26, 5:35] = 3  # by its colour the shadow below the chin went to the face
    drawn = {i: np.zeros(owner.shape, bool) for i in range(4)}
    drawn[0][:, :] = drawn[3][:15, 5:35] = drawn[1][:, 13:30] = True
    _skin(owner, order, drawn)
    assert (owner[:18, 5:35] == 3).all()  # its own outline stays
    assert (owner[19:, 13:30] == 1).all() and (owner[19:, 5:13] == 0).all()
