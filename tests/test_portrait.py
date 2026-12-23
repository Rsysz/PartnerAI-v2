"""C1 · The head that is painted on its own: where it is, and which half is mirrored."""

import numpy as np
from PIL import Image, ImageDraw

from partnerai.spine.production import painting, portrait

EYES, LINE = 304, 479
"""Rows of the pose in the full painting."""


def figure(shift: int = 0) -> Image.Image:
    """A face with an ear on the left of the picture and hair over the other one. The hair on the
    right throws a shadow on the collar."""
    image = Image.new("RGB", painting.FULL, "white")
    pen, x = ImageDraw.Draw(image), 832 + shift
    pen.ellipse((x - 165, 120, x + 165, 470), fill=(30, 25, 40))
    pen.rectangle((x - 118, EYES, x - 80, EYES + 60), fill=(250, 210, 190))
    pen.ellipse((x - 85, 200, x + 85, 450), fill=(255, 225, 210))
    for side in (-1, 1):
        pen.ellipse(
            (x + side * 48 - 14, EYES - 4, x + side * 48 + 14, EYES + 30), fill=(90, 70, 150)
        )
    pen.rectangle((x - 85, 180, x + 85, 285), fill=(30, 25, 40))
    pen.rectangle((x - 60, 445, x + 60, 700), fill=(220, 215, 210))
    pen.rectangle((x, 445, x + 60, LINE), fill=(150, 145, 140))
    pen.rectangle((x - 300, 520, x - 200, 700), fill="blue")
    return image


def test_the_head_is_found_where_the_face_really_is() -> None:
    for shift in (-15, 0, 12):
        head = portrait.find(figure(shift), painting.pose())
        left, top, right, bottom = head.box
        assert (head.eyes, head.line) == (EYES, LINE)
        assert abs(head.middle - 832 - shift) <= 1
        assert right - left == bottom - top and top < 120 and bottom > LINE
        assert left < 832 + shift - 165 and right > 832 + shift + 165


def test_the_half_with_the_covered_ear_is_on_both_sides() -> None:
    whole = figure()
    head = portrait.find(whole, painting.pose())
    made = np.asarray(portrait.even(whole, head)).astype(int)
    before = np.asarray(whole).astype(int)
    # The ear is gone, although the picture had one on the left.
    assert before[EYES + 30, head.middle - 100].sum() > 600
    assert made[EYES + 30, head.middle - 100].sum() < 120
    upper = made[EYES : EYES + 120]  # the crown above keeps its own shine
    left = upper[:, head.middle - 160 : head.middle][:, ::-1]
    np.testing.assert_array_equal(left, upper[:, head.middle : head.middle + 160])
    # The collar is the lit one on both sides, and below the shoulders nothing changes.
    collar = made[455:465, head.middle - 40 : head.middle + 40]
    assert collar.min() > 200
    np.testing.assert_array_equal(made[LINE:], before[LINE:])


def test_only_the_head_is_painted_again_and_not_the_collar() -> None:
    head = portrait.find(figure(), painting.pose())
    mask = np.asarray(portrait.area(head))
    scale = portrait.CLOSE / (head.box[2] - head.box[0])
    at = lambda x, y: mask[round((y - head.box[1]) * scale), round((x - head.box[0]) * scale)]  # noqa: E731
    assert mask.shape == (portrait.CLOSE, portrait.CLOSE)
    assert at(head.middle, EYES) == 255 and at(head.middle - 150, LINE - 20) == 255
    assert at(head.middle, LINE - 10) == 0 and at(head.middle - 150, LINE + 20) == 0


def test_the_small_copy_leaves_the_rest_of_the_figure_alone() -> None:
    whole = figure()
    head = portrait.find(whole, painting.pose())
    red = Image.new("RGB", (portrait.CLOSE, portrait.CLOSE), "red")
    made, before = np.asarray(portrait.into(whole, red, head.box)), np.asarray(whole)
    left, top, right, bottom = head.box
    assert tuple(made[EYES, head.middle]) == (255, 0, 0)
    outside = np.ones(made.shape[:2], bool)
    outside[top:bottom, left:right] = False
    np.testing.assert_array_equal(made[outside], before[outside])


def test_the_mole_lies_under_her_own_left_eye_and_keeps_the_alpha() -> None:
    skin = Image.new("RGBA", (1280, 1280), (255, 225, 210, 200))
    made = np.asarray(portrait.mole(skin, (770, 594), "left", 1280))
    dark = np.argwhere(made[..., 0] < 120)
    y, x = dark.mean(0)
    assert 795 < x < 812 and 645 < y < 660 and 30 < len(dark) < 90
    assert (made[..., 3] == 200).all()


def test_an_older_person_keeps_the_pose_she_was_painted_in() -> None:
    now = painting.pose()
    larger = {name: [416 + (x - 416) / 0.95, y / 0.95] for name, (x, y) in now["points"].items()}
    same = np.asarray(painting.pose_picture(now))
    other = np.asarray(painting.pose_picture({**now, "points": larger}))
    low = [int(np.flatnonzero(art.max((1, 2)) > 60)[-1]) for art in (same, other)]
    assert abs(low[1] - low[0] / 0.95) <= 2
