"""C1: of a painting that was made for clothes, only the clothes stay."""

import numpy as np

from partnerai.spine.production.tidy import tidy

SKIN, RED, BLACK, NAVY = (150, 180, 230), (40, 40, 200), (30, 25, 25), (90, 40, 30)
SIZE = (160, 120)


def box(top, bottom, left, right):
    mask = np.zeros(SIZE, bool)
    mask[top:bottom, left:right] = True
    return mask


SWEATER, SKIRT = box(20, 70, 30, 90), box(70, 100, 35, 85)
JACKET = box(20, 80, 35, 85)


def paint(*areas):
    picture = np.full((*SIZE, 3), 255, np.uint8)
    for mask, colour in areas:
        picture[mask] = colour
    return picture


def layer(mask, colour=RED):
    everything = slice(0, SIZE[0]), slice(0, SIZE[1])
    colours = np.zeros((*SIZE, 3), np.float32) + np.array(colour, np.float32)
    return everything, colours, mask.astype(np.float32) * 255


BASE = paint((SWEATER, NAVY), (SKIRT, BLACK))


def dress(painting, worn):
    return tidy(painting, BASE, {"topwear": layer(worn)}, SWEATER, SKIRT)


def test_a_second_skirt_below_the_hem_gives_way_to_her_own():
    made = dress(paint((SKIRT, BLACK), (box(80, 95, 35, 85), RED), (JACKET, RED)), JACKET)
    assert (made[JACKET] == RED).all()
    assert (made[SKIRT & ~JACKET] == BLACK).all()


def test_scraps_and_the_rim_of_the_old_clothes_disappear():
    scrap, tint = box(40, 43, 100, 103), box(30, 60, 86, 89)
    painting = paint((SKIRT, BLACK), (JACKET, RED), (scrap, RED), (tint, (225, 235, 240)))
    made = dress(painting, JACKET | scrap)
    assert (made[~JACKET & ~SKIRT] == 255).all()


def test_white_fur_gets_a_line_and_dark_cloth_keeps_its_own_edge():
    fur = box(20, 40, 35, 85)
    made = dress(paint((SKIRT, BLACK), (JACKET, RED), (fur, (250, 252, 253))), JACKET)
    rim = made[20:23, 45:75].min(axis=(0, 2))
    assert (rim < 170).all()  # it cannot run out into the ground any more
    assert (made[26:38, 45:75] == (250, 252, 253)).all()
    assert (made[50:70, 35:85] == RED).all()
