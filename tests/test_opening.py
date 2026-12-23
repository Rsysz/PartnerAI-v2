import numpy as np

from partnerai.spine.production.opening import opening, with_her_own_sweater

CREAM, SHADED, NAVY, STAIN = (210, 216, 228), (190, 196, 208), (70, 48, 46), (30, 60, 90)
SIZE = (300, 240)


def box(top, bottom, left, right):
    mask = np.zeros(SIZE, bool)
    mask[top:bottom, left:right] = True
    return mask


SWEATER, GAP, MARK = box(20, 280, 40, 200), box(20, 220, 80, 160), box(100, 106, 110, 122)
HERS = np.full((*SIZE, 3), CREAM, np.uint8)


def painted(coat, inside):
    picture = np.full((*SIZE, 3), coat, np.uint8)
    picture[GAP] = inside
    picture[MARK] = STAIN
    return picture


def test_the_opening_shows_her_own_sweater_and_the_coat_stays():
    coat = painted(NAVY, SHADED)
    made = with_her_own_sweater(coat, HERS, SWEATER)
    assert (made[box(60, 180, 100, 140)] == CREAM).all()
    outside = SWEATER & ~box(20, 230, 70, 170)
    assert np.array_equal(made[outside], coat[outside])
    assert np.array_equal(made[~SWEATER], coat[~SWEATER])


def test_the_shade_beside_the_lapel_stays():
    made = with_her_own_sweater(painted(NAVY, SHADED), HERS, SWEATER)
    row = made[150, 80:121, 0].astype(int)
    assert row[0] <= SHADED[0] + 3 and row[-1] == CREAM[0]
    assert (np.diff(row[4:]) >= 0).all()


def test_a_closed_coat_has_no_opening():
    closed = np.full((*SIZE, 3), NAVY, np.uint8)
    assert not opening(closed, HERS, SWEATER).any()
    assert np.array_equal(with_her_own_sweater(closed, HERS, SWEATER), closed)
