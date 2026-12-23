import numpy as np
import pytest
from PIL import Image
from test_depth import SIZE, drawn_head, measured

from partnerai.spine.closeup import SIDE_HAIR
from partnerai.spine.production import closeup, sides, splitting
from partnerai.spine.production.jobs import Queue
from partnerai.spine.production.painting import Drawing
from partnerai.spine.production.work import Tools, Work
from partnerai.spine.relief import FULL_TRAVEL, _shown_while_near

FULL = FULL_TRAVEL["head_x"][1]
BACKGROUND = 230


@pytest.fixture(scope="module")
def layers():
    return drawn_head()


@pytest.fixture(scope="module")
def head(layers) -> sides.TurnedHead:
    return sides.TurnedHead(layers, measured(layers))


@pytest.fixture(scope="module")
def painting() -> np.ndarray:
    return np.full((SIZE, SIZE, 3), BACKGROUND, np.float32)


@pytest.mark.parametrize("way", [-1, 1])
def test_only_the_hair_that_comes_round_is_painted_anew(head, painting, way) -> None:
    side = head.side(way * FULL, painting)
    columns = np.nonzero(side.mask > 128)[1]
    assert len(columns) > 300
    assert (columns < SIZE / 2).all() if way > 0 else (columns > SIZE / 2).all()
    assert (side.hair[side.mask > 200] > 0.3).all(), "neither her skin nor the background"


@pytest.mark.parametrize("way", [-1, 1])
def test_a_side_goes_back_to_where_it_lies_when_she_looks_ahead(
    head,
    painting,
    layers,
    way,
) -> None:
    side = head.side(way * FULL, painting)
    rest = head.at_rest(way * FULL, side, side.seen)
    assert rest.shape == (SIZE * sides.FINER, SIZE * sides.FINER, 4)
    shown = rest[:: sides.FINER, :: sides.FINER, 3] > 200
    assert shown.sum() > 300
    assert (layers["hair_front"][1][shown] > 0.5).all()
    colour = rest[:: sides.FINER, :: sides.FINER, :3][shown]
    np.testing.assert_allclose(colour, np.full_like(colour, (90, 50, 50)), atol=12)


def test_a_painting_with_skin_among_the_locks_is_not_taken(head, painting) -> None:
    side = head.side(FULL, painting)
    odd = side.seen.copy()
    rows, columns = np.nonzero(side.mask > 128)
    odd[rows[::3], columns[::3]] = (200, 210, 244)
    assert sides.oddness(side, odd) > sides.oddness(side, side.seen)
    assert sides.least_odd(side, [odd, side.seen, odd]) is side.seen


def test_a_side_shows_only_while_it_is_near() -> None:
    for slot, way in SIDE_HAIR.items():
        keys = _shown_while_near(way)
        times, values = [key["time"] for key in keys], [key["value"] for key in keys]
        assert times == sorted(times) and times[0] == 0 and times[-1] == 1, slot
        assert np.interp(0.5, times, values) == 0
        assert np.interp(0.5 + way / 2, times, values) == 1
        assert np.interp(0.5 - way / 2, times, values) == 0


def test_the_sides_are_painted_once(layers, tmp_path, monkeypatch) -> None:
    seeds = []

    class Painter:
        def side_hair(self, head: Image.Image, mask: Image.Image, costume: str, seed: int):
            seeds.append(seed)
            return head

        def rest(self) -> None: ...

        def wanted(self) -> bool:
            return False

    where = Queue(tmp_path).new("毛衣", "sweater", Drawing(checkpoint="", who="", body=""))
    (where / "config.json").write_text('{"generation": {"seed": 7}}', encoding="utf-8")
    Image.new("RGB", (SIZE, SIZE)).save(where / splitting.HEAD_PICTURE)
    monkeypatch.setattr(splitting, "_clean_head_layers", lambda folder: layers)
    monkeypatch.setattr(splitting, "_charts", lambda folder, some: measured(some))
    painter = Painter()
    tools = Tools(painter, painter, None, None, tmp_path, "")
    splitting.side_hair(Work(where, tools))
    assert len(seeds) == splitting.SIDES_TO_CHOOSE_FROM * len(SIDE_HAIR)
    assert len(set(seeds)) == splitting.SIDES_TO_CHOOSE_FROM
    for path in splitting._side_pictures(where).values():
        assert closeup.read_layer(path).shape == (SIZE * sides.FINER, SIZE * sides.FINER, 4)
    splitting.side_hair(Work(where, tools))
    assert len(seeds) == splitting.SIDES_TO_CHOOSE_FROM * len(SIDE_HAIR)


def test_the_hair_behind_goes_on_under_the_locks_in_front() -> None:
    back = np.zeros((SIZE, SIZE), np.float32)
    front = back.copy()
    back[60:330, 120:280] = 1
    front[40:300, 60:160] = front[40:300, 240:340] = 1
    colour = np.full((SIZE, SIZE, 3), (90, 50, 50), np.float32)
    art, alpha = closeup._reaching_under_the_locks((colour, back), front)
    assert alpha[180, 90] > 0.9 and alpha[180, 310] > 0.9
    assert (alpha[:, :60] < 0.05).all(), "nothing sticks out beside the front hair"
    assert (alpha[back > 0.5] == 1).all()
    np.testing.assert_allclose(art[180, 90], (90, 50, 50), atol=2)
