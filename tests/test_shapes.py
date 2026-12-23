"""C1 and C2 · Another shape for both hands, on an arm of plain colours."""

import math
import shutil
from contextlib import nullcontext

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from partnerai.spine.build import PACKED, read, write
from partnerai.spine.extras import EXTRAS, Extras
from partnerai.spine.production import hands
from partnerai.spine.production.jobs import Queue, load, save
from partnerai.spine.production.painting import Drawing
from partnerai.spine.production.pipeline import make
from partnerai.spine.production.work import Tools, Work

SIZE = (600, 800)
ELBOW, WRIST = np.array([200.0, 300.0]), np.array([110.0, 420.0])
SKIN, PALE = (230, 180, 160), (200, 200, 210)
FIST = hands.SHAPES["fist"]
DRAWING = Drawing(checkpoint="paper", who="a woman", body="standing")


def bones():
    """The arms are mirror images. Her right one is on the left of the picture."""
    rows = []
    for side, way in (("r", 1), ("l", -1)):
        turn = math.degrees(math.atan2(-120, -90 * way))
        for i, (x, y) in enumerate((ELBOW, WRIST), 1):
            at = {"x": way * (x - 300), "y": 800 - y, "rotation": turn}
            rows.append({"name": f"sleeve_{side}{i}", "parent": "root", **at})
    return [{"name": "root"}, *rows]


@pytest.fixture
def person(tmp_path):
    queue = Queue(tmp_path)
    where = queue.new("毛衣", "navy sweater", DRAWING)
    job = load(where)
    job.go_to("pack")
    job.done = True
    save(where, job)
    painting = Image.new("RGB", SIZE, "white")
    pen, ahead = ImageDraw.Draw(painting), (WRIST - ELBOW) / 150
    pen.line([tuple(ELBOW), tuple(WRIST + 50 * ahead)], SKIN, 24)
    painting.save(where / "painting.png")
    (where / "out/parts").mkdir(parents=True)
    hand = Image.new("RGBA", SIZE)
    ImageDraw.Draw(hand).line([tuple(WRIST - 12 * ahead), tuple(WRIST + 50 * ahead)], SKIN, 24)
    x, y, right, bottom = hand.getbbox()
    hand.crop((x, y, right, bottom)).save(where / "out/parts/hand_r.png")
    write(where / "out/parts.json", {"parts": [{"name": "hand_r", "x": x, "y": y}]})
    (where / PACKED).mkdir(parents=True)
    write(where / PACKED / "skeleton.json", {"bones": bones()})
    write(where / "pose.json", {})
    return where


class Artist:
    """A pale fist, half as wide again as her wrist."""

    words = ""

    def hand(self, base, mask, words, avoid, seed, *, strength):
        self.words = words
        made = base.copy()
        pen = ImageDraw.Draw(made)
        pen.rectangle(mask.getbbox(), "white")
        if "nothing" not in self.words:
            pen.rectangle((512 - 80, 500, 512 + 80, 760), PALE)
            pen.ellipse((512 - 160, 260 + seed % 4, 512 + 160, 580), PALE)
        return made

    def rest(self):
        pass


class Card:
    def open(self, go_on):
        return nullcontext()

    def wanted(self):
        return False


def work(where, artist):
    return Work(where, Tools(Card(), artist, None, None, where, ""))


def test_the_forearm_stands_upright_in_the_picture(person):
    base, mask = hands.scene(person, FIST)
    seen = hands.view(person)
    assert base.size == mask.size == (1024, 1024)
    assert seen.back(512, seen.wrist) == pytest.approx(WRIST, abs=0.5)
    arm = np.asarray(base)[..., 2] < 200
    middle = [np.flatnonzero(arm[row]).mean() for row in (seen.wrist + 40, seen.wrist + 100)]
    assert not arm[: seen.wrist - 4].any()  # her open hand would show above a fist
    assert middle == pytest.approx([512, 512], abs=8)
    top, bottom = mask.getbbox()[1], mask.getbbox()[3]
    assert top < seen.wrist < bottom < seen.wrist + 10


def test_a_hand_painted_on_a_leaning_arm_stands_upright_again(person):
    shape = hands.Shape("", high=0.6, lean=50)
    base, mask = hands.scene(person, shape)
    wrist = hands.view(person).wrist
    out = np.array([-math.sin(math.radians(50)), -math.cos(math.radians(50))])
    joint = 512 - (wrist - 512) * out  # turned about the middle of the picture
    assert mask.getpixel(tuple(np.rint(joint + 60 * out).astype(int))) == 255
    assert mask.getpixel(tuple(np.rint(joint - 60 * out).astype(int))) == 0
    assert np.asarray(base)[tuple(np.rint(joint - 60 * out).astype(int)[::-1])][2] < 200
    # A finger as wide as the arm, straight on from it.
    ends = [tuple(joint + far * out) for far in (-20, 300)]
    ImageDraw.Draw(base).line(ends, PALE, round(24 * hands.view(person).zoom))
    made = hands.join(person, shape, base)
    left, top, right, _ = made.getbbox()
    assert (left + right) / 2 == pytest.approx(512, abs=8)
    assert wrist - top == pytest.approx(300, abs=20)


def test_the_back_of_the_hand_is_painted_over_a_guide(person):
    back = hands.SHAPES["back"]
    assert back.strength < 1 == FIST.strength
    base, mask = hands.scene(person, back)
    hand = (np.asarray(base).min(2) < 230) & (np.asarray(mask) > 0)
    assert 30_000 < hand.sum() < 90_000
    # It hangs from the wrist. Painted as it is, it comes out upright on her wrist.
    made = np.asarray(hands.join(person, back, base))
    wrist = hands.view(person).wrist
    solid = made[..., 3] > 200
    assert 220 < wrist - np.flatnonzero(solid.any(1))[0] < 440  # her wrist is a thin one
    assert solid[wrist].sum() == pytest.approx(24 * hands.view(person).zoom, abs=12)


@pytest.mark.parametrize(("ground", "open_"), [(255, True), (244, False)])
def test_one_sees_through_between_fingers_but_not_through_light_on_the_skin(ground, open_):
    picture = np.full((200, 200, 3), 255, np.uint8)
    picture[40:160, 40:160] = SKIN
    picture[80:120, 90:110] = ground
    assert (hands._solid(picture)[100, 100] == 0) == open_


def test_he_picks_a_fist_and_both_hands_get_it(person, tmp_path):
    queue, artist = Queue(tmp_path), Artist()
    where = queue.hand(person.name, "fist")
    assert where.name == "毛衣 fist"
    assert not make(work(where, artist)) and load(where).choose
    assert artist.words == f"{FIST.words}, raised hand"
    with Image.open(where / "choices.png") as sheet:
        assert sheet.size == (4 * 840, 900)
        assert sheet.getpixel((10, 100)) == (96, 110, 120)
    queue.pick(where.name, 2)
    assert make(work(where, artist)) and load(where).done
    assert load(person).step == "pack" and not load(person).done
    extras = Extras.model_validate(read(person / EXTRAS))
    right, left = extras.pieces
    assert [(p.shape, p.side) for p in extras.pieces] == [("fist", "r"), ("fist", "l")]
    assert right.at[0] + left.at[0] == pytest.approx(600, abs=0.1)
    assert right.at[1] == pytest.approx(left.at[1], abs=0.1)
    assert math.remainder(right.turn + left.turn, 360) == pytest.approx(0, abs=0.01)
    # Further along the forearm than the wrist, by about half a fist.
    away = np.array(right.at) - WRIST
    assert away @ ((WRIST - ELBOW) / 150) == pytest.approx(np.hypot(*away), abs=2)
    pictures = [Image.open(person / f"extras/{p.name}.png") for p in extras.pieces]
    first, second = (np.asarray(image).astype(int) for image in pictures)
    assert np.array_equal(first[:, ::-1], second)
    solid = first[..., 3] > 200
    widths = solid.sum(axis=1)
    assert widths[widths > 0][-12] == pytest.approx(24, abs=3) and widths.max() > 40
    inside = cv2.erode(solid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert np.abs(first[inside][:, :3] - SKIN).max() < 12  # her light, not that of the model
    with pytest.raises(ValueError, match="不是做好的角色"):
        queue.hand(person.name, "peace")


def test_the_next_fist_replaces_the_first_and_the_others_stay(person, tmp_path):
    folder = (person / EXTRAS).parent
    folder.mkdir()
    old = [
        {"name": f"{shape}_r", "shape": shape, "side": "r", "at": [1, 2], "turn": 3}
        for shape in ("fist", "peace")
    ]
    for piece in old:
        Image.new("RGBA", (4, 4), "red").save(folder / f"{piece['name']}.png")
    write(person / EXTRAS, {"canvas": SIZE, "pieces": old, "costumes": {"聖誕": ["鹿角"]}})
    order = tmp_path / "order"
    order.mkdir()
    painted = Artist().hand(*hands.scene(person, FIST), "", "", 1, strength=1)
    hands.join(person, FIST, painted).save(order / "painting.png")
    hands.wear(person, order, "fist")
    extras = read(person / EXTRAS)
    assert extras["pieces"][0] == old[1] and extras["costumes"] == {"聖誕": ["鹿角"]}
    assert [p["shape"] for p in extras["pieces"]] == ["peace", "fist", "fist"]
    assert {p.stem for p in folder.glob("*.png")} == {p["name"] for p in extras["pieces"]}


def test_light_on_a_painted_hand_is_no_whiter_than_on_her_own():
    grey = np.linspace(60, 255, 500)
    painted, hers = (np.repeat(c[:, None], 3, axis=1) for c in (grey, 40 + grey * 0.7))
    made = hands._tone(painted[None], painted, hers)[0]
    assert np.percentile(made, 98) == pytest.approx(np.percentile(hers, 98), abs=2)
    assert np.median(made) == pytest.approx(np.median(hers), abs=1)
    assert (np.diff(made[:, 0]) > 0).all()


def test_another_body_of_hers_gets_the_same_hands_without_painting(person, tmp_path):
    queue = Queue(tmp_path)
    other = queue.new("洋裝", "blue dress", DRAWING)
    shutil.copytree(person, other, dirs_exist_ok=True)
    with pytest.raises(ValueError, match="沒有手勢圖"):
        queue.hands(other.name, person.name)
    painted = Artist().hand(*hands.scene(person, FIST), "", "", 1, strength=1)
    order = tmp_path / "order"
    order.mkdir()
    hands.join(person, FIST, painted).save(order / "painting.png")
    hands.wear(person, order, "fist")
    assert queue.hands(other.name, person.name) == ["fist"]
    assert load(other).step == "pack" and not load(other).done and load(person).done
    mine, hers = (Extras.model_validate(read(w / EXTRAS)).pieces for w in (person, other))
    assert [(p.shape, p.side, p.turn) for p in mine] == [(p.shape, p.side, p.turn) for p in hers]
    for one, two in zip(mine, hers, strict=True):
        assert one.at == pytest.approx(two.at, abs=2.5)  # the joint is a little higher
        sizes = [
            Image.open(w / f"extras/{p.name}.png").size for w, p in ((person, one), (other, two))
        ]
        assert sizes[0] == pytest.approx(sizes[1], abs=5)


def test_an_empty_picture_is_no_hand(person, tmp_path):
    queue = Queue(tmp_path)
    where = queue.hand(person.name, "peace", "nothing")
    assert not make(work(where, Artist()))
    queue.pick(where.name, 1)
    assert not make(work(where, Artist())) and "沒有畫出手" in load(where).error
    assert load(person).done and not (person / EXTRAS).exists()


def test_without_a_wrist_nothing_is_painted(person, tmp_path):
    write(person / PACKED / "skeleton.json", {"bones": [{"name": "root"}]})
    with pytest.raises(ValueError, match="手腕"):
        Queue(tmp_path).hand(person.name, "fist")
    assert Queue(tmp_path).jobs() == [person]
