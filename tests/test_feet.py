from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from partnerai.spine.build import PACKED, read, write
from partnerai.spine.extras import EXTRAS, Extras
from partnerai.spine.production import feet
from partnerai.spine.production.jobs import Queue, load, save
from partnerai.spine.production.painting import Drawing
from partnerai.spine.production.pipeline import make
from partnerai.spine.production.restore import save_run
from partnerai.spine.production.work import Tools, Work

SIZE = (600, 900)
SHOE, FLOOR = 600, 839
LEGS = {"r": (170, 229), "l": (370, 429)}
STOCKING, BOOT, TOE = (90, 70, 70), (20, 20, 30), (200, 60, 60)
DRAWING = Drawing(checkpoint="paper", who="a woman", body="standing")
BONES = {"foot_r": "turn_foot_r", "foot_l": "turn_foot_l"}


def dressed_as(person: Path, *, boots: bool = True) -> None:
    stockings, shoes = Image.new("RGBA", SIZE), Image.new("RGBA", SIZE)
    for left, right in LEGS.values():
        ImageDraw.Draw(stockings).rectangle((left, 200, right, SHOE), STOCKING)
        if boots:
            ImageDraw.Draw(shoes).rectangle((left - 30, SHOE, right + 30, FLOOR), BOOT)
    painting = Image.new("RGBA", SIZE, "white")
    painting.alpha_composite(stockings)
    painting.alpha_composite(shoes)
    painting.convert("RGB").save(person / "painting.png")
    parts = {
        name: (0, 0, np.array(image)[..., [2, 1, 0, 3]])
        for name, image in (("legwear", stockings), ("footwear", shoes))
        if image.getbbox()
    }
    clean = person / "layers/clean"
    save_run(clean, parts, {name: name for name in parts}, SIZE, b"", square=False)


@pytest.fixture
def person(tmp_path: Path) -> Path:
    queue = Queue(tmp_path)
    where = queue.new("毛衣", "navy sweater", DRAWING)
    job = load(where)
    job.go_to("pack")
    job.done = True
    save(where, job)
    dressed_as(where)
    plan = [["legwear", "full", "legwear"], ["shoes", "full", "footwear"]]
    write(where / "config.json", {"assemble": {"plan": plan}})
    write(where / "pose.json", {})
    (where / PACKED).mkdir(parents=True)
    slots = [{"name": slot, "bone": bone} for slot, bone in BONES.items()]
    write(where / PACKED / "skeleton.json", {"slots": slots})
    return where


class Artist:
    def __init__(self, *, draws: bool = True) -> None:
        self.draws = draws
        self.words: list[str] = []

    def foot(self, sketch: Image.Image, mask: Image.Image, words: str, seed: int) -> Image.Image:
        self.words.append(words)
        made = sketch.copy()
        if not self.draws:
            made.paste("white", mask.getbbox())
            return made
        rows = np.flatnonzero((np.asarray(made).min(2) < 200).any(1))
        foot = np.flatnonzero(np.asarray(made)[rows[-1] - 30].min(1) < 200)
        ImageDraw.Draw(made).rectangle((foot[-1] - 12, rows[-1] - 34, foot[-1], rows[-1] - 26), TOE)
        return made

    def rest(self) -> None:
        pass


class Card:
    def open(self, go_on: Any) -> Any:
        return nullcontext()

    def wanted(self) -> bool:
        return False


def work(where: Path, artist: Artist) -> Work:
    tools: Any = Tools(Card(), artist, None, None, where, "")  # type: ignore[arg-type]
    return Work(where, tools)


def painted(person: Path, artist: Artist) -> Image.Image:
    return feet.paint_over(person, lambda sketch, area: artist.foot(sketch, area, "", 1))


def columns(image: Image.Image, colour: tuple[int, int, int], half: slice) -> np.ndarray[Any, Any]:
    same = (np.asarray(image)[:, half] == colour).all(2)
    return np.flatnonzero(same.any(0)) + (half.start or 0)


def test_her_boots_give_way_to_feet_and_her_legs_stay_as_painted(person: Path) -> None:
    made = np.asarray(painted(person, Artist()))
    with Image.open(person / "painting.png") as image:
        before = np.asarray(image)
    from_here = SHOE - round(0.3 * (FLOOR - SHOE))
    assert (made[:from_here] == before[:from_here]).all()
    assert (made[from_here : SHOE - 10, 180:220] == before[from_here : SHOE - 10, 180:220]).all()
    assert not (made == BOOT).all(2).any()
    ground = np.flatnonzero((made.min(2) < 200).any(1))[-1]
    assert FLOOR - 12 < ground <= FLOOR


def test_both_big_toes_are_on_the_inner_side(person: Path) -> None:
    made = painted(person, Artist())
    right, left = (columns(made, TOE, half) for half in (slice(0, 300), slice(300, None)))
    assert right.mean() > sum(LEGS["r"]) / 2 + 20
    assert left.mean() < sum(LEGS["l"]) / 2 - 20


def test_the_boots_can_be_taken_off_after_one_picture_is_chosen(person: Path) -> None:
    queue, artist = Queue(person.parent), Artist()
    where = queue.feet(person.name, "bare foot")
    assert not make(work(where, artist)) and load(where).choose
    assert artist.words == ["bare foot"] * 8
    with Image.open(where / "choices.png") as sheet:
        assert sheet.size == (4 * 840, 900)
    queue.pick(where.name, 2)
    assert make(work(where, artist))
    pieces = {piece.slot: piece for piece in Extras.model_validate(read(person / EXTRAS)).pieces}
    assert {slot: piece.bone for slot, piece in pieces.items()} == BONES
    assert {piece.set for piece in pieces.values()} == {"barefoot"}
    for side, (left, right) in LEGS.items():
        piece = pieces[f"foot_{side}"]
        with Image.open((person / EXTRAS).with_name(f"{piece.name}.png")) as image:
            alpha = np.asarray(image.convert("RGBA"))[..., 3]
        assert piece.at[0] == pytest.approx((left + right) / 2, abs=12)
        assert piece.at[1] + len(alpha) / 2 == pytest.approx(FLOOR, abs=12)
        assert alpha[0].max() < 40 and alpha[len(alpha) // 2].max() == 255
    assert load(person).step == "pack" and not load(person).done


def test_a_picture_without_feet_is_refused(person: Path) -> None:
    queue, artist = Queue(person.parent), Artist(draws=False)
    where = queue.feet(person.name, "bare foot")
    assert not make(work(where, artist))
    queue.pick(where.name, 1)
    assert not make(work(where, artist))
    assert "沒有畫出腳" in load(where).error and not (person / EXTRAS).exists()


def test_without_shoes_there_is_nothing_to_take_off(person: Path) -> None:
    dressed_as(person, boots=False)
    with pytest.raises(ValueError, match="沒有鞋子可以脫"):
        Queue(person.parent).feet(person.name, "bare foot")
