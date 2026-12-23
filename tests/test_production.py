"""C1 and C2 · The real queue, paintings, masks and files with small pretend outside tools."""

import json
import shutil
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import BytesIO, TextIOWrapper
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from partnerai.spine.__main__ import main
from partnerai.spine.build import COMPILED, PACKED, read, write
from partnerai.spine.extras import EXTRAS, Extras
from partnerai.spine.production import accessories, dressing, portrait
from partnerai.spine.production.jobs import BUSY, Queue, load
from partnerai.spine.production.judging import Score
from partnerai.spine.production.painting import AGE_LOCK, Drawing, Painter, picture, png
from partnerai.spine.production.pipeline import make, run
from partnerai.spine.production.restore import save_run
from partnerai.spine.production.work import Tools, Work

SIZE = (120, 200)
HEAD = (30, 0, 90, 60)
PLAN = [["bottomwear", "full", "skirt"], ["topwear", "full", "top"], ["face", "head", "face"]]
DRAWING = Drawing(checkpoint="paper", who="a woman", body="standing")


@pytest.fixture(autouse=True)
def small_heads(monkeypatch):
    """The pretend person is far too small to stand in the real pose."""
    head = portrait.Head(middle=60, eyes=20, line=40, box=HEAD)
    monkeypatch.setattr(portrait, "find", lambda figure, pose: head)


def test_a_redirected_list_keeps_the_names_in_utf8(tmp_path):
    Queue(tmp_path / "characters").new("毛衣", "navy sweater", DRAWING)
    stream = TextIOWrapper(BytesIO(), encoding="ascii")
    with redirect_stdout(stream), redirect_stderr(stream):
        assert main(["--data", str(tmp_path), "list"]) == 0
    stream.flush()
    assert "毛衣" in stream.buffer.getvalue().decode("utf-8")


def pieces(seed):
    return {
        "skirt": (39, 76, Image.new("RGBA", (42, 75), (40, 20, 60 + seed % 190))),
        "top": (44, 40, Image.new("RGBA", (32, 38), "navy")),
        "face": (45, 12, Image.new("RGBA", (30, 30), "tan")),
    }


class Studio:
    plan = PLAN

    def __init__(self, where):
        self.where = where
        self.seeds = []
        self.finished = []
        """Seeds of the chosen draft: once for all of her and once for her head."""
        self.freed = 0
        self.holding = False
        self.recall = False
        self.stopped = False
        self.refusals = 0
        self.blocked = False
        self.notes = []
        self.commands, self.images, self.quick = [], [], {}
        self.pages = 1
        self.after_picture = lambda: None

    def work(self):
        artist = Painter(self, load(self.where).drawing)
        tools = Tools(self, artist, self.judge, self.run, self.where, "studio")
        return Work(self.where, tools, lambda: self.stopped, self.notes.append)

    def make(self):
        return make(self.work())

    @contextmanager
    def open(self, go_on):
        assert not self.holding
        if self.recall:
            go_on()
            self.recall = False
        self.holding = True
        try:
            yield
        finally:
            self.holding = False
            self.freed += 1

    def wanted(self):
        return self.recall

    def upload(self, picture, name):
        if name == "partnerai_mask.png":
            with Image.open(BytesIO(picture)) as mask:
                assert mask.getextrema() == (0, 255)

    def render(self, workflow):
        assert self.holding
        seed = workflow["paint"]["inputs"]["seed"]
        inside = "noise" in workflow
        close = inside and workflow["save"]["inputs"]["images"] == ["image", 0]
        finishes = close and "fit" in workflow if inside else "base" in workflow
        (self.finished if finishes else self.seeds).append(seed)
        painting = Image.new("RGB", SIZE, "white")
        for x, y, part in pieces(seed).values():
            painting.paste(part, (x, y))
        self.after_picture()
        return png(painting.crop(HEAD) if close else painting)

    def free(self):
        assert self.holding

    def judge(self, paths):
        assert self.holding and all(path.is_file() for path in paths)
        return [Score(True, n, "") for n in range(len(paths))]

    def split(self, out):
        head = out.name == "head"
        size = (60, 60) if head else SIZE
        with Image.open(out.parent.parent / "painting.png") as painting:
            parts = {}
            for tag, (x, y, art) in pieces(0).items():
                if (tag == "face") == head:
                    crop = painting.crop((x, y, x + art.width, y + art.height))
                    pixels = np.array(crop.convert("RGBA"))[..., [2, 1, 0, 3]]
                    parts[tag] = (x - HEAD[0] if head else x, y, pixels)
        save_run(out, parts, {tag: tag for tag in parts}, size, b"", square=True)

    def run(self, command, limit):
        step = command[3]
        self.commands.append(step)
        assert self.holding == (step in ("inputs", "comfy"))
        where = self.where
        if step == "inputs":
            assert (where / command[command.index("--source") + 1]).is_file()
        elif step == "comfy":
            out = command[command.index("--out") + 1]
            self.images.append(command[command.index("--image") + 1])
            self.quick[out] = "--steps" in command
            self.split(where / out)
        elif "--head-box" in command:
            return json.dumps({"head_box": HEAD})
        elif "--propose-plan" in command:
            return json.dumps({"plan": self.plan, "extend_below_crop": []})
        elif step == "assemble":
            clean, rig = where / "layers/clean", where / command[-1] / "rig"
            (rig / "parts").mkdir(parents=True, exist_ok=True)
            parts = []
            for layer in read(clean / "layers.json")["layers"]:
                tag = layer["name"]
                name = next(name for name, _, t in self.plan if t == tag)
                shutil.copyfile(clean / f"parts/{tag}.png", rig / f"parts/{name}.png")
                parts.append({"name": name, "x": layer["left"], "y": layer["top"]})
            info = {"parts": parts, "rig_size": SIZE, "scale_rig_per_source": 1}
            write(rig / "parts.json", info)
        elif step == "propose":
            write(where / "work/proposal.json", {"bones": [{"name": "hip", "at": [60, 76]}]})
        elif step == "rig":
            assert read(where / command[command.index("--parts") + 1] / "parts.json")["parts"]
            (where / command[-1]).mkdir(parents=True)
            for name in ("rig", "motion"):
                write(where / command[-1] / f"{name}.json", {})
        elif step == "build":
            if "--rig" in command:
                self.commands[-1] = "skeleton"
                assert (where / command[command.index("--motion") + 1]).is_file()
            if self.refusals:
                self.refusals -= 1
                return "FAIL bad seam"
            if not self.blocked:
                compiled = where / COMPILED
                compiled.mkdir(parents=True, exist_ok=True)
                write(compiled / "skeleton.json", read(where / "made.json"))
                (compiled / "skeleton.atlas").write_text("skeleton.png")
                shutil.copyfile(where / "painting.png", compiled / "skeleton.png")
            return "build: PASS"
        elif step == "repack":
            shutil.copytree(where / COMPILED, where / PACKED)
            for page in range(2, self.pages + 1):
                shutil.copyfile(where / "painting.png", where / PACKED / f"skeleton{page}.png")
        else:
            pytest.fail(f"unexpected command {command}")
        return ""


class Jeweller(Studio):
    """Paint over everything, even her face. Only the mask can save it."""

    def __init__(self, where, layers):
        super().__init__(where)
        self.layers = layers
        self.uploads = {}

    def upload(self, picture, name):
        super().upload(picture, name)
        with Image.open(BytesIO(picture)) as image:
            self.uploads[name] = image.size

    def render(self, workflow):
        assert self.holding
        self.seeds.append(workflow["paint"]["inputs"]["seed"])
        self.positive = workflow["pos"]["inputs"]["text"]
        self.negative = workflow["neg"]["inputs"]["text"]
        return png(Image.new("RGB", (70, 70), "red"))

    def split(self, out):
        assert out == self.where / "layers/head"
        save_run(out, self.layers, {tag: tag for tag in self.layers}, (140, 140), b"")


def jewellery():
    band = np.full((32, 64, 4), (0, 0, 255, 255), np.uint8)
    pair = np.zeros((42, 88, 4), np.uint8)
    pair[:24, :16] = (0, 0, 255, 255)
    pair[:24, -16:] = (255, 0, 0, 255)
    pair[-1, 30] = (0, 255, 0, 255)
    return {"headwear": (38, 6, band), "earwear": (26, 72, pair)}


def test_the_head_fits_in_the_painting_with_room_for_antlers():
    assert accessories.raised((642, 160, 1033, 551)) == (16, (642, 176, 1033, 567))
    assert accessories.raised((40, 20, 80, 60)) == (0, (40, 20, 80, 60))
    assert accessories.crop((642, 160, 1033, 551), (1664, 2432)) == (497, 0, 1177, 680)
    assert accessories.crop((80, 160, 120, 200), SIZE) == (50, 130, 120, 200)


def test_only_the_head_is_split_and_the_pieces_go_straight_on_the_finished_person(tmp_path):
    queue = Queue(tmp_path / "characters")
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    studio = Studio(person)
    assert studio.make()
    studio.commands.clear()
    # Both ears are there, but the fringe hides one of them.
    config = read(person / "config.json")
    config["seethrough"]["head_box"] = [40, 20, 80, 60]
    config["assemble"]["plan"] += [
        ["ear_r", "head", "right"],
        ["ear_l", "head", "left"],
        ["hair_front", "head", "hair"],
    ]
    write(person / "config.json", config)
    ear = np.full((10, 5, 4), 255, np.uint8)
    parts = {"right": (40, 30, ear), "left": (76, 30, ear), "hair": (76, 30, ear)}
    save_run(person / "layers/clean", parts, {tag: tag for tag in parts}, SIZE, b"")
    words = "red antlers headband, red ball earrings"
    order = ["dress", person.name, "聖誕", "accessories", words, "--avoid", "hat", "--as", "鹿角"]
    assert main(["--data", str(tmp_path), *order]) == 0
    where = queue.where("聖誕")
    artist = Jeweller(where, jewellery())

    def start(path):
        return studio.work() if path == person else artist.work()

    assert run(queue, start, review) == [{"name": "聖誕", "state": "choose"}]
    assert len(set(artist.seeds)) == 4
    assert read(where / "config.json")["seethrough"]["head_box"] == [25, 2, 95, 72]
    assert artist.uploads["partnerai_base.png"] == (1024, 1024)
    assert artist.uploads["partnerai_mask.png"] == (1024, 1024)
    expected = ("best quality", DRAWING.who, f"({words}:1.2)", "navy sweater", "white background")
    assert all(word in artist.positive for word in expected)
    assert AGE_LOCK in artist.negative and "hat" in artist.negative
    sheet = picture(where / "choices.png")
    assert sheet.size == (4 * 840, 900)
    original = picture(person / "painting.png")
    assert sheet.getpixel((420, 480)) == original.getpixel((60, 37))
    queue.pick(where.name, 3)
    before = np.asarray(original)
    after = np.asarray(picture(where / "painting.png"))
    mask = dressing.region(person, "accessories")
    assert mask[12, 60] and mask[44, 42] and not mask[44, 78]
    assert np.array_equal(after[~mask], before[~mask])
    assert tuple(after[16, 60]) == (255, 0, 0) and after[44, 42, 1] < before[44, 42, 1]
    assert run(queue, start, review) == [{"name": "毛衣", "state": "made", "version": "a123456"}]
    assert artist.commands == ["inputs", "comfy"] and studio.commands == ["repack"]
    assert load(where).done and load(person).done
    extras = Extras.model_validate(read(person / EXTRAS))
    assert extras.canvas == SIZE and len(extras.pieces) == 3
    worn = {p.slot: p for p in extras.pieces}
    for slot, at, size, colour in (
        ("headwear", (60, 13), (36, 20), (255, 0, 0, 255)),
        ("earwear_r", (42, 44), (12, 16), (255, 0, 0, 255)),
        ("earwear_l", (78, 44), (12, 16), (0, 0, 255, 255)),
    ):
        piece = worn[slot]
        assert (piece.set, piece.bone, piece.over, piece.at) == ("鹿角", "head", "hair_front", at)
        with Image.open(person / f"extras/{piece.name}.png") as image:
            assert image.size == size
            assert image.getpixel((image.width // 2, image.height // 2)) == colour


def test_antlers_may_stand_higher_than_the_painting(tmp_path):
    queue = Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    assert Studio(person).make()
    config = read(person / "config.json")
    config["seethrough"]["head_box"] = [40, 10, 80, 50]
    write(person / "config.json", config)
    where = queue.dress(person.name, "聖誕", "accessories", "red antlers", alias="鹿角")
    artist = Jeweller(where, jewellery())
    assert not artist.make() and load(where).choose
    assert read(where / "config.json")["seethrough"]["head_box"] == [25, 0, 95, 70]
    queue.pick(where.name, 1)
    before, after = picture(person / "painting.png"), picture(where / "painting.png")
    assert after.size == (SIZE[0], SIZE[1] + 8)
    assert after.crop((0, 68, SIZE[0], after.height)).tobytes() == (
        before.crop((0, 60, *SIZE)).tobytes()
    )
    assert after.getpixel((60, 12)) == (255, 0, 0)
    assert artist.make()
    pieces = {p.slot: p for p in Extras.model_validate(read(person / EXTRAS)).pieces}
    assert pieces["headwear"].at == (60, 3) and pieces["earwear_r"].at == (42, 34)


def test_replacing_one_set_keeps_the_other_set_the_hands_and_the_costume(tmp_path):
    queue = Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    assert Studio(person).make()
    folder = (person / EXTRAS).parent
    folder.mkdir()
    fist = {"name": "fist", "shape": "fist", "side": "r", "at": [10, 100], "turn": 140}
    Image.new("RGBA", (8, 8), "tan").save(folder / "fist.png")
    write(person / EXTRAS, {"canvas": SIZE, "pieces": [fist]})

    def add(name, alias, layers):
        where = queue.dress(person.name, name, "accessories", "pearls", alias=alias)
        artist = Jeweller(where, layers)
        assert not artist.make() and load(where).choose
        queue.pick(name, 1)
        assert artist.make() and Studio(person).make()
        return read(person / EXTRAS)

    first = add("珍珠", None, jewellery())
    first["costumes"] = {"晚宴": ["accessories"]}
    write(person / EXTRAS, first)
    band = {"headwear": jewellery()["headwear"]}
    both = add("聖誕", "鹿角", band)
    assert len(both["pieces"]) == 5
    horns = next(p for p in both["pieces"] if p.get("set") == "鹿角")
    final = add("珍珠", None, {"earwear": jewellery()["earwear"]})
    assert final["costumes"] == first["costumes"]
    assert fist in final["pieces"] and horns in final["pieces"]
    assert sorted(p["slot"] for p in final["pieces"] if p.get("set") == "accessories") == [
        "earwear_l",
        "earwear_r",
    ]
    assert {p.stem for p in folder.glob("*.png")} == {p["name"] for p in final["pieces"]}


def test_if_the_new_set_cannot_be_saved_the_old_one_still_fits(tmp_path, monkeypatch):
    queue = Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    assert Studio(person).make()
    path = person / EXTRAS
    path.parent.mkdir()
    old = {
        "name": "band", "at": [60, 15], "slot": "headwear", "bone": "head", "over": "hair_front",
        "set": "鹿角",
    }  # fmt: skip
    write(path, {"canvas": SIZE, "pieces": [old]})
    band = path.with_name("band.png")
    Image.new("RGBA", (20, 8), "gold").save(band)
    before = path.read_bytes(), band.read_bytes()
    where = queue.dress(person.name, "聖誕", "accessories", "red antlers", alias="鹿角")
    artist = Jeweller(where, jewellery())
    assert not artist.make() and load(where).choose
    queue.pick(where.name, 1)
    replace = Path.replace

    def busy(source, target):
        if target == path:
            raise PermissionError("檔案使用中")
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", busy)
        assert not artist.make() and "檔案使用中" in load(where).error
    assert (path.read_bytes(), band.read_bytes()) == before
    assert list(path.parent.glob("*.png")) == [band] and load(person).done
    assert artist.make() and not band.exists()
    assert artist.commands == ["inputs", "comfy"]


@pytest.mark.parametrize("layers", [{}, {"earwear": (5, 6, np.full((1, 1, 4), 255, np.uint8))}])
def test_she_says_when_there_is_nothing_to_wear(tmp_path, layers):
    queue = Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    assert Studio(person).make()
    where = queue.dress(person.name, "耳環", "accessories", "red earrings")
    artist = Jeweller(where, layers)
    assert not artist.make() and load(where).choose
    queue.pick(where.name, 1)
    (problem,) = run(queue, lambda w: artist.work(), review)
    assert problem["state"] == "stuck" and "沒拆出頭飾或耳環" in problem["problem"]
    assert load(person).done and not (person / EXTRAS).exists()


def test_more_clothes_than_one_texture_holds_are_not_her_fault(tmp_path):
    queue = Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    studio = Studio(person)
    studio.pages = 2
    assert not studio.make()
    job = load(person)
    assert (job.step, job.tries) == ("pack", 0) and "一張貼圖放不下" in job.error


def test_a_second_coat_has_its_own_name_and_the_old_order_still_works(tmp_path):
    queue = Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    assert Studio(person).make()
    for alias in ("happy", "a/b", "", "鹿" * 21):
        with pytest.raises(ValueError, match="名稱"):
            queue.dress(person.name, "外套", "coat", "coat", alias=alias)
    assert queue.jobs() == [person]
    for name, alias in (("外套", None), ("西裝", "西裝外套")):
        where = queue.dress(person.name, name, "coat", "coat", alias=alias)
        if alias is None:
            old = read(where / "job.json")
            del old["garment"]["alias"]
            write(where / "job.json", old)
        assert not Studio(where).make() and load(where).choose
        queue.pick(name, 1)
    assert run(queue, lambda w: Studio(w).work(), review) == [
        {"name": "毛衣", "state": "made", "version": "a123456"}
    ]
    sets = read(person / PACKED / "skeleton.json")["assemble"]["alternates"]
    assert [(s["name"], s["parts"], s["source"]) for s in sets] == [
        ("coat", ["topwear"], "alt/coat/painting.png"),
        ("西裝外套", ["topwear"], "alt/西裝外套/painting.png"),
    ]


def test_she_makes_the_person_again_with_the_skirt_he_picked(tmp_path):
    queue = Queue(tmp_path)
    drawing = DRAWING.model_copy(update={"faces": {"happy": "smiling"}})
    person = queue.new("毛衣", "navy sweater", drawing, seed=10)
    studio = Studio(person)
    assert studio.make() and load(person).done
    assert read(person / "config.json")["generation"]["seed"] == 13
    assert studio.freed == 6 and queue.waiting() == []
    skirt = queue.dress(person.name, "長裙", "skirt", "purple skirt")
    clothes = Studio(skirt)
    assert run(queue, lambda w: clothes.work(), review) == [{"name": "長裙", "state": "choose"}]
    assert (skirt / "choices.png").is_file() and queue.waiting() == []
    queue.pick(skirt.name, 2)
    picked = skirt / f"paint/{clothes.seeds[1]}.png"
    assert (skirt / "painting.png").read_bytes() == picked.read_bytes()
    studios = {person: studio, skirt: clothes}
    made = run(queue, lambda w: studios[w].work(), review)
    assert made == [{"name": "毛衣", "state": "made", "version": "a123456"}]
    assert load(skirt).done and load(person).done and studio.freed == 6
    sets = read(person / PACKED / "skeleton.json")["assemble"]["alternates"]
    assert [(s["name"], s["parts"]) for s in sets] == [
        ("happy", ["face"]),
        ("skirt", ["bottomwear"]),
    ]


@pytest.fixture
def in_a_short_skirt(tmp_path, monkeypatch):
    long = pieces

    def short(seed):
        x, y, skirt = long(seed)["skirt"]
        return long(seed) | {"skirt": (x, y, skirt.crop((0, 0, 42, 30)))}

    monkeypatch.setitem(globals(), "pieces", short)
    queue = Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    assert Studio(person).make()
    return queue, person


@pytest.mark.parametrize(("tint", "colour"), [(None, None), ("#a02030", (160, 32, 48))])
def test_a_longer_skirt_is_sketched_before_it_is_painted(in_a_short_skirt, tint, colour):
    queue, person = in_a_short_skirt
    before = picture(person / "painting.png")
    where = queue.dress(person.name, "長裙", "skirt", "long skirt", hem="knee", tint=tint)
    assert not Studio(where).make() and load(where).choose
    sketch = picture(where / "base.png")
    own = before.getpixel((60, 100))
    assert sketch.getpixel((60, 104)) == (colour or own)
    assert sketch.getpixel((60, 118)) == (colour or own) != before.getpixel((60, 118))
    assert sketch.getpixel((60, 126)) == before.getpixel((60, 126))
    mask = dressing.region(person, "skirt")
    assert np.array_equal(np.asarray(sketch)[~mask], np.asarray(before)[~mask])


def test_a_skirt_that_is_long_already_is_not_sketched_shorter(tmp_path):
    queue = Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    assert Studio(person).make()
    where = queue.dress(person.name, "短裙", "skirt", "skirt", hem="knee")
    assert not Studio(where).make() and "本來就比這個長" in load(where).error


@pytest.mark.parametrize(
    ("part", "hem", "tint", "why"),
    [
        ("coat", "knee", None, "只有裙子"),
        ("skirt", None, "#a02030", "--hem"),
        ("skirt", "knee", "reddish", "看不懂底色"),
    ],
)
def test_a_length_that_makes_no_sense_is_refused(tmp_path, part, hem, tint, why):
    queue = Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    assert Studio(person).make()
    with pytest.raises(ValueError, match=why):
        queue.dress(person.name, "新衣", part, "words", hem=hem, tint=tint)
    assert queue.jobs() == [person]


def test_only_her_own_body_is_measured_again(tmp_path):
    queue = Queue(tmp_path)
    drawing = DRAWING.model_copy(update={"faces": {"happy": "smiling"}})
    person = queue.new("毛衣", "navy sweater", drawing, seed=10)
    studio = Studio(person)

    def again(step):
        queue.redo(person.name, step)
        studio.commands.clear()
        assert studio.make() and load(person).check == "pass"
        return studio.commands

    assert studio.make() and studio.commands[-2:] == ["build", "repack"]
    shorter = ["assemble", "rig", "skeleton", "repack"]
    assert again("faces") == shorter
    assert read(person / COMPILED / "skeleton.json")["assemble"]["alternates"]
    config = read(person / "config.json")
    write(person / "config.json", config | {"idle": {"breath": 2}})
    measured = again("faces")
    assert measured[0] == "assemble" and measured[-3:] == ["propose", "build", "repack"]
    assert again("faces") == shorter
    assert again("propose")[-2:] == ["build", "repack"]


class Portraits(Studio):
    """The head is six times as large as its square in the figure."""

    plan = (*PLAN, ("iris_l", "head", "irides-l"))

    def render(self, workflow):
        made = super().render(workflow)
        if "noise" not in workflow:
            return made
        if "fit" in workflow:
            with Image.open(BytesIO(made)) as crop:
                head = crop.resize((360, 360))
            head.paste("blue", (0, 0, 24, 24))  # outside the part copied into the figure
        else:
            head = Image.new("RGB", (360, 360), (235, 110 + self.seeds[-1] % 100, 150))
        if "closed eyes" not in workflow["pos"]["inputs"]["text"]:
            head.paste("navy", (186, 124, 247, 153))
        return png(head)

    def split(self, out):
        if out.name != "head":
            return super().split(out)
        head = picture(self.where / self.images[-1])
        assert head.size == (360, 360)
        # The layer is paler than the painting. Cleaning takes back the colour that shows.
        skin = np.full((180, 180, 4), (190, 205, 235, 255), np.uint8)
        parts = {"face": (90, 72, skin)}
        if head.getpixel((216, 138)) == (0, 0, 128):
            parts["irides-l"] = (186, 124, np.full((29, 61, 4), (128, 0, 0, 255), np.uint8))
        save_run(out, parts, {tag: tag for tag in parts}, head.size, b"")


def test_a_face_ordered_later_is_as_large_as_the_others_even_when_he_replaces_it(tmp_path):
    queue = Queue(tmp_path)
    drawing = DRAWING.model_copy(update={"faces": {"calm": "at ease"}, "mole": "left"})
    person = queue.new("毛衣", "navy sweater", drawing, seed=10)
    studio = Portraits(person)
    assert studio.make()
    checked = load(person).checked
    face = person / "alt/shy"
    close = person / "close"
    kept = [
        person / "painting.png", person / "head.png", *(person / "layers").rglob("*"),
        *(person / "alt/calm").rglob("*"), *close.glob("*.png"),
    ]  # fmt: skip
    before = {path: path.read_bytes() for path in kept if path.is_file()}

    def choose(words, pick):
        previous = (face / "head.png").read_bytes() if face.exists() else None
        order = queue.face(person.name, "shy", words)
        artist = Portraits(order)
        studio.commands.clear()

        def start(where):
            return studio.work() if where == person else artist.work()

        assert run(queue, start, review) == [{"name": order.name, "state": "choose"}]
        sheet = picture(order / "choices.png")
        assert sheet.size == (4 * 840, 900) and len(set(artist.seeds)) == 4
        for i, seed in enumerate(artist.seeds):
            candidate = picture(order / f"paint/{seed}.png")
            assert candidate.size == (360, 360)
            assert sheet.getpixel((840 * i + 24, 84)) == (0, 0, 255)
            assert sheet.getpixel((840 * i + 420, 480)) == candidate.getpixel((180, 180))
        queue.pick(order.name, pick)
        chosen = picture(order / f"paint/{artist.seeds[pick - 1]}.png")
        if previous:
            assert (face / "head.png").read_bytes() == previous
        assert run(queue, start, review) == [
            {"name": person.name, "state": "made", "version": "a123456"}
        ]
        assert artist.images == ["head.png"] and artist.quick == {"layers/head": True}
        assert studio.commands == ["assemble", "rig", "skeleton", "repack"]
        assert checked and load(person).checked == checked
        assert all(path.read_bytes() == data for path, data in before.items())
        assert load(person).drawing.faces["shy"] == words
        assert (face / "split").is_file() and (face / "layers/clean/layers.json").is_file()
        head = portrait.mole(chosen, (216, 138), "left", 360)
        small = portrait.into(picture(person / "painting.png"), chosen, HEAD)
        small = portrait.mole(small, (66, 23), "left", 60)
        assert picture(face / "head.png") == head and picture(face / "painting.png") == small
        assert picture(face / "layers/head/parts/face.png").getpixel((135, 83))[0] < 140
        assert picture(close / "shy_face.png").getpixel((92, 110)) == chosen.getpixel((180, 180))
        sets = read(person / PACKED / "skeleton.json")["assemble"]["alternates"]
        assert [one["name"] for one in sets] == ["calm", "shy"]
        names = [piece["name"] for piece in read(close / "close.json")["pieces"]]
        assert names.count("shy_face") == 1 and "calm_face" in names
        return sets[1], names

    first, names = choose("blushing", 3)
    assert first["parts"] == ["face", "iris_l"]
    assert "shy_iris_l" in names and (close / "shy_iris_l.png").is_file()
    second, names = choose("blushing, closed eyes", 1)
    assert second["parts"] == ["face"] and second["hides"] == ["iris_l"]
    assert "shy_iris_l" not in names and not (close / "shy_iris_l.png").exists()


def test_he_can_still_order_faces_for_a_person_without_a_large_head(tmp_path):
    queue = Queue(tmp_path / "characters")
    drawing = DRAWING.model_copy(update={"faces": {"happy": "smiling", "calm": "at ease"}})
    person = queue.new("毛衣", "navy sweater", drawing, seed=10)
    studio = Studio(person)
    assert studio.make()
    assert studio.quick == {
        "layers/full": False, "layers/head": False,
        "alt/happy/layers/head": True, "alt/calm/layers/head": True,
    }  # fmt: skip
    # A person made before heads were painted on their own.
    for head in person.rglob("head.png"):
        head.unlink()
    shutil.rmtree(person / "close")
    calm = (person / "alt/calm/painting.png").read_bytes()
    with pytest.raises(ValueError, match="shy"):
        queue.face(person.name, "shy")
    for feeling, words, asked in (("happy", "", "smiling"), ("shy", "blushing", "blushing")):
        order = filter(None, ("face", person.name, feeling, words))
        assert main(["--data", str(tmp_path), *order]) == 0
        where = queue.where(f"毛衣 {feeling}")
        artist = Studio(where)
        assert not artist.make() and load(where).choose and load(where).costume == asked
        assert picture(where / "choices.png").size == (4 * 840, 900)
        queue.pick(where.name, 3)
        studio.commands.clear()
        assert artist.make() and studio.make()
        assert artist.commands == ["inputs", "comfy"] and artist.quick == {"layers/head": True}
        assert artist.images == ["inputs/st_input_head.png"]
        assert studio.commands == ["assemble", "rig", "skeleton", "repack"]
        face = person / f"alt/{feeling}"
        assert not (face / "head.png").exists() and not (person / "close").exists()
        assert (face / "painting.png").read_bytes() == (where / "painting.png").read_bytes()
        assert load(person).drawing.faces[feeling] == asked
    assert (person / "alt/calm/painting.png").read_bytes() == calm
    sets = read(person / PACKED / "skeleton.json")["assemble"]["alternates"]
    assert [one["name"] for one in sets] == ["happy", "calm", "shy"]


def test_a_bad_seam_repaints_but_retry_keeps_the_last_picture(tmp_path):
    queue = Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    studio = Studio(person)
    studio.refusals = 3
    (failed,) = run(queue, lambda w: studio.work(), review)
    assert failed["state"] == "stuck" and "retry" in failed["problem"]
    assert studio.seeds == list(range(10, 22)) and queue.waiting() == []
    assert "bad seam" in load(person).error
    assert queue.retry() == ["毛衣"] and load(person).step == "build"
    assert studio.make() and load(person).check == "pass"
    assert len(studio.seeds) == 12


def test_a_missing_compiler_output_needs_him_instead_of_another_painting(tmp_path):
    queue = Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    studio = Studio(person)
    studio.blocked = True
    assert not studio.make()
    assert "rig-c" in load(person).error and load(person).step == "build"
    assert queue.retry() == [] and queue.waiting() == [person]
    studio.blocked = False
    assert studio.make()
    queue.redo(person.name, "full")
    assert load(person).step == "full" and studio.make()
    assert studio.seeds == [10, 11, 12, 13] and studio.finished == [13, 13]


def test_both_a_shutdown_and_a_recall_keep_every_whole_picture(tmp_path):
    person = Queue(tmp_path).new("毛衣", "navy sweater", DRAWING, seed=10)
    first = Studio(person)

    def quit_early():
        first.stopped = True

    first.after_picture = quit_early
    assert not first.make() and load(person).step == "paint"
    assert first.freed == 1 and first.seeds == [10]
    second = Studio(person)

    def ask_for_card():
        second.recall = len(second.seeds) == 1

    second.after_picture = ask_for_card
    assert second.make() and second.seeds == [11, 12, 13]
    assert "毛衣：畫圖（1/13），等顯示卡空出來" in second.notes
    assert second.freed == 6 and not second.holding


def test_the_next_order_counts_even_while_the_only_maker_is_working(tmp_path):
    queue, other = Queue(tmp_path), Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    studio = Studio(person)

    def order():
        if len(studio.seeds) == 1:
            other.new("長褲", "black pants", DRAWING)
            other.redo("毛衣", "paint", DRAWING.model_copy(update={"faces": {"happy": "smile"}}))

    studio.after_picture = order
    with queue.alone():
        with pytest.raises(ValueError, match=BUSY), other.alone():
            pytest.fail("two makers")
        made = run(queue, lambda w: studio.work() if w == person else Studio(w).work(), review)
        assert {one["name"] for one in made if one["state"] == "made"} == {"毛衣", "長褲"}
    with other.alone():
        assert not other.waiting()
        assert (person / "alt/happy/painting.png").is_file()


def review(where):
    with Image.open(where / PACKED / "skeleton.png") as picture:
        picture.verify()
    return "a123456"


def test_a_failed_review_only_repeats_the_last_step(tmp_path):
    queue = Queue(tmp_path)
    person = queue.new("毛衣", "navy sweater", DRAWING, seed=10)
    studio = Studio(person)

    def failed(where):
        raise ValueError("播放器畫不出來")

    def start(where):
        return studio.work()

    (problem,) = run(queue, start, failed)
    assert problem["state"] == "stuck" and "播放器" in problem["problem"]
    assert queue.waiting() == [person] and load(person).step == "pack"
    assert run(queue, start, review) == [{"name": "毛衣", "state": "made", "version": "a123456"}]
    assert studio.seeds == [10, 11, 12, 13]


def test_a_restart_keeps_every_result_for_this_task_only(tmp_path):
    queue = Queue(tmp_path)
    first = Studio(queue.new("A", "skirt", DRAWING, seed=10))
    second = Studio(queue.new("B", "coat", DRAWING, seed=20))

    def start(where):
        return first.work() if where == first.where else second.work()

    second.stopped = True
    assert run(queue, start, review, "pc:one") == []
    assert load(first.where).done and not load(second.where).done
    second.stopped = False
    assert [one["name"] for one in run(queue, start, review, "pc:one")] == ["A", "B"]
    assert first.seeds == [10, 11, 12, 13]
    assert run(queue, start, review, "pc:two") == []
