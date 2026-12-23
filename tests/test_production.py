"""C1 and C2 · The real queue, paintings, masks and files with small pretend outside tools."""

import json
import shutil
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import BytesIO, TextIOWrapper

import numpy as np
import pytest
from PIL import Image

from partnerai.spine.__main__ import main
from partnerai.spine.build import COMPILED, PACKED, read, write
from partnerai.spine.production.jobs import BUSY, Queue, load
from partnerai.spine.production.judging import Score
from partnerai.spine.production.painting import Drawing, Painter, png
from partnerai.spine.production.pipeline import make, run
from partnerai.spine.production.restore import save_run
from partnerai.spine.production.work import Tools, Work

SIZE = (120, 200)
HEAD = (30, 0, 90, 60)
PLAN = [["bottomwear", "full", "skirt"], ["topwear", "full", "top"], ["face", "head", "face"]]
DRAWING = Drawing(checkpoint="paper", who="a woman", body="standing")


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
    def __init__(self, where):
        self.where = where
        self.seeds = []
        self.freed = 0
        self.holding = False
        self.recall = False
        self.stopped = False
        self.refusals = 0
        self.blocked = False
        self.notes = []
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
        self.seeds.append(seed)
        painting = Image.new("RGB", SIZE, "white")
        for x, y, part in pieces(seed).values():
            painting.paste(part, (x, y))
        self.after_picture()
        return png(painting if "fit" in workflow else painting.crop(HEAD))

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
        assert self.holding == (step in ("inputs", "comfy"))
        where = self.where
        if step == "inputs":
            assert (where / command[command.index("--source") + 1]).is_file()
        elif step == "comfy":
            self.split(where / command[command.index("--out") + 1])
        elif "--head-box" in command:
            return json.dumps({"head_box": HEAD})
        elif "--propose-plan" in command:
            return json.dumps({"plan": PLAN, "extend_below_crop": []})
        elif step == "assemble":
            clean, rig = where / "layers/clean", where / "work/rig"
            (rig / "parts").mkdir(parents=True, exist_ok=True)
            parts = []
            for layer in read(clean / "layers.json")["layers"]:
                tag = layer["name"]
                name = next(name for name, _, t in PLAN if t == tag)
                shutil.copyfile(clean / f"parts/{tag}.png", rig / f"parts/{name}.png")
                parts.append({"name": name, "x": layer["left"], "y": layer["top"]})
            info = {"parts": parts, "rig_size": SIZE, "scale_rig_per_source": 1}
            write(rig / "parts.json", info)
        elif step == "propose":
            write(where / "work/proposal.json", {"bones": [{"name": "hip", "at": [60, 76]}]})
        elif step == "build":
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
        else:
            pytest.fail(f"unexpected command {command}")
        return ""


def test_she_makes_the_person_again_with_the_skirt_he_picked(tmp_path):
    queue = Queue(tmp_path)
    drawing = DRAWING.model_copy(update={"faces": {"happy": "smiling"}})
    person = queue.new("毛衣", "navy sweater", drawing, seed=10)
    studio = Studio(person)
    assert studio.make() and load(person).done
    assert read(person / "config.json")["generation"]["seed"] == 13
    assert studio.freed == 4 and queue.waiting() == []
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
    assert load(skirt).done and load(person).done and studio.freed == 4
    sets = read(person / PACKED / "skeleton.json")["assemble"]["alternates"]
    assert [(s["name"], s["parts"]) for s in sets] == [
        ("happy", ["face"]),
        ("skirt", ["bottomwear"]),
    ]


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
    assert studio.seeds == [10, 11, 12, 13]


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
    assert "毛衣：畫圖（1/11），等顯示卡空出來" in second.notes
    assert second.freed == 4 and not second.holding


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
