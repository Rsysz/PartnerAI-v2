from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from partnerai.spine.production.painting import Drawing, Painter, Workflow, keep_marks, png

SKIN = (236, 205, 192)


def face(*moles: tuple[int, int], skin: tuple[int, int, int] = SKIN) -> Image.Image:
    image = Image.new("RGB", (200, 200), skin)
    pen = ImageDraw.Draw(image)
    pen.ellipse((60, 70, 90, 90), fill=(40, 30, 70))
    for x, y in moles:
        pen.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(70, 40, 40))
    return image


def dark(image: Image.Image, x: int, y: int) -> bool:
    return int(np.asarray(image.convert("L"))[y, x]) < 120


def test_only_the_mole_of_the_original_face_stays() -> None:
    blush = (240, 180, 170)
    made = keep_marks(face((130, 100), (50, 110), skin=blush), face((140, 95)))
    assert dark(made, 140, 95)
    assert not dark(made, 130, 100) and not dark(made, 50, 110)
    assert dark(made, 75, 80), "the eye is still there"
    assert made.getpixel((100, 150)) == blush


def test_a_face_without_a_mole_gets_none() -> None:
    made = keep_marks(face((130, 100)), face())
    assert not dark(made, 130, 100)
    tiny = face()
    ImageDraw.Draw(tiny).rectangle((50, 110, 51, 111), fill=(70, 40, 40))
    assert dark(tiny, 50, 110) and not dark(keep_marks(tiny, face()), 50, 110)


class Canvas:
    def upload(self, picture: bytes, name: str) -> None:
        pass

    def render(self, workflow: Workflow) -> bytes:
        self.paint = {key: workflow[key]["inputs"] for key in ("pos", "neg", "paint")}
        return png(Image.new("RGB", (1024, 1024), SKIN))

    def free(self) -> None:
        pass


def test_each_picture_says_what_must_not_be_in_it(tmp_path: Path) -> None:
    canvas = Canvas()
    painter = Painter(canvas, Drawing(checkpoint="paper", who="a woman", body="standing"))
    face().save(tmp_path / "painting.png")
    white = Image.new("L", (200, 200), 255)
    box = (0, 0, 200, 200)
    painter.face(tmp_path / "painting.png", white, box, "sweater", "shy", 1)
    assert "shy" in canvas.paint["pos"]["text"] and "stray hair" in canvas.paint["neg"]["text"]
    painter.hand(face(), white, "back of hand", "palm", 1, strength=0.55)
    assert "back of hand" in canvas.paint["pos"]["text"]
    assert canvas.paint["neg"]["text"].endswith(", palm")
    assert canvas.paint["paint"]["denoise"] == 0.55
    painter.foot(face(), white, "foot in black pantyhose", 1)
    assert "foot in black pantyhose" in canvas.paint["pos"]["text"]
    assert "shoes" in canvas.paint["neg"]["text"]
