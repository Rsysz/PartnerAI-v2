"""C1 · What is corrected on a new face before it is used."""

import numpy as np
from PIL import Image, ImageDraw

from partnerai.spine.production.painting import keep_marks

SKIN = (236, 205, 192)


def face(*moles: tuple[int, int], skin: tuple[int, int, int] = SKIN) -> Image.Image:
    image = Image.new("RGB", (200, 200), skin)
    pen = ImageDraw.Draw(image)
    pen.ellipse((60, 70, 90, 90), fill=(40, 30, 70))  # an eye is no mole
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
