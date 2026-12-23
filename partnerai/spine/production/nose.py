"""C1 · Draw the side of the nose, which a painting from the front does not have.

From the front an anime nose is a dot. Once she turns, its ridge stands out against the cheek
behind it, and without that the face looks like a sheet of paper. The picture holds the nose as it
looks when she turns to the left of the viewer, and beside it the same mirrored. The skeleton folds
both away and opens one of them with the turn (`spine/nose.py`).
"""

from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from ..nose import HIGH, WIDE

Field = NDArray[np.float32]

TIP = (-0.065, 0.0)
"""In half face widths from the tip in the painting, with y down."""
RIDGE = ((0.035, -0.32), (-0.005, -0.17), TIP)
"""From between the eyes down to the tip, as the points of a curve."""
BASE = (TIP, (-0.032, 0.05), (0.022, 0.052))
"""From the tip back to the wing."""
INK = (0.48, 0.5, 0.74)
"""Share of blue, green and red that a drawn line leaves of the skin."""
DIM = (0.8, 0.8, 0.94)
"""The same for the side of the nose that turns away from the light."""
LINE = 0.0075
"""Half the width of the line."""
SIDE = 0.1
"""How far the dim side reaches from the ridge."""


def find(
    skin: Field, right: tuple[float, float], left: tuple[float, float], mouth: float
) -> tuple[float, float]:
    """The tip in the painted face: the strongest small mark between eyes and mouth."""
    middle, apart = (right[0] + left[0]) / 2, left[0] - right[0]
    level = (right[1] + left[1]) / 2
    top, low = round(level + 0.3 * (mouth - level)), round(level + 0.7 * (mouth - level))
    start, end = round(middle - 0.12 * apart), round(middle + 0.12 * apart)
    light = skin.mean(-1)
    mark = np.abs(light - cv2.GaussianBlur(light, (0, 0), 0.05 * apart))[top:low, start:end]
    mark = np.where(mark > 0.5 * mark.max(), mark, 0)
    if mark.max() < 4:
        return middle, level + 0.48 * (mouth - level)
    ys, xs = np.mgrid[top:low, start:end]
    return float((xs * mark).sum() / mark.sum()), float((ys * mark).sum() / mark.sum())


def draw(tone: NDArray[np.floating[Any]], unit: float) -> tuple[Field, Field]:
    """BGR colour and alpha of the picture. `unit` counts pixels per half face width."""
    wide, high = round(WIDE * unit), round((HIGH[1] - HIGH[0]) * unit)
    y, x = np.mgrid[0:high, 0:wide].astype(np.float64)
    a, b = (x + 0.5) / unit - WIDE / 2, (y + 0.5) / unit + HIGH[0]
    ridge, base = _curve(RIDGE), _curve(BASE)
    (up, along), (below, back) = _near(a, b, ridge), _near(a, b, base)
    soft = 1.2 / unit
    line = np.maximum(
        _band(up, LINE * (0.35 + 0.75 * along), soft) * np.clip((along - 0.35) / 0.65, 0, 1) ** 1.6,
        _band(below, LINE * (1.1 - 0.5 * back), soft) * (1 - 0.55 * back),
    )
    # Everything behind the ridge, seen from where she looks.
    edge = np.interp(b, ridge[:, 1], ridge[:, 0])
    behind = np.clip((a - edge) / 0.012, 0, 1) * np.clip(1 - (a - edge) / SIDE, 0, 1) ** 1.3
    tall = np.clip((b - HIGH[0]) / 0.25, 0, 1) * np.clip((0.065 - b) / 0.04, 0, 1)
    plane = behind * tall * 0.8
    skin = np.asarray(tone, np.float64)
    alpha = line + plane * (1 - line)
    colour = skin * INK * line[..., None] + skin * DIM * (plane * (1 - line))[..., None]
    colour = np.where(
        alpha[..., None] > 1e-4, colour / np.maximum(alpha, 1e-4)[..., None], skin * DIM
    )
    one = np.dstack([colour, alpha]).astype(np.float32)
    both = np.concatenate([one, one[:, ::-1]], axis=1)
    return cast(Field, both[..., :3]), cast(Field, both[..., 3])


def _curve(points: tuple[tuple[float, float], ...]) -> NDArray[np.float64]:
    """A smooth line through the first and last point, drawn towards the one between."""
    first, middle, last = (np.array(p, float) for p in points)
    pull = 2 * middle - (first + last) / 2
    t = np.linspace(0, 1, 41)[:, None]
    return np.asarray((1 - t) ** 2 * first + 2 * t * (1 - t) * pull + t**2 * last)


def _near(a: Any, b: Any, curve: NDArray[np.float64]) -> tuple[Any, Any]:
    """Distance to the curve and how far along it that is."""
    gaps = np.hypot(a[..., None] - curve[:, 0], b[..., None] - curve[:, 1])
    return gaps.min(-1), gaps.argmin(-1) / (len(curve) - 1)


def _band(far: Any, half: Any, soft: float) -> Any:
    return np.clip((half - far) / soft + 0.5, 0, 1)
