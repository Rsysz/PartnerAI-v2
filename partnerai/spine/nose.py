"""C2 · Open the side of the nose with the turn.

The picture holds two noses side by side: the left one for a turn to the left of the viewer and the
right one for the other way. From the front both are folded into a line that nobody sees.
"""

import math

import numpy as np

from .head import FULL, Array, Face, ease
from .mesh import Mesh

WIDE = 0.5
"""Width of one nose with its empty margin, in half face widths."""
HIGH = (-0.45, 0.15)
"""Its height above and below the tip."""
OPEN = (0.27, 0.85)
"""Shares of a full turn at which it starts to open and is open. Up to there a glance to the side
shows nothing, or a faint line would come and go on her nose."""
CELL = 0.05


class Nose:
    """The folded mesh. `across` says where each point lies beside the ridge once it is open."""

    def __init__(self, mesh: Mesh, face: Face) -> None:
        self.face = face
        mesh.grid(CELL * face.wide)
        self.u, self.v = face.seat(mesh.at)
        middle = float(self.u.mean())
        # Both noses stand half a picture away from the middle.
        self.side = np.sign(self.u - middle)
        self.across = self.u - middle - self.side * WIDE / 2
        self.u = np.full(len(self.u), middle)
        mesh.at = face.place(self.u, self.v)

    def move(self, yaw: float) -> Array:
        """World displacement from the folded state."""
        s = math.sin(math.radians(yaw)) / math.sin(math.radians(FULL))
        much = float(ease(np.array((abs(s) - OPEN[0]) / (OPEN[1] - OPEN[0]))))
        out = np.where(self.side * yaw > 0, self.across * much, 0)
        across = self.face.turn(self.u, self.v, yaw) + out
        return np.asarray(self.face.wide * across[:, None] * self.face.axis)
