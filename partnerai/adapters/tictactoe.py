"""A small game for trying S2 without a real one. It keeps its board in a file, like a program
of its own would, so a restarted session can ask what really happened."""

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from ..skills.game import Action, Outcome, Position, Result

LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
ME, OTHER, FREE = "XO."


class TicTacToe:
    name = "井字棋"

    def __init__(self, path: Path) -> None:
        self._path = path
        self.board = FREE * 9
        self.results: list[Result] = []
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.board, self.results = saved["board"], saved["results"]

    async def look(self) -> Position:
        rows = [self.board[i : i + 3] for i in (0, 3, 6)]
        free = [i + 1 for i, cell in enumerate(self.board) if cell == FREE]
        return Position(
            text="你是 X，對手是 O，輪到你。格子由左到右、由上到下是 1 到 9：\n" + "\n".join(rows),
            actions=(
                Action(
                    name="place",
                    about="在一個空格畫 X",
                    schema={
                        "type": "object",
                        "properties": {"cell": {"enum": free}},
                        "required": ["cell"],
                    },
                ),
            ),
            results=tuple(self.results),
            mark=self._mark(),
        )

    async def act(self, name: str, data: Any) -> Outcome:
        cell = data["cell"] - 1
        if name != "place" or self.board[cell] != FREE:
            return Outcome(False, "那一格不能下")
        self._place(cell, ME)
        if not self._ended():
            self._place(self._answer(), OTHER)
            self._ended()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps({"board": self.board, "results": self.results}), encoding="utf-8"
        )
        return Outcome(True, f"下在 {cell + 1}")

    def _place(self, cell: int, who: str) -> None:
        self.board = self.board[:cell] + who + self.board[cell + 1 :]

    def _answer(self) -> int:
        """Take a win when there is one, otherwise any free cell. Beatable, but not blind."""
        free = [i for i, cell in enumerate(self.board) if cell == FREE]
        for cell in free:
            after = self.board[:cell] + OTHER + self.board[cell + 1 :]
            if _won(after, OTHER):
                return cell
        return random.Random(self._mark()).choice(free)

    def _ended(self) -> bool:
        if _won(self.board, ME):
            self.results.append("win")
        elif _won(self.board, OTHER):
            self.results.append("loss")
        elif FREE not in self.board:
            self.results.append("draw")
        else:
            return False
        self.board = FREE * 9
        return True

    def _mark(self) -> str:
        return hashlib.sha256(json.dumps([self.board, self.results]).encode()).hexdigest()[:16]


def _won(board: str, who: str) -> bool:
    return any(all(board[i] == who for i in line) for line in LINES)
