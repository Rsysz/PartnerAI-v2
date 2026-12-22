"""Two complete devices with real databases, for tests that need both sides."""

from partnerai.adapters.database import Database
from partnerai.adapters.tictactoe import TicTacToe
from partnerai.core.contracts import Envelope, dump
from partnerai.core.endpoint import Endpoint
from partnerai.skills import CATALOG
from partnerai.skills.calendar import CalendarWorker
from partnerai.skills.game import GameWorker
from tests.support import FakeCalendar, first_free, settle


class Side:
    """One device: a database file that survives, and a program that can stop and start."""

    def __init__(self, side, clock, folder, catalog=CATALOG):
        self.side, self.clock, self.folder, self.catalog = side, clock, folder, catalog
        self.calendar = FakeCalendar()
        self.notices, self.finished, self.questions, self.asked = [], [], [], []
        self.share = True
        self.numbers = iter(range(1, 10_000))
        self.start()

    def start(self):
        self.db = Database(self.folder / f"{self.side}.db")

        async def connect():
            return TicTacToe(self.folder / "game.json")

        async def act(game, move):
            return await game.act(move.name, move.data)

        workers = {
            "pc": {"game.play": GameWorker(connect, first_free, act)},
            "muse": {"calendar.lookup": CalendarWorker(self.calendar)},
        }[self.side]

        async def ask(asked_by, action, target):
            self.asked.append((asked_by, action, target))
            return "approved"

        async def share(record):
            return self.share

        self.end = Endpoint(
            self.side,
            self.catalog,
            workers,
            self.db.stores,
            ask=ask,
            share=share,
            questions=self,
            permissions=lambda: frozenset({"game.control", "calendar.read"}),
            now=self.clock,
            new_id=lambda: f"{self.side}-{next(self.numbers)}",
            changed=lambda task: self.finished.append(task) if task.final else None,
            notice=self.notices.append,
        )

    def ask(self, question):
        self.questions.append(question)

    def answered(self, answer):
        self.questions.append(answer)

    async def restart(self):
        await self.end.close()
        self.db.close()
        self.start()
        await self.end.start()


def carry(sender: Side, receiver: Side, *, confirm=True) -> int:
    """One trip on any route: read what waits, hand it over as text, bring confirmations back."""
    count = 0
    for envelope in sender.end.exchange.waiting():
        arrived = Envelope.model_validate_json(dump(envelope))
        if receiver.end.exchange.take(arrived) and confirm:
            sender.end.exchange.confirmed(arrived.message_id)
        count += 1
    return count


async def meet(a: Side, b: Side) -> None:
    for _ in range(6):
        carry(a, b)
        carry(b, a)
        await settle()
