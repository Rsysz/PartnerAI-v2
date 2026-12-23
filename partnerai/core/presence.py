from collections.abc import Callable
from datetime import datetime, timedelta

from .contracts import Place, Presence, Side, Spoke

AWAY_AFTER = timedelta(minutes=5)
PLACE_SETTLES_AFTER = timedelta(minutes=1)
REPORT_STAYS_FRESH = timedelta(minutes=12)
REMEMBER_TOPICS = timedelta(days=7)


class Whereabouts:
    def __init__(self, now: Callable[[], datetime]) -> None:
        self._now = now
        self._moving: tuple[Place, datetime] | None = None
        self.place: Place | None = None
        self.since: datetime | None = None

    def saw(self, *, idle: timedelta, full: bool, locked: bool = False) -> bool:
        place: Place = "away" if locked or idle >= AWAY_AFTER else "full" if full else "active"
        now = self._now()
        if self._moving is None or self._moving[0] != place:
            self._moving = (place, now)
        if place == self.place:
            return False
        if self.place is not None and now - self._moving[1] < PLACE_SETTLES_AFTER:
            return False
        self.place, self.since = place, self._moving[1]
        return True

    def report(self) -> Presence | None:
        if self.place is None or self.since is None:
            return None
        return Presence(place=self.place, since=self.since, seen_at=self._now())


class Initiative:
    def __init__(self, side: Side, now: Callable[[], datetime]) -> None:
        self._side = side
        self._now = now
        self._spoken: dict[tuple[str, Side], datetime] = {}
        self._presence: Presence | None = None

    def spoke(self, topic: str) -> Spoke:
        note = Spoke(topic=topic, side=self._side, at=self._now())
        self.heard(note)
        return note

    def heard(self, message: Spoke | Presence) -> None:
        if isinstance(message, Presence):
            if self._presence is None or message.seen_at > self._presence.seen_at:
                self._presence = message
            return
        key = (message.topic, message.side)
        self._spoken[key] = max(message.at, self._spoken.get(key, message.at))
        limit = self._now() - REMEMBER_TOPICS
        self._spoken = {k: at for k, at in self._spoken.items() if at > limit}

    def known(self) -> list[Spoke | Presence]:
        spoken = [Spoke(topic=t, side=side, at=at) for (t, side), at in self._spoken.items()]
        return [*spoken, self._presence] if self._presence else [*spoken]

    def already(self, topic: str, within: timedelta, *, over_there: bool = False) -> bool:
        limit = self._now() - within
        return any(
            t == topic and at > limit and not (over_there and side == self._side)
            for (t, side), at in self._spoken.items()
        )

    @property
    def place(self) -> Place | None:
        seen = self._presence
        return seen.place if seen and self._now() - seen.seen_at < REPORT_STAYS_FRESH else None
