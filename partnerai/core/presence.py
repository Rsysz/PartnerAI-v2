"""X3 · Where the user is and who has already spoken. No program names, no window titles."""

from collections.abc import Callable
from datetime import datetime, timedelta

from .contracts import Place, Presence, Side, Spoke

AWAY = timedelta(minutes=5)
"""Without any input for this long the user counts as away."""
SETTLE = timedelta(minutes=1)
"""A new place counts after a minute, so a short glance elsewhere changes nothing (v1)."""
FRESH = timedelta(minutes=12)
"""An older report says nothing about now (v1's `link.ONLINE`)."""
REMEMBER = timedelta(days=7)


class Whereabouts:
    """The PC's own view of the user."""

    def __init__(self, now: Callable[[], datetime]) -> None:
        self._now = now
        self._moving: tuple[Place, datetime] | None = None
        self.place: Place | None = None
        self.since: datetime | None = None

    def saw(self, *, idle: timedelta, full: bool, locked: bool = False) -> bool:
        """Feed one look at the desktop. True when the settled place changed."""
        place: Place = "away" if locked or idle >= AWAY else "full" if full else "active"
        now = self._now()
        if self._moving is None or self._moving[0] != place:
            self._moving = (place, now)
        if place == self.place:
            return False
        if self.place is not None and now - self._moving[1] < SETTLE:
            return False
        self.place, self.since = place, self._moving[1]
        return True

    def report(self) -> Presence | None:
        if self.place is None or self.since is None:
            return None
        return Presence(place=self.place, since=self.since, seen_at=self._now())


class Initiative:
    """Keeps one side from repeating what the other one already brought up."""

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
        limit = self._now() - REMEMBER
        self._spoken = {k: at for k, at in self._spoken.items() if at > limit}

    def known(self) -> list[Spoke | Presence]:
        """What `heard` needs to go on after a restart. On MUSE every call is a new program."""
        spoken = [Spoke(topic=t, side=side, at=at) for (t, side), at in self._spoken.items()]
        return [*spoken, self._presence] if self._presence else [*spoken]

    def already(self, topic: str, within: timedelta, *, over_there: bool = False) -> bool:
        """Somebody brought this up recently, or only the other side did."""
        limit = self._now() - within
        return any(
            t == topic and at > limit and not (over_there and side == self._side)
            for (t, side), at in self._spoken.items()
        )

    @property
    def place(self) -> Place | None:
        """Where the user is according to the other side, or None when that is unknown."""
        seen = self._presence
        return seen.place if seen and self._now() - seen.seen_at < FRESH else None
