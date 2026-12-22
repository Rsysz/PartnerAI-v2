"""B4 · Finds what the two talked about long ago, so she can take it up when he mentions it.

The words decide, as in v1: pairs of neighbouring characters, and rare pairs count more. Nothing
is stored for this. The index is made from the private conversation and lives in memory.
"""

import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from typing import Protocol

PAST = re.compile(
    r"還記得|[你妳]記得|記得[那上我你妳嗎吧]|上次|上回|那次|那天|那時|老地方|再去|又去|再吃|又吃|"
    r"[去吃看玩聊說]過|約定|約好|說好|答應|(?:^|[，。？！、 你妳我們])(?:之前|以前)"
)
"""He speaks of something that both should know. 「記得帶傘」 and 「睡覺之前」 do not."""
KIN = {"我妹": "妹妹", "我姊": "姊姊", "我姐": "姊姊", "我哥": "哥哥", "我弟": "弟弟",
       "我媽": "媽媽", "我爸": "爸爸", "我阿嬤": "奶奶", "我阿公": "爺爺"}  # fmt: skip
EMPTY = frozenset(
    re.findall(
        "..",
        "今天明天昨天現在什麼怎麼這個那個一個我們你們他們自己可以沒有不是就是還是還有因為所以如果"
        "時候知道覺得記得還記得嗎喜歡東西上次之前以前一下一起是不不要不會想要說了的時了嗎好啊真的"
        "那次那天那時那間那家那部後來最近",
    )
)
HERS, RELATED = 0.5, 0.7
"""Her own words count less, and so do words that only mean something similar."""
RARE, FEW = 0.01, 3
"""A pair in more than this share of the conversation says nothing. A few times are always fine,
or she would forget what he asks about again and again."""
MOST = 3


class Line(Protocol):
    @property
    def role(self) -> str: ...

    @property
    def text(self) -> str: ...

    @property
    def at(self) -> datetime: ...


@dataclass(frozen=True)
class Memory:
    """What he once said and her answer. One of the two may be empty."""

    at: datetime
    said: str
    answer: str


@dataclass
class _Moment:
    first: int
    """The number of its first line."""
    at: datetime
    said: str = ""
    answer: str = ""


class Recall:
    def __init__(self, read: Callable[[int], Sequence[Line]]) -> None:
        """`read` returns every line after the first so many."""
        self._read = read
        self._lines = 0
        self._moments: list[_Moment] = []
        self._where: defaultdict[str, dict[int, float]] = defaultdict(dict)

    def find(
        self, text: str, *, known: int, least: int = 1, related: Iterable[str] = ()
    ) -> list[Memory]:
        """The moments that share the rarest words with this sentence, oldest first, and at least
        `least` of them. The last `known` lines are left out: the model sees them anyway."""
        self._catch_up()
        terms = dict.fromkeys(pairs(_kin(text)), 1.0)
        for word in related:
            for pair in pairs(word):
                terms.setdefault(pair, RELATED)
        scores: defaultdict[int, list[float]] = defaultdict(list)
        most = max(FEW, len(self._moments) * RARE)
        for pair, weight in terms.items():
            places = self._where.get(pair, {})
            if 0 < len(places) <= most:
                rarity = math.log(1 + len(self._moments) / len(places))
                for index, whose in places.items():
                    scores[index].append(rarity * weight * whose)
        fitting = {
            index: sum(parts)
            for index, parts in scores.items()
            if len(parts) >= least and self._moments[index].first < self._lines - known
        }
        best = sorted(fitting, key=lambda index: (fitting[index], index), reverse=True)[:MOST]
        chosen = [self._moments[i] for i in sorted(best) if fitting[i] >= fitting[best[0]] / 2]
        return [Memory(moment.at, moment.said, moment.answer) for moment in chosen]

    def _catch_up(self) -> None:
        for line in self._read(self._lines):
            his = line.role == "user"
            if his or not self._moments or self._moments[-1].answer:
                self._moments.append(_Moment(self._lines, line.at))
            index = len(self._moments) - 1
            if his:
                self._moments[index].said = line.text
            else:
                self._moments[index].answer = line.text
            for pair in pairs(line.text):
                places = self._where[pair]
                places[index] = max(places.get(index, 0.0), 1.0 if his else HERS)
            self._lines += 1


def pairs(text: str) -> set[str]:
    """Neighbouring Chinese characters, and whole words of other scripts."""
    text = text.lower()
    found = set(re.findall(r"[a-z0-9]{2,}", text))
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        found.update(a + b for a, b in pairwise(run))
    return found - EMPTY


def _kin(text: str) -> str:
    """He says 「我妹」, but the older sentence may say 「妹妹」 (v1)."""
    for call, kin in KIN.items():
        text = text.replace(call, f"{call} {kin}")
    return text
