import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from typing import Protocol

SPEAKS_OF_THE_PAST = re.compile(
    r"還記得|[你妳]記得|記得[那上我你妳嗎吧]|上次|上回|那次|那天|那時|老地方|再去|又去|再吃|又吃|"
    r"[去吃看玩聊說]過|約定|約好|說好|答應|(?:^|[，。？！、 你妳我們])(?:之前|以前)"
)
KINSHIP = {"我妹": "妹妹", "我姊": "姊姊", "我姐": "姊姊", "我哥": "哥哥", "我弟": "弟弟",
       "我媽": "媽媽", "我爸": "爸爸", "我阿嬤": "奶奶", "我阿公": "爺爺"}  # fmt: skip
SAYS_NOTHING = frozenset(
    re.findall(
        "..",
        "今天明天昨天現在什麼怎麼這個那個一個我們你們他們自己可以沒有不是就是還是還有因為所以如果"
        "時候知道覺得記得還記得嗎喜歡東西上次之前以前一下一起是不不要不會想要說了的時了嗎好啊真的"
        "那次那天那時那間那家那部後來最近",
    )
)
WEIGHT_OF_HER_WORDS, WEIGHT_OF_RELATED_WORDS = 0.5, 0.7
COMMON_SHARE, ALWAYS_RARE = 0.01, 3
MOST_MEMORIES = 3


class Line(Protocol):
    @property
    def role(self) -> str: ...

    @property
    def text(self) -> str: ...

    @property
    def at(self) -> datetime: ...


@dataclass(frozen=True)
class Memory:
    at: datetime
    said: str
    answer: str


@dataclass
class _Moment:
    first: int
    at: datetime
    said: str = ""
    answer: str = ""


class Recall:
    def __init__(self, read: Callable[[int], Sequence[Line]]) -> None:
        self._read = read
        self._lines = 0
        self._moments: list[_Moment] = []
        self._where: defaultdict[str, dict[int, float]] = defaultdict(dict)

    def find(
        self, text: str, *, known: int, least: int = 1, related: Iterable[str] = ()
    ) -> list[Memory]:
        self._catch_up()
        terms = dict.fromkeys(neighbouring_pairs(_with_kinship(text)), 1.0)
        for word in related:
            for pair in neighbouring_pairs(word):
                terms.setdefault(pair, WEIGHT_OF_RELATED_WORDS)
        scores: defaultdict[int, list[float]] = defaultdict(list)
        most = max(ALWAYS_RARE, len(self._moments) * COMMON_SHARE)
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
        best = sorted(fitting, key=lambda index: (fitting[index], index), reverse=True)[
            :MOST_MEMORIES
        ]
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
            for pair in neighbouring_pairs(line.text):
                places = self._where[pair]
                places[index] = max(places.get(index, 0.0), 1.0 if his else WEIGHT_OF_HER_WORDS)
            self._lines += 1


def neighbouring_pairs(text: str) -> set[str]:
    text = text.lower()
    found = set(re.findall(r"[a-z0-9]{2,}", text))
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        found.update(a + b for a, b in pairwise(run))
    return found - SAYS_NOTHING


def _with_kinship(text: str) -> str:
    for call, kin in KINSHIP.items():
        text = text.replace(call, f"{call} {kin}")
    return text
