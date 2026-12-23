import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

NOT_JAPANESE = set(
    "这们吗呢你妳啦喔哦吧嗎麼么她它啊呀嘛這們說還沒讓從點對會來樣實經學戰鬥劍擊裡怎很哪嗯喂哈唔"
    "與腦號帶聽讀寫覺氣當邊幫處戲夠歡擔隻臺鬆跟耶蛤咧欸喲哎"
    "说还让给从对时开关为样现认识实经战剑击级发东车长门问间听见觉读气边帮处戏够欢于"
)
COUNTERS = (
    "秒|分鐘|分|點|小時|個|天|日|號|月|年|週|周|次|遍|歲|塊|元|公里|張|件|套|隻|人|位|頁|關|層|名|"
    "杯|碗|輛|台|臺|部|集|章|倍|%"
)
AMOUNT = re.compile(rf"[零〇一二兩两三四五六七八九十百千萬万]+(?=半?(?:{COUNTERS}))")
DIGITS = {c: n for n, c in enumerate("〇一二三四五六七八九")} | {"零": 0, "兩": 2, "两": 2}
UNITS = {"十": 10, "百": 100, "千": 1000}
NATIVE = {"ふた": 2, "みっ": 3, "よっ": 4, "いつ": 5, "むっ": 6, "なな": 7, "やっ": 8, "ここの": 9}
CHINESE_NOT = re.compile(r"不|沒|別|未|無|甭|免")
LOOKS_LIKE_A_NOT = re.compile(
    r"不過|不錯|不然|不如|不管|不少|不久|不得了|不好意思|差不多|不一樣|別人|別的|特別|分別|識別|無聊|沒錯|不愧|免得|未來"
    r"|要不要|是不是|有沒有|好不好|對不對|會不會|能不能|可不可以|怕不怕|了沒|沒[？?]"
)
JAPANESE_NOT = re.compile(
    r"な[いくかけさ]|ぬ|ず|ません|ねえ|ねぇ|無|不|非|未|いや|違|まい|るな|な[。！!…、よ]|だめ|ダメ|駄目"
    r"|ん[。、！？…ぞだよじ]|やめ|止め|嫌"
)
JAPANESE_QUESTION = re.compile(r"[？?]|か[。、…！!]|か$|の[。…]|だろう")
QUOTED = re.compile(r"[『「]([^』」]{2,12})[』」]")


@dataclass(frozen=True)
class Rules:
    must: Mapping[str, Sequence[str]] = field(default_factory=dict)
    never: Mapping[str, str] = field(default_factory=dict)
    instead: Mapping[str, str] = field(default_factory=dict)


def spoken_words(answer: str, chinese: str, rules: Rules) -> str:
    text = " ".join(answer.split())
    text = re.sub(r"\*[^*]*\*|（[^）]*）|\([^)]*\)", "", text).replace("*", "").strip(' "')
    if len(text) > 2 and text[0] == "「" and text.find("」") == len(text) - 1:
        text = text[1:-1]
    for pattern, own in rules.instead.items():
        text = re.sub(pattern, own, text)
    return _lost_names(chinese, text)


def is_not_japanese(japanese: str) -> bool:
    kana, letters = len(re.findall(r"[\u3040-\u30ff]", japanese)), _length_in_characters(japanese)
    return bool(set(japanese) & NOT_JAPANESE) or not kana or (letters > 8 and kana < letters * 0.25)


def problems(chinese: str, japanese: str, rules: Rules) -> list[str]:
    if is_not_japanese(japanese):
        left = "".join(dict.fromkeys(c for c in japanese if c in NOT_JAPANESE))
        return [f"中国語の字（{left}）が残っている" if left else "日本語になっていない"]
    found = []
    if lost := sorted(_amounts(chinese) - _possible_numbers(japanese)):
        found.append(f"数字（{'、'.join(map(str, lost))}）が抜けているか変わっている")
    long, short = _length_in_characters(chinese), _length_in_characters(japanese)
    if long >= 6 and short < long * 0.6:
        found.append("短すぎる。省略しないで全部訳す")
    elif long >= 4 and short > long * 3.5 + 4:
        found.append("長すぎる。付け足さない")
    if latin := [w for w in re.findall(r"[A-Za-z]{2,}", japanese) if not w.isupper()]:
        found.append(f"英字（{'、'.join(latin)}）はカタカナにする")
    for word, wanted in rules.must.items():
        if word in chinese and not any(w in japanese for w in wanted):
            found.append(f"「{word}」は「{wanted[0]}」と訳す")
    found += [hint for pattern, hint in rules.never.items() if re.search(pattern, japanese)]
    if re.search(r"[？?]", chinese) and not JAPANESE_QUESTION.search(japanese):
        found.append("疑問文のまま訳す")
    if CHINESE_NOT.search(LOOKS_LIKE_A_NOT.sub("", chinese)) and not JAPANESE_NOT.search(japanese):
        found.append("否定の意味が抜けている")
    return found


def _lost_names(chinese: str, japanese: str) -> str:
    for name in QUOTED.findall(chinese):
        for found in QUOTED.findall(japanese):
            same = sum(a == b for a, b in zip(found, name, strict=False))
            if found != name and len(found) == len(name) and same * 2 >= len(name):
                japanese = japanese.replace(found, name)
    return japanese


def _length_in_characters(text: str) -> int:
    return len(re.findall(r"\w", re.sub(r"[A-Za-z]+", "abc", text)))


def _amounts(chinese: str) -> set[int]:
    text = unicodedata.normalize("NFKC", chinese).replace("百分之", "")
    found = {int(n) for n in re.findall(r"\d+", text)}
    for numeral in AMOUNT.findall(text):
        found |= _values(numeral)
    return found - {0, 1}


def _possible_numbers(japanese: str) -> set[int]:
    text = unicodedata.normalize("NFKC", japanese)
    found = {int(n) for n in re.findall(r"\d+", text)}
    for numeral in re.findall(r"[〇零一二三四五六七八九十百千万]+", text):
        found |= _values(numeral)
        if all(c in DIGITS for c in numeral):
            found.add(int("".join(str(DIGITS[c]) for c in numeral)))
    found |= {n for word, n in NATIVE.items() if re.search(rf"{word}[つかり]", text)}
    found |= {n for word, n in (("とお[かの]|十日", 10), ("はつか", 20)) if re.search(word, text)}
    return found


def _values(numeral: str) -> set[int]:
    if all(c in DIGITS for c in numeral):
        return {DIGITS[c] for c in numeral}
    total = section = digit = 0
    for c in numeral.replace("萬", "万"):
        if c in DIGITS:
            digit = DIGITS[c]
        elif c in UNITS:
            section += (digit or 1) * UNITS[c]
            digit = 0
        else:
            total += (section + digit) * 10000
            section = digit = 0
    return {total + section + digit}
