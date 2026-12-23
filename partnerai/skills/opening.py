"""Open a named Start menu entry, a known folder or a web page."""

import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timedelta, tzinfo
from typing import Literal, Protocol, Self
from urllib.parse import quote, urlsplit

from pydantic import Field, ValidationError, model_validator

from ..core.catalog import Fields, Skill, Spoken
from ..core.contracts import Data
from ..core.models import Unavailable
from ..core.tasks import Context, Refused, Unknown
from ..core.tools import Tools

SITES = {
    "youtube": "https://www.youtube.com", "yt": "https://www.youtube.com",
    "gmail": "https://mail.google.com", "信箱": "https://mail.google.com",
    "google": "https://www.google.com", "行事曆": "https://calendar.google.com",
    "地圖": "https://maps.google.com", "google 地圖": "https://maps.google.com",
    "facebook": "https://www.facebook.com", "臉書": "https://www.facebook.com",
    "instagram": "https://www.instagram.com", "ig": "https://www.instagram.com",
    "twitter": "https://x.com", "推特": "https://x.com", "twitch": "https://www.twitch.tv",
    "netflix": "https://www.netflix.com", "網飛": "https://www.netflix.com",
    "github": "https://github.com", "巴哈姆特": "https://www.gamer.com.tw",
    "巴哈": "https://www.gamer.com.tw", "動畫瘋": "https://ani.gamer.com.tw",
    "ptt": "https://www.ptt.cc/bbs/index.html", "dcard": "https://www.dcard.tw",
    "蝦皮": "https://shopee.tw", "chatgpt": "https://chatgpt.com", "claude": "https://claude.ai",
    "雲端硬碟": "https://drive.google.com", "維基百科": "https://zh.wikipedia.org",
}  # fmt: skip
FOLDERS = ("下載", "桌面", "文件", "圖片", "音樂", "影片")
NICKNAMES = {
    "chrome": ("Google Chrome",),
    "瀏覽器": ("Google Chrome", "Microsoft Edge"),
    "vscode": ("Visual Studio Code",),
    "vs code": ("Visual Studio Code",),
    "計算機": ("小算盤", "Calculator"),
    "小算盤": ("Calculator",),
    "記事本": ("Notepad",),
    "設定": ("Settings",),
    "檔案總管": ("File Explorer",),
    "工作管理員": ("Task Manager",),
    "小畫家": ("Paint",),
    "終端機": ("Terminal",),
}
SEARCH = {
    "google": ("Google", "https://www.google.com/search?q="),
    "youtube": ("YouTube", "https://www.youtube.com/results?search_query="),
}
EXCLUDE = re.compile(
    r"解除安裝|移除|卸載|說明|讀我|uninstall|remove|read[ _-]*me|help|關機|鎖定|重新開機"
    r"|shutdown|restart|logoff|lockworkstation",
    re.I,
)
HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}", re.I | re.ASCII)
BARE = re.compile(r"\.(?:com|tw|org|net|io|ai|tv|cc|dev|gov|edu|app|me|jp)$", re.I)


def address(name: str) -> str | None:
    """A whole web address. Never pick a domain out of a path or another scheme."""
    if not name.isprintable() or re.search(r'[\s\\<>"|]', name):
        return None
    url = name if re.match(r"https?://", name, re.I) else "https://" + name
    try:
        parts = urlsplit(url)
        host = parts.hostname
        if not host or not HOST.fullmatch(host) or len(host) > 253:
            return None
        if "@" in parts.netloc or parts.netloc.endswith(":") or parts.port == 0:
            return None
    except ValueError:
        return None
    if url != name and not BARE.search(host):  # report.pdf is a file, not a website
        return None
    return url


class OpenInputs(Fields):
    name: str = Field(min_length=1, max_length=1000)
    on: Literal["google", "youtube"] | None = None

    @model_validator(mode="after")
    def safe(self) -> Self:
        name = self.name
        if name != name.strip() or not name.isprintable():
            raise ValueError("expected one line")
        if self.on or address(name):
            return self
        if (
            not re.fullmatch(r"\w[\w +()（）'-]*", name)
            or re.search(r" -\S|然後|接著", name)
            or EXCLUDE.search(name)
        ):
            raise ValueError("expected a name or web address")
        return self


class OpenOutput(Fields):
    opened: str


class Target(Fields):
    """The tool accepts a menu name, never an AppID from the requester."""

    kind: Literal["app", "folder", "web"]
    value: str


LEAD = (
    r"(?:希亞|[欸誒喂嘿嗨]|請問|請|麻煩|[你妳]|能不能|可不可以|可以|能|幫我|幫忙|替我|先|[，, ])*"
)
VERB = r"(?:打開|開啟|啟動|開)"
FIND = re.compile(
    rf"^{LEAD}(?:(?:用|在|{VERB})?\s*(?P<site>youtube|yt|google)\s*"
    r"(?:然後|再|幫我|[，, ])*)?(?P<verb>搜尋|搜|查詢|查)(?:一下|下)?\s*(?P<words>.*)$",
    re.I,
)
OPENING = re.compile(
    rf"^{LEAD}(?:把\s*(?P<first>.+?)\s*{VERB}(?:一下)?|{VERB}(?:一下|下(?!載)|個)?\s*(?P<last>.*))$"
)
CUE = re.compile(
    rf"^{LEAD}(?:{VERB}(?!\s*個?\s*(?:會|始|心|店|機|玩|[一兩二三四五六七八九十\d]+\s*[局盤]|遊戲|聲音|到))"
    r"|把.{1,80}(?:打開|開啟)|(?:用|在)?\s*(?:google|youtube|yt)\s*(?:搜|查)|搜尋|搜一下)",
    re.I,
)


def asked(text: str, now: datetime) -> OpenInputs:
    if "." not in text:
        text = text.rstrip("?! ")
    text = re.sub(r"(?:一下|好不好|好嗎|可以嗎|[嗎吧喔哦啦啊。！？～ ])+$", "", text.strip())
    on = None
    if found := FIND.fullmatch(text):
        if not found["site"] and found["verb"].startswith("查"):
            raise Refused("which_search")
        on = "youtube" if (found["site"] or "").lower() in ("youtube", "yt") else "google"
        name = found["words"]
    elif found := OPENING.fullmatch(text):
        name = (found["first"] or found["last"]).strip(" 「」『』").removeprefix("我的")
    else:
        raise Refused("which_open")
    try:
        return OpenInputs(name=name.strip(" 「」『』"), on=on)
    except ValidationError:
        raise Refused("which_search" if on else "which_open") from None


def describe(inputs: OpenInputs) -> str:
    if inputs.on:
        return f"在 {SEARCH[inputs.on][0]} 搜尋「{inputs.name}」"
    return f"在電腦上打開「{inputs.name}」"


def report(inputs: OpenInputs, output: OpenOutput, zone: tzinfo) -> str:
    if inputs.on:
        return f"已{describe(inputs)}"
    return f"已打開「{output.opened}」"


OPEN = Skill(
    skill_id="pc.open",
    executor="pc",
    inputs=OpenInputs,
    output=OpenOutput,
    describe=describe,
    approval="remote",
    time_limit=timedelta(seconds=15),
    collect_within=timedelta(minutes=30),
    spoken=Spoken(
        cue=CUE,
        what="打開程式、資料夾、網站，或在 Google、YouTube 搜尋",
        asks=("幫我開 Discord", "可以把記事本打開嗎", "用 Google 查一下羽田機場"),
        mentions=("他開了一間店", "開會開到剛剛", "打開心房", "開一局遊戲"),
        inputs=asked,
        report=report,
        quick="done",
    ),
)


def flat(name: str) -> str:
    return re.sub(r"[\s\-_.()（）]", "", name).casefold()


def best(want: str, names: Sequence[str]) -> str | None:
    """A nickname first, then an exact match, a prefix or a part. Shorter wins a tie."""
    names = [name for name in names if not EXCLUDE.search(name)]
    for known in NICKNAMES.get(want.casefold(), ()):
        if known in names:
            return known
    key = flat(want)
    ranked = [
        (word != key, not word.startswith(key), len(name), name)
        for name in names
        if (word := flat(name)) == key or (len(key) >= 2 and key in word)
    ]
    return min(ranked)[-1] if ranked else None


class Opener(Protocol):
    async def apps(self, want: str) -> Sequence[str]: ...

    async def open(self, target: Target) -> None: ...


Choose = Callable[[str, Sequence[str]], Awaitable[str | None]]


class OpenWorker:
    def __init__(self, pc: Opener, choose: Choose, tools: Tools) -> None:
        self._pc = pc
        self._choose = choose
        self._tools = tools

    async def run(self, inputs: OpenInputs, context: Context) -> OpenOutput:
        try:
            target = await self._find(inputs, context.requester == "pc")
            async with context.acting():
                await self._tools.call("pc.open", target.model_dump(), context.requester)
        except Unavailable:
            raise Refused("model_unavailable") from None
        except OSError:
            raise Refused("cannot_open") from None
        name = target.value if target.kind == "app" else inputs.name
        return OpenOutput(opened=name)

    async def _find(self, inputs: OpenInputs, local: bool) -> Target:
        name = inputs.name
        if inputs.on:
            return Target(kind="web", value=SEARCH[inputs.on][1] + quote(name, safe=""))
        if url := address(name):
            return Target(kind="web", value=url)
        folder = re.sub(r"的?資料夾$", "", name)
        if folder in FOLDERS:
            return Target(kind="folder", value=folder)
        names = [n for n in await self._pc.apps(name) if not EXCLUDE.search(n)]
        app = best(name, names)
        if app and (flat(app) == flat(name) or app in NICKNAMES.get(name.casefold(), ())):
            return Target(kind="app", value=app)
        if site := SITES.get(name.casefold()):
            return Target(kind="web", value=site)
        if not local:  # A partial match could open a different app from the one he approved.
            raise Refused("no_app")
        if not app and names:
            app = await self._choose(name, names)
        if not app or app not in names:
            raise Refused("no_app")
        return Target(kind="app", value=app)

    async def recover(self, inputs: OpenInputs, saved: Data | None) -> Unknown:
        return Unknown("interrupted")
