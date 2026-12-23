"""The PC's entry point: it reads the settings, wires the modules together and runs them.

`python -m partnerai.app` talks to the desktop program on standard input and output.
"""

import asyncio
import hashlib
import logging
import os
import random
import secrets
import sys
import time
import tomllib
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import UTC, datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from .adapters import speech, tailscale
from .adapters.acting import Acting, Script
from .adapters.database import Database
from .adapters.dialogue import Character, Dialogue
from .adapters.direct import DirectServer
from .adapters.hands import WindowsHands
from .adapters.llama import LlamaServer
from .adapters.phone import Phone
from .adapters.programs import WindowsPrograms, downloads
from .adapters.relay import GitBoxes, Relay
from .adapters.shelf import Shelf
from .adapters.stdio import Desktop
from .adapters.studio import door, lend
from .adapters.tictactoe import TicTacToe
from .adapters.windows import Windows, traditional, words_in
from .adapters.workshop import Workshop
from .core.approvals import Approvals, Device
from .core.card import Card
from .core.catalog import Fields
from .core.commands import Commands
from .core.contracts import (
    APPROVAL_LIFE,
    Activity,
    ApprovalAnswer,
    ApprovalClosed,
    ApprovalRequest,
    Cancel,
    ChatLine,
    FromDesktop,
    FrontWindow,
    Notice,
    PlaybackStatus,
    Ready,
    Recording,
    RigAbilities,
    Sample,
    SampleRequest,
    Settings,
    Source,
    SourceGrants,
    TaskCancel,
    TaskControl,
    TaskPause,
    TaskResume,
    Tasks,
    TaskView,
    ToDesktop,
    Touched,
    UserInput,
    complaint,
    dump,
)
from .core.endpoint import Endpoint
from .core.hearing import Hearing
from .core.models import Engine, Models, Status, Unavailable
from .core.observing import DesktopView, Interpreter, Observer, Planner, Reader
from .core.policy import REPEAT, Habit, Policy, Proposal, Situation
from .core.presence import Whereabouts
from .core.records import Record
from .core.speech import Voice
from .core.tasks import Key, Refused, Task
from .core.timers import Reminder, Reminders
from .core.tools import Tool, Tools
from .core.touch import Quips
from .core.turns import Turns
from .skills import CATALOG
from .skills.companion import SayInputs, SayWorker
from .skills.condition import Computer, StatusWorker
from .skills.game import PERMISSION, Game, GameWorker, Move, Outcome, Position
from .skills.making import Maker, MakeWorker
from .skills.opening import Opener, OpenWorker, Target
from .skills.sound import MEDIA, VOLUME, Sound, SoundWorker
from .skills.watching import Programs, WatchWorker

log = logging.getLogger(__name__)

HOME = Path(__file__).resolve().parent.parent
AI = Path(r"D:\AI")
"""The programs and models that are too large for this project."""
LLM = AI / "llm"

LOOK = 1.0
FULL_LOOKS = 5
"""Seconds a program has to stay in full screen before the models leave the GPU."""
EARLIER = 50
"""Lines from before the start that the chat window shows."""
REPORT = timedelta(minutes=10)
"""MUSE forgets where the user is after twelve minutes, so the PC repeats it in time."""
AWAY_LIFE = timedelta(minutes=10)
"""An answer from the phone passes through MUSE and takes longer than one on the screen."""
REMARK_LIFE = timedelta(seconds=30)
ROWS = 6
BROKEN_SETTINGS = 2
"""Exit code. Starting again would not help, so the desktop waits until the user writes."""


# ── Settings ──


class Config(BaseModel):
    """`data/config.toml`. Every value has a default, and both routes stay closed without one."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    llama_server: Path = LLM / "bin/llama-server.exe"
    chat_model: Path = LLM / "models/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q6_K.gguf"
    vision_projector: Path | None = LLM / "models/mmproj-Qwen3.5-9B-F16.gguf"
    speech: Path = AI / "speech/bin/speech.exe"
    voice_model: str = "irodori-tts-v5-mf"
    hearing_model: str = "qwen3-asr-0.6b"
    """The two are used by name, after `speech pull` has stored them. Her voice itself is
    `data/voice/her.voice.gguf`."""
    gpu_memory: int = 10500
    """MiB for all models together. Windows and the desktop need the rest of the 12 GB."""
    muse_device: str | None = None
    """MUSE's name in Tailscale. Only this device may connect directly."""
    port: int = Field(default=8713, ge=1, le=65535)
    relay: str | None = None
    """Address of the private git repository that keeps messages while one side sleeps."""
    my_box: str = "box-pc"
    their_box: str = "box-muse"
    gate: Annotated[str | None, Field(pattern=r"^[\w.-]+:\d+$")] = None
    """Address of the Mac that can wake this PC."""
    comfy: str = "http://127.0.0.1:8188"
    comfy_folder: Path = AI / "ComfyUI"
    rigc: Path = AI / "rigtools/rig-c_parts"
    """Only for making characters: ComfyUI with See-through, and the compiler rig-c/parts."""

    @classmethod
    def read(cls, folder: Path) -> "Config":
        file = folder / "config.toml"
        return cls.model_validate(
            tomllib.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
        )

    def engines(self, folder: Path) -> list[Engine]:
        """The memory was measured with these files on this PC on 22 December 2026. Eyes and
        voice together fill the budget."""
        eyes = self.eyes()
        return [
            LlamaServer(self.llama_server, self.chat_model, memory=7300),
            *([eyes] if eyes else []),
            speech.Voice(self.speech, self.voice_model, _voice(folder), memory=2300),
            speech.Hearing(self.speech, self.hearing_model),
        ]

    def eyes(self) -> LlamaServer | None:
        """The chat model that can also read pictures."""
        if self.vision_projector is None:
            return None
        return LlamaServer(
            self.llama_server, self.chat_model, projector=self.vision_projector, memory=8200
        )

    def shelf(self, folder: Path) -> Shelf:
        file = _voice(folder)
        digest = hashlib.sha256(file.read_bytes()).hexdigest() if file.exists() else ""
        return Shelf(folder / "voice/lines", f"{self.voice_model} {digest}")


def _voice(folder: Path) -> Path:
    return folder / "voice/her.voice.gguf"


# ── The agent ──


class Line(Protocol):
    """The desktop program, as this program sees it."""

    def send(self, message: ToDesktop) -> None: ...

    def messages(self) -> AsyncIterator[FromDesktop]: ...


class Hands(Opener, Sound, Computer, Protocol):
    pass


class GameAct(Fields):
    name: str
    data: JsonValue = None


Loop = tuple[str, Callable[[], Awaitable[None]]]


class Agent:
    """Everything on the PC besides the desktop program. It only connects the modules."""

    def __init__(
        self,
        line: Line,
        database: Database,
        character: Character,
        script: Script,
        shelf: Shelf,
        engines: Sequence[Engine],
        view: DesktopView,
        *,
        gpu_memory: int,
        connect_game: Callable[[], Awaitable[Game]],
        programs: Programs,
        workshop: Maker,
        lend_card: Callable[[Models], Awaitable[None]],
        hands: Hands,
        phone: Callable[[str], Awaitable[bool]] | None,
        polish: Callable[[str], str],
        linked: bool,
        now: Callable[[], datetime],
        new_id: Callable[[], str],
    ) -> None:
        """`linked` tells whether MUSE can be reached at all."""
        self._line = line
        self._database = database
        self._view = view
        self._connect_game = connect_game
        self._lend_card = lend_card
        self._linked = linked
        self._met = False
        self._now = now
        zone = timezone(timedelta(hours=character.utc_offset))

        def local(at: datetime) -> datetime:
            return at.astimezone(zone)

        self._local = local
        self._at = Situation(speak_first=False)  # until the desktop has sent the settings
        self._settings = Settings(observe=False, speak_first=False, speak_aloud=False)
        self._grants: dict[str, Source] = {}
        self._rig: RigAbilities | None = None
        self._samples: dict[str, asyncio.Future[Sample]] = {}
        self._from_muse: dict[str, asyncio.TimerHandle] = {}
        self._whereabouts = Whereabouts(now)

        def permissions() -> frozenset[str]:
            return frozenset(self._settings.permissions)

        self._here = Device(APPROVAL_LIFE, show=line.send, close=self._close_question)
        self._approvals = Approvals(now=now, new_id=new_id, device=self._device)
        # A record that may not leave yet is only shown here, never sent along with the question.
        self._sharing = Approvals(now=now, new_id=new_id, device=lambda: self._here)
        self._models = Models(
            [*engines, Card(gpu_memory)], budget=gpu_memory, now=now, changed=self._models_changed
        )
        self._status: Status = "idle"
        self._heard = False
        """Her voice can still be heard."""
        self._dialogue = Dialogue(self._models, character, polish=polish, local=local)
        self._voice = Voice(
            self._models,
            Acting(self._models, script),
            aloud=lambda: self._settings.speak_aloud,
            notice=lambda text: self.tell(text, "problem"),
            new_seed=lambda: random.randrange(1 << 31),
        )
        self._quips = Quips(script.quips(), shelf, self._voice, choose=random.choice)
        self._hearing = Hearing(self._models, names=script.names, polish=polish, send=line.send)
        self._game: Game | None = None
        self._tools = Tools(
            [
                self._game_tool(),
                Tool("pc.open", Target, hands.open, lambda t: f"打開「{t.value}」"),
                Tool("pc.volume", VOLUME.inputs, hands.volume, VOLUME.describe),
                Tool("pc.media", MEDIA.inputs, hands.media, MEDIA.describe),
            ],
            ask=self._approvals.ask,
            permissions=permissions,
        )
        self.end = Endpoint(
            "pc",
            CATALOG,
            {
                "game.play": GameWorker(self._open_game, self._choose, self._act),
                "companion.say": SayWorker(self._say_for_muse),
                "program.watch": WatchWorker(programs),
                "character.make": MakeWorker(workshop),
                "pc.open": OpenWorker(hands, self._dialogue.app, self._tools),
                "pc.volume": SoundWorker(VOLUME, self._tools),
                "pc.media": SoundWorker(MEDIA, self._tools),
                "pc.status": StatusWorker(hands),
            },
            database.stores,
            ask=self._approvals.ask,
            share=self._share,
            questions=self,
            permissions=permissions,
            now=now,
            new_id=new_id,
            changed=self._task_changed,
            remark=self._remark,
            notice=lambda text: self.tell(text, "problem"),
        )
        self._reminders = Reminders(database.reminders, ring=self._ring, now=now, new_id=new_id)
        self._commands = Commands(
            "pc",
            CATALOG,
            runner=self.end.runner,
            requests=self.end.requests,
            journal=database.tasks,
            reminders=self._reminders,
            records=self.end.records,
            linked=linked,
            local=lambda: local(now()),
            new_id=new_id,
        )
        self._turns = Turns(
            self._dialogue,
            self._commands,
            database.said,
            self._voice,
            records=self.end.records.live,
            abilities=lambda: self._rig,
            send=line.send,
            changed=self._turn_changed,
            speaking=self._speaks,
            now=now,
            new_id=new_id,
        )
        self._habit = Habit(database.notes, now)
        self._policy = Policy(
            self._at,
            self._habit,
            deliver=self._turns.deliver,
            phone=phone,
            already=lambda p: self.end.initiative.already(p.topic, REPEAT, over_there=p.once),
            spoke=lambda topic: self.end.exchange.post(self.end.initiative.spoke(topic)),
            now=now,
        )
        self._observer = Observer(
            Planner(self._dialogue, now=now, new_id=new_id),
            Reader(grants=lambda: self._grants, request=self._sample, view=view, now=now),
            Interpreter(character.user, self._dialogue, local=local),
            sources=lambda: list(self._grants.values()) if self._settings.observe else [],
            offer=self._policy.offer,
            now=now,
            new_id=new_id,
        )

    # ── Lifetime ──

    async def run(self, routes: Sequence[Loop] = ()) -> None:
        """Until the desktop program is gone."""
        loops: list[Loop] = [
            ("提醒", self._reminders.run),
            ("主動說話", self._policy.run),
            ("觀察", self._observer.run),
            ("模型", self._models.run),
            ("顯示卡出借", lambda: self._lend_card(self._models)),
            ("點擊台詞", self._quips.run),
            ("在場狀態", self._watch),
            *routes,
        ]
        try:
            await self.end.start()
            said = self._database.said.recent(EARLIER)
            self._line.send(Ready(said=[ChatLine(role=s.role, text=s.text, at=s.at) for s in said]))
            self._show_tasks()
            async with asyncio.TaskGroup() as group:
                work = [group.create_task(self._keep(*loop)) for loop in loops]
                work.append(group.create_task(self.end.records.resume()))
                async for message in self._line.messages():
                    try:
                        self._receive(message)
                    except Exception:
                        log.exception("could not handle %s", message.type)
                    del message  # The next line may be hours away.
                for task in work:
                    task.cancel()
        finally:
            for part in (self._turns, self._hearing, self._commands, self.end, self._models):
                await part.close()

    async def _keep(self, name: str, loop: Callable[[], Awaitable[None]]) -> None:
        """One broken part must not take the others with it."""
        while True:
            try:
                return await loop()
            except Exception:
                log.exception("%s stopped", name)
                self.tell(f"「{name}」出了問題，已經重新啟動，細節在紀錄檔裡", "problem")
                await asyncio.sleep(10)

    def tell(self, text: str, level: Literal["info", "problem"] = "info") -> None:
        self._line.send(Notice(text=text[:300], level=level))

    def met_muse(self) -> None:
        """She says it once. MUSE comes by for a moment several times a day."""
        if not self._met:
            self._met = True
            self.tell("MUSE 連上了")

    # ── From the desktop ──

    def _receive(self, message: FromDesktop) -> None:
        match message:
            case UserInput():
                self._policy.heard(message.text)
                self._turns.hear(message)
            case Cancel():
                self._turns.cancel(message.turn_id)
            case Recording():
                self._hearing.take(message)
            case PlaybackStatus():
                self._turns.played(message)
            case Sample():
                answer = self._samples.get(message.observation_id)
                if answer and not answer.done():
                    answer.set_result(message)
            case SourceGrants():
                self._grants = {source.source_id: source for source in message.sources}
                self._observer.reconsider()
            case Settings():
                self._settings = message
                self._at.speak_first = message.speak_first
                self._at.focus_until = message.focus_until
                if not message.speak_aloud:
                    self._turns.hush()
                self._observer.reconsider()
                self._policy.poke()
            case RigAbilities():
                self._rig = message
            case Touched():
                self._habit.answered()
                if found := self._quips.pick(message.animation):
                    self._turns.touched(*found)
            case ApprovalAnswer():
                self._answer(message)
            case TaskControl():
                self._steer(message)

    def _steer(self, message: TaskControl) -> None:
        task = self._database.tasks.get((message.requester, message.task_id))
        if task is None or task.final:
            return
        if task.executor != "pc":
            self.end.requests.control(task, message.action)
            return
        kind = {"pause": TaskPause, "resume": TaskResume, "cancel": TaskCancel}[message.action]
        self.end.runner.control(kind(requester=task.requester, task_id=task.task_id), "pc")

    # ── Questions to the user ──

    def _device(self) -> Device:
        """The phone, through MUSE, while nobody is at the PC."""
        if self._at.place == "away" and self._linked:
            return Device(AWAY_LIFE, show=self.end.exchange.post)
        return self._here

    async def _share(self, record: Record) -> bool:
        if not self._linked:  # nobody to tell, so the question waits for a start with MUSE
            await asyncio.Event().wait()
        return await self._sharing.ask("pc", "memory.share", record.text) == "approved"

    def ask(self, question: ApprovalRequest) -> None:
        """MUSE asks here, because the user is at the PC."""
        left = (question.expires_at - self._now()).total_seconds()
        if left <= 0:
            return
        loop = asyncio.get_running_loop()
        self._from_muse[question.approval_id] = loop.call_later(
            left, self._close_question, question.approval_id
        )
        self._line.send(question)

    def answered(self, answer: ApprovalAnswer) -> None:
        """The answer to a question from here came from the phone."""
        self._approvals.answer(answer)

    def _answer(self, answer: ApprovalAnswer) -> None:
        if answer.approval_id in self._from_muse:
            self.end.exchange.post(answer)
            self._close_question(answer.approval_id)
        elif not self._approvals.answer(answer) and not self._sharing.answer(answer):
            log.info("an answer came too late")

    def _close_question(self, approval_id: str) -> None:
        if timer := self._from_muse.pop(approval_id, None):
            timer.cancel()
        self._line.send(ApprovalClosed(approval_id=approval_id))

    # ── What the modules report ──

    def _turn_changed(self, busy: bool) -> None:
        self._at.in_turn = busy
        self._policy.poke()
        if not busy:
            self._quips.poke()

    def _models_changed(self, status: Status) -> None:
        self._status = status
        if not self._heard:
            self._line.send(Activity(state=status))

    def _speaks(self, on: bool) -> None:
        self._heard = on
        self._line.send(Activity(state="speaking" if on else self._status))

    def _task_changed(self, task: Task) -> None:
        self._show_tasks()
        if proposal := self._commands.outcome(task):
            self._policy.offer(proposal)

    def _show_tasks(self) -> None:
        """Everything that still runs, then the latest results."""

        def visible(task: Task) -> bool:
            skill = CATALOG.get(task.skill_id)
            return not (task.requester == "pc" and skill and skill.spoken and skill.spoken.quick)

        running = [t for t in self._database.tasks.open() if visible(t)]
        ended = [t for t in self._database.tasks.latest(ROWS) if t.final and visible(t)]
        rows = [*running, *ended[: max(0, ROWS - len(running))]]
        self._line.send(Tasks(tasks=[_view(task) for task in rows]))

    def _remark(self, key: Key, topic: str, text: str) -> None:
        self._policy.offer(
            Proposal(kind="remark", topic=topic, text=text, expires_at=self._now() + REMARK_LIFE)
        )

    async def _ring(self, reminder: Reminder) -> None:
        text = reminder.text if "時間到" in reminder.text else f"{reminder.text}，時間到了"
        await self._policy.offer(
            Proposal(
                kind="reminder",
                topic=reminder.reminder_id,
                text=f"{text}！",
                due=self._local(reminder.due),
                emotion="happy",
                animation="wave",
            )
        )

    async def _say_for_muse(self, line: SayInputs) -> bool:
        return await self._policy.offer(
            Proposal(kind="remark", topic=line.topic, text=line.text, emotion=line.emotion)
        )

    async def _sample(self, request: SampleRequest) -> Sample:
        answer: asyncio.Future[Sample] = asyncio.get_running_loop().create_future()
        self._samples[request.observation_id] = answer
        self._line.send(request)
        try:
            return await answer
        finally:
            del self._samples[request.observation_id]

    async def _watch(self) -> None:
        """Where the user is, what is in front, and whether a game needs the GPU."""
        app, box, full, reported = "", None, 0, self._now()
        while True:
            seen = self._view.look()
            if seen.box != box:
                box = seen.box
                self._line.send(FrontWindow(box=box))
            self._at.idle, self._at.full = seen.idle, seen.full
            moved = self._whereabouts.saw(idle=seen.idle, full=seen.full, locked=seen.locked)
            self._at.place = self._whereabouts.place
            if moved:
                self._policy.poke()
            if moved or (self._at.place != "away" and self._now() - reported >= REPORT):
                reported = self._now()
                if presence := self._whereabouts.report():
                    self.end.exchange.post(presence)
            full = min(full + 1, FULL_LOOKS) if seen.full else 0
            if full in (0, FULL_LOOKS):
                self._models.step_back("full_screen" if full else None)
            if seen.app != app:
                app = seen.app
                self._observer.changed("activity")
            await asyncio.sleep(LOOK)

    # ── Gameplay ──

    def _game_tool(self) -> Tool[GameAct, Outcome]:
        async def act(move: GameAct) -> Outcome:
            assert self._game is not None
            return await self._game.act(move.name, move.data)

        return Tool("game.act", GameAct, act, lambda m: f"遊戲動作 {m.name}", permission=PERMISSION)

    async def _open_game(self) -> Game:
        self._game = await self._connect_game()
        return self._game

    async def _choose(self, position: Position, trouble: str) -> Move:
        try:
            return await self._dialogue.choose(position, trouble)
        except Unavailable as err:
            raise Refused("model_unavailable") from err

    async def _act(self, game: Game, move: Move) -> Outcome:
        result = await self._tools.call("game.act", {"name": move.name, "data": move.data}, "pc")
        assert isinstance(result, Outcome)
        return result


def _view(task: Task) -> TaskView:
    skill = CATALOG.get(task.skill_id)
    title = skill.describe(skill.inputs.model_validate(task.inputs)) if skill else task.skill_id
    return TaskView(
        requester=task.requester,
        task_id=task.task_id,
        title=title[:300],
        executor=task.executor,
        state=task.state,
        note=task.note[:300],
    )


# ── The program ──


def _now() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return secrets.token_hex(8)


async def serve(config: Config, folder: Path, line: Desktop) -> None:
    home = HOME / "character"
    character = Character.read(home)
    database = Database(folder / "agent.db")

    async def game() -> Game:
        return TicTacToe(folder / "tictactoe.json")

    def private_words() -> Sequence[str]:
        return words_in(folder / "private.txt")

    view = Windows(private_words)
    agent = Agent(
        line,
        database,
        character,
        Script.read(home),
        config.shelf(folder),
        config.engines(folder),
        view,
        gpu_memory=config.gpu_memory,
        connect_game=game,
        programs=WindowsPrograms(view, downloads, time.time_ns),
        workshop=Workshop(HOME, folder),
        lend_card=lambda models: lend(models, door(folder)),
        hands=WindowsHands(_now, private_words),
        phone=Phone(folder / "phone.txt", character.nickname).send,
        polish=traditional,
        linked=bool(config.muse_device or config.relay),
        now=_now,
        new_id=_new_id,
    )
    try:
        await agent.run(_routes(config, folder, agent))
    finally:
        database.close()
        line.close()


def _routes(config: Config, folder: Path, agent: Agent) -> list[Loop]:
    routes: list[Loop] = []
    direct: DirectServer | None = None
    if device := config.muse_device:
        direct = DirectServer(
            agent.end,
            address=tailscale.own_address,
            port=config.port,
            allowed=lambda caller: tailscale.is_device(caller, device),
            met=agent.met_muse,
            notice=lambda text: agent.tell(text, "problem"),
        )
        routes.append(("直連", direct.run))
    if config.relay:
        boxes = GitBoxes(folder / "relay.git", config.relay, config.my_box, config.their_box)
        relay = Relay(
            agent.end,
            boxes,
            now=_now,
            direct=lambda: direct.open_at if direct else None,
            gate=config.gate,
            notice=agent.tell,
        )
        routes.append(("中繼站", relay.run))
    return routes


def log_to(folder: Path) -> None:
    """Times, IDs and problems. What was said or seen never goes in here."""
    folder.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        folder / "agent.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logging.getLogger("websockets").setLevel(logging.WARNING)


def main() -> int:
    folder = Path(os.environ.get("PARTNERAI_DATA") or HOME / "data")
    sink, sys.stdout = sys.stdout.buffer, sys.stderr  # a stray print must not reach the desktop
    log_to(folder / "logs")
    try:
        config = Config.read(folder)
    except (ValidationError, tomllib.TOMLDecodeError) as err:
        log.error("broken settings: %s", complaint(err))
        text = f"設定檔 config.toml 看不懂，修好再說一句話就會重新啟動：{complaint(err)}"
        sink.write(dump(Notice(text=text[:300], level="problem")).encode() + b"\n")
        sink.flush()
        return BROKEN_SETTINGS

    async def run() -> None:
        await serve(config, folder, Desktop(sys.stdin.buffer, sink))

    try:
        asyncio.run(run())
    except BaseException:
        log.exception("the agent stopped")
        return 1
    return 0


if __name__ == "__main__":
    code = main()
    logging.shutdown()
    os._exit(code)  # a thread may still wait for the desktop, and Python would wait for it
