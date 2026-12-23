"""Every message that crosses a device or process boundary.

`CrossSide` messages travel between the PC and MUSE (X1 to X3) over T1 or T2.
`FromDesktop` and `ToDesktop` messages travel as JSON Lines between Electron and Python.
This file is the only source. `npm run contracts` derives the JSON Schema and the TypeScript types.
"""

from datetime import timedelta
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)

PROTOCOL = 1

Side = Literal["pc", "muse"]
Id = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}$")]
Garment = Annotated[str, StringConstraints(pattern=r'^[^\s<>:"/\\|?*][^\n\r\t<>:"/\\|?*]{0,39}$')]
"""He names his clothes himself, in any language. A file may carry the name."""
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Line = Annotated[str, StringConstraints(max_length=300)]
Text = Annotated[str, StringConstraints(min_length=1, max_length=4000)]
Data = dict[str, JsonValue]


class Part(BaseModel):
    """Unknown fields are refused, so both ends notice a version difference at once."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        json_schema_serialization_defaults_required=True,
    )


class Message(Part):
    schema_version: Literal[1] = 1


# ── X1 · Task exchange ──

TaskState = Literal[
    "queued", "waiting", "running", "paused", "completed", "failed", "cancelled", "uncertain"
]
FinalState = Literal["completed", "failed", "cancelled", "uncertain"]
FINAL: frozenset[str] = frozenset({"completed", "failed", "cancelled", "uncertain"})


class TaskMessage(Message):
    """Both sides number their own tasks, so the requester is part of the identity."""

    requester: Side
    task_id: Id


class TaskRequest(TaskMessage):
    type: Literal["TaskRequest"] = "TaskRequest"
    skill_id: Id
    inputs: Data = {}
    catalog: Digest
    """Version of the requester's skill catalog. The executor compares it before running."""


class TaskProgress(TaskMessage):
    type: Literal["TaskProgress"] = "TaskProgress"
    seq: Annotated[int, Field(ge=0)]
    state: TaskState
    note: Line = ""


class TaskResult(TaskMessage):
    type: Literal["TaskResult"] = "TaskResult"
    state: FinalState
    output: Data = {}
    reason: Line | None = None


class TaskStatus(TaskMessage):
    """Ask for the current state. The answer is a TaskProgress or a TaskResult."""

    type: Literal["TaskStatus"] = "TaskStatus"


class TaskCancel(TaskMessage):
    type: Literal["TaskCancel"] = "TaskCancel"


class TaskPause(TaskMessage):
    type: Literal["TaskPause"] = "TaskPause"


class TaskResume(TaskMessage):
    type: Literal["TaskResume"] = "TaskResume"


class ApprovalRequest(Message):
    """One exact action. The answer repeats the digest and counts once."""

    type: Literal["ApprovalRequest"] = "ApprovalRequest"
    approval_id: Id
    asked_by: Side
    action: Id
    target: Text
    digest: Digest
    expires_at: AwareDatetime


class ApprovalAnswer(Message):
    type: Literal["ApprovalAnswer"] = "ApprovalAnswer"
    approval_id: Id
    digest: Digest
    approved: bool


# ── X2 · Memory exchange ──

RecordKind = Literal["todo", "milestone", "rule", "follow_up", "fact", "preference", "summary"]
SHARED_BY_RULE: frozenset[str] = frozenset({"todo", "milestone"})
"""These cross without a question. Every other kind asks the user, one record at a time."""
CORRECTABLE: frozenset[str] = frozenset({"todo", "rule", "follow_up"})
"""Both sides may change these. Other kinds are only added or withdrawn."""


class Change(Message):
    """The later change wins on both sides. The side breaks a tie."""

    record_id: Id
    kind: RecordKind
    changed_at: AwareDatetime
    changed_by: Side


class MemoryEvent(Change):
    type: Literal["MemoryEvent"] = "MemoryEvent"
    text: Text
    due: AwareDatetime | None = None
    origin: Side
    created_at: AwareDatetime


class MemoryCorrection(Change):
    type: Literal["MemoryCorrection"] = "MemoryCorrection"
    text: Text
    due: AwareDatetime | None = None


class MemoryWithdrawal(Change):
    """Carries no content, so the text also disappears from the other side."""

    type: Literal["MemoryWithdrawal"] = "MemoryWithdrawal"


# ── X3 · Presence and initiative ──

Place = Literal["active", "full", "away"]


class Presence(Message):
    """Where the user is. Never a program name or a window title."""

    type: Literal["Presence"] = "Presence"
    place: Place
    since: AwareDatetime
    seen_at: AwareDatetime


class Spoke(Message):
    """Who already brought up a topic on their own initiative."""

    type: Literal["Spoke"] = "Spoke"
    topic: Id
    side: Side
    at: AwareDatetime


class Hello(Message):
    """First message on a connection and part of every relay box."""

    type: Literal["Hello"] = "Hello"
    side: Side
    protocol: int
    catalog: Digest
    records: Digest
    """Digest of the shared records. A difference makes both sides send theirs again."""


CrossSide = (
    TaskRequest
    | TaskProgress
    | TaskResult
    | TaskStatus
    | TaskCancel
    | TaskPause
    | TaskResume
    | ApprovalRequest
    | ApprovalAnswer
    | MemoryEvent
    | MemoryCorrection
    | MemoryWithdrawal
    | Presence
    | Spoke
)


class Envelope(Message):
    """One delivery. The ID makes a second arrival harmless on either route."""

    type: Literal["Envelope"] = "Envelope"
    message_id: Id
    sender: Side
    sent_at: AwareDatetime
    expires_at: AwareDatetime
    body: Annotated[CrossSide, Field(discriminator="type")]


class Ack(Message):
    type: Literal["Ack"] = "Ack"
    message_id: Id


class ObservationPlan(Message):
    """The model's choice for the next look. It names a granted source and grants nothing."""

    type: Literal["ObservationPlan"] = "ObservationPlan"
    observation_id: Id
    source_id: Id
    after_ms: Annotated[int, Field(ge=0)]


Frame = Annotated[Hello | Envelope | Ack, Field(discriminator="type")]
"""What may cross a direct connection (T1)."""


class Box(Message):
    """The whole content of one relay branch (T2). Only its owner writes it."""

    type: Literal["Box"] = "Box"
    hello: Hello
    alive_at: AwareDatetime
    direct: Line | None = None
    """Address of the direct route while it is open."""
    gate: Line | None = None
    """Address of the always-on Mac that can wake the PC (T3)."""
    envelopes: list[Envelope] = []
    acks: list[Id] = []


# ── Desktop to Python ──

SourceKind = Literal["screen", "window", "activity"]


class Source(Part):
    """Something the user allows the agent to look at."""

    source_id: Id
    kind: SourceKind
    label: Line


class UserInput(Message):
    type: Literal["UserInput"] = "UserInput"
    turn_id: Id
    text: Text
    spoken: bool = False
    """He said it aloud, so the answer is as short as in a conversation."""
    image: str | None = Field(default=None, repr=False)
    """A picture he gave her with these words, as a JPEG in Base64. She sees it for this answer
    only, and it is stored nowhere. What she saw stays in the conversation, in words."""


class Cancel(Message):
    type: Literal["Cancel"] = "Cancel"
    turn_id: Id


class SourceGrants(Message):
    """The complete current list. A source that is missing here is revoked."""

    type: Literal["SourceGrants"] = "SourceGrants"
    sources: list[Source]


class Settings(Message):
    type: Literal["Settings"] = "Settings"
    observe: bool
    """Off means no observation at all, also for granted sources."""
    speak_first: bool
    """Off means the character only answers. Reminders still ring."""
    speak_aloud: bool
    """Off means that she only writes."""
    focus_until: AwareDatetime | None = None
    permissions: list[Id] = []
    """What skills may do on this PC, for example `game.control`."""


class Sample(Message):
    """One answer to a SampleRequest. Without an image, `problem` says why."""

    type: Literal["Sample"] = "Sample"
    observation_id: Id
    source_id: Id
    image: str | None = None
    """Base64 JPEG. Kept in memory for one inference only."""
    problem: Literal["not_granted", "closed", "paused", "failed"] | None = None


class RigAbilities(Message):
    """What the loaded character can really do. Comes again whenever she changes her clothes."""

    type: Literal["RigAbilities"] = "RigAbilities"
    version: Id
    animations: list[Id]
    emotions: list[Id]
    outfits: list[Garment]
    worn: list[Garment]


class Touched(Message):
    """The user clicked or stroked the character. The desktop already reacted."""

    type: Literal["Touched"] = "Touched"
    animation: Id | None = None


class Recording(Message):
    """Something the user said into the microphone. The answer is a Transcript."""

    type: Literal["Recording"] = "Recording"
    recording_id: Id
    audio: str
    """Base64 of 16-bit mono samples at 16 kHz. Kept in memory for one transcription only."""


class PlaybackStatus(Message):
    """What became of an AudioChunk. Pieces of a turn that was stopped are dropped in silence."""

    type: Literal["PlaybackStatus"] = "PlaybackStatus"
    turn_id: Id
    seq: Annotated[int, Field(ge=0)]
    state: Literal["started", "finished", "failed"]


# ── Python to desktop ──

Emotion = Literal[
    "calm",
    "happy",
    "smug",
    "shy",
    "angry",
    "surprised",
    "tired",
    "jealous",
    "miss",
    "horny",
]
TurnSource = Literal["observation", "reminder", "remark", "answer", "touch"]
"""`touch` is her answer to a click. It stays out of the chat and of her memory."""


class TurnOpened(Message):
    """Python opened this turn itself. Without the notice the desktop would drop its cues."""

    type: Literal["TurnOpened"] = "TurnOpened"
    turn_id: Id
    source: TurnSource


class Reply(Message):
    """The whole text so far. With `final` it is complete."""

    type: Literal["Reply"] = "Reply"
    turn_id: Id
    seq: Annotated[int, Field(ge=0)]
    text: str
    final: bool
    caption: str | None = None
    """Her voice follows, and until then the bubble shows only this part. None means that the
    bubble shows the whole text and that she is not heard, or not any longer."""


class AudioChunk(Message):
    """One piece of her voice. The desktop plays the pieces of a turn once and in order, and
    answers each with a PlaybackStatus."""

    type: Literal["AudioChunk"] = "AudioChunk"
    turn_id: Id
    seq: Annotated[int, Field(ge=0)]
    """Counts on from the cue and the replies of the same turn."""
    audio: str
    """Base64 of 16-bit mono samples."""
    rate: Annotated[int, Field(gt=0)]
    """Samples per second."""
    caption: str
    """The part of the reply that is heard now. The bubble shows it from the first sound on."""


class Transcript(Message):
    """The words of a Recording. The desktop sends them back as an ordinary UserInput."""

    type: Literal["Transcript"] = "Transcript"
    recording_id: Id
    text: str
    """Empty when there were no words in it."""
    problem: Literal["unavailable", "failed"] | None = None


class OutfitChange(Part):
    """One piece of clothing. Asking for what she already wears changes nothing."""

    name: Garment
    on: bool


class CharacterCue(Message):
    type: Literal["CharacterCue"] = "CharacterCue"
    turn_id: Id
    seq: Annotated[int, Field(ge=0)]
    intent: Id
    emotion: Emotion
    animation: Id | None = None
    outfit: OutfitChange | None = None


class SampleRequest(Message):
    type: Literal["SampleRequest"] = "SampleRequest"
    observation_id: Id
    source_id: Id
    capture: bool
    """False only checks the grant. Structured sources are then read by Python."""


class Notice(Message):
    """Something the user should know that is not a reply."""

    type: Literal["Notice"] = "Notice"
    text: Line
    level: Literal["info", "problem"] = "info"


class Activity(Message):
    """What the agent is doing now, for a small status text."""

    type: Literal["Activity"] = "Activity"
    state: Literal["idle", "thinking", "loading", "speaking", "yielding"]
    """`speaking` lasts from the complete text until her voice has ended."""
    note: Line = ""


class TaskView(Part):
    """One row of the task list in the tray."""

    requester: Side
    task_id: Id
    title: Line
    """What it does, in the user's words."""
    executor: Side
    state: TaskState
    note: Line = ""


class Tasks(Message):
    type: Literal["Tasks"] = "Tasks"
    tasks: list[TaskView]


class TaskControl(TaskMessage):
    """The user pauses, resumes or cancels a task from the desktop."""

    type: Literal["TaskControl"] = "TaskControl"
    action: Literal["pause", "resume", "cancel"]


class ApprovalClosed(Message):
    """An approval expired or was answered elsewhere, so the prompt can go."""

    type: Literal["ApprovalClosed"] = "ApprovalClosed"
    approval_id: Id


class ChatLine(Part):
    role: Literal["user", "assistant"]
    text: str
    at: AwareDatetime


class Ready(Message):
    """Python finished starting. The desktop may now send a waiting turn."""

    type: Literal["Ready"] = "Ready"
    said: list[ChatLine] = []
    """The end of the conversation so far, oldest first. The chat window begins with it."""


class Rect(Part):
    x: int
    y: int
    width: int
    height: int


class FrontWindow(Message):
    """Where the window in front is, whenever that changes, so that she can stand on it. Nothing
    tells which window it is."""

    type: Literal["FrontWindow"] = "FrontWindow"
    box: Rect | None = None
    """The frame that he sees, in physical pixels. None if she cannot stand there: the desktop
    itself, a maximized window or one from the private list."""


FromDesktop = Annotated[
    UserInput
    | Cancel
    | SourceGrants
    | Settings
    | Sample
    | RigAbilities
    | Touched
    | Recording
    | PlaybackStatus
    | ApprovalAnswer
    | TaskControl,
    Field(discriminator="type"),
]
ToDesktop = Annotated[
    Ready
    | TurnOpened
    | Reply
    | AudioChunk
    | Transcript
    | CharacterCue
    | SampleRequest
    | ApprovalRequest
    | ApprovalClosed
    | Notice
    | Activity
    | Tasks
    | FrontWindow,
    Field(discriminator="type"),
]

from_desktop: TypeAdapter[FromDesktop] = TypeAdapter(FromDesktop)
to_desktop: TypeAdapter[ToDesktop] = TypeAdapter(ToDesktop)
frame: TypeAdapter[Frame] = TypeAdapter(Frame)

APPROVAL_LIFE = timedelta(seconds=90)
"""How long the user has to answer, as in v1."""


def dump(message: Message) -> str:
    """One line of JSON with every field, so the reader never has to guess a default."""
    return message.model_dump_json()


def complaint(err: Exception) -> str:
    """What is wrong with a message, without its content. That could be private."""
    if not isinstance(err, ValidationError):
        return str(err)
    first = err.errors(include_input=False, include_url=False, include_context=False)[0]
    place = ".".join(str(part) for part in first["loc"])
    return f"{err.error_count()} problems, first {place or 'message'}: {first['type']}"


def load[M: Message](kind: TypeAdapter[M], line: str | bytes) -> M:
    """Read one message. The sender must state the version, a default does not count."""
    message = kind.validate_json(line)
    if "schema_version" not in message.model_fields_set:
        raise ValueError("schema_version is missing")
    return message
