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
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Line = Annotated[str, StringConstraints(max_length=300)]
Text = Annotated[str, StringConstraints(min_length=1, max_length=4000)]
Data = dict[str, JsonValue]


class Part(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        json_schema_serialization_defaults_required=True,
    )


class Message(Part):
    schema_version: Literal[1] = 1


TaskState = Literal[
    "queued", "waiting", "running", "paused", "completed", "failed", "cancelled", "uncertain"
]
FinalState = Literal["completed", "failed", "cancelled", "uncertain"]
FINAL: frozenset[str] = frozenset({"completed", "failed", "cancelled", "uncertain"})


class TaskMessage(Message):
    requester: Side
    task_id: Id


class TaskRequest(TaskMessage):
    type: Literal["TaskRequest"] = "TaskRequest"
    skill_id: Id
    inputs: Data = {}
    catalog: Digest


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
    type: Literal["TaskStatus"] = "TaskStatus"


class TaskCancel(TaskMessage):
    type: Literal["TaskCancel"] = "TaskCancel"


class TaskPause(TaskMessage):
    type: Literal["TaskPause"] = "TaskPause"


class TaskResume(TaskMessage):
    type: Literal["TaskResume"] = "TaskResume"


class ApprovalRequest(Message):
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


RecordKind = Literal["todo", "milestone", "rule", "follow_up", "fact", "preference", "summary"]
SHARED_BY_RULE: frozenset[str] = frozenset({"todo", "milestone"})
CORRECTABLE_ON_BOTH_SIDES: frozenset[str] = frozenset({"todo", "rule", "follow_up"})


class Change(Message):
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
    type: Literal["MemoryWithdrawal"] = "MemoryWithdrawal"


Place = Literal["active", "full", "away"]


class Presence(Message):
    type: Literal["Presence"] = "Presence"
    place: Place
    since: AwareDatetime
    seen_at: AwareDatetime


class Spoke(Message):
    type: Literal["Spoke"] = "Spoke"
    topic: Id
    side: Side
    at: AwareDatetime


class Hello(Message):
    type: Literal["Hello"] = "Hello"
    side: Side
    protocol: int
    catalog: Digest
    records: Digest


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
    type: Literal["ObservationPlan"] = "ObservationPlan"
    observation_id: Id
    source_id: Id
    after_ms: Annotated[int, Field(ge=0)]


Frame = Annotated[Hello | Envelope | Ack, Field(discriminator="type")]


class Box(Message):
    type: Literal["Box"] = "Box"
    hello: Hello
    alive_at: AwareDatetime
    direct: Line | None = None
    gate: Line | None = None
    envelopes: list[Envelope] = []
    acks: list[Id] = []


SourceKind = Literal["screen", "window", "activity"]


class Source(Part):
    source_id: Id
    kind: SourceKind
    label: Line


class UserInput(Message):
    type: Literal["UserInput"] = "UserInput"
    turn_id: Id
    text: Text
    spoken: bool = False
    image: str | None = Field(default=None, repr=False)


class Cancel(Message):
    type: Literal["Cancel"] = "Cancel"
    turn_id: Id


class SourceGrants(Message):
    type: Literal["SourceGrants"] = "SourceGrants"
    sources: list[Source]


class Settings(Message):
    type: Literal["Settings"] = "Settings"
    observe: bool
    speak_first: bool
    speak_aloud: bool
    focus_until: AwareDatetime | None = None
    permissions: list[Id] = []


class Sample(Message):
    type: Literal["Sample"] = "Sample"
    observation_id: Id
    source_id: Id
    image: str | None = None
    problem: Literal["not_granted", "closed", "paused", "failed"] | None = None


class RigAbilities(Message):
    type: Literal["RigAbilities"] = "RigAbilities"
    version: Id
    animations: list[Id]
    emotions: list[Id]
    outfits: list[Garment]
    worn: list[Garment]


class Touched(Message):
    type: Literal["Touched"] = "Touched"
    animation: Id | None = None


class Recording(Message):
    type: Literal["Recording"] = "Recording"
    recording_id: Id
    audio: str


class PlaybackStatus(Message):
    type: Literal["PlaybackStatus"] = "PlaybackStatus"
    turn_id: Id
    seq: Annotated[int, Field(ge=0)]
    state: Literal["started", "finished", "failed"]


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


class TurnOpened(Message):
    type: Literal["TurnOpened"] = "TurnOpened"
    turn_id: Id
    source: TurnSource


class Reply(Message):
    type: Literal["Reply"] = "Reply"
    turn_id: Id
    seq: Annotated[int, Field(ge=0)]
    text: str
    final: bool
    caption: str | None = None


class AudioChunk(Message):
    type: Literal["AudioChunk"] = "AudioChunk"
    turn_id: Id
    seq: Annotated[int, Field(ge=0)]
    audio: str
    rate: Annotated[int, Field(gt=0)]
    caption: str


class Transcript(Message):
    type: Literal["Transcript"] = "Transcript"
    recording_id: Id
    text: str
    problem: Literal["unavailable", "failed"] | None = None


class OutfitChange(Part):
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


class Notice(Message):
    type: Literal["Notice"] = "Notice"
    text: Line
    level: Literal["info", "problem"] = "info"


class Activity(Message):
    type: Literal["Activity"] = "Activity"
    state: Literal["idle", "thinking", "loading", "speaking", "yielding"]
    note: Line = ""


class TaskView(Part):
    requester: Side
    task_id: Id
    title: Line
    executor: Side
    state: TaskState
    note: Line = ""


class Tasks(Message):
    type: Literal["Tasks"] = "Tasks"
    tasks: list[TaskView]


class TaskControl(TaskMessage):
    type: Literal["TaskControl"] = "TaskControl"
    action: Literal["pause", "resume", "cancel"]


class ApprovalClosed(Message):
    type: Literal["ApprovalClosed"] = "ApprovalClosed"
    approval_id: Id


class ChatLine(Part):
    role: Literal["user", "assistant"]
    text: str
    at: AwareDatetime


class Ready(Message):
    type: Literal["Ready"] = "Ready"
    said: list[ChatLine] = []


class Rect(Part):
    x: int
    y: int
    width: int
    height: int


class FrontWindow(Message):
    type: Literal["FrontWindow"] = "FrontWindow"
    box: Rect | None = None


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


def dump(message: Message) -> str:
    return message.model_dump_json()


def complaint(err: Exception) -> str:
    if not isinstance(err, ValidationError):
        return str(err)
    first = err.errors(include_input=False, include_url=False, include_context=False)[0]
    place = ".".join(str(part) for part in first["loc"])
    return f"{err.error_count()} problems, first {place or 'message'}: {first['type']}"


def load[M: Message](kind: TypeAdapter[M], line: str | bytes) -> M:
    message = kind.validate_json(line)
    if "schema_version" not in message.model_fields_set:
        raise ValueError("schema_version is missing")
    return message
