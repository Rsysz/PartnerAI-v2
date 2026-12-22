/**
 * A1 · Numbers the user's turns and decides which of Python's messages still belong to the
 * current one. Late, doubled and unknown messages end here, so no window ever sees them.
 */
import type {AudioChunk, Cancel, CharacterCue, ChatLine, Reply, TurnOpened, UserInput} from '../contracts';

const KEPT = 200;
const PICTURES = 5;
const LONGEST = 4000;

export interface Line {
  id: string;
  who: 'me' | 'her' | 'note' | 'problem';
  text: string;
  image?: string;
  at: number;
}

interface Turn {
  id: string;
  /** Null when the user opened it. */
  source: TurnOpened['source'] | null;
  open: boolean;
  seq: number;
}

export class Conversation {
  readonly lines: Line[] = [];
  private turn: Turn | null = null;
  private begun = false;

  constructor(
    private readonly parts: {newId(): string; now(): number; show(line: Line): void},
  ) {}

  /** True while the user waits for the rest of an answer. */
  get busy(): boolean {
    return Boolean(this.turn?.open);
  }

  get current(): string | undefined {
    return this.turn?.id;
  }

  say(words: string, spoken = false, image: string | null = null): UserInput | null {
    const text = words.trim().slice(0, LONGEST) || (image ? '看看這張圖' : '');
    if (!text) return null;
    const id = this.parts.newId();
    this.turn = {id, source: null, open: true, seq: -1};
    this.put({id: `${id}.me`, who: 'me', text, image: image ?? undefined});
    return {schema_version: 1, type: 'UserInput', turn_id: id, text, spoken, image};
  }

  stop(): Cancel | null {
    const {turn} = this;
    this.turn = null;
    return turn ? {schema_version: 1, type: 'Cancel', turn_id: turn.id} : null;
  }

  /** Whether the message belongs to the current turn. */
  receive(message: TurnOpened | Reply | CharacterCue | AudioChunk): boolean {
    if (message.type === 'TurnOpened') {
      if (this.turn?.source === null && this.turn.open) return false; // the user was faster
      this.turn = {id: message.turn_id, source: message.source, open: true, seq: -1};
      return true;
    }
    const {turn} = this;
    if (!turn || message.turn_id !== turn.id || message.seq <= turn.seq) return false;
    turn.seq = message.seq;
    if (message.type === 'Reply') {
      turn.open = !message.final;
      if (message.text && turn.source !== 'touch') this.put({id: turn.id, who: 'her', text: message.text});
    }
    return true;
  }

  /** What was said before this start. Python repeats it when it starts again. */
  earlier(said: readonly ChatLine[]): boolean {
    if (this.begun) return false;
    this.begun = true;
    this.lines.unshift(...said.map(({role, text, at}, i): Line =>
      ({id: `earlier.${i}`, who: role === 'user' ? 'me' : 'her', text, at: Date.parse(at)})));
    return said.length > 0;
  }

  note(text: string, problem = false): void {
    this.put({id: this.parts.newId(), who: problem ? 'problem' : 'note', text});
  }

  /** Python died. An open question keeps its ID, and its answer is numbered from the start. */
  restarted(): void {
    if (this.turn?.source === null && this.turn.open) this.turn.seq = -1;
    else this.turn = null;
  }

  /** Nobody will answer any more. */
  giveUp(): void {
    this.turn = null;
  }

  private put(line: Omit<Line, 'at'>): void {
    const known = this.lines.findLast((other) => other.id === line.id);
    const full = {...line, at: known?.at ?? this.parts.now()};
    if (known) this.lines[this.lines.lastIndexOf(known)] = full;
    else this.lines.push(full);
    if (this.lines.length > KEPT) this.forgetPicture(this.lines.shift()!);
    if (full.image) {
      const old = this.lines.filter((other) => other.image).at(-PICTURES - 1);
      if (old) this.forgetPicture(old);
    }
    this.parts.show(full);
  }

  private forgetPicture(line: Line): void {
    if (!line.image) return;
    delete line.image;
    this.parts.show(line); // An open window still has its own copy.
  }
}
