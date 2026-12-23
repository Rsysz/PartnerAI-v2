import type {FromPet} from '../bridge';
import type {Recording, Transcript} from '../contracts';

const OPEN_AFTER_HER_WORDS_MS = 400;
const NOTHING_SAID_FOR_MS = 60_000;
const WORDS_FOR_A_PROBLEM = {
  denied: '請到「設定 → 隱私權與安全性 → 麥克風」，允許桌面應用程式存取麥克風',
  missing: '找不到麥克風，接好後再試一次',
  failed: '麥克風沒辦法用，檢查一下連線再試一次',
};

export class Listening {
  private state: 'off' | 'waiting' | 'open' | {id: string} = 'off';
  private busy = false;
  private waitingSince: number | null = null;
  private cancel: (() => void) | null = null;

  constructor(
    private readonly parts: {
      now(): number;
      after(milliseconds: number, then: () => void): () => void;
      newId(): string;
      listen(on: boolean): void;
      send(recording: Recording): void;
      say(text: string): void;
      tell(text: string): void;
      changed(): void;
    },
  ) {}

  get active(): boolean {
    return this.state !== 'off';
  }

  get microphone(): boolean {
    return this.state === 'open';
  }

  get status(): string | null {
    if (this.microphone) return '在聽…停一下就會送出';
    return typeof this.state === 'object' ? '聽寫中…' : null;
  }

  start(): void {
    this.state = 'waiting';
    this.next();
  }

  end(): void {
    this.pause();
    this.state = 'off';
  }

  setBusy(on: boolean): void {
    if (on === this.busy) return;
    this.busy = on;
    if (!this.active) return;
    if (on) return this.pause();
    this.cancel = this.parts.after(OPEN_AFTER_HER_WORDS_MS, () => {
      this.cancel = null;
      this.next();
      this.parts.changed();
    });
  }

  heard(message: Extract<FromPet, {type: 'heard'}>): void {
    if (!this.microphone) return;
    if (message.problem) {
      this.state = 'off';
      this.waitingSince = null;
      if (message.problem !== 'silence') this.parts.tell(WORDS_FOR_A_PROBLEM[message.problem]);
    } else {
      const id = this.parts.newId();
      this.state = {id};
      const {buffer, byteOffset, byteLength} = message.audio;
      const audio = Buffer.from(buffer, byteOffset, byteLength).toString('base64');
      this.parts.send({schema_version: 1, type: 'Recording', recording_id: id, audio});
    }
    this.parts.changed();
  }

  transcript({recording_id, problem, text}: Transcript): void {
    if (typeof this.state !== 'object' || this.state.id !== recording_id) return;
    this.state = 'waiting';
    if (problem === 'unavailable') {
      this.end();
      this.parts.tell('現在沒辦法聽寫，先打字跟我說吧');
    } else if (!problem && text.trim()) {
      this.waitingSince = null;
      return this.parts.say(text);
    } else {
      if (problem) this.parts.tell('剛剛那句聽寫失敗了，再說一次好嗎？');
      this.next();
    }
    this.parts.changed();
  }

  private pause(): void {
    this.cancel?.();
    this.cancel = this.waitingSince = null;
    if (this.microphone) {
      this.state = 'waiting';
      this.parts.listen(false);
    }
  }

  private next(): void {
    if (this.state !== 'waiting' || this.busy || this.cancel) return;
    this.waitingSince ??= this.parts.now();
    if (this.parts.now() - this.waitingSince >= NOTHING_SAID_FOR_MS) return this.end();
    this.state = 'open';
    this.parts.listen(true);
  }
}
