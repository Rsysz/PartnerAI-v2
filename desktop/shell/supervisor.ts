/**
 * A4 · Keeps the Python program alive. The character stays on the screen while it restarts.
 *
 * It holds one thing from the conversation: the sentence that has no answer yet. After a crash
 * that sentence is sent once more. If the program dies on it again, the sentence is dropped.
 */
import type {Cancel, FromDesktop, ToDesktop, UserInput} from '../contracts';

const RESTARTS = 3;
const WITHIN = 5 * 60_000;
const PAUSE = 1_000;
const PATIENCE = 10_000;
/** Exit code of partnerai.app. Starting again would not help, so the user has to act first. */
export const BROKEN_SETTINGS = 2;

export interface Program {
  write(message: FromDesktop): void;
  /** Close the line. The program then stops its models and ends by itself. */
  hangUp(): void;
  kill(): void;
}

export interface Host {
  /** Must not call back before it returns. */
  start(on: {message(message: ToDesktop): void; exit(code: number | null): void}): Program;
  now(): number;
  /** Returns a function that cancels the call. */
  after(milliseconds: number, then: () => void): () => void;
}

export interface Listener {
  /** What the program has to know after every start. */
  hello(): FromDesktop[];
  message(message: ToDesktop): void;
  /** The program is gone, and its questions with it. `kept`: the open sentence is sent again. */
  lost(kept: boolean): void;
  problem(text: string): void;
}

export class Supervisor {
  private program: Program | null = null;
  private ready = false;
  private crashes: number[] = [];
  private open: {input: UserInput; sent: number} | null = null;
  private dropRestart: (() => void) | null = null;
  private left: (() => void) | null = null;

  constructor(
    private readonly host: Host,
    private readonly listener: Listener,
  ) {}

  /** Neither ready nor given up. */
  get starting(): boolean {
    return !this.ready && Boolean(this.program ?? this.dropRestart);
  }

  start(): void {
    this.dropRestart?.();
    this.dropRestart = null;
    if (this.program || this.left) return;
    const program: Program = this.host.start({
      message: (message) => {
        if (this.program === program) this.receive(message);
      },
      exit: (code) => {
        if (this.program === program) this.ended(code);
      },
    });
    this.program = program;
  }

  /** The sentence waits here until the program is ready. Writing also ends a longer pause. */
  say(input: UserInput): void {
    this.open = {input, sent: 0};
    if (this.ready) this.deliver();
    else this.start();
  }

  cancel(message: Cancel): void {
    if (this.open?.input.turn_id === message.turn_id) this.open = null;
    this.send(message);
  }

  /** Settings and grants need no queue, because `hello` repeats them after every start. */
  send(message: FromDesktop): void {
    if (this.ready) this.program?.write(message);
  }

  /** Resolves when the program has ended. */
  close(): Promise<void> {
    this.dropRestart?.();
    const {program} = this;
    return new Promise((done) => {
      if (!program) {
        this.left = done;
        return done();
      }
      const giveUp = this.host.after(PATIENCE, () => {
        program.kill();
        done();
      });
      this.left = () => {
        giveUp();
        done();
      };
      program.hangUp();
    });
  }

  private deliver(): void {
    if (!this.open) return;
    this.open.sent += 1;
    this.send(this.open.input);
  }

  private receive(message: ToDesktop): void {
    if (message.type === 'Ready') {
      this.ready = true;
      for (const known of this.listener.hello()) this.send(known);
      this.deliver();
    } else if (message.type === 'Reply' && message.final) {
      if (message.turn_id === this.open?.input.turn_id) this.open = null;
    }
    this.listener.message(message);
  }

  private ended(code: number | null): void {
    this.program = null;
    this.ready = false;
    if (this.left) return this.left();
    if (code === BROKEN_SETTINGS) return this.rest();
    const now = this.host.now();
    this.crashes = [...this.crashes.filter((at) => now - at < WITHIN), now];
    if (this.crashes.length > RESTARTS) {
      this.rest();
      this.listener.problem('我這邊一直出錯，先不自己重開了。再跟我說一句話，我就會重新啟動');
      return;
    }
    this.dropRestart = this.host.after(PAUSE, () => this.start());
    if (this.open && this.open.sent > 1) {
      this.rest();
      this.listener.problem('剛剛那句一直弄不出來，換個說法試試');
    } else {
      this.listener.lost(this.open !== null);
    }
  }

  private rest(): void {
    this.open = null;
    this.listener.lost(false);
  }
}
