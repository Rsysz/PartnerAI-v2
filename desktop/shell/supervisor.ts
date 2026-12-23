import type {Cancel, FromDesktop, ToDesktop, UserInput} from '../contracts';

const MOST_CRASHES = 3;
const CRASHES_COUNT_FOR_MS = 5 * 60_000;
const RESTART_AFTER_MS = 1_000;
const KILL_AFTER_MS = 10_000;
export const EXIT_BROKEN_SETTINGS = 2;

export interface Program {
  write(message: FromDesktop): void;
  hangUp(): void;
  kill(): void;
}

export interface Host {
  start(on: {message(message: ToDesktop): void; exit(code: number | null): void}): Program;
  now(): number;
  after(milliseconds: number, then: () => void): () => void;
}

export interface Listener {
  hello(): FromDesktop[];
  message(message: ToDesktop): void;
  lost(kept: boolean): void;
  problem(text: string): void;
}

export class Supervisor {
  private program: Program | null = null;
  private ready = false;
  private crashes: number[] = [];
  private unanswered: {input: UserInput; sent: number} | null = null;
  private cancelRestart: (() => void) | null = null;
  private whenEnded: (() => void) | null = null;

  constructor(
    private readonly host: Host,
    private readonly listener: Listener,
  ) {}

  get starting(): boolean {
    return !this.ready && Boolean(this.program ?? this.cancelRestart);
  }

  start(): void {
    this.cancelRestart?.();
    this.cancelRestart = null;
    if (this.program || this.whenEnded) return;
    const program: Program = this.host.start({
      message: (message) => {
        if (this.program === program) this.receive(message);
      },
      exit: (code) => {
        if (this.program === program) this.programEnded(code);
      },
    });
    this.program = program;
  }

  say(input: UserInput): void {
    this.unanswered = {input, sent: 0};
    if (this.ready) this.deliver();
    else this.start();
  }

  cancel(message: Cancel): void {
    if (this.unanswered?.input.turn_id === message.turn_id) this.unanswered = null;
    this.send(message);
  }

  send(message: FromDesktop): void {
    if (this.ready) this.program?.write(message);
  }

  close(): Promise<void> {
    this.cancelRestart?.();
    const {program} = this;
    return new Promise((done) => {
      if (!program) {
        this.whenEnded = done;
        return done();
      }
      const giveUp = this.host.after(KILL_AFTER_MS, () => {
        program.kill();
        done();
      });
      this.whenEnded = () => {
        giveUp();
        done();
      };
      program.hangUp();
    });
  }

  private deliver(): void {
    if (!this.unanswered) return;
    this.unanswered.sent += 1;
    this.send(this.unanswered.input);
  }

  private receive(message: ToDesktop): void {
    if (message.type === 'Ready') {
      this.ready = true;
      for (const known of this.listener.hello()) this.send(known);
      this.deliver();
    } else if (message.type === 'Reply' && message.final) {
      if (message.turn_id === this.unanswered?.input.turn_id) this.unanswered = null;
    }
    this.listener.message(message);
  }

  private programEnded(code: number | null): void {
    this.program = null;
    this.ready = false;
    if (this.whenEnded) return this.whenEnded();
    if (code === EXIT_BROKEN_SETTINGS) return this.forgetSentence();
    const now = this.host.now();
    this.crashes = [...this.crashes.filter((at) => now - at < CRASHES_COUNT_FOR_MS), now];
    if (this.crashes.length > MOST_CRASHES) {
      this.forgetSentence();
      this.listener.problem('我這邊一直出錯，先不自己重開了。再跟我說一句話，我就會重新啟動');
      return;
    }
    this.cancelRestart = this.host.after(RESTART_AFTER_MS, () => this.start());
    if (this.unanswered && this.unanswered.sent > 1) {
      this.forgetSentence();
      this.listener.problem('剛剛那句一直弄不出來，換個說法試試');
    } else {
      this.listener.lost(this.unanswered !== null);
    }
  }

  private forgetSentence(): void {
    this.unanswered = null;
    this.listener.lost(false);
  }
}
