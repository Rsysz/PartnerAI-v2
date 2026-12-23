import type {PlaybackStatus, Reply} from '../contracts';

const SECONDS_PER_CHARACTER = 0.22;
const SHORTEST_S = 3;
const LINGER_S = 1.5;

export class Reading {
  text = '';
  fromTheProgram = false;
  private moreTextFollows = false;
  private voice: 'waiting' | 'playing' | 'finished' | null = null;
  private voiceFailed = false;
  private wholeReply = '';
  private since = 0;
  private until = 0;

  begin(): void {
    this.text = this.wholeReply = '';
    this.voice = null;
    this.voiceFailed = false;
    this.moreTextFollows = false;
  }

  say({text, final, caption}: Pick<Reply, 'text' | 'final' | 'caption'>, now: number): void {
    if (caption !== null && !this.voiceFailed) {
      this.wholeReply = text;
      this.moreTextFollows = !final;
      if (this.voice === 'playing' || this.voice === 'finished') return;
      this.voice = 'waiting';
      this.fromTheProgram = false;
      this.text = caption;
      return;
    }
    if (this.voice) this.begin();
    this.moreTextFollows = !final && text !== '';
    if (!text) return;
    if (!this.text || this.fromTheProgram) this.since = now;
    this.show(text, false, now);
  }

  played(caption: string, state: PlaybackStatus['state'], now: number): void {
    if (state === 'failed') {
      if (this.voice) this.say({text: this.wholeReply, final: !this.moreTextFollows, caption: null}, now);
      this.voiceFailed = true;
    } else if (state === 'started') {
      this.voice = 'playing';
      this.fromTheProgram = false;
      this.text = caption;
      this.since = now;
    } else {
      this.voice = 'finished';
      this.until = Math.max(now + LINGER_S, this.since + SHORTEST_S);
    }
  }

  note(text: string, now: number): void {
    if (this.talking(now) || (this.voice && this.visible(now))) return;
    this.voice = null;
    this.since = now;
    this.show(text, true, now);
  }

  visible(now: number): boolean {
    return this.text !== '' && (this.moreTextFollows || this.speaking || now < this.until);
  }

  talking(now: number): boolean {
    return this.voice ? this.speaking || this.moreTextFollows : this.visible(now) && !this.fromTheProgram;
  }

  private get speaking(): boolean {
    return this.voice === 'waiting' || this.voice === 'playing';
  }

  mouth(now: number, open: number): number {
    if (this.voice) return this.voice === 'playing' ? open : 0;
    return this.talking(now) ? 0.3 + 0.3 * Math.sin((now * 1000) / 90) : 0;
  }

  scrolled(now: number, progress: number): number {
    if (this.voice === 'waiting') return 0;
    if (this.voice === 'playing') return progress;
    if (this.voice === 'finished') return 1;
    const part = (now - this.since) / Math.max(SHORTEST_S, this.text.length * SECONDS_PER_CHARACTER);
    return Math.min(1, Math.max(0, part * 1.4 - 0.2));
  }

  private show(text: string, isNote: boolean, now: number): void {
    this.text = text;
    this.fromTheProgram = isNote;
    this.until = Math.max(now + SHORTEST_S, this.since + text.length * SECONDS_PER_CHARACTER);
  }
}
