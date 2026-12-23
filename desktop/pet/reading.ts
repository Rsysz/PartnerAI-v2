import type {PlaybackStatus, Reply} from '../contracts';

const PACE = 0.22;
const SHORTEST = 3;
const LINGER = 1.5;

export class Reading {
  text = '';
  isNote = false;
  private growing = false;
  private voice: 'waiting' | 'playing' | 'finished' | null = null;
  private failed = false;
  private whole = '';
  private since = 0;
  private until = 0;

  begin(): void {
    this.text = this.whole = '';
    this.voice = null;
    this.failed = false;
    this.growing = false;
  }

  say({text, final, caption}: Pick<Reply, 'text' | 'final' | 'caption'>, now: number): void {
    if (caption !== null && !this.failed) {
      this.whole = text;
      this.growing = !final;
      if (this.voice === 'playing' || this.voice === 'finished') return;
      this.voice = 'waiting';
      this.isNote = false;
      this.text = caption;
      return;
    }
    if (this.voice) this.begin();
    this.growing = !final && text !== '';
    if (!text) return;
    if (!this.text || this.isNote) this.since = now;
    this.show(text, false, now);
  }

  played(caption: string, state: PlaybackStatus['state'], now: number): void {
    if (state === 'failed') {
      if (this.voice) this.say({text: this.whole, final: !this.growing, caption: null}, now);
      this.failed = true;
    } else if (state === 'started') {
      this.voice = 'playing';
      this.isNote = false;
      this.text = caption;
      this.since = now;
    } else {
      this.voice = 'finished';
      this.until = Math.max(now + LINGER, this.since + SHORTEST);
    }
  }

  note(text: string, now: number): void {
    if (this.talking(now) || (this.voice && this.visible(now))) return;
    this.voice = null;
    this.since = now;
    this.show(text, true, now);
  }

  visible(now: number): boolean {
    return this.text !== '' && (this.growing || this.speaking || now < this.until);
  }

  talking(now: number): boolean {
    return this.voice ? this.speaking || this.growing : this.visible(now) && !this.isNote;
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
    const part = (now - this.since) / Math.max(SHORTEST, this.text.length * PACE);
    return Math.min(1, Math.max(0, part * 1.4 - 0.2));
  }

  private show(text: string, isNote: boolean, now: number): void {
    this.text = text;
    this.isNote = isNote;
    this.until = Math.max(now + SHORTEST, this.since + text.length * PACE);
  }
}
