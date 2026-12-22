/** A3 · How long words stay above her head, and how far a long text has scrolled. */

/** Seconds per character, and at least this long (v1). */
const PACE = 0.22;
const SHORTEST = 3;

export class Reading {
  text = '';
  /** From the program, not from her. */
  isNote = false;
  private growing = false;
  private since = 0;
  private until = 0;

  begin(): void {
    this.text = '';
    this.growing = false;
  }

  say(text: string, final: boolean, now: number): void {
    this.growing = !final && text !== '';
    if (!text) return;
    if (!this.text || this.isNote) this.since = now;
    this.show(text, false, now);
  }

  /** Her own words are more important. The chat keeps the note in any case. */
  note(text: string, now: number): void {
    if (this.talking(now)) return;
    this.since = now;
    this.show(text, true, now);
  }

  visible(now: number): boolean {
    return this.text !== '' && (this.growing || now < this.until);
  }

  talking(now: number): boolean {
    return this.visible(now) && !this.isNote;
  }

  /** From 0 at the top to 1 at the end, with a pause at both. */
  scrolled(now: number): number {
    const part = (now - this.since) / Math.max(SHORTEST, this.text.length * PACE);
    return Math.min(1, Math.max(0, part * 1.4 - 0.2));
  }

  private show(text: string, isNote: boolean, now: number): void {
    this.text = text;
    this.isNote = isNote;
    // A growing text was partly read already, so only the rest needs time.
    this.until = Math.max(now + SHORTEST, this.since + text.length * PACE);
  }
}
