/** One sentence, in 50 ms steps. The microphone's blocks need not end on a step. */
export const RATE = 16_000;
const STEP = RATE / 20;
const SETTLE = 6;
const MARGIN = 6;
const SHORTEST = 5;
const PAUSE = 20;
const LIMIT = 60 * 20;

export class Utterance {
  level = 0;
  private floor = 1;
  private elapsed = 0;
  private loud = 0;
  private quiet = 0;
  private steps: Float32Array[] = [];
  private step = new Float32Array(STEP);
  private used = 0;

  take(samples: Float32Array): Uint8Array | 'silence' | null {
    for (const sample of samples) {
      this.step[this.used++] = sample;
      if (this.used < STEP) continue;
      const result = this.measure();
      if (result) return result;
      this.step = new Float32Array(STEP);
      this.used = 0;
    }
    return null;
  }

  private measure(): Uint8Array | 'silence' | null {
    let sum = 0;
    for (const sample of this.step) sum += sample * sample;
    this.level = Math.sqrt(sum / STEP);
    this.floor = Math.min(this.level, this.floor * 1.005 + 1e-5);
    this.elapsed++;
    this.steps.push(this.step);
    // Learn the room and keep the first sounds even while the gain settles.
    if (this.elapsed > SETTLE && this.level > Math.max(0.01, this.floor * 3)) {
      this.loud++;
      this.quiet = 0;
    } else if (this.loud) {
      this.quiet++;
    }
    if (this.quiet >= PAUSE || this.elapsed === LIMIT) {
      if (this.loud >= SHORTEST) {
        const extra = Math.max(0, this.quiet - MARGIN);
        return pcm(this.steps.slice(0, this.steps.length - extra));
      }
      if (this.elapsed === LIMIT) return 'silence';
      this.loud = 0; // just a knock
      this.quiet = 0;
    }
    if (!this.loud && this.steps.length > MARGIN) this.steps = this.steps.slice(-MARGIN);
    return null;
  }
}

function pcm(steps: Float32Array[]): Uint8Array {
  const bytes = new Uint8Array(steps.length * STEP * 2);
  const view = new DataView(bytes.buffer);
  let at = 0;
  for (const step of steps) {
    for (const sample of step) {
      const value = Math.round(sample * 32768);
      view.setInt16(at, Math.max(-32768, Math.min(32767, value)), true);
      at += 2;
    }
  }
  return bytes;
}
