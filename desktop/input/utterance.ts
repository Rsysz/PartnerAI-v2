export const SAMPLES_PER_S = 16_000;
const SAMPLES_PER_STEP = SAMPLES_PER_S / 20;
const STEPS_TO_LEARN_THE_ROOM = 6;
const STEPS_KEPT_AROUND = 6;
const LOUD_STEPS_OF_A_SENTENCE = 5;
const QUIET_STEPS_THAT_END_IT = 20;
const MOST_STEPS = 60 * 20;

export class Utterance {
  level = 0;
  private quietestLevel = 1;
  private elapsed = 0;
  private loud = 0;
  private quiet = 0;
  private steps: Float32Array[] = [];
  private step = new Float32Array(SAMPLES_PER_STEP);
  private used = 0;

  take(samples: Float32Array): Uint8Array | 'silence' | null {
    for (const sample of samples) {
      this.step[this.used++] = sample;
      if (this.used < SAMPLES_PER_STEP) continue;
      const result = this.judgeStep();
      if (result) return result;
      this.step = new Float32Array(SAMPLES_PER_STEP);
      this.used = 0;
    }
    return null;
  }

  private judgeStep(): Uint8Array | 'silence' | null {
    let sum = 0;
    for (const sample of this.step) sum += sample * sample;
    this.level = Math.sqrt(sum / SAMPLES_PER_STEP);
    this.quietestLevel = Math.min(this.level, this.quietestLevel * 1.005 + 1e-5);
    this.elapsed++;
    this.steps.push(this.step);
    if (this.elapsed > STEPS_TO_LEARN_THE_ROOM && this.level > Math.max(0.01, this.quietestLevel * 3)) {
      this.loud++;
      this.quiet = 0;
    } else if (this.loud) {
      this.quiet++;
    }
    if (this.quiet >= QUIET_STEPS_THAT_END_IT || this.elapsed === MOST_STEPS) {
      if (this.loud >= LOUD_STEPS_OF_A_SENTENCE) {
        const extra = Math.max(0, this.quiet - STEPS_KEPT_AROUND);
        return to16Bit(this.steps.slice(0, this.steps.length - extra));
      }
      if (this.elapsed === MOST_STEPS) return 'silence';
      this.loud = 0;
      this.quiet = 0;
    }
    if (!this.loud && this.steps.length > STEPS_KEPT_AROUND) this.steps = this.steps.slice(-STEPS_KEPT_AROUND);
    return null;
  }
}

function to16Bit(steps: Float32Array[]): Uint8Array {
  const bytes = new Uint8Array(steps.length * SAMPLES_PER_STEP * 2);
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
