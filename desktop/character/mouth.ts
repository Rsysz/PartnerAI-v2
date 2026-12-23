/** A3 · Her voice pulls mouth_aim down to open the lips, and right to round them. */
import type {Bone} from '@esotericsoftware/spine-webgl';

/** Seconds to travel 95% of the way. */
const OPEN = 0.06, CLOSE = 0.11;
const QUIET = 0.035;
/** Small changes of vowel, one per syllable. */
const ROUND = [8, 27, 14, 34, 19];

export class Mouth {
  private target = 0;
  private shown = 0;
  private rising = false;
  private syllable = -1;

  constructor(private readonly aim: Bone) {}

  speak(open: number): void {
    if (open < QUIET) open = 0;
    if (open === this.target || (open && Math.abs(open - this.target) < QUIET)) return;
    const rise = open > this.target;
    if (rise && !this.rising) this.syllable = (this.syllable + 1) % ROUND.length;
    this.rising = rise;
    this.target = open;
  }

  update(delta: number): void {
    if (!this.shown && !this.target) return;
    const seconds = this.target > this.shown ? OPEN : CLOSE;
    const step = 1 - Math.exp(-3 * delta / seconds);
    this.shown += (this.target - this.shown) * step;
    if (Math.abs(this.shown - this.target) < 0.01) this.shown = this.target;
    const {pose} = this.aim;
    pose.y = -100 * this.shown;
    pose.x += (ROUND[this.syllable]! * this.shown - pose.x) * step;
    if (!this.shown) pose.x = 0;
  }
}
