import type {Bone} from '@esotericsoftware/spine-webgl';

const OPEN_S = 0.06, CLOSE_S = 0.11;
const SMALLEST_CHANGE = 0.035;
const ROUNDNESS_PER_SYLLABLE = [8, 27, 14, 34, 19];

export class Mouth {
  private target = 0;
  private shown = 0;
  private rising = false;
  private syllable = -1;

  constructor(private readonly aim: Bone) {}

  speak(open: number): void {
    if (open < SMALLEST_CHANGE) open = 0;
    if (open === this.target || (open && Math.abs(open - this.target) < SMALLEST_CHANGE)) return;
    const rise = open > this.target;
    if (rise && !this.rising) this.syllable = (this.syllable + 1) % ROUNDNESS_PER_SYLLABLE.length;
    this.rising = rise;
    this.target = open;
  }

  update(delta: number): void {
    if (!this.shown && !this.target) return;
    const seconds = this.target > this.shown ? OPEN_S : CLOSE_S;
    const step = 1 - Math.exp(-3 * delta / seconds);
    this.shown += (this.target - this.shown) * step;
    if (Math.abs(this.shown - this.target) < 0.01) this.shown = this.target;
    const {pose} = this.aim;
    pose.y = -100 * this.shown;
    pose.x += (ROUNDNESS_PER_SYLLABLE[this.syllable]! * this.shown - pose.x) * step;
    if (!this.shown) pose.x = 0;
  }
}
