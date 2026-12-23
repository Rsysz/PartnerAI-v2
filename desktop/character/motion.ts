import type {Bone, Skeleton} from '@esotericsoftware/spine-webgl';
import {Walk} from './walking';

type Channel = 'x' | 'y' | 'rotation' | 'scaleX' | 'scaleY';

const LID_CONTROL = {bone: 'lids_aim', shut: 100};
const BLINK = [[0, 0], [0.07, 1], [0.12, 1], [0.28, 0]] as const;

const FASTEST_HIP_FELT = {sideways: 0.007, upright: 0.025};

function throughTurningPoints(t: number, keys: readonly (readonly [number, number])[]): number {
  const next = keys.findIndex(([at]) => at > t);
  if (next < 0) return keys.at(-1)![1];
  if (!next) return keys[0]![1];
  const [a, from] = keys[next - 1]!, [b, to] = keys[next]!;
  return from + smooth((t - a) / (b - a), to - from);
}

export class Motion {
  private offsets: [bone: Bone, channel: Channel, amount: number][] = [];
  private blinking: {time: number; swap: (() => void) | null} | null = null;
  private hip: {x: number; y: number} | null = null;
  private readonly walking: Walk;
  private readonly chest: {bone: Bone; x: number; y: number; vx: number; vy: number}[];
  private readonly softness: number;

  constructor(
    private readonly skeleton: Skeleton,
    private readonly height: number,
    bust: number,
  ) {
    this.softness = 0.6 + 0.4 * bust;
    this.walking = new Walk(skeleton, height);
    this.chest = ['boob_r', 'boob_l']
      .map((name) => skeleton.findBone(name))
      .filter((bone): bone is Bone => bone !== null)
      .map((bone) => ({bone, x: 0, y: 0, vx: 0, vy: 0}));
    for (const constraint of skeleton.physics) {
      if (constraint.data.name.includes('boob')) constraint.pose.mix = 0;
    }
  }

  get lidsStillClosing(): boolean {
    return Boolean(this.blinking?.swap);
  }

  blink(swap: () => void): void {
    if (this.blinking?.swap) this.blinking.swap = swap;
    else this.blinking = {time: 0, swap};
  }

  walk(way: -1 | 0 | 1): void {
    this.walking.go(way);
  }

  takeBackOffsets(): void {
    for (const [bone, channel, amount] of this.offsets) bone.pose[channel] -= amount;
    this.offsets.length = 0;
    this.walking.takeBack();
  }

  addOffsets(delta: number): void {
    const hip = this.skeleton.findBone('hip');
    this.walking.step(delta, (bone, channel, amount) => this.offsetNamed(bone, channel, amount));
    if (this.blinking) this.moveLids(this.blinking, delta);
    this.addChestSprings(hip, delta);
  }

  private moveLids(blink: {time: number; swap: (() => void) | null}, delta: number): void {
    blink.time += delta;
    if (blink.swap && blink.time >= BLINK[1][0]) {
      blink.swap();
      blink.swap = null;
    }
    const lids = this.skeleton.findBone(LID_CONTROL.bone)!;
    this.offsetBone(lids, 'y', Math.min(0, -LID_CONTROL.shut * throughTurningPoints(blink.time, BLINK) - lids.pose.y));
    if (blink.time >= BLINK[3][0]) this.blinking = null;
  }

  private offsetNamed(name: string, channel: Channel, amount: number): void {
    const bone = this.skeleton.findBone(name);
    if (bone) this.offsetBone(bone, channel, amount);
  }

  private offsetBone(bone: Bone, channel: Channel, amount: number): void {
    if (!amount) return;
    bone.pose[channel] += amount;
    this.offsets.push([bone, channel, amount]);
  }

  private addChestSprings(hip: Bone | null, delta: number): void {
    const jump = this.skeleton.findBone('root')?.pose.y ?? 0;
    const at = {x: hip?.pose.x ?? 0, y: (hip?.pose.y ?? 0) + jump * 0.2};
    const felt = (way: number, fastest: number) => {
      const most = fastest * this.height * delta;
      return most && most * Math.tanh(way / most);
    };
    const dx = felt(at.x - (this.hip ?? at).x, FASTEST_HIP_FELT.sideways);
    const dy = felt(at.y - (this.hip ?? at).y, FASTEST_HIP_FELT.upright);
    this.hip = at;
    for (const side of this.chest) {
      side.vy += (-side.y * 45 - side.vy * 2.1) * delta - dy * 18 * this.softness;
      side.vx += (-side.x * 45 - side.vx * 2.0) * delta - dx * 36 * this.softness;
      side.y += side.vy * delta;
      side.x += side.vx * delta;
      this.offsetBone(side.bone, 'y', side.y);
      this.offsetBone(side.bone, 'x', side.x);
      this.offsetBone(side.bone, 'rotation', (side.y / this.height) * 500);
      this.offsetBone(side.bone, 'scaleY', (side.y / this.height) * 3);
    }
    const [first] = this.chest;
    if (!first) return;
    this.offsetNamed('chest', 'y', first.y * 0.5);
    this.offsetNamed('chest', 'rotation', (first.y / this.height) * 90);
  }
}

function smooth(value: number, span: number): number {
  const x = Math.max(0, Math.min(1, value));
  return span * x * x * (3 - 2 * x);
}
