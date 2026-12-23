import type {Bone, Skeleton} from '@esotericsoftware/spine-webgl';

type Channel = 'x' | 'y' | 'rotation' | 'scaleY';

const TURNING_PARTS = ['turn', 'eye_r', 'eye_l', 'brow_r', 'brow_l', 'mouth'];
const LID_CONTROL = {bone: 'lids_aim', shut: 100};
const BLINK = [[0, 0], [0.07, 1], [0.12, 1], [0.28, 0]] as const;

export const HEIGHTS_PER_S = 0.095;
const STRIDE_S = 1.3;
export const START_OR_STOP_S = 0.3;

const FASTEST_HIP_FELT = 0.007;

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
  private walkingWay = 0;
  private wantedWay: -1 | 0 | 1 = 0;
  private strideShare = 0;
  private readonly chest: {bone: Bone; x: number; y: number; vx: number; vy: number}[];
  private readonly softness: number;

  constructor(
    private readonly skeleton: Skeleton,
    private readonly height: number,
    bust: number,
  ) {
    this.softness = 0.6 + 0.4 * bust;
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
    if (way && !this.walkingWay) this.strideShare = 0;
    this.wantedWay = way;
  }

  takeBackOffsets(): void {
    for (const [bone, channel, amount] of this.offsets) bone.pose[channel] -= amount;
    this.offsets.length = 0;
  }

  addOffsets(delta: number): void {
    const hip = this.skeleton.findBone('hip');
    if (this.wantedWay || this.walkingWay) this.stepSideways(delta);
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

  private stepSideways(delta: number): void {
    const change = Math.sign(this.wantedWay - this.walkingWay) * delta / START_OR_STOP_S;
    const arrived = Math.abs(this.wantedWay - this.walkingWay) <= Math.abs(change);
    this.walkingWay = arrived ? this.wantedWay : this.walkingWay + change;
    this.strideShare = (this.strideShare + delta / STRIDE_S) % 1;
    const {height, walkingWay: going, strideShare: stride} = this, much = Math.abs(going);
    const length = HEIGHTS_PER_S * height * STRIDE_S / 2;
    for (const [side, late] of [['r', 0], ['l', 0.5]] as const) {
      const part = ((stride + late) % 1) * 2, lifted = part < 1;
      const at = lifted ? 6 * part ** 2 - 4 * part ** 3 - part : 2 - part;
      this.offsetNamed(`ankle_${side}_ik`, 'x', (at - 0.5) * length * going);
      if (lifted) this.offsetNamed(`ankle_${side}_ik`, 'y', Math.sin(part * Math.PI) * height * 0.012 * much);
    }
    const over = Math.sin(stride * 2 * Math.PI);
    this.offsetNamed('hip', 'x', over * height * 0.004 * much);
    this.offsetNamed('hip', 'y', (Math.abs(over) * 0.002 - 0.002) * height * much);
    this.offsetNamed('chest', 'rotation', over * 1.2 * much);
    this.offsetNamed('head', 'rotation', -over * 0.8 * much);
    this.offsetNamed('sleeve_r1', 'rotation', -(3 + over * 5) * much);
    this.offsetNamed('sleeve_l1', 'rotation', (3 - over * 5) * much);
    this.offsetNamed('head', 'rotation', -1.5 * going);
    for (const part of TURNING_PARTS) this.offsetNamed(part, 'x', height * 0.004 * going);
  }

  private addChestSprings(hip: Bone | null, delta: number): void {
    const jump = this.skeleton.findBone('root')?.pose.y ?? 0;
    const at = {x: hip?.pose.x ?? 0, y: (hip?.pose.y ?? 0) + jump * 0.2};
    const [way, dy] = this.hip ? [at.x - this.hip.x, at.y - this.hip.y] : [0, 0];
    this.hip = at;
    const most = FASTEST_HIP_FELT * this.height * delta, dx = most && most * Math.tanh(way / most);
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
