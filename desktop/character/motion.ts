import type {Bone, Skeleton} from '@esotericsoftware/spine-webgl';

type Channel = 'x' | 'y' | 'rotation' | 'scaleX' | 'scaleY';

interface Gesture {
  seconds: number;
  bones: readonly string[];
}

const HEAD = ['head'];
const ARMS = ['sleeve_r0', 'sleeve_r1', 'sleeve_l0', 'sleeve_l1'];
export const GESTURES: Readonly<Record<string, Gesture>> = {
  wave: {seconds: 2.8, bones: ['sleeve_r0', 'sleeve_r1']},
  nod: {seconds: 1.8, bones: HEAD},
  tilt: {seconds: 1.8, bones: HEAD},
  shake: {seconds: 1.8, bones: HEAD},
  bow: {seconds: 2.4, bones: ['chest', 'head']},
  look: {seconds: 2.8, bones: HEAD},
  shrug: {seconds: 1.8, bones: ['chest', 'sleeve_r0', 'sleeve_l0']},
  swaystep: {seconds: 2.8, bones: ['hip', 'chest']},
  stretch: {seconds: 2.8, bones: ARMS},
  bounce: {seconds: 1.8, bones: ['hip']},
  jump: {seconds: 1.8, bones: ['hip']},
  dance: {seconds: 2.6, bones: ['hip', 'chest']},
};

const SIDES = [
  ['r', 1],
  ['l', -1],
] as const;

const FACE = ['eye_r', 'eye_l', 'brow_r', 'brow_l', 'mouth'];
const TURN = ['turn', ...FACE];
const LEGS = ['leg_r0', 'leg_r1', 'leg_l0', 'leg_l1'];
const LOOK = [[0, 0], [0.4, 1], [1.05, 1], [1.55, -1], [2.2, -1], [2.6, 0]] as const;
const WAVE = {
  shoulder: [[0, 0], [0.14, 3], [0.56, -21], [0.8, -18], [1.98, -18], [2.44, 2], [2.8, 0]],
  elbow: [[0, 0], [0.2, 5], [0.68, -114], [0.86, -108], [2.06, -108], [2.56, 4], [2.8, 0]],
  head: [[0, 0], [0.24, -1.2], [0.8, 5], [2.1, 5], [2.7, 0]],
  chest: [[0, 0], [0.18, 0.8], [0.7, -1.4], [2.05, -1.4], [2.6, 0]],
  swing: [[0.5, 0], [0.8, 1], [1.85, 1], [2.15, 0]],
} as const;

const LIDS = {bone: 'lids_aim', shut: 100};
const BLINK = [[0, 0], [0.07, 1], [0.12, 1], [0.28, 0]] as const;

export const PACE = 0.095;
const STRIDE = 1.3;
export const START = 0.3;

const SWAY = 0.007;

function along(t: number, keys: readonly (readonly [number, number])[]): number {
  const next = keys.findIndex(([at]) => at > t);
  if (next < 0) return keys.at(-1)![1];
  if (!next) return keys[0]![1];
  const [a, from] = keys[next - 1]!, [b, to] = keys[next]!;
  return from + smooth((t - a) / (b - a), to - from);
}

function waveAngles(t: number) {
  const swing = along(t, WAVE.swing) * Math.sin((t - 0.6) * 13);
  return {
    shoulder: along(t, WAVE.shoulder) + swing * 1.5,
    elbow: along(t, WAVE.elbow) - swing * 14,
  };
}

export class Motion {
  private offsets: [bone: Bone, channel: Channel, amount: number][] = [];
  private gesture: {name: string; seconds: number; time: number} | null = null;
  private blinking: {time: number; swap: (() => void) | null} | null = null;
  private clock = 0;
  private hip: {x: number; y: number} | null = null;
  private knees = 0;
  private going = 0;
  private way: -1 | 0 | 1 = 0;
  private stride = 0;
  private readonly chest: {bone: Bone; x: number; y: number; vx: number; vy: number}[];
  private readonly softness: number;

  constructor(
    private readonly skeleton: Skeleton,
    private readonly height: number,
    bust: number,
    private readonly alive = false,
  ) {
    this.softness = 0.6 + 0.4 * bust;
    this.chest = ['boob_r', 'boob_l']
      .map((name) => skeleton.findBone(name))
      .filter((bone): bone is Bone => bone !== null)
      .map((bone) => ({bone, x: 0, y: 0, vx: 0, vy: 0}));
    for (const constraint of skeleton.physics) {
      if (/boob|^bang_[rl]/.test(constraint.data.name)) constraint.pose.mix = 0;
    }
  }

  get playing(): string | null {
    return this.gesture?.name ?? null;
  }

  can(name: string): boolean {
    const found = Object.hasOwn(GESTURES, name) ? GESTURES[name] : undefined;
    return Boolean(found?.bones.every((bone) => this.skeleton.findBone(bone)));
  }

  play(name: string): boolean {
    if (!this.can(name)) return false;
    this.gesture = {name, seconds: GESTURES[name]!.seconds, time: 0};
    return true;
  }

  stop(): void {
    this.gesture = null;
  }

  get closing(): boolean {
    return Boolean(this.blinking?.swap);
  }

  blink(swap: () => void): void {
    if (!this.skeleton.findBone(LIDS.bone)) swap();
    else if (this.blinking?.swap) this.blinking.swap = swap;
    else this.blinking = {time: 0, swap};
  }

  walk(way: -1 | 0 | 1): void {
    if (way && !this.going) this.stride = 0;
    this.way = way;
  }

  takeBack(): void {
    for (const [bone, channel, amount] of this.offsets) bone.pose[channel] -= amount;
    this.offsets.length = 0;
  }

  add(delta: number): void {
    const hip = this.skeleton.findBone('hip');
    if (hip && !this.alive) {
      const {x, y} = hip.data.setupPose;
      hip.pose.x = x + (hip.pose.x - x) * 0.45;
      hip.pose.y = y + (hip.pose.y - y) * 0.35;
    }
    this.breathe(delta);
    this.knees = 0;
    if (this.gesture) this.act(this.gesture, delta);
    if (this.way || this.going) this.step(delta);
    if (this.blinking) this.lids(this.blinking, delta);
    this.spring(hip, delta);
  }

  private lids(blink: {time: number; swap: (() => void) | null}, delta: number): void {
    blink.time += delta;
    if (blink.swap && blink.time >= BLINK[1][0]) {
      blink.swap();
      blink.swap = null;
    }
    const lids = this.skeleton.findBone(LIDS.bone)!;
    this.shift(lids, 'y', Math.min(0, -LIDS.shut * along(blink.time, BLINK) - lids.pose.y));
    if (blink.time >= BLINK[3][0]) this.blinking = null;
  }

  private move(name: string, channel: Channel, amount: number): void {
    const bone = this.skeleton.findBone(name);
    if (bone) this.shift(bone, channel, amount);
  }

  private shift(bone: Bone, channel: Channel, amount: number): void {
    if (!amount) return;
    bone.pose[channel] += amount;
    this.offsets.push([bone, channel, amount]);
  }

  private breathe(delta: number): void {
    this.clock += delta;
    const breath = this.clock * 1.9;
    if (!this.alive) {
      this.move('chest', 'y', Math.sin(breath) * this.height * 0.0016);
      this.move('head', 'rotation', Math.sin(breath - 0.5) * 0.7 + Math.sin(this.clock * 0.43) * 1.1);
    }
    this.move('bun', 'rotation', Math.sin(breath - 1.1) * 1.4);
    for (const [side, sign] of SIDES) {
      for (let i = 0; i < 4; i++) {
        const swing = Math.sin(breath - 0.4 - i * 0.45) * (0.35 + i * 0.3);
        this.move(`robe_${side}${i}`, 'rotation', swing * sign);
      }
    }
  }

  private loose(): number {
    return this.skeleton.findBone('sleeve_r2') ? 1 : 0.2;
  }

  private arms(part: 0 | 1 | 2, right: number, left = right): void {
    const scale = part === 0 ? this.loose() : 1;
    this.move(`sleeve_r${part}`, 'rotation', -right * scale);
    this.move(`sleeve_l${part}`, 'rotation', left * scale);
  }

  private nod(amount: number): void {
    this.move('head', 'y', -this.height * 0.008 * amount);
    this.move('head', 'scaleY', -0.03 * amount);
    for (const part of FACE) this.move(part, 'y', -this.height * 0.004 * amount);
  }

  private turn(side: number): void {
    this.move('head', 'rotation', -1.5 * side);
    for (const part of TURN) this.move(part, 'x', this.height * 0.004 * side);
  }

  private crouch(amount: number): void {
    const drop = this.height * amount;
    const legs = LEGS.map((name) => this.skeleton.findBone(name)).filter((leg) => leg !== null);
    const length = legs.reduce((sum, leg) => sum + leg.data.length, 0) / 2;
    this.move('hip', 'y', -drop);
    for (const leg of legs) this.shift(leg, 'scaleX', -drop / length);
  }

  private step(delta: number): void {
    const change = Math.sign(this.way - this.going) * delta / START;
    this.going = Math.abs(this.way - this.going) <= Math.abs(change) ? this.way : this.going + change;
    this.stride = (this.stride + delta / STRIDE) % 1;
    const {height, going, stride} = this, much = Math.abs(going);
    const length = PACE * height * STRIDE / 2;
    for (const [side, late] of [['r', 0], ['l', 0.5]] as const) {
      const part = ((stride + late) % 1) * 2, lifted = part < 1;
      const at = lifted ? 6 * part ** 2 - 4 * part ** 3 - part : 2 - part;
      this.move(`ankle_${side}_ik`, 'x', (at - 0.5) * length * going);
      if (lifted) this.move(`ankle_${side}_ik`, 'y', Math.sin(part * Math.PI) * height * 0.012 * much);
    }
    const over = Math.sin(stride * 2 * Math.PI);
    this.move('hip', 'x', over * height * 0.004 * much);
    this.move('hip', 'y', (Math.abs(over) * 0.002 - 0.002) * height * much);
    this.move('chest', 'rotation', over * 1.2 * much);
    this.move('head', 'rotation', -over * 0.8 * much);
    this.arms(1, (3 + over * 5) * much, (3 - over * 5) * much);
    this.turn(going);
  }

  private wave(t: number): void {
    const arm = this.skeleton.findBone('sleeve_r1');
    if (!arm) return;
    const {shoulder, elbow} = waveAngles(t), before = waveAngles(t - 0.07);
    this.move('sleeve_r0', 'rotation', shoulder * this.loose());
    this.shift(arm, 'rotation', elbow);
    const trail = before.shoulder + before.elbow - shoulder - elbow;
    this.move('sleeve_r2', 'rotation', Math.max(-16, Math.min(16, trail)));

    const short = 0.25 * Math.sin(Math.PI * Math.min(1, Math.max(0, -elbow / 108)));
    const angle = arm.pose.rotation * Math.PI / 180, back = -this.height * 0.027 * short;
    this.shift(arm, 'scaleX', -short);
    this.shift(arm, 'x', back * Math.cos(angle));
    this.shift(arm, 'y', back * Math.sin(angle));
    this.move('head', 'rotation', along(t, WAVE.head));
    this.move('chest', 'rotation', along(t, WAVE.chest));
  }

  private act(gesture: {name: string; seconds: number; time: number}, delta: number): void {
    gesture.time += delta;
    const t = gesture.time;
    const part = Math.min(1, t / gesture.seconds);
    const ease = (late = 0) => {
      const p = part - late;
      return smooth(p / 0.3) * (1 - smooth((p - 0.7) / 0.3));
    };
    const now = ease();
    const rotate = (bone: string, degrees: number) => this.move(bone, 'rotation', degrees);
    const {height} = this;
    const {abs, cos, sin} = Math;
    switch (gesture.name) {
      case 'wave':
        this.wave(t);
        break;
      case 'nod':
        this.nod(sin(t * 3.9) ** 2 * now);
        break;
      case 'tilt':
        rotate('head', 5.5 * now);
        rotate('chest', 2 * ease(0.08));
        this.move('hip', 'x', height * 0.002 * ease(0.14));
        break;
      case 'shake':
        this.turn(sin(t * 9) * now);
        rotate('chest', sin(t * 9 - 0.7) * 0.8 * now);
        break;
      case 'bow': {
        const down = ease(0.04);
        this.move('chest', 'scaleY', -0.13 * down);
        this.move('head', 'scaleY', 0.13 * down);
        this.nod(1.8 * ease(0.1));
        this.arms(0, -7 * down);
        this.arms(1, -9 * ease(0.1));
        rotate('bun', 5 * ease(0.2));
        break;
      }
      case 'look': {
        const gaze = along(t, LOOK) * height * 0.002;
        for (const [s] of SIDES) this.move(`turn_iris_${s}_eye_${s}`, 'x', gaze);
        this.turn(along(t - 0.12, LOOK));
        rotate('chest', -1.2 * along(t - 0.2, LOOK));
        break;
      }
      case 'shrug':
        this.move('chest', 'y', height * 0.007 * now);
        this.move('head', 'y', -height * 0.008 * now);
        rotate('head', 4 * ease(0.06));
        this.arms(0, -7 * now);
        this.arms(1, 58 * ease(0.05));
        this.arms(2, 18 * ease(0.1));
        break;
      case 'swaystep': {
        const side = sin(t * 2.8);
        this.move('hip', 'x', side * height * 0.008 * now);
        this.crouch((0.003 - abs(cos(t * 2.8)) * 0.004) * now);
        rotate('chest', -side * 2.5 * ease(0.07));
        rotate('head', side * 2 * ease(0.13));
        break;
      }
      case 'stretch':
        this.arms(0, 36 * now);
        this.arms(1, 64 * ease(0.06));
        this.arms(2, -12 * ease(0.1));
        this.move('chest', 'y', height * 0.008 * now);
        this.move('chest', 'scaleY', 0.015 * now);
        this.nod(-0.6 * ease(0.1));
        break;
      case 'bounce':
      case 'jump': {
        const [pace, high, swing] = gesture.name === 'jump' ? [4.2, 0.02, 16] : [6.5, 0.012, 8];
        const up = abs(sin(t * pace)), soft = 0.005 * Math.max(0, 1 - up * 4) * now;
        this.move('hip', 'y', up * height * high * now);
        this.crouch(soft);
        this.knees = height * soft;
        this.arms(1, swing * abs(sin(t * pace - 0.5)) * now);
        rotate('chest', sin(t * pace - 0.8) * 1.5 * now);
        rotate('head', sin(t * pace - 1.3) * 2 * now);
        break;
      }
      case 'dance': {
        const side = sin(t * 4.4);
        this.move('hip', 'x', side * height * 0.006 * now);
        this.move('hip', 'y', abs(side) * height * 0.008 * now);
        rotate('chest', sin(t * 4.4 - 0.5) * 3.5 * now);
        rotate('head', sin(t * 4.4 - 1) * 3 * now);
        this.arms(0, 8 * now);
        this.arms(1, (26 + side * 18) * now, (26 - side * 18) * now);
        break;
      }
    }
    if (part >= 1) this.gesture = null;
  }

  private spring(hip: Bone | null, delta: number): void {
    const jump = this.skeleton.findBone('root')?.pose.y ?? 0;
    const at = {x: hip?.pose.x ?? 0, y: (hip?.pose.y ?? 0) + this.knees + jump * 0.2};
    const [way, dy] = this.hip ? [at.x - this.hip.x, at.y - this.hip.y] : [0, 0];
    this.hip = at;
    const most = SWAY * this.height * delta, dx = most && most * Math.tanh(way / most);
    for (const side of this.chest) {
      side.vy += (-side.y * 45 - side.vy * 2.1) * delta - dy * 18 * this.softness;
      side.vx += (-side.x * 45 - side.vx * 2.0) * delta - dx * 36 * this.softness;
      side.y += side.vy * delta;
      side.x += side.vx * delta;
      this.shift(side.bone, 'y', side.y);
      this.shift(side.bone, 'x', side.x);
      this.shift(side.bone, 'rotation', (side.y / this.height) * 500);
      this.shift(side.bone, 'scaleY', (side.y / this.height) * 3);
    }
    const [first] = this.chest;
    if (!first) return;
    this.move('chest', 'y', first.y * 0.5);
    this.move('chest', 'rotation', (first.y / this.height) * 90);
  }
}

function smooth(value: number, span = 1): number {
  const x = Math.max(0, Math.min(1, value));
  return span * x * x * (3 - 2 * x);
}
