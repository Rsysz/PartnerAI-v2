import type {Bone, Skeleton, Slot} from '@esotericsoftware/spine-webgl';

export const HEIGHTS_PER_S = 0.17;
export const START_OR_STOP_S = 0.3;

const STRIDE_S = 1.15;
const ON_THE_GROUND = 0.6;
const HEEL_LEAVES_AT = 0.5;
const FEET_COME_CLOSER_BY = 0.62;
const FOOT_RISES = 0.026;
const HEEL_RISES = 0.01;
const KNEE = {standing: 0.004, loaded: 0.009, swinging: 0.042};
const HIP_BOBS = 0.0045;
const HAIR_AND_SKIRT_FEEL = 0.5;
const NEAR_SIDE_COMES_FORWARD_AT = 0.4;
const FACES_THE_WAY = {body: 88, head: 62, gaze: 30};

export type Offset = (bone: string, channel: 'x' | 'y' | 'rotation' | 'scaleX' | 'scaleY', amount: number) => void;

interface Leg {
  side: 'r' | 'l';
  thigh: Bone;
  shin: Bone;
  ankle: Bone;
  bend: {bendDirection: number};
  usualBend: number;
  usualKnee: number;
}

interface Step {
  along: number;
  up: number;
  knee: number;
}

export function stepAt(share: number): Step {
  const reach = HEIGHTS_PER_S * STRIDE_S * ON_THE_GROUND / 2;
  if (share < ON_THE_GROUND) {
    const heel = Math.max(0, (share - HEEL_LEAVES_AT) / (ON_THE_GROUND - HEEL_LEAVES_AT));
    const loaded = Math.sin(Math.PI * Math.min(1, share / 0.24)) ** 2;
    return {
      along: reach * (1 - 2 * share / ON_THE_GROUND),
      up: HEEL_RISES * heel ** 2,
      knee: KNEE.standing + (KNEE.loaded - KNEE.standing) * loaded + (KNEE.swinging / 2 - KNEE.standing) * heel ** 2,
    };
  }
  const p = (share - ON_THE_GROUND) / (1 - ON_THE_GROUND);
  const slope = -2 * reach * (1 - ON_THE_GROUND) / ON_THE_GROUND;
  const far = smooth(p);
  return {
    along: reach * (2 * far - 1) + slope * (p * (1 - p) ** 2 - p ** 2 * (1 - p)),
    up: HEEL_RISES * (1 - far) + FOOT_RISES * Math.sin(Math.PI * p ** 0.8),
    knee: KNEE.swinging / 2 * (1 - far) + KNEE.standing * far + KNEE.swinging * Math.sin(Math.PI * p ** 0.75) * 0.8,
  };
}

export class Walk {
  private way: -1 | 0 | 1 = 0;
  private going = 0;
  private share = 0;
  private reordered = false;
  private readonly legs: Leg[];

  constructor(private readonly skeleton: Skeleton, private readonly height: number) {
    this.legs = (['r', 'l'] as const).flatMap((side) => {
      const [thigh, shin, ankle] = [`leg_${side}0`, `leg_${side}1`, `ankle_${side}_ik`].map((name) => skeleton.findBone(name));
      const bend = skeleton.constraints.find(({data}) => data.name === `leg_${side}_ik`)?.pose as Leg['bend'] | undefined;
      if (!thigh || !shin || !ankle || !bend) return [];
      const turned = thigh.data.setupPose.rotation, usualKnee = kneeBeside(thigh, shin, turned);
      return [{side, thigh, shin, ankle, bend, usualBend: bend.bendDirection, usualKnee}];
    });
  }

  go(way: -1 | 0 | 1): void {
    if (way && !this.going) this.share = way > 0 ? 0.55 : 0.05;
    this.way = way;
  }

  takeBack(): void {
    if (this.reordered) this.skeleton.drawOrder.setupPose();
    this.reordered = false;
    for (const leg of this.legs) leg.bend.bendDirection = leg.usualBend;
  }

  step(delta: number, offset: Offset): void {
    const change = Math.sign(this.way - this.going) * delta / START_OR_STOP_S;
    const arrived = Math.abs(this.way - this.going) <= Math.abs(change);
    this.going = arrived ? this.way : this.going + change;
    if (!this.going) return;
    this.share = (this.share + delta / STRIDE_S) % 1;
    const {height, going, share} = this, much = Math.abs(going);
    const [right, left] = [stepAt(share), stepAt((share + 0.5) % 1)];
    const reach = HEIGHTS_PER_S * STRIDE_S * ON_THE_GROUND / 2;
    const ahead = {r: right.along / reach, l: left.along / reach};
    const twist = ahead.r * Math.sign(going);

    offset('hip', 'y', (HIP_BOBS * Math.cos(4 * Math.PI * (share - 0.32)) - 1.6 * HIP_BOBS) * height * much);
    offset('hip', 'rotation', 1.3 * Math.sin(2 * Math.PI * (share - 0.05)) * much);
    offset('chest', 'rotation', (-1.6 * Math.sin(2 * Math.PI * (share - 0.02)) - 1.1 * Math.sign(going)) * much);
    offset('head', 'rotation', (0.5 * Math.sin(2 * Math.PI * (share - 0.12)) + 0.6 * Math.sign(going)) * much);
    offset('body_aim', 'x', FACES_THE_WAY.body * going + 16 * twist * much);
    offset('body_aim', 'y', 14 * Math.cos(4 * Math.PI * (share - 0.4)) * much);
    offset('head_aim', 'x', FACES_THE_WAY.head * going - 5 * twist * much);
    offset('head_aim', 'y', 5 * Math.cos(4 * Math.PI * (share - 0.46)) * much);
    offset('gaze_aim', 'x', FACES_THE_WAY.gaze * going);
    for (const [side, out, other] of [['r', -1, 'l'], ['l', 1, 'r']] as const) {
      const forward = ahead[other];
      offset(`shoulder_${side}_aim`, 'y', (10 * Math.cos(4 * Math.PI * (share - 0.36)) + 8 * forward) * much);
      offset(`sleeve_${side}0`, 'rotation', -out * 10 * much + 9 * forward * going);
      offset(`sleeve_${side}1`, 'rotation', (3 + 10 * smooth((forward + 0.4) / 1.4)) * going);
      offset(`sleeve_${side}2`, 'rotation', 5 * ahead[side] * -going);
    }
    for (const leg of this.legs) {
      const {along, up, knee} = leg.side === 'r' ? right : left;
      offset(leg.ankle.data.name, 'x', along * height * going - leg.ankle.data.setupPose.x * FEET_COME_CLOSER_BY * much);
      offset(leg.ankle.data.name, 'y', up * height * much);
      offset(`foot_${leg.side}`, 'rotation', -300 * up * going);
      this.bendTheKnee(leg, leg.usualKnee * (1 - much) + knee * height * going, offset);
    }
    if (much > NEAR_SIDE_COMES_FORWARD_AT) this.putNearSideInFront(going > 0 ? 'r' : 'l');
    this.skeleton.physicsTranslate(HEIGHTS_PER_S * height * going * delta * HAIR_AND_SKIRT_FEEL, 0);
  }

  private bendTheKnee({side, thigh, shin, ankle, bend}: Leg, knee: number, offset: Offset): void {
    const hip = this.skeleton.findBone('hip')!.pose, root = thigh.pose;
    const turned = hip.rotation * Math.PI / 180;
    const x = hip.x + root.x * Math.cos(turned) - root.y * Math.sin(turned);
    const y = hip.y + root.x * Math.sin(turned) + root.y * Math.cos(turned);
    const far = Math.hypot(ankle.pose.x - x, ankle.pose.y - y);
    const [upper, lower] = [thigh.data.length, shin.data.length];
    const size = (far + knee ** 2 * (1 / upper + 1 / lower) / 2) / (upper + lower);
    offset(`leg_${side}0`, 'scaleX', size - thigh.pose.scaleX);
    offset(`leg_${side}1`, 'scaleX', size - shin.pose.scaleX);
    bend.bendDirection = knee > 0 ? -1 : 1;
  }

  private putNearSideInFront(near: 'r' | 'l'): void {
    const order = this.skeleton.drawOrder.pose, far = near === 'r' ? 'l' : 'r';
    const take = (parts: string[], side: string) => {
      const names = parts.map((part) => `${part}_${side}`);
      const taken = order.filter((slot) => names.some((name) => slot.data.name.includes(name)));
      order.splice(0, order.length, ...order.filter((slot) => !taken.includes(slot)));
      return taken;
    };
    const legs = ['thigh', 'shin', 'foot'];
    const farArm = take(['upperarm', 'forearm', 'hand'], far), farLeg = take(legs, far), nearLeg = take(legs, near);
    const nearArm = take(['forearm', 'hand'], near);
    const behindTheNeck = order.findIndex((slot) => slot.data.name === 'neck');
    order.splice(behindTheNeck, 0, ...farArm, ...farLeg, ...nearLeg);
    order.push(...nearArm);
    this.reordered = true;
  }
}

function kneeBeside(thigh: Bone, shin: Bone, turned: number): number {
  const [a, b] = [turned, turned + shin.data.setupPose.rotation].map((angle) => angle * Math.PI / 180) as [number, number];
  const knee = [thigh.data.length * Math.cos(a), thigh.data.length * Math.sin(a)] as const;
  const foot = [knee[0] + shin.data.length * Math.cos(b), knee[1] + shin.data.length * Math.sin(b)] as const;
  return (knee[1] * foot[0] - knee[0] * foot[1]) / Math.hypot(...foot);
}

function smooth(value: number): number {
  const x = Math.max(0, Math.min(1, value));
  return x * x * (3 - 2 * x);
}
