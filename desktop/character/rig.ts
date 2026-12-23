import {
  AnimationState, AnimationStateData, Physics, Skeleton, SliderData,
  type Attachment, type SkeletonData,
} from '@esotericsoftware/spine-webgl';
import type {Abilities, Bundle, SlotSet} from '../bridge';
import type {CharacterCue} from '../contracts';
import type {Player} from './controller';
import {GESTURES, Motion} from './motion';
import {Mouth} from './mouth';
import {Outfits} from './outfits';

const EMOTIONS: readonly CharacterCue['emotion'][] = [
  'calm', 'happy', 'smug', 'shy', 'angry', 'surprised', 'tired', 'jealous', 'miss', 'horny',
];
const ALWAYS_RUNNING = ['idle', 'sway'];
const GESTURE_TRACK = 2;
const ALIVE = {name: 'alive', track: 3};
const FADE_OUT_S = 0.12;
const BLEND_BETWEEN_GESTURES_S = 0.15;
const MOUTH_STRETCH = 0.9;
const MARGIN = 1.04;
const MEASURE_EVERY_S = 0.1;
const GIVE_UP_AFTER_S = 20;
const MOUTH_POSITION_S = 0.09;

export interface Frame {
  center: number;
  bottom: number;
  width: number;
  height: number;
  figure: number;
  reach: number;
  rise: number;
}

type MadeForTheSkeleton = Partial<Pick<Bundle, 'sets' | 'bust' | 'gestures'>>;

export class Rig implements Player {
  readonly frame: Frame;
  readonly skeleton: Skeleton;
  readonly abilities: Pick<Abilities, 'animations' | 'emotions' | 'outfits'>;
  private readonly state: AnimationState;
  private readonly motion: Motion;
  private readonly outfits: Outfits<Attachment>;
  private readonly mouth;
  private readonly lips;
  private readonly additiveGestures: ReadonlySet<string>;
  private open = 0;
  private shown = 0;
  private held = 0;

  constructor(
    private readonly data: SkeletonData,
    {sets = {}, bust = 1, gestures = [], frame}: MadeForTheSkeleton & {frame?: Frame} = {},
  ) {
    this.skeleton = new Skeleton(data);
    this.state = new AnimationState(new AnimationStateData(data));
    this.startIdling(this.state);
    this.frame = frame ?? this.outlineWhileIdling();
    this.additiveGestures = new Set(gestures);
    const alive = this.additiveGestures.has(ALIVE.name);
    if (alive) this.state.setAnimation(ALIVE.track, ALIVE.name, true).additive = true;
    this.motion = new Motion(this.skeleton, this.frame.figure, bust, alive);
    this.outfits = new Outfits(this.skeleton, sets);
    this.mouth = this.skeleton.findBone('mouth');
    const aim = this.skeleton.findBone('mouth_aim');
    this.lips = aim && new Mouth(aim);
    const parts = data.constraints.flatMap((it) => (it instanceof SliderData ? [it.animation.name] : []));
    const inner = new Set([...ALWAYS_RUNNING, ALIVE.name, ...parts]);
    const own = data.animations.map((animation) => animation.name).filter((name) => !inner.has(name));
    const drawn = Object.keys(GESTURES).filter((name) => this.motion.can(name));
    const names = Object.keys(sets);
    const isFace = (name: string) => (EMOTIONS as string[]).includes(name);
    this.abilities = {
      animations: [...new Set([...own, ...drawn])],
      emotions: names.filter(isFace),
      outfits: names.filter((name) => !isFace(name)),
    };
    if (!frame) Object.assign(this.frame, this.farthestOfAllGestures({sets, bust, gestures}));
  }

  get worn(): readonly string[] {
    return this.outfits.worn;
  }

  get playing(): string | null {
    return this.state.tracks[GESTURE_TRACK]?.animation?.name.replace('<empty>', '') || this.motion.playing;
  }

  busy(): boolean {
    return this.playing !== null;
  }

  play(name: string): boolean {
    if (!this.abilities.animations.includes(name)) return false;
    this.stop();
    if (!this.data.findAnimation(name)) return this.motion.play(name);
    const entry = this.state.setAnimation(GESTURE_TRACK, name, false);
    if (this.additiveGestures.has(name)) [entry.additive, entry.mixDuration] = [true, BLEND_BETWEEN_GESTURES_S];
    this.state.addEmptyAnimation(GESTURE_TRACK, FADE_OUT_S, 0);
    return true;
  }

  stop(): void {
    this.motion.stop();
    if (this.state.tracks[GESTURE_TRACK]) this.state.setEmptyAnimation(GESTURE_TRACK, FADE_OUT_S);
  }

  walk(way: -1 | 0 | 1): void {
    this.motion.walk(way);
  }

  face(emotion: string, atOnce = false): void {
    const swap = () => this.outfits.show(emotion);
    if (atOnce || (this.outfits.shows(emotion) && !this.motion.lidsStillClosing)) swap();
    else this.motion.blink(swap);
  }

  wear(name: string, on: boolean): void {
    if (!this.abilities.outfits.includes(name)) throw new Error(`no such clothes: ${name}`);
    this.outfits.wear(name, on);
  }

  speak(open: number): void {
    if (this.lips) return this.lips.speak(open);
    const level = open <= 0 ? 0 : (1 + Math.min(2, Math.floor(open * 3))) / 3;
    if (level === this.open || this.held < MOUTH_POSITION_S) return;
    this.open = level;
    this.held = 0;
  }

  update(delta: number): void {
    const {skeleton} = this;
    this.held += delta;
    this.motion.takeBackOffsets();
    this.state.update(delta);
    this.state.apply(skeleton);
    this.motion.addOffsets(delta);
    if (this.lips) this.lips.update(delta);
    else if (this.mouth) {
      this.shown += (this.open - this.shown) * Math.min(1, delta * 30);
      this.mouth.pose.scaleY = this.mouth.data.setupPose.scaleY * (1 + MOUTH_STRETCH * this.shown);
    }
    skeleton.update(delta);
    skeleton.updateWorldTransform(Physics.update);
  }

  private startIdling(state: AnimationState): void {
    ALWAYS_RUNNING.forEach((name, track) => {
      if (this.data.findAnimation(name)) state.setAnimation(track, name, true);
    });
  }

  private outlineWhileIdling(): Frame {
    const {skeleton, data} = this;
    const longest = Math.max(...ALWAYS_RUNNING.map((name) => data.findAnimation(name)?.duration ?? 0)) || 1;
    let [left, bottom, right, top] = [Infinity, Infinity, -Infinity, -Infinity];
    for (let i = 0; i < 12; i++) {
      const state = new AnimationState(new AnimationStateData(data));
      this.startIdling(state);
      state.update((longest * i) / 12);
      skeleton.setupPose();
      state.apply(skeleton);
      skeleton.updateWorldTransform(Physics.reset);
      const box = skeleton.getBoundsRect();
      [left, bottom] = [Math.min(left, box.x), Math.min(bottom, box.y)];
      [right, top] = [Math.max(right, box.x + box.width), Math.max(top, box.y + box.height)];
    }
    skeleton.setupPose();
    skeleton.updateWorldTransform(Physics.reset);
    const [width, figure] = [right - left, top - bottom];
    return {
      center: (left + right) / 2,
      bottom: bottom - figure * 0.01,
      width: width * MARGIN,
      height: figure * MARGIN,
      figure,
      reach: 0,
      rise: 0,
    };
  }

  private farthestOfAllGestures(made: MadeForTheSkeleton): Pick<Frame, 'reach' | 'rise'> {
    const {frame, data} = this;
    const double = new Rig(data, {...made, frame});
    let [reach, rise] = [frame.width / 2, frame.height];
    for (const piece of [null, ...double.abilities.outfits]) {
      if (piece) double.wear(piece, true);
      for (const name of double.abilities.animations) {
        double.play(name);
        for (let time = 0; double.busy() && time < GIVE_UP_AFTER_S; time += MEASURE_EVERY_S) {
          double.update(MEASURE_EVERY_S);
          const {x, y, width, height} = double.skeleton.getBoundsRect();
          reach = Math.max(reach, (frame.center - x) * MARGIN, (x + width - frame.center) * MARGIN);
          rise = Math.max(rise, (y + height - frame.bottom) * MARGIN);
        }
      }
      if (piece) double.wear(piece, false);
    }
    return {reach, rise};
  }
}
