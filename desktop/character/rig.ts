/**
 * A3 · One loaded character: its skeleton, animations, gestures, face and clothes. It draws
 * nothing itself, so the tests run it without a window.
 */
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
/** Always running, on tracks 0 and 1. Gestures use track 2. */
const IDLE = ['idle', 'sway'];
const GESTURE = 2;
/** Blinks, breathes and looks around, whatever else she does. */
const ALIVE = {name: 'alive', track: 3};
const FADE = 0.12;
/** From one gesture into the next. */
const BLEND = 0.15;
const WIDEST = 0.9;
const MARGIN = 1.04;
/** Seconds between two measurements of a gesture, and when to give up on one without an end. */
const TRY = 0.1;
const LONGEST = 20;
/** The mouth keeps each of its four positions for this long. */
const HOLD = 0.09;

/** The room that the character needs, in skeleton units. */
export interface Frame {
  center: number;
  bottom: number;
  width: number;
  height: number;
  /** From the soles to the top of the head. */
  figure: number;
  /** From the center to the farthest point of any gesture. */
  reach: number;
  /** From the bottom to the highest point of any gesture. */
  rise: number;
}

/** What belongs to a skeleton, apart from its pictures. */
type Made = Partial<Pick<Bundle, 'sets' | 'bust' | 'gestures'>>;

export class Rig implements Player {
  readonly frame: Frame;
  readonly skeleton: Skeleton;
  readonly abilities: Pick<Abilities, 'animations' | 'emotions' | 'outfits'>;
  private readonly state: AnimationState;
  private readonly motion: Motion;
  private readonly outfits: Outfits<Attachment>;
  private readonly mouth;
  private readonly lips;
  private readonly added: ReadonlySet<string>;
  private open = 0;
  private shown = 0;
  private held = 0;

  /** Without `frame` she is measured, which a rig without pictures cannot be. */
  constructor(
    private readonly data: SkeletonData,
    {sets = {}, bust = 1, gestures = [], frame}: Made & {frame?: Frame} = {},
  ) {
    this.skeleton = new Skeleton(data);
    this.state = new AnimationState(new AnimationStateData(data));
    this.idle(this.state);
    this.frame = frame ?? this.measure();
    this.added = new Set(gestures);
    const alive = this.added.has(ALIVE.name);
    if (alive) this.state.setAnimation(ALIVE.track, ALIVE.name, true).additive = true;
    this.motion = new Motion(this.skeleton, this.frame.figure, bust, alive);
    this.outfits = new Outfits(this.skeleton, sets);
    this.mouth = this.skeleton.findBone('mouth');
    const aim = this.skeleton.findBone('mouth_aim');
    this.lips = aim && new Mouth(aim);
    // The sliders that turn her head and body are animations too, but no gestures.
    const parts = data.constraints.flatMap((it) => (it instanceof SliderData ? [it.animation.name] : []));
    const inner = new Set([...IDLE, ALIVE.name, ...parts]);
    const own = data.animations.map((animation) => animation.name).filter((name) => !inner.has(name));
    const drawn = Object.keys(GESTURES).filter((name) => this.motion.can(name));
    const names = Object.keys(sets);
    const isFace = (name: string) => (EMOTIONS as string[]).includes(name);
    this.abilities = {
      animations: [...new Set([...own, ...drawn])],
      emotions: names.filter(isFace),
      outfits: names.filter((name) => !isFace(name)),
    };
    if (!frame) Object.assign(this.frame, this.farthest({sets, bust, gestures}));
  }

  get worn(): readonly string[] {
    return this.outfits.worn;
  }

  get playing(): string | null {
    return this.state.tracks[GESTURE]?.animation?.name.replace('<empty>', '') || this.motion.playing;
  }

  busy(): boolean {
    return this.playing !== null;
  }

  /** The rig's own animation if it has one, because those look better than the gestures. */
  play(name: string): boolean {
    if (!this.abilities.animations.includes(name)) return false;
    this.stop();
    if (!this.data.findAnimation(name)) return this.motion.play(name);
    const entry = this.state.setAnimation(GESTURE, name, false);
    if (this.added.has(name)) [entry.additive, entry.mixDuration] = [true, BLEND];
    this.state.addEmptyAnimation(GESTURE, FADE, 0);
    return true;
  }

  stop(): void {
    this.motion.stop();
    if (this.state.tracks[GESTURE]) this.state.setEmptyAnimation(GESTURE, FADE);
  }

  walk(way: -1 | 0 | 1): void {
    this.motion.walk(way);
  }

  /** The face changes during a blink, or for a picture `atOnce`. */
  face(emotion: string, atOnce = false): void {
    const swap = () => this.outfits.show(emotion);
    if (atOnce || (this.outfits.shows(emotion) && !this.motion.closing)) swap();
    else this.motion.blink(swap);
  }

  wear(name: string, on: boolean): void {
    if (!this.abilities.outfits.includes(name)) throw new Error(`no such clothes: ${name}`);
    this.outfits.wear(name, on);
  }

  /** Loudness from 0 to 1. Older rigs stretch a single picture in four steps. */
  speak(open: number): void {
    if (this.lips) return this.lips.speak(open);
    const level = open <= 0 ? 0 : (1 + Math.min(2, Math.floor(open * 3))) / 3;
    if (level === this.open || this.held < HOLD) return;
    this.open = level;
    this.held = 0;
  }

  /** Everything for one frame. The drawing follows. */
  update(delta: number): void {
    const {skeleton} = this;
    this.held += delta;
    this.motion.takeBack();
    this.state.update(delta);
    this.state.apply(skeleton);
    this.motion.add(delta);
    if (this.lips) this.lips.update(delta);
    else if (this.mouth) {
      this.shown += (this.open - this.shown) * Math.min(1, delta * 30);
      this.mouth.pose.scaleY = this.mouth.data.setupPose.scaleY * (1 + WIDEST * this.shown);
    }
    skeleton.update(delta);
    // The physics come last, or the hair would not follow the gestures.
    skeleton.updateWorldTransform(Physics.update);
  }

  private idle(state: AnimationState): void {
    IDLE.forEach((name, track) => {
      if (this.data.findAnimation(name)) state.setAnimation(track, name, true);
    });
  }

  /** The largest outline while idling. */
  private measure(): Frame {
    const {skeleton, data} = this;
    const longest = Math.max(...IDLE.map((name) => data.findAnimation(name)?.duration ?? 0)) || 1;
    let [left, bottom, right, top] = [Infinity, Infinity, -Infinity, -Infinity];
    for (let i = 0; i < 12; i++) {
      const state = new AnimationState(new AnimationStateData(data));
      this.idle(state);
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
      reach: 0, // unknown until the gestures are known
      rise: 0,
    };
  }

  /** Somebody else tries every gesture in all clothes, so this one still stands as it was loaded. */
  private farthest(made: Made): Pick<Frame, 'reach' | 'rise'> {
    const {frame, data} = this;
    const double = new Rig(data, {...made, frame});
    let [reach, rise] = [frame.width / 2, frame.height];
    for (const piece of [null, ...double.abilities.outfits]) {
      if (piece) double.wear(piece, true);
      for (const name of double.abilities.animations) {
        double.play(name);
        for (let time = 0; double.busy() && time < LONGEST; time += TRY) {
          double.update(TRY);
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
