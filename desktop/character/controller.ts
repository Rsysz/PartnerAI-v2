/**
 * A2 · Decides what the character does. Direct input comes before the conversation, and the
 * conversation before idling. The player only carries out what this class chose.
 */
import type {Cue} from '../bridge';

export interface Player {
  readonly abilities: {
    readonly animations: readonly string[];
    readonly emotions: readonly string[];
    readonly outfits: readonly string[];
  };
  readonly worn: readonly string[];
  play(name: string): boolean;
  stop(): void;
  walk(way: -1 | 0 | 1): void;
  busy(): boolean;
  /** An unknown emotion keeps the original face. */
  face(emotion: string): void;
  /** Throws and changes nothing when the pieces do not go together. */
  wear(name: string, on: boolean): void;
}

/**
 * A feeling moves the character even if the model named no gesture (v1's Rig.ACTS). It takes one of
 * those that the rig has.
 */
const FELT: Partial<Record<Cue['emotion'], readonly string[]>> = {
  happy: ['bounce', 'giggle', 'clap', 'cheer'],
  smug: ['tilt', 'peace', 'okay'],
  shy: ['tilt', 'shy'],
  angry: ['shake', 'sulk'],
  surprised: ['jump'],
  tired: ['stretch'],
  jealous: ['shake', 'sulk'],
  miss: ['nod', 'heart'],
  horny: ['dance'],
};
const PASTIMES = [
  'wave', 'nod', 'bounce', 'stretch', 'tilt', 'dance', 'bow', 'look', 'shrug', 'swaystep', 'hello',
  'think', 'giggle', 'peace', 'idea',
];
const CALM_AFTER = 8;
/** Seconds without a pastime after a gesture or the last word. */
const REST = 5;
const PAUSE = [18, 43] as const;

export class Controller {
  private emotion: Cue['emotion'] = 'calm';
  /** The running gesture answers a click. */
  private direct = false;
  private talking = false;
  private still = false;
  private walking = false;
  private quietSince = 0;
  private nextPastime: number;
  private now = 0;

  constructor(
    private readonly player: Player,
    private readonly random: () => number = Math.random,
  ) {
    this.nextPastime = this.pause();
  }

  /** A new turn. The gesture of the last one stops, an answer to a click plays on. */
  begin(): void {
    if (!this.clicked()) this.player.stop();
  }

  cue({emotion, animation, outfit}: Cue): void {
    const felt = emotion === this.emotion ? undefined : this.oneOf(FELT[emotion] ?? []);
    this.feel(emotion);
    if (outfit) this.wear(outfit.name, outfit.on);
    const gesture = animation ?? felt;
    if (gesture && !this.clicked()) this.play(gesture);
  }

  /** While this is true the face stays and no pastime begins. */
  talk(on: boolean): void {
    if (this.talking && !on) {
      this.quietSince = this.now;
      this.rest();
    }
    this.talking = on;
  }

  /**
   * Where she was touched, from the top left (0, 0) to the bottom right (1, 1) of her body. The
   * borders were measured on a finished rig. All rigs are painted in the same pose.
   */
  touch(x: number, y: number): string | null {
    const has = (piece: string) => this.player.abilities.outfits.includes(piece);
    const arms = 0.17 + Math.max(0, y - 0.26) / 2; // they hang away from the body, further down more so
    const [piece, gesture] =
      y < 0.47 && Math.abs(x - 0.5) > arms ? ['', 'wave']
      : y < 0.18 ? ['accessories', 'tilt'] // head and neck
      : y < 0.39 && has('coat') ? ['coat', 'bounce']
      : y < 0.28 ? ['', 'bounce'] // chest
      : y < 0.39 ? ['', 'stretch'] // waist
      : y < 0.64 ? [has('skirt') ? 'skirt' : 'dress', 'dance'] // hips and thighs
      : ['shoes', 'jump'];
    if (has(piece)) this.wear(piece, !this.player.worn.includes(piece));
    if (!this.play(gesture)) return null;
    this.direct = true;
    return gesture;
  }

  /** False when the pieces do not go together. She then keeps on what she wears. */
  wear(name: string, on: boolean): boolean {
    try {
      this.player.wear(name, on);
      return true;
    } catch {
      return false;
    }
  }

  stop(): void {
    this.direct = false;
    this.talking = false;
    this.player.stop();
    this.feel('calm');
  }

  /** Only her legs are busy, so she can still wave or talk on the way. */
  walk(way: -1 | 0 | 1): void {
    if (this.walking && !way) this.rest();
    this.walking = way !== 0;
    this.player.walk(way);
  }

  /** No pastimes while the user concentrates. */
  keepStill(on: boolean): void {
    this.still = on;
  }

  /** Once per frame, with the seconds since the last one. */
  update(delta: number): void {
    this.now += delta;
    if (this.talking) return;
    if (this.emotion !== 'calm' && this.now - this.quietSince > CALM_AFTER) this.feel('calm');
    if (this.player.busy()) return;
    this.direct = false;
    if (this.still || this.walking || this.now < this.nextPastime) return;
    const pick = this.oneOf(PASTIMES);
    if (pick) this.play(pick);
    this.nextPastime = this.pause();
  }

  private oneOf(names: readonly string[]): string | undefined {
    const known = names.filter((name) => this.player.abilities.animations.includes(name));
    return known[Math.floor(this.random() * known.length)];
  }

  private clicked(): boolean {
    return this.direct && this.player.busy();
  }

  private play(name: string): boolean {
    this.direct = false;
    this.rest();
    return this.player.play(name);
  }

  private rest(): void {
    this.nextPastime = Math.max(this.nextPastime, this.now + REST);
  }

  private feel(emotion: Cue['emotion']): void {
    this.emotion = emotion;
    this.quietSince = this.now;
    this.player.face(emotion);
  }

  private pause(): number {
    return this.now + PAUSE[0] + (PAUSE[1] - PAUSE[0]) * this.random();
  }
}
