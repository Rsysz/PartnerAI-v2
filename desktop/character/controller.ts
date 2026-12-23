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
  face(emotion: string): void;
  wear(name: string, on: boolean): void;
}

const GESTURES_FOR_A_FEELING: Partial<Record<Cue['emotion'], readonly string[]>> = {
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
const CALM_AFTER_S = 8;
const PASTIME_AFTER_A_GESTURE_S = 5;
const PAUSE_BETWEEN_PASTIMES_S = [18, 43] as const;

export class Controller {
  private emotion: Cue['emotion'] = 'calm';
  private answersAClick = false;
  private talking = false;
  private concentrating = false;
  private walking = false;
  private quietSince = 0;
  private nextPastime: number;
  private now = 0;

  constructor(
    private readonly player: Player,
    private readonly random: () => number = Math.random,
  ) {
    this.nextPastime = this.timeOfNextPastime();
  }

  begin(): void {
    if (!this.answeringAClick()) this.player.stop();
  }

  cue({emotion, animation, outfit}: Cue): void {
    const felt = emotion === this.emotion ? undefined : this.oneTheRigHas(GESTURES_FOR_A_FEELING[emotion] ?? []);
    this.feel(emotion);
    if (outfit) this.wear(outfit.name, outfit.on);
    const gesture = animation ?? felt;
    if (gesture && !this.answeringAClick()) this.play(gesture);
  }

  talk(on: boolean): void {
    if (this.talking && !on) {
      this.quietSince = this.now;
      this.delayPastime();
    }
    this.talking = on;
  }

  touch(x: number, y: number): string | null {
    const has = (piece: string) => this.player.abilities.outfits.includes(piece);
    const arms = 0.17 + Math.max(0, y - 0.26) / 2;
    const [piece, gesture] =
      y < 0.47 && Math.abs(x - 0.5) > arms ? ['', 'wave']
      : y < 0.18 ? ['accessories', 'tilt']
      : y < 0.39 && has('coat') ? ['coat', 'bounce']
      : y < 0.28 ? ['', 'bounce']
      : y < 0.39 ? ['', 'stretch']
      : y < 0.64 ? [has('skirt') ? 'skirt' : 'dress', 'dance']
      : ['shoes', 'jump'];
    if (has(piece)) this.wear(piece, !this.player.worn.includes(piece));
    if (!this.play(gesture)) return null;
    this.answersAClick = true;
    return gesture;
  }

  wear(name: string, on: boolean): boolean {
    try {
      this.player.wear(name, on);
      return true;
    } catch {
      return false;
    }
  }

  stop(): void {
    this.answersAClick = false;
    this.talking = false;
    this.player.stop();
    this.feel('calm');
  }

  walk(way: -1 | 0 | 1): void {
    if (this.walking && !way) this.delayPastime();
    this.walking = way !== 0;
    this.player.walk(way);
  }

  keepStill(on: boolean): void {
    this.concentrating = on;
  }

  update(delta: number): void {
    this.now += delta;
    if (this.talking) return;
    if (this.emotion !== 'calm' && this.now - this.quietSince > CALM_AFTER_S) this.feel('calm');
    if (this.player.busy()) return;
    this.answersAClick = false;
    if (this.concentrating || this.walking || this.now < this.nextPastime) return;
    const pick = this.oneTheRigHas(PASTIMES);
    if (pick) this.play(pick);
    this.nextPastime = this.timeOfNextPastime();
  }

  private oneTheRigHas(names: readonly string[]): string | undefined {
    const known = names.filter((name) => this.player.abilities.animations.includes(name));
    return known[Math.floor(this.random() * known.length)];
  }

  private answeringAClick(): boolean {
    return this.answersAClick && this.player.busy();
  }

  private play(name: string): boolean {
    this.answersAClick = false;
    this.delayPastime();
    return this.player.play(name);
  }

  private delayPastime(): void {
    this.nextPastime = Math.max(this.nextPastime, this.now + PASTIME_AFTER_A_GESTURE_S);
  }

  private feel(emotion: Cue['emotion']): void {
    this.emotion = emotion;
    this.quietSince = this.now;
    this.player.face(emotion);
  }

  private timeOfNextPastime(): number {
    const [shortest, longest] = PAUSE_BETWEEN_PASTIMES_S;
    return this.now + shortest + (longest - shortest) * this.random();
  }
}
