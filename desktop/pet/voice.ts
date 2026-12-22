/** Web Audio schedules the sound. The clock at the speakers tells us which words he hears. */
import type {Piece} from '../bridge';
import type {PlaybackStatus} from '../contracts';

const PATIENCE = 3;
const IDLE = 10;
const WINDOW = 1024 / 48000;
/** The clock of a device moves in steps. When it rests longer, there is no sound. */
const STEP = 0.2;

interface Sound {
  piece: Piece;
  source: AudioBufferSourceNode;
  samples: Float32Array;
  queued: number;
  start: number;
  end: number;
  started: boolean;
  deadline: number;
}

/** The view sent over IPC need not begin at an even address. */
function samplesOf({audio}: Piece): Float32Array<ArrayBuffer> {
  if (!audio.length || audio.length % 2) throw new Error('incomplete sample');
  const bytes = new DataView(audio.buffer, audio.byteOffset, audio.byteLength);
  const samples = new Float32Array(audio.length / 2);
  for (let i = 0; i < samples.length; i++) samples[i] = bytes.getInt16(i * 2, true) / 32768;
  return samples;
}

/** This piece's share of the mean square over the last 21 ms. */
function power(sound: Sound, heard: number): number {
  const {samples, piece: {rate}} = sound;
  const end = Math.floor((heard - sound.start) * rate);
  const count = Math.round(WINDOW * rate);
  let sum = 0;
  for (let i = Math.max(0, end - count); i < end && i < samples.length; i++) sum += samples[i]! ** 2;
  return sum / count;
}

export class Voice {
  private context: AudioContext | null = null;
  private readonly queue: Sound[] = [];
  private previous: Sound | undefined;
  private failed: string | null = null;
  private cancel: (() => void) | null = null;
  private level = 0;
  private lastHeard = -1;
  private moved = 0;

  constructor(
    private readonly parts: {
      create(): AudioContext;
      now(): number;
      after(seconds: number, then: () => void): () => void;
      played(piece: Piece, state: PlaybackStatus['state']): void;
    },
  ) {}

  play(piece: Piece): void {
    if (piece.turn_id === this.failed) return this.parts.played(piece, 'failed');
    let context: AudioContext, sound: Sound;
    try {
      context = this.context ??= this.parts.create();
      sound = this.schedule(context, piece);
    } catch {
      return this.fail(piece);
    }
    this.queue.push(sound);
    if (this.queue.length > 1) return;
    this.cancel?.();
    if (context.state !== 'running') void this.wake(context, sound);
    this.check(sound);
  }

  stop(): void {
    if (!this.queue.length) return;
    this.drop();
    this.rest();
  }

  /** From the start to the end of the caption, even if the device pauses. */
  get progress(): number {
    const sound = this.queue[0];
    if (!sound?.started) return 0;
    return Math.max(0, Math.min(1, (this.heard - sound.start) / (sound.end - sound.start)));
  }

  /** Once per drawing frame. */
  mouth(): number {
    if (!this.queue.length || this.context?.state !== 'running') return this.level = 0;
    const heard = this.heard, now = this.parts.now();
    if (heard !== this.lastHeard) this.moved = now;
    this.lastHeard = heard;
    const sound = this.queue.find(({start, end}) => start <= heard && heard < end);
    if (!sound || now - this.moved > STEP) return this.level = 0;
    const before = sound === this.queue[0] ? this.previous : this.queue[0];
    const rms = Math.sqrt(power(sound, heard) + (before ? power(before, heard) : 0));
    this.level += (Math.min(1, rms * 4) - this.level) * 0.35;
    return Math.min(1, Math.max(0, (this.level - 0.08) / 0.5));
  }

  private get heard(): number {
    return this.context!.currentTime - this.context!.outputLatency;
  }

  private schedule(context: AudioContext, piece: Piece): Sound {
    const samples = samplesOf(piece);
    const buffer = context.createBuffer(1, samples.length, piece.rate);
    buffer.copyToChannel(samples, 0);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    const queued = context.currentTime;
    const start = Math.max(queued, this.queue.at(-1)?.end ?? 0);
    source.start(start);
    const deadline = this.parts.now() + (start - queued) + context.outputLatency + PATIENCE;
    return {piece, source, samples, queued, start, end: start + buffer.duration, started: false, deadline};
  }

  private async wake(context: AudioContext, sound: Sound): Promise<void> {
    try {
      await context.resume();
    } catch {
      if (this.queue[0] === sound) this.fail();
    }
  }

  /** The browser's ended event can come before the headphones play the last word. */
  private check(sound: Sound): void {
    if (this.queue[0] !== sound) return;
    const now = this.parts.now(), heard = this.heard;
    if (!sound.started && heard >= sound.start && this.context!.currentTime > sound.queued) {
      sound.started = true;
      sound.deadline = now + (sound.end - heard) + PATIENCE;
      this.parts.played(sound.piece, 'started');
    }
    if (heard >= sound.end) {
      this.queue.shift();
      this.parts.played(sound.piece, 'finished');
      const next = this.queue[0];
      this.previous = next ? sound : undefined;
      return next ? this.check(next) : this.rest();
    }
    // Wall time keeps going when the audio clock stops.
    if (now >= sound.deadline) return this.fail();
    const left = (sound.started ? sound.end : sound.start) - heard;
    const wait = Math.min(sound.deadline - now, Math.max(0.01, left));
    this.cancel = this.parts.after(wait, () => this.check(sound));
  }

  private rest(): void {
    this.level = 0;
    const context = this.context!;
    this.cancel = this.parts.after(IDLE, () => {
      if (this.queue.length) return;
      void context.suspend().then(() => {
        // A new piece can arrive while the device is going to sleep.
        const next = this.queue[0];
        if (next && context === this.context && context.state === 'suspended') {
          void this.wake(context, next);
        }
      }, () => {});
    });
  }

  private drop(): Piece[] {
    this.cancel?.();
    this.level = 0;
    this.previous = undefined;
    return this.queue.splice(0).map(({source, piece}) => {
      source.stop();
      source.disconnect();
      return piece;
    });
  }

  private fail(extra?: Piece): void {
    const pieces = this.drop();
    if (extra) pieces.push(extra);
    this.failed = pieces[0]!.turn_id;
    // A fresh context on the next turn also gives a new device a chance.
    void this.context?.close().catch(() => {});
    this.context = null;
    for (const piece of pieces) this.parts.played(piece, 'failed');
  }
}
