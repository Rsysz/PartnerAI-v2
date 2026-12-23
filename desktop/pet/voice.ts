import type {Piece} from '../bridge';
import type {PlaybackStatus} from '../contracts';

const LATE_BY_S = 3;
const SLEEP_AFTER_S = 10;
const LOUDNESS_WINDOW_S = 1024 / 48000;
const CLOCK_STEP_S = 0.2;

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

function samplesOf({audio}: Piece): Float32Array<ArrayBuffer> {
  if (!audio.length || audio.length % 2) throw new Error('incomplete sample');
  const bytes = new DataView(audio.buffer, audio.byteOffset, audio.byteLength);
  const samples = new Float32Array(audio.length / 2);
  for (let i = 0; i < samples.length; i++) samples[i] = bytes.getInt16(i * 2, true) / 32768;
  return samples;
}

function meanSquareAt(sound: Sound, heard: number): number {
  const {samples, piece: {rate}} = sound;
  const end = Math.floor((heard - sound.start) * rate);
  const count = Math.round(LOUDNESS_WINDOW_S * rate);
  let sum = 0;
  for (let i = Math.max(0, end - count); i < end && i < samples.length; i++) sum += samples[i]! ** 2;
  return sum / count;
}

export class Voice {
  private context: AudioContext | null = null;
  private readonly queue: Sound[] = [];
  private previous: Sound | undefined;
  private failedTurn: string | null = null;
  private cancel: (() => void) | null = null;
  private level = 0;
  private lastHeard = -1;
  private clockMovedAt = 0;

  constructor(
    private readonly parts: {
      create(): AudioContext;
      now(): number;
      after(seconds: number, then: () => void): () => void;
      played(piece: Piece, state: PlaybackStatus['state']): void;
    },
  ) {}

  play(piece: Piece): void {
    if (piece.turn_id === this.failedTurn) return this.parts.played(piece, 'failed');
    let context: AudioContext, sound: Sound;
    try {
      context = this.context ??= this.parts.create();
      sound = this.schedule(context, piece);
    } catch {
      return this.giveUpTurn(piece);
    }
    this.queue.push(sound);
    if (this.queue.length > 1) return;
    this.cancel?.();
    if (context.state !== 'running') void this.wake(context, sound);
    this.check(sound);
  }

  stop(): void {
    if (!this.queue.length) return;
    this.dropQueue();
    this.sleepWhenIdle();
  }

  get progress(): number {
    const sound = this.queue[0];
    if (!sound?.started) return 0;
    return Math.max(0, Math.min(1, (this.timeAtTheSpeakers - sound.start) / (sound.end - sound.start)));
  }

  mouth(): number {
    if (!this.queue.length || this.context?.state !== 'running') return this.level = 0;
    const heard = this.timeAtTheSpeakers, now = this.parts.now();
    if (heard !== this.lastHeard) this.clockMovedAt = now;
    this.lastHeard = heard;
    const sound = this.queue.find(({start, end}) => start <= heard && heard < end);
    if (!sound || now - this.clockMovedAt > CLOCK_STEP_S) return this.level = 0;
    const before = sound === this.queue[0] ? this.previous : this.queue[0];
    const rms = Math.sqrt(meanSquareAt(sound, heard) + (before ? meanSquareAt(before, heard) : 0));
    this.level += (Math.min(1, rms * 4) - this.level) * 0.35;
    return Math.min(1, Math.max(0, (this.level - 0.08) / 0.5));
  }

  private get timeAtTheSpeakers(): number {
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
    const deadline = this.parts.now() + (start - queued) + context.outputLatency + LATE_BY_S;
    return {piece, source, samples, queued, start, end: start + buffer.duration, started: false, deadline};
  }

  private async wake(context: AudioContext, sound: Sound): Promise<void> {
    try {
      await context.resume();
    } catch {
      if (this.queue[0] === sound) this.giveUpTurn();
    }
  }

  private check(sound: Sound): void {
    if (this.queue[0] !== sound) return;
    const now = this.parts.now(), heard = this.timeAtTheSpeakers;
    if (!sound.started && heard >= sound.start && this.context!.currentTime > sound.queued) {
      sound.started = true;
      sound.deadline = now + (sound.end - heard) + LATE_BY_S;
      this.parts.played(sound.piece, 'started');
    }
    if (heard >= sound.end) {
      this.queue.shift();
      this.parts.played(sound.piece, 'finished');
      const next = this.queue[0];
      this.previous = next ? sound : undefined;
      return next ? this.check(next) : this.sleepWhenIdle();
    }
    if (now >= sound.deadline) return this.giveUpTurn();
    const left = (sound.started ? sound.end : sound.start) - heard;
    const wait = Math.min(sound.deadline - now, Math.max(0.01, left));
    this.cancel = this.parts.after(wait, () => this.check(sound));
  }

  private sleepWhenIdle(): void {
    this.level = 0;
    const context = this.context!;
    this.cancel = this.parts.after(SLEEP_AFTER_S, () => {
      if (this.queue.length) return;
      void context.suspend().then(() => {
        const next = this.queue[0];
        if (next && context === this.context && context.state === 'suspended') {
          void this.wake(context, next);
        }
      }, () => {});
    });
  }

  private dropQueue(): Piece[] {
    this.cancel?.();
    this.level = 0;
    this.previous = undefined;
    return this.queue.splice(0).map(({source, piece}) => {
      source.stop();
      source.disconnect();
      return piece;
    });
  }

  private giveUpTurn(extra?: Piece): void {
    const pieces = this.dropQueue();
    if (extra) pieces.push(extra);
    this.failedTurn = pieces[0]!.turn_id;
    void this.context?.close().catch(() => {});
    this.context = null;
    for (const piece of pieces) this.parts.played(piece, 'failed');
  }
}
