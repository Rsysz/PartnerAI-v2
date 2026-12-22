import {expect, test, vi} from 'vitest';
import type {Piece} from '../bridge';
import {Voice} from '../pet/voice';

/** The device clock can stop while the clock on the wall goes on. */
class Output {
  currentTime = 0;
  outputLatency = 0;
  state: AudioContextState = 'running';
  sounds: {at: number; rate: number; samples: Float32Array; stopped: boolean}[] = [];

  async suspend() { this.state = 'suspended'; }
  async resume() { this.state = 'running'; }
  async close() { this.state = 'closed'; }

  createBuffer(channels: number, length: number, rate: number) {
    if (channels !== 1) throw new Error('expected mono');
    return {
      duration: length / rate, rate, samples: new Float32Array(length),
      copyToChannel(data: Float32Array) { this.samples.set(data); },
    };
  }

  createBufferSource() {
    const {sounds} = this;
    const source = {
      buffer: null as ReturnType<Output['createBuffer']> | null,
      connect() {}, disconnect() {},
      start(at: number) { sounds.push({at, ...source.buffer!, stopped: false}); },
      stop() { sounds.find((s) => s.samples === source.buffer!.samples)!.stopped = true; },
    };
    return source;
  }
}

function room() {
  const output = new Output();
  const create = vi.fn(() => output as unknown as AudioContext);
  const reports: string[] = [];
  let now = 0;
  const timers = new Set<{at: number; then(): void}>();
  const voice = new Voice({
    create, now: () => now,
    after(delay, then) {
      const timer = {at: now + delay, then};
      timers.add(timer);
      return () => timers.delete(timer);
    },
    played: ({turn_id, seq}, state) => reports.push(`${turn_id} ${seq} ${state}`),
  });
  const pass = (seconds: number, sound = seconds) => {
    now += seconds;
    output.currentTime += sound;
    for (const timer of [...timers]) {
      if (timer.at > now) continue;
      timers.delete(timer);
      timer.then();
    }
  };
  return {voice, create, output, reports, pass, timers};
}

function piece(seq: number, turn_id = 'a'): Piece {
  return {turn_id, seq, caption: '嗨', rate: 24000, audio: new Uint8Array(48000)};
}

test('even with headphones each word follows the last one exactly, without a drawing frame', () => {
  const {voice, output, reports, pass} = room();
  output.outputLatency = 0.125;
  const audio = new Uint8Array(48002).subarray(1, 48001);
  audio.set([0, 128, 0, 64, 1, 0]);
  voice.play({...piece(2), audio});
  pass(0.0625);
  expect(reports).toEqual([]);
  pass(0.0625);
  expect(reports).toEqual(['a 2 started']);
  voice.play({...piece(5), rate: 48000});
  expect(output.sounds.map(({at, rate}) => [at, rate])).toEqual([[0, 24000], [1, 48000]]);
  expect([...output.sounds[0]!.samples.slice(0, 3)]).toEqual([-1, 0.5, 1 / 32768]);
  pass(0.875);
  expect([reports, voice.progress]).toEqual([['a 2 started'], 0.875]);
  pass(0.125);
  expect(reports).toEqual(['a 2 started', 'a 2 finished', 'a 5 started']);
  pass(0.5);
  expect(reports).toEqual(['a 2 started', 'a 2 finished', 'a 5 started', 'a 5 finished']);
});

test('her mouth follows the last 21 ms at the headphones and closes when the sound ends', () => {
  const {voice, output, pass} = room();
  output.outputLatency = 0.125;
  const sound = piece(1);
  // Half a window at a quarter of full volume, ending at half a second.
  for (let i = 12000 - 256; i < 12000; i++) sound.audio[2 * i + 1] = 32;
  voice.play(sound);
  pass(0.5);
  expect(voice.mouth()).toBe(0);
  pass(0.125);
  expect(voice.mouth()).toBeCloseTo((Math.sqrt(0.5) * 0.35 - 0.08) / 0.5);
  pass(0.5);
  expect(voice.mouth()).toBe(0);
});

test('a change of caption does not cut the last syllable off at her lips', () => {
  const {voice, pass} = room();
  const sound = piece(1);
  sound.audio.fill(64, -1024);
  voice.play(sound);
  pass(0.5);
  voice.play(piece(2));
  pass(0.5);
  expect(voice.mouth()).toBeCloseTo((0.35 - 0.08) / 0.5);
});

test('an interruption cuts off both pieces and a late callback cannot touch the new turn', () => {
  const {voice, output, reports, pass, timers} = room();
  voice.play(piece(1));
  pass(0.5);
  voice.play(piece(2));
  const late = [...timers][0]!.then;
  voice.stop();
  expect(output.sounds.map((s) => s.stopped)).toEqual([true, true]);
  voice.play(piece(1, 'b'));
  pass(0.5);
  late();
  pass(5);
  expect(reports).toEqual(['a 1 started', 'b 1 started', 'b 1 finished']);
});

test('stopping while the device wakes silences even a late rejection', async () => {
  const {voice, output, reports, pass} = room();
  let reject!: () => void;
  output.state = 'suspended';
  output.resume = () => new Promise((_, fail) => { reject = fail; });
  voice.play(piece(1));
  voice.stop();
  output.state = 'running';
  voice.play(piece(1, 'b'));
  reject();
  await Promise.resolve();
  pass(1);
  expect(output.sounds.map((s) => s.stopped)).toEqual([true, false]);
  expect(reports).toEqual(['b 1 started', 'b 1 finished']);
});

test('a context that never wakes fails in three seconds and the next turn tries again', () => {
  const {voice, output, reports, pass, create} = room();
  output.state = 'suspended';
  output.resume = () => new Promise(() => {});
  voice.play(piece(1));
  pass(2.9, 0);
  expect(reports).toEqual([]);
  pass(0.1, 0);
  expect(reports).toEqual(['a 1 failed']);
  voice.play(piece(2));
  expect(output.sounds.map((s) => s.stopped)).toEqual([true]);
  const fresh = new Output();
  create.mockReturnValue(fresh as unknown as AudioContext);
  voice.play(piece(1, 'b'));
  fresh.currentTime = 1;
  pass(1);
  expect(reports).toEqual(['a 1 failed', 'a 2 failed', 'b 1 started', 'b 1 finished']);
});

test('an unplugged device fails the unfinished piece and its neighbour once', () => {
  const {voice, output, reports, pass} = room();
  const sound = piece(1);
  sound.audio.fill(64);
  voice.play(sound);
  pass(0.5);
  const open = voice.mouth();
  expect(open).toBeGreaterThan(0);
  pass(0.05, 0);
  expect(voice.mouth()).toBeGreaterThan(open); // the clock only moves in steps
  voice.play(piece(2));
  pass(3.2, 0);
  expect(voice.mouth()).toBe(0);
  expect(reports).toEqual(['a 1 started']);
  pass(0.25, 0);
  expect(reports).toEqual(['a 1 started', 'a 1 failed', 'a 2 failed']);
  expect(output.sounds.every((s) => s.stopped)).toBe(true);
  pass(20);
  expect(reports).toHaveLength(3);
});

test('a broken device cannot leave Python waiting even for the first word', () => {
  const {voice, create, reports} = room();
  create.mockImplementation(() => { throw new Error('no output'); });
  voice.play(piece(1));
  voice.play(piece(2));
  expect(reports).toEqual(['a 1 failed', 'a 2 failed']);
  expect(create).toHaveBeenCalledOnce();
});

test('a rejected resume fails once without waiting for the timeout', async () => {
  const {voice, output, reports, pass} = room();
  output.state = 'suspended';
  output.resume = () => Promise.reject(new Error('unavailable'));
  voice.play(piece(1));
  await Promise.resolve();
  expect(reports).toEqual(['a 1 failed']);
  pass(5);
  expect(reports).toHaveLength(1);
});

test('the stream opens on demand, sleeps after ten quiet seconds and wakes for the next word', () => {
  const {voice, output, create, pass, reports} = room();
  expect(create).not.toHaveBeenCalled();
  voice.play(piece(1));
  pass(1);
  pass(9.5);
  expect(output.state).toBe('running');
  voice.play(piece(2));
  pass(0.5);
  expect(output.state).toBe('running');
  voice.stop();
  pass(10);
  expect(output.state).toBe('suspended');
  voice.play(piece(3, 'b'));
  pass(0.5);
  expect([output.state, reports.at(-1)]).toEqual(['running', 'b 3 started']);
  expect(create).toHaveBeenCalledOnce();
});

test('a word arriving just as the stream goes to sleep still wakes it', async () => {
  const {voice, output, reports, pass} = room();
  let sleep!: () => void;
  output.suspend = () => new Promise((done) => {
    sleep = () => {
      output.state = 'suspended';
      done();
    };
  });
  voice.play(piece(1));
  pass(1);
  pass(10);
  voice.play(piece(2));
  sleep();
  await Promise.resolve();
  expect(output.state).toBe('running');
  pass(1);
  expect(reports).toEqual(['a 1 started', 'a 1 finished', 'a 2 started', 'a 2 finished']);
});
