import {expect, test} from 'vitest';
import {Utterance} from '../input/utterance';

const sound = (ms: number, level = 0) => new Float32Array(ms * 16).fill(level);

test('a quiet minute ends even with a loud start and a knock', () => {
  const it = new Utterance();
  expect(it.take(sound(300, 0.8))).toBeNull();
  expect(it.take(sound(5000))).toBeNull();
  expect(it.take(sound(200, 0.4))).toBeNull();
  expect(it.take(sound(54_499, 0.009))).toBeNull();
  expect(it.take(sound(1))).toBe('silence');
});

test('she hears a voice above a fan and leaves the long wait and the knock out', () => {
  const it = new Utterance();
  expect(it.take(sound(20_000, 0.05))).toBeNull();
  expect(it.take(sound(100, 0.5))).toBeNull();
  expect(it.take(sound(1000, 0.1))).toBeNull();
  it.take(sound(250, 0.2));
  const audio = it.take(sound(1000, 0.05)) as Uint8Array;
  expect(audio.byteLength).toBe((300 + 250 + 300) * 32);
});

test('short pauses count as part of a sentence, only loud steps count towards its minimum', () => {
  const it = new Utterance();
  it.take(sound(1000));
  it.take(sound(100, 0.5));
  expect(it.take(sound(950))).toBeNull();
  it.take(sound(150, -0.5));
  expect(it.take(sound(999))).toBeNull();
  const audio = it.take(sound(1)) as Uint8Array;
  expect(audio.byteLength).toBe((300 + 100 + 950 + 150 + 300) * 32);
  const view = new DataView(audio.buffer);
  expect(view.getInt16(300 * 32, true)).toBe(16384);
  expect(view.getInt16(1350 * 32, true)).toBe(-16384);
  expect(view.getInt16(1500 * 32, true)).toBe(0);
});

test('when he starts at once even the first samples survive the gain settling', () => {
  const it = new Utterance();
  const samples = sound(1550);
  samples[0] = 1.1;
  samples[1] = -1.1;
  samples.fill(0.5, 100 * 16, 550 * 16);
  // The worklet delivers 128 samples at a time.
  let audio;
  for (let at = 0; at < samples.length; at += 128) {
    audio = it.take(samples.subarray(at, at + 128));
  }
  expect(audio).toHaveLength(850 * 32);
  expect(audio?.slice(0, 4)).toEqual(new Uint8Array([255, 127, 0, 128]));
});

test('a sentence that goes on for a minute ends without waiting for a pause', () => {
  const it = new Utterance();
  for (let i = 0; i < 59; i++) {
    expect(it.take(sound(300))).toBeNull();
    expect(it.take(sound(700, 0.4))).toBeNull();
  }
  expect(it.take(sound(999, 0.4))).toBeNull();
  expect(it.take(sound(1, 0.4))).toHaveLength(60_000 * 32);
});
