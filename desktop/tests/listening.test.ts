import {afterEach, beforeEach, expect, test, vi} from 'vitest';
import type {Recording, Transcript} from '../contracts';
import {Listening} from '../input/listening';

beforeEach(() => { vi.useFakeTimers(); });
afterEach(() => { vi.useRealTimers(); });

function talk() {
  const microphone: boolean[] = [], said: string[] = [], told: string[] = [];
  const sent: Recording[] = [];
  let id = 0;
  const it = new Listening({
    now: Date.now,
    after: (ms, then) => {
      const timer = setTimeout(then, ms);
      return () => clearTimeout(timer);
    },
    newId: () => `r-${++id}`,
    listen: (on) => microphone.push(on),
    send: (recording) => sent.push(recording),
    say: (text) => said.push(text),
    tell: (text) => told.push(text),
    changed() {},
  });
  const hear = () => it.heard({type: 'heard', audio: new Uint8Array([1, 2]), problem: null});
  const words = (recording_id: string, text = '', problem: Transcript['problem'] = null) =>
    it.transcript({schema_version: 1, type: 'Transcript', recording_id, text, problem});
  return {it, microphone, sent, said, told, hear, words};
}

test('she waits for 400 quiet milliseconds even if another turn begins in the gap', () => {
  const {it, microphone, sent, hear} = talk();
  it.setBusy(true);
  it.start();
  expect([it.active, microphone]).toEqual([true, []]);
  it.setBusy(false);
  vi.advanceTimersByTime(399);
  it.setBusy(true);
  vi.advanceTimersByTime(1000);
  expect(microphone).toEqual([]);
  it.setBusy(false);
  vi.advanceTimersByTime(400);
  it.setBusy(true);
  hear(); // already on its way when she began
  expect([microphone, sent]).toEqual([[true, false], []]);
  it.setBusy(false);
  it.end();
  vi.advanceTimersByTime(400);
  expect(microphone).toEqual([true, false]);
});

test('only the outstanding transcript is said, once, even in the middle of her answer', () => {
  const {it, said, microphone, hear, words} = talk();
  it.start();
  hear();
  it.end();
  it.start();
  hear();
  it.setBusy(true);
  words('r-1', '上一回');
  words('unknown', '', 'unavailable');
  words('r-2', '等等');
  words('r-2', '重複');
  expect([said, microphone, it.active]).toEqual([['等等'], [true, true], true]);
});

test('a minute of noise ends the conversation, but never while he may be talking', () => {
  const {it, hear, words, told, said, microphone} = talk();
  it.start();
  for (let id = 1; id <= 2; id++) {
    vi.advanceTimersByTime(20_000);
    hear();
    words(`r-${id}`, '  ');
  }
  vi.advanceTimersByTime(25_000);
  expect(it.microphone).toBe(true);
  hear();
  words('r-3', '  ');
  expect([it.active, microphone, said, told]).toEqual([false, [true, true, true], [], []]);
});

test('a slow transcript can still be understood and her answer takes none of his next minute', () => {
  const {it, said, hear, words} = talk();
  it.start();
  hear();
  words('r-1');
  vi.advanceTimersByTime(50_000);
  hear();
  vi.advanceTimersByTime(20_000);
  words('r-2', '還在嗎');
  it.setBusy(true);
  vi.advanceTimersByTime(70_000);
  it.setBusy(false);
  vi.advanceTimersByTime(400);
  expect([said, it.microphone]).toEqual([['還在嗎'], true]);
  hear();
  vi.advanceTimersByTime(60_000);
  words('r-3');
  expect(it.active).toBe(false);
});

test('she asks him to repeat a failed sentence and switches to typing if listening is unavailable', () => {
  const {it, told, said, hear, words} = talk();
  it.start();
  hear();
  words('r-1', '', 'failed');
  expect([it.microphone, told.length]).toEqual([true, 1]);
  hear();
  words('r-2', '', 'unavailable');
  expect([it.active, said, told.length]).toEqual([false, [], 2]);
});

test.each(['silence', 'denied', 'missing', 'failed'] as const)('%s ends without sending audio', (problem) => {
  const {it, sent, told} = talk();
  it.start();
  it.heard({type: 'heard', audio: null, problem});
  expect([it.active, sent, told.length]).toEqual([false, [], problem === 'silence' ? 0 : 1]);
  if (problem === 'denied') expect(told[0]).toContain('設定 → 隱私權與安全性 → 麥克風');
});
