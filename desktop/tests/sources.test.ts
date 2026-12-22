import {expect, test, vi} from 'vitest';
import type {Source} from '../contracts';
import {Questions, type Question} from '../input/questions';
import {Sources} from '../input/sources';

const BUILD: Source = {source_id: 'window:7:0', kind: 'window', label: 'build'};
const SCREEN: Source = {source_id: 'screen:1', kind: 'screen', label: '螢幕 1'};
const ACTIVITY: Source = {source_id: 'activity', kind: 'activity', label: '程式'};

function eyes(picture: () => Promise<string | null> = async () => 'QUJD') {
  const state = {paused: false};
  const capture = vi.fn((_source: Source) => picture());
  const changed = vi.fn();
  const it = new Sources({paused: () => state.paused, capture, changed});
  const look = async (source_id: string, capture = true) => {
    const {image, problem} = await it.sample({schema_version: 1, type: 'SampleRequest', observation_id: 'o-1', source_id, capture});
    return image ?? problem ?? 'fine';
  };
  return {it, state, capture, changed, look};
}

test('only the granted source is read', async () => {
  const {it, capture, look} = eyes();
  it.grant(BUILD);
  expect(await look('window:7:0')).toBe('QUJD');
  expect(capture.mock.calls).toEqual([[BUILD]]);
  expect(await look('window:8:0')).toBe('not_granted');
  it.revoke('window:7:0');
  expect(await look('window:7:0')).toBe('not_granted');
  expect(capture).toHaveBeenCalledTimes(1);
});

test('a pause reads nothing, and program names never become a picture', async () => {
  const {it, state, capture, look} = eyes();
  it.grant(SCREEN);
  it.grant(ACTIVITY);
  expect([await look('activity', false), await look('activity')]).toEqual(['fine', 'failed']);
  state.paused = true;
  expect([await look('screen:1'), await look('activity', false)]).toEqual(['paused', 'paused']);
  expect(capture).not.toHaveBeenCalled();
});

test.each([
  ['taken back', (e: ReturnType<typeof eyes>) => e.it.revoke('screen:1'), 'not_granted'],
  ['paused', (e: ReturnType<typeof eyes>) => (e.state.paused = true), 'paused'],
])('a picture that was %s meanwhile is dropped', async (_, change, problem) => {
  let done = (_: string) => {};
  const all = eyes(() => new Promise((resolve) => (done = resolve)));
  all.it.grant(SCREEN);
  const answer = all.look('screen:1');
  change(all);
  done('QUJD');
  expect(await answer).toBe(problem);
});

test('a closed window loses its grant, a missing screen does not', async () => {
  const {it, look, changed} = eyes(async () => null);
  it.grant(BUILD);
  it.grant(SCREEN);
  expect([await look('window:7:0'), await look('screen:1')]).toEqual(['closed', 'closed']);
  expect(it.list).toEqual([SCREEN]);
  expect(changed).toHaveBeenCalledTimes(3);
});

test('a broken capture is reported, not replaced', async () => {
  const {it, look} = eyes(() => Promise.reject(new Error('driver')));
  it.grant(SCREEN);
  expect(await look('screen:1')).toBe('failed');
});

function prompt() {
  const shown: (Question | null)[] = [];
  const answer = vi.fn();
  const it = new Questions({show: (question) => shown.push(question), answer});
  const ask = (approval_id: string, action = 'game.play', asked_by: 'pc' | 'muse' = 'pc') =>
    it.ask({schema_version: 1, type: 'ApprovalRequest', approval_id, asked_by, action, target: `做 ${approval_id}`, digest: approval_id.padEnd(64, '0'), expires_at: '2026-12-22T10:00:00Z'});
  return {it, shown, answer, ask, ids: () => shown.map((question) => question?.id ?? null)};
}

test('one question at a time, and the answer names exactly what was shown', () => {
  const {it, shown, answer, ask, ids} = prompt();
  ask('a1', 'memory.share');
  ask('a2', 'game.play', 'muse');
  expect(shown[0]).toMatchObject({title: '這件事可以告訴 MUSE 嗎？', text: '做 a1', no: '只留在這台電腦'});
  it.reply('a2', true); // not on the screen yet
  expect(answer).not.toHaveBeenCalled();
  it.reply('a1', false);
  expect(answer).toHaveBeenCalledWith({schema_version: 1, type: 'ApprovalAnswer', approval_id: 'a1', digest: 'a1'.padEnd(64, '0'), approved: false});
  expect(shown[1]?.title).toBe('MUSE 那邊想請我做一件事。可以做這件事嗎？');
  it.reply('a1', true); // the same button twice
  expect([answer.mock.calls.length, ids()]).toEqual([1, ['a1', 'a2']]);
});

test('a question leaves when it was answered elsewhere or Python is gone', () => {
  const {it, answer, ask, ids} = prompt();
  ask('a1');
  ask('a2');
  ask('a3');
  it.closed('a2');
  it.closed('a1');
  it.clear();
  it.reply('a3', true);
  expect(ids()).toEqual(['a1', 'a3', null]);
  expect(answer).not.toHaveBeenCalled();
});
