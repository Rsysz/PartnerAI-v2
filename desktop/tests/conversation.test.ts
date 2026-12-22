import {expect, test} from 'vitest';
import {Conversation, type Line} from '../input/conversation';

function talk() {
  let id = 0;
  const shown: Line[] = [];
  const it = new Conversation({newId: () => `t-${++id}`, now: () => 1000 + id, show: (line) => shown.push(line)});
  const reply = (turn_id: string, seq: number, text: string, final = false) =>
    it.receive({schema_version: 1, type: 'Reply', turn_id, seq, text, final, caption: null});
  const cue = (turn_id: string, seq: number) =>
    it.receive({schema_version: 1, type: 'CharacterCue', turn_id, seq, intent: 'reply', emotion: 'calm', animation: null, outfit: null});
  const opened = (turn_id: string) =>
    it.receive({schema_version: 1, type: 'TurnOpened', turn_id, source: 'remark'});
  return {it, shown, reply, cue, opened, texts: () => it.lines.map((line) => `${line.who}: ${line.text}`)};
}

test('a growing answer stays one line', () => {
  const {it, reply, cue, texts} = talk();
  expect(it.say('  嗨 ')).toMatchObject({type: 'UserInput', turn_id: 't-1', text: '嗨', spoken: false});
  expect([cue('t-1', 0), reply('t-1', 1, '嗨'), it.busy]).toEqual([true, true, true]);
  expect([reply('t-1', 2, '嗨，回來啦', true), it.busy]).toEqual([true, false]);
  expect(texts()).toEqual(['me: 嗨', 'her: 嗨，回來啦']);
  expect(it.say('   ')).toBeNull();
});

test('late, doubled and unknown messages are dropped', () => {
  const {it, reply, cue, texts} = talk();
  it.say('一');
  expect(cue('t-1', 0)).toBe(true);
  expect(cue('t-1', 0)).toBe(false);
  it.say('二');
  expect([reply('t-1', 5, '太晚了', true), reply('t-9', 0, '誰')]).toEqual([false, false]);
  expect(texts()).toEqual(['me: 一', 'me: 二']);
});

test('stopping cancels once and silences the rest', () => {
  const {it, reply} = talk();
  it.say('說個故事');
  reply('t-1', 0, '從前');
  expect(it.stop()).toEqual({schema_version: 1, type: 'Cancel', turn_id: 't-1'});
  expect([it.stop(), reply('t-1', 1, '從前有')]).toEqual([null, false]);
});

test('the agent may open a turn, but not while the user waits', () => {
  const {it, reply, opened} = talk();
  expect(opened('n-1')).toBe(true);
  expect(reply('n-1', 0, '跑完了')).toBe(true);
  it.say('嗨');
  expect([opened('n-2'), reply('n-2', 0, '對了')]).toEqual([false, false]);
  reply('t-1', 0, '嗨', true);
  expect(opened('n-3')).toBe(true);
});

test('after a crash only the open question goes on, numbered from the start', () => {
  const {it, reply, opened} = talk();
  it.say('嗨');
  reply('t-1', 6, '嗯');
  it.restarted();
  expect([reply('t-1', 0, '嗨', true), it.busy]).toEqual([true, false]);
  opened('n-1');
  it.restarted();
  expect([reply('n-1', 0, '對了'), it.busy]).toEqual([false, false]);
});

test('only the last 200 lines stay', () => {
  const {it} = talk();
  for (let i = 0; i < 205; i++) it.note(`${i}`);
  expect([it.lines.length, it.lines[0]?.text]).toEqual([200, '5']);
});
