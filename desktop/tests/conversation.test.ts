import {expect, test} from 'vitest';
import {Conversation, type Line} from '../input/conversation';

function talk() {
  let id = 0;
  const shown: Line[] = [];
  const it = new Conversation({
    newId: () => `t-${++id}`, now: () => 1000 + id, show: (line) => shown.push({...line}),
  });
  const reply = (turn_id: string, seq: number, text: string, final = false) =>
    it.receive({schema_version: 1, type: 'Reply', turn_id, seq, text, final, caption: null});
  const cue = (turn_id: string, seq: number) =>
    it.receive({schema_version: 1, type: 'CharacterCue', turn_id, seq, intent: 'reply', emotion: 'calm', animation: null, outfit: null});
  const voice = (turn_id: string, seq: number) =>
    it.receive({schema_version: 1, type: 'AudioChunk', turn_id, seq, audio: 'AAA=', rate: 48000, caption: '嗨'});
  const opened = (turn_id: string) =>
    it.receive({schema_version: 1, type: 'TurnOpened', turn_id, source: 'remark'});
  return {it, shown, reply, cue, voice, opened, texts: () => it.lines.map((line) => `${line.who}: ${line.text}`)};
}

test('a growing answer stays one line', () => {
  const {it, reply, cue, texts} = talk();
  expect(it.say('  嗨 ')).toMatchObject({type: 'UserInput', turn_id: 't-1', text: '嗨', spoken: false});
  expect([cue('t-1', 0), reply('t-1', 1, '嗨'), it.busy]).toEqual([true, true, true]);
  expect([reply('t-1', 2, '嗨，回來啦', true), it.busy]).toEqual([true, false]);
  expect(texts()).toEqual(['me: 嗨', 'her: 嗨，回來啦']);
  expect(it.say('   ')).toBeNull();
});

test('a picture can go on its own and stays with his sentence', () => {
  const {it, reply, shown} = talk();
  expect(it.say('  ', false, 'QUJD')).toMatchObject({text: '看看這張圖', image: 'QUJD'});
  reply('t-1', 0, '好可愛', true);
  expect(it.say('真的')).toMatchObject({text: '真的', image: null});
  expect(shown.map(({text, image}) => [text, image])).toEqual([
    ['看看這張圖', 'QUJD'], ['好可愛', undefined], ['真的', undefined],
  ]);
});

test('only the newest five pictures stay, even in a window that was open all along', () => {
  const {it, shown, reply} = talk();
  for (let i = 1; i <= 6; i++) {
    it.say(`第 ${i} 張`, false, `picture${i}`);
    reply(`t-${i}`, 0, '嗯', true);
  }
  const open = new Map(shown.map((line) => [line.id, line]));
  expect([...open.values()]).toEqual(it.lines);
  expect(it.lines.filter((line) => line.who === 'me').map((line) => line.image)).toEqual([
    undefined, 'picture2', 'picture3', 'picture4', 'picture5', 'picture6',
  ]);
  expect(it.lines[0]?.text).toBe('第 1 張');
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

test('the chat begins with what was said before the start, once', () => {
  const {it, texts} = talk();
  it.say('你醒了嗎');
  const said = [{role: 'user', text: '晚安', at: '2026-12-22T15:00:00Z'},
    {role: 'assistant', text: '嗯，晚安。', at: '2026-12-22T15:00:04Z'}] as const;
  expect(it.earlier(said)).toBe(true);
  expect(texts()).toEqual(['me: 晚安', 'her: 嗯，晚安。', 'me: 你醒了嗎']);
  expect(it.lines[0]!.at).toBe(Date.parse('2026-12-22T15:00:00Z'));
  expect([it.earlier(said), it.lines.length]).toEqual([false, 3]);
});

test('stopping cancels once and silences the rest', () => {
  const {it, reply} = talk();
  it.say('說個故事');
  reply('t-1', 0, '從前');
  expect(it.stop()).toEqual({schema_version: 1, type: 'Cancel', turn_id: 't-1'});
  expect([it.stop(), reply('t-1', 1, '從前有')]).toEqual([null, false]);
});

test('voice shares the numbering of the words and can be stopped after the last line', () => {
  const {it, cue, reply, voice, texts} = talk();
  it.say('嗨');
  cue('t-1', 0);
  reply('t-1', 1, '嗨');
  expect([voice('t-1', 1), voice('t-1', 2), voice('t-1', 2)]).toEqual([false, true, false]);
  expect([reply('t-1', 2, '晚了'), cue('t-1', 1)]).toEqual([false, false]);
  reply('t-1', 3, '嗨，回來啦', true);
  expect([it.busy, voice('t-1', 4)]).toEqual([false, true]);
  expect(it.stop()).toEqual({schema_version: 1, type: 'Cancel', turn_id: 't-1'});
  expect([voice('t-1', 5), it.stop()]).toEqual([false, null]);
  expect(texts()).toEqual(['me: 嗨', 'her: 嗨，回來啦']);
});

test('an answer to a click stays out of the chat, including its first words', () => {
  const {it, reply, voice, shown} = talk();
  it.receive({schema_version: 1, type: 'TurnOpened', turn_id: 'n', source: 'touch'});
  expect(reply('n', 0, '嗯')).toBe(true);
  expect(voice('n', 1)).toBe(true);
  expect(reply('n', 2, '嗯？', true)).toBe(true);
  expect([it.busy, shown, it.lines]).toEqual([false, [], []]);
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
