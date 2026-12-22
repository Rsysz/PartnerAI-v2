import {expect, test} from 'vitest';
import {Reading} from '../pet/reading';

const long = '一二三四五六七八九十'.repeat(4);

test('without sound she talks while the words are fresh, and a note never moves her mouth', () => {
  const it = new Reading();
  it.say({text: '嗨', final: false, caption: null}, 0);
  it.note('先等等', 5);
  expect([it.text, it.talking(5)]).toEqual(['嗨', true]);
  expect(it.mouth(5, 0)).toBeGreaterThan(0);
  it.say({text: '嗨，回來啦', final: true, caption: null}, 6);
  expect([it.visible(8.9), it.visible(9), it.mouth(9, 0)]).toEqual([true, false, 0]);
  it.note('好了', 9);
  expect([it.text, it.visible(10), it.talking(10), it.mouth(10, 0)]).toEqual(['好了', true, false, 0]);
});

test('the part already read while she wrote counts towards a long reply', () => {
  const it = new Reading();
  it.say({text: long.slice(0, 10), final: false, caption: null}, 0);
  it.say({text: long, final: true, caption: null}, 4);
  expect(it.scrolled(4.4, 0)).toBeCloseTo(0.5);
  expect([it.visible(8), it.visible(8.9)]).toEqual([true, false]);
});

test('even an empty caption reserves her turn, and growing words wait quietly for sound', () => {
  const it = new Reading();
  it.say({text: '*笑*', final: false, caption: ''}, 0);
  it.note('等等', 1);
  expect([it.visible(1), it.talking(1)]).toEqual([false, true]);
  it.say({text: '*笑* 嗨', final: false, caption: '嗨'}, 2);
  it.say({text: '*笑* 嗨，回來啦。過來坐。', final: true, caption: '嗨，回來啦。'}, 3);
  it.note('等等', 20);
  expect([it.text, it.visible(20), it.mouth(20, 0), it.scrolled(20, 0)])
    .toEqual(['嗨，回來啦。', true, 0, 0]);
  it.begin();
  expect([it.visible(21), it.talking(21)]).toEqual([false, false]);
});

test('the bubble follows each sound through later replies, then gives him time to read', () => {
  const it = new Reading();
  it.say({text: '嗨', final: false, caption: '嗨'}, 1);
  it.played('嗨', 'started', 2);
  it.played('嗨', 'finished', 3);
  it.played(long, 'started', 3);
  it.say({text: '嗨' + long, final: true, caption: '嗨'}, 4);
  it.note('有提醒', 7);
  expect([it.text, it.visible(12), it.mouth(12, 0.6), it.scrolled(12, 0.75)])
    .toEqual([long, true, 0.6, 0.75]);
  it.played(long, 'finished', 14);
  expect([it.scrolled(14, 0), it.talking(14), it.mouth(14, 0)]).toEqual([1, false, 0]);
  expect([it.visible(15.4), it.visible(15.5)]).toEqual([true, false]);
});

test('even a short last word stays for three seconds in all', () => {
  const it = new Reading();
  it.say({text: '嗯', final: true, caption: '嗯'}, 0);
  it.played('嗯', 'started', 4);
  it.played('嗯', 'finished', 4.5);
  expect([it.visible(6.9), it.visible(7)]).toEqual([true, false]);
});

test.each(['turned off', 'failed'])('when sound is %s the full reply gets its own reading time', (why) => {
  const it = new Reading();
  it.say({text: long, final: true, caption: '一二'}, 1);
  it.played('一二', 'started', 3);
  if (why === 'failed') it.played('一二', 'failed', 20);
  else it.say({text: long, final: true, caption: null}, 20);
  expect([it.text, it.scrolled(20, 0.9), it.talking(28), it.visible(29)])
    .toEqual([long, 0, true, false]);
  expect(it.mouth(20, 0)).toBeGreaterThan(0);
});

test('a reply already on its way cannot put her back to waiting for a broken voice', () => {
  const it = new Reading();
  it.say({text: '今天好冷', final: false, caption: '今天'}, 1);
  it.played('今天', 'failed', 2);
  it.say({text: '今天好冷喔', final: true, caption: '今天'}, 3);
  expect([it.text, it.visible(7)]).toEqual(['今天好冷喔', false]);
  it.begin();
  it.say({text: '明天呢', final: true, caption: '明天'}, 8);
  expect(it.text).toBe('明天');
});
