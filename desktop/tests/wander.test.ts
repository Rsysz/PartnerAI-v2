import {expect, test} from 'vitest';
import {Wander, type World} from '../shell/wander';

const MINUTE = 60_000;
const home = Object.freeze({x: 500, y: 800});
const box = {x: 540, y: 600, width: 400, height: 200};
const landing = {x: 600, y: 600};
const back = {type: 'leap', to: home};

function world(): World {
  return {
    home, foot: home, tall: 480, area: {x: 0, y: 0, width: 1000, height: 800}, front: null,
    enabled: true, busy: false, microphone: false, question: false, focus: false,
    dragging: false, touching: false, hidden: false, walking: false, leaping: false,
  };
}

test('she walks after one to three minutes and sometimes walks straight home', () => {
  const it = new Wander(0, () => 0), where = world();
  const left = {x: 400, y: 800};
  expect(it.next(MINUTE - 1, where)).toBeNull();
  expect(it.next(MINUTE, where)).toEqual({type: 'walk', to: left});
  where.foot = left;
  expect(it.next(2 * MINUTE, where)).toEqual({type: 'walk', to: home});

  const slow = new Wander(0, () => 0.999999);
  expect(slow.next(3 * MINUTE - 1, world())).toBeNull();
  expect(slow.next(3 * MINUTE, world())).toEqual({type: 'walk', to: {x: 880, y: 800}});
});

test('asked to walk, she goes at once and is not stopped by her own answer', () => {
  const it = new Wander(0, () => 0), where = world();
  where.busy = true;
  it.walkAbout();
  expect(it.next(100, where)).toEqual({type: 'walk', to: {x: 240, y: 800}});
  where.walking = true;
  expect(it.next(400, where)).toBeNull();
  where.dragging = true;
  expect(it.next(800, where)).toEqual({type: 'stop'});
  where.dragging = false;
  expect(it.next(900, where)).toEqual({type: 'stop'});
  where.walking = false;
  expect(it.next(1000, where)).toBeNull();
});

test.each([
  'busy', 'microphone', 'question', 'dragging', 'touching', 'focus', 'hidden',
] as const)('%s stops a walk and gives him twenty quiet seconds afterwards', (reason) => {
  const it = new Wander(0, () => 0), where = world();
  expect(it.next(2 * MINUTE, where)?.type).toBe('walk');
  where.foot = {x: 472, y: 800};
  where.walking = where[reason] = true;
  expect(it.next(2 * MINUTE + 700, where)).toEqual({type: 'stop'});
  where.walking = false;
  where.front = box;
  expect(it.next(10 * MINUTE, where)).toBeNull();
  where[reason] = false;
  expect(it.next(12 * MINUTE, where)).toBeNull();
  expect(it.next(12 * MINUTE + 19_999, where)).toBeNull();
  expect(it.next(12 * MINUTE + 20_000, where)).toEqual({type: 'leap', to: landing});
});

test('she lands at the nearest point, walks along the edge and goes home after the visit', () => {
  const it = new Wander(0, () => 0), where = world();
  where.front = box;
  expect(it.next(3 * MINUTE + 20_000, where)?.type).toBe('walk');
  where.foot = {x: 400, y: 800};
  expect(it.next(4 * MINUTE - 1, where)).toBeNull();
  expect(it.next(4 * MINUTE, where)).toEqual({type: 'leap', to: landing});
  where.leaping = true;
  expect(it.next(4 * MINUTE + 500, where)).toBeNull();
  where.leaping = false;
  where.foot = landing;
  const landed = 4 * MINUTE + 700;
  expect(it.next(landed, where)).toBeNull();
  expect(it.next(landed + 19_999, where)).toBeNull();
  const along = {x: 700, y: 600};
  expect(it.next(landed + 20_000, where)).toEqual({type: 'walk', to: along});
  where.foot = along;
  expect(it.next(landed + 3 * MINUTE, where)).toEqual(back);
  where.foot = home;
  expect(it.next(8 * MINUTE, where)?.type).toBe('walk');
  expect(it.next(landed + 7 * MINUTE, where)).toEqual({type: 'leap', to: landing});
});

test('a distant window cannot take her beyond reach, even on her own screen', () => {
  const it = new Wander(0, () => 0), where = world();
  where.home = where.foot = {x: 280, y: 800};
  where.front = {...box, x: 660, width: 300};
  expect(it.next(4 * MINUTE, where)?.type).toBe('walk');
  where.front = {...box, x: 630, width: 300};
  expect(it.next(8 * MINUTE, where)).toEqual({type: 'leap', to: {x: 690, y: 600}});
});

test('she leaves a vanishing ledge mid-step and can visit the new window later', () => {
  const it = new Wander(0, () => 0), where = world();
  where.front = box;
  expect(it.next(4 * MINUTE, where)).toEqual({type: 'leap', to: landing});
  where.foot = landing;
  expect(it.next(5 * MINUTE, where)?.type).toBe('walk');
  where.walking = true;
  where.foot = {x: 630, y: 600};
  where.front = {...box, x: 120, y: 650};
  expect(it.next(5 * MINUTE + 1000, where)).toEqual(back);
  where.walking = false;
  where.foot = home;
  expect(it.next(10 * MINUTE, where)).toEqual({type: 'leap', to: {x: 460, y: 650}});
});

test('only losing her footing brings her home in the middle of an answer', () => {
  for (const changed of [null, {...box, y: 605}, {...box, width: 395}, {...box, height: 195},
    {...box, x: 542, y: 603}]) {
    const it = new Wander(0, () => 0), where = world();
    where.front = box;
    expect(it.next(4 * MINUTE, where)).toEqual({type: 'leap', to: landing});
    where.foot = landing;
    where.busy = true;
    where.front = {...box, x: 542, y: 602};
    expect(it.next(8 * MINUTE, where)).toBeNull();
    where.front = changed;
    expect(it.next(8 * MINUTE + 1, where)).toEqual(back);
    expect(it.next(8 * MINUTE + 2, where)).toBeNull();
  }
});

test('he can pick her up from a ledge and put her down on another screen', () => {
  const it = new Wander(0, () => 0), where = world();
  where.front = box;
  expect(it.next(4 * MINUTE, where)).toEqual({type: 'leap', to: landing});
  where.foot = landing;
  where.dragging = true;
  expect(it.next(5 * MINUTE, where)).toBeNull();
  where.area = {...where.area, x: 1000};
  where.home = where.foot = {x: 1070, y: 750};
  where.dragging = false;
  expect(it.next(6 * MINUTE, where)).toBeNull();
  expect(it.next(10 * MINUTE, where)).toEqual({type: 'walk', to: {x: 1170, y: 750}});
  expect(where.home).toEqual({x: 1070, y: 750});
});

test('turning walks off brings her home from a walk or a window and keeps her there', () => {
  for (const front of [null, box]) {
    const it = new Wander(0, () => 0), where = world();
    where.front = front;
    expect(it.next(4 * MINUTE, where)?.type).toBe(front ? 'leap' : 'walk');
    where.walking = !front;
    where.foot = front ? landing : {x: 465, y: 800};
    where.enabled = false;
    expect(it.next(4 * MINUTE + 1000, where)).toEqual(back);
    where.walking = false;
    where.foot = home;
    expect(it.next(60 * MINUTE, where)).toBeNull();
    where.enabled = true;
    expect(it.next(70 * MINUTE, where)).not.toBeNull();
  }
});

test('after a whole day her steps still fit the screen, the ledge and the reach from home', () => {
  let seed = 123;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const it = new Wander(0, random), where = world();
  where.home = where.foot = Object.freeze({x: 790, y: 800});
  where.front = box;
  let walks = 0, visits = 0, along = 0, landed = 0;
  for (let now = 0; now < 24 * 60 * MINUTE; now += 250) {
    where.leaping = now < landed;
    const move = it.next(now, where);
    if (!move) continue;
    if (move.type === 'stop') throw new Error('nothing to stop');
    const {to} = move;
    expect(Math.abs(to.x - 790)).toBeLessThanOrEqual(420);
    expect(to.x).toBeGreaterThanOrEqual(50);
    expect(to.x).toBeLessThanOrEqual(950);
    if (move.type === 'walk') {
      const distance = Math.abs(to.x - where.foot.x);
      expect(distance).toBeGreaterThanOrEqual(60);
      expect(distance).toBeLessThanOrEqual(420);
      expect(to.y).toBe(where.foot.y);
      walks++;
      if (to.y === box.y) along++;
    } else {
      landed = now + 700;
      if (where.foot.y === box.y) expect(to).toEqual(where.home);
      else {
        expect(to.y).toBe(box.y);
        visits++;
      }
    }
    if (to.y === box.y) {
      expect(to.x).toBeGreaterThanOrEqual(600);
      expect(to.x).toBeLessThanOrEqual(880);
    }
    where.foot = to;
  }
  expect(Math.min(walks, visits, along)).toBeGreaterThan(50);
  expect(where.home).toEqual({x: 790, y: 800});
});
