import {createHash} from 'node:crypto';
import {mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import type {Session, WebContents} from 'electron';
import {afterEach, beforeEach, describe, expect, test, vi} from 'vitest';
import {HEIGHTS_PER_S, START_OR_STOP_S} from '../character/walking';
import type {Desk} from '../desk';
import {callAfterEachSwitch, published, read} from '../shell/library';
import {menu, type Shell} from '../shell/menu';
import {permissions} from '../shell/permissions';
import {
  boundsAt, goalWhenStopping, halfBehindNearestEdge, onScreen, pointOfLeap, pointOfWalk, standableEdge,
} from '../shell/place';
import {restore, Store} from '../shell/store';

let folder: string;
beforeEach(() => {
  folder = mkdtempSync(join(tmpdir(), 'partnerai-'));
});
afterEach(() => rmSync(folder, {recursive: true, force: true}));

test('only her page can ask for the microphone alone, and only during a recording', () => {
  const checks = vi.fn<Session['setPermissionCheckHandler']>();
  const requests = vi.fn<Session['setPermissionRequestHandler']>();
  const session = {setPermissionCheckHandler: checks, setPermissionRequestHandler: requests};
  const page = {session} as unknown as WebContents, chat = {} as WebContents;
  let looking = false, microphone = false;
  permissions(page, () => looking, () => microphone);
  const check = checks.mock.calls[0]![0]!, request = requests.mock.calls[0]![0]!;
  const frame = {isMainFrame: true, requestingUrl: 'file:///pet.html'};
  const ask = (from: WebContents, permission: Parameters<typeof request>[1],
    mediaTypes?: ('audio' | 'video')[], isMainFrame = true) => {
    const answer = vi.fn();
    request(from, permission, answer, {...frame, isMainFrame, mediaTypes});
    return answer.mock.calls[0]![0];
  };
  const allowed = () => check(page, 'media', '', {...frame, mediaType: 'audio'});
  expect([allowed(), ask(page, 'media', ['audio'])]).toEqual([false, false]);
  microphone = true;
  expect([allowed(), ask(page, 'media', ['audio'])]).toEqual([true, true]);
  expect(check(page, 'media', '', {...frame, mediaType: 'video'})).toBe(false);
  expect(ask(page, 'media', ['audio'], false)).toBe(false);
  expect(ask(page, 'media', ['audio', 'video'])).toBe(false);
  expect(ask(page, 'media', ['video'])).toBe(false);
  expect(ask(page, 'media', [])).toBe(false);
  expect(ask(page, 'media')).toBe(false);
  expect(ask(page, 'notifications')).toBe(false);
  expect(ask(chat, 'media', ['audio'])).toBe(false);
  expect(ask(page, 'display-capture')).toBe(false);
  microphone = false;
  looking = true;
  expect(ask(page, 'display-capture')).toBe(true);
  expect(ask(chat, 'display-capture')).toBe(false);
  expect(ask(page, 'media', ['audio'])).toBe(false);
});

describe('places', () => {
  const left = {x: 0, y: 0, width: 1000, height: 800};
  const right = {x: 1000, y: 0, width: 1000, height: 800};
  const size = {width: 300, height: 500};

  test('a new size keeps the feet where they are', () => {
    const foot = {x: 500, y: 800};
    expect(boundsAt(foot, size)).toEqual({x: 350, y: 300, width: 300, height: 500});
    expect(boundsAt(foot, {width: 600, height: 200})).toEqual({x: 200, y: 600, width: 600, height: 200});
  });

  test('she stays reachable on the screen', () => {
    expect(onScreen({x: -80, y: 2000}, left, size)).toEqual({x: 50, y: 800});
    expect(onScreen({x: 400, y: 100}, left, size)).toEqual({x: 400, y: 500});
    expect(onScreen({x: 400, y: 100}, left, {width: 900, height: 3000}).y).toBe(800);
  });

  test('she steps behind the nearest free edge, never onto the next screen', () => {
    expect(halfBehindNearestEdge({x: 900, y: 800}, left, [left])).toEqual({x: 1000, y: 800});
    expect(halfBehindNearestEdge({x: 900, y: 800}, left, [left, right])).toEqual({x: 0, y: 800});
    const middle = {x: 1000, y: 0, width: 500, height: 800};
    const last = {x: 1500, y: 0, width: 500, height: 800};
    expect(halfBehindNearestEdge({x: 1200, y: 800}, middle, [left, middle, last])).toBeNull();
  });

  test('a leap rises, and ends exactly there', () => {
    const [from, to] = [{x: 0, y: 800}, {x: 100, y: 800}];
    expect([pointOfLeap(from, to, 0), pointOfLeap(from, to, 1)]).toEqual([from, to]);
    expect(pointOfLeap(from, to, 0.5)).toEqual({x: 50, y: 760});
  });

  test('the upper edge needs room for her head, the bubble and both ends', () => {
    const box = {x: 300, y: 570, width: 200, height: 230};
    expect(standableEdge(box, left, 480)).toEqual({left: 360, right: 440, y: 570});
    expect(standableEdge({...box, width: 199}, left, 480)).toBeNull();
    expect(standableEdge({...box, y: 569}, left, 480)).toBeNull();
    expect(standableEdge(box, left, 500)).toBeNull();
    expect(standableEdge({...box, y: 720}, left, 480)).not.toBeNull();
    expect(standableEdge({...box, y: 721}, left, 480)).toBeNull();
  });

  test('only the part on her own screen counts, even when the window spans two', () => {
    const box = {x: 810, y: 600, width: 600, height: 200};
    expect(standableEdge(box, left, 480)).toBeNull();
    expect(standableEdge(box, right, 480)).toEqual({left: 1060, right: 1350, y: 600});
    const above = {...left, y: -800};
    expect(standableEdge({...box, x: 0, y: -200}, above, 480)?.y).toBe(-200);
  });

  test('her window matches the feet at full speed and eases equally at both ends', () => {
    const tall = 480, speed = HEIGHTS_PER_S * tall, end = 2 + START_OR_STOP_S;
    const at = (seconds: number) => pointOfWalk(0, 2 * speed, tall, seconds * 1000);
    expect(at(START_OR_STOP_S / 2).x).toBeCloseTo(speed * START_OR_STOP_S / 8);
    expect(at(1.5).x - at(0.5).x).toBeCloseTo(speed);
    expect(at(1.99).stopping).toBe(false);
    expect(at(2).stopping).toBe(true);
    expect(at(end - START_OR_STOP_S / 2).x).toBeCloseTo(2 * speed - at(START_OR_STOP_S / 2).x);
    expect(at(end).x).toBe(2 * speed);
    expect(pointOfWalk(0, 200, tall * 2, 1000).x).toBeCloseTo(at(1).x * 2);
  });

  test('a walk that he interrupts slows down from that very moment, wherever it was', () => {
    for (const now of [0, 100, 299, 1000, 2100]) {
      const {x} = pointOfWalk(300, 210, 480, now), goal = goalWhenStopping(300, 210, 480, now);
      expect(pointOfWalk(300, goal, 480, now).x).toBeCloseTo(x);
      expect(pointOfWalk(300, goal, 480, now + 1).stopping).toBe(true);
      expect(Math.abs(goal - x)).toBeLessThanOrEqual(HEIGHTS_PER_S * 480 * START_OR_STOP_S / 2 + 1e-9);
      expect(pointOfWalk(300, goal, 480, now + START_OR_STOP_S * 1000).x).toBe(goal);
      expect(goalWhenStopping(300, goal, 480, now + 100)).toBe(goal);
    }
  });

  test('even one pixel to the left ends exactly there without passing it', () => {
    for (const goal of [99, 300]) {
      let last = 100;
      for (let ms = 0; ms <= 6000; ms += 16) {
        const {x} = pointOfWalk(100, goal, 480, ms);
        expect(x).toBeGreaterThanOrEqual(Math.min(last, goal));
        expect(x).toBeLessThanOrEqual(Math.max(last, goal));
        last = x;
      }
      expect(last).toBe(goal);
    }
  });
});

describe('what the desktop remembers', () => {
  const window = {source_id: 'window:7:0', kind: 'window', label: 'build'} as const;
  const screen = {source_id: 'screen:1', kind: 'screen', label: '螢幕 1'} as const;

  test('walking is checked just below speaking first until he switches it off', () => {
    const file = join(folder, 'desktop.json');
    const store = new Store(file);
    const desk = {
      saved: store.saved, focusUntil: null, tasks: [], sources: {list: [], has: () => false},
    } as unknown as Desk;
    const items = menu(desk, {screens: []} as unknown as Shell);
    const settings = items.find((item) => item.label === '設定')?.submenu;
    expect(Array.isArray(settings) && settings.slice(0, 2)).toMatchObject([
      {label: '主動跟我說話'}, {label: '到處走走', type: 'checkbox', checked: true},
    ]);
    store.saved.wander = false;
    store.flush();
    expect(new Store(file).saved.wander).toBe(false);
    expect(restore('{"wander":"no"}').wander).toBe(true);
  });

  test('one damaged value does not reset the others', () => {
    const saved = restore(JSON.stringify({zoom: 1.4, foot: {x: 1}, observe: 'no', worn: ['coat'], left: 3}));
    expect(saved).toMatchObject({zoom: 1.4, foot: null, observe: true, worn: ['coat']});
    expect(saved).not.toHaveProperty('left');
    for (const text of ['', '{', 'null', '7', '[]']) expect(restore(text).zoom).toBe(1);
  });

  test('a granted window is forgotten, a granted screen is not', () => {
    const file = join(folder, 'deep/desktop.json');
    const store = new Store(file);
    store.saved.sources = [window, screen];
    store.saved.foot = {x: 12, y: 34};
    store.flush();
    expect(new Store(file).saved).toMatchObject({sources: [screen], foot: {x: 12, y: 34}});
    expect(store.saved.sources).toHaveLength(2);
    expect(restore(JSON.stringify({sources: [window]})).sources).toEqual([]);
  });

  test('many changes are written once', () => {
    vi.useFakeTimers();
    const file = join(folder, 'desktop.json');
    const store = new Store(file);
    for (store.saved.zoom = 0.5; store.saved.zoom < 1; store.saved.zoom += 0.1) store.save();
    expect(() => readFileSync(file)).toThrow();
    vi.advanceTimersByTime(500);
    expect(JSON.parse(readFileSync(file, 'utf8')).zoom).toBeGreaterThan(0.9);
    vi.useRealTimers();
  });
});

describe('the published character', () => {
  const hash = (content: string) => createHash('sha256').update(content).digest('hex');
  const files = {
    'skeleton.json': '{"bones":[]}',
    'skeleton.atlas': 'skeleton.png\n',
    'skeleton.png': 'pixels',
    'sets.json': '{"sets":{"coat":{"slots":{"body":"coat_body"}}},"bust":{"size":0.5}}',
  };

  function publish(content = files) {
    const hashes = Object.fromEntries(Object.entries(content).map(([name, text]) => [name, hash(text)]));
    const manifest = JSON.stringify({files: hashes});
    const version = hash(manifest);
    mkdirSync(join(folder, version));
    for (const [name, text] of Object.entries(content)) writeFileSync(join(folder, version, name), text);
    writeFileSync(join(folder, version, 'manifest.json'), manifest);
    return version;
  }

  function point(version: string, previous: string | null = null) {
    writeFileSync(join(folder, 'pending'), JSON.stringify({version, previous}));
    renameSync(join(folder, 'pending'), join(folder, 'current.json'));
  }

  test('only a complete, unchanged version is loaded', async () => {
    const version = publish();
    const bundle = await read(folder, version);
    expect(bundle).toMatchObject({version, skeleton: {bones: []}, atlas: 'skeleton.png\n', bust: 0.5});
    expect(Buffer.from(bundle.texture).toString()).toBe('pixels');
    writeFileSync(join(folder, version, 'skeleton.png'), 'other pixels');
    await expect(read(folder, version)).rejects.toThrow('skeleton.png changed');
    await expect(read(folder, '0'.repeat(64))).rejects.toThrow('ENOENT');
  });

  test('the pointer names the current and the previous version', async () => {
    expect(await published(folder)).toEqual([]);
    const [a, b] = ['a'.repeat(64), 'b'.repeat(64)];
    point(b, a);
    expect(await published(folder)).toEqual([b, a]);
    writeFileSync(join(folder, 'current.json'), '{"version": "../../secrets"}');
    expect(await published(folder)).toEqual([]);
  });

  test('a switch is noticed once', async () => {
    const changed = vi.fn();
    const stop = await callAfterEachSwitch(join(folder, '.'), changed);
    writeFileSync(join(folder, 'notes.txt'), 'nothing');
    point('a'.repeat(64));
    point('b'.repeat(64));
    await vi.waitFor(() => expect(changed).toHaveBeenCalled(), 3000);
    await new Promise((resolve) => setTimeout(resolve, 400));
    expect(changed).toHaveBeenCalledTimes(1);
    stop();
  });
});
