/** A4 with a program that dies on command and a clock that the tests move. */
import {beforeEach, expect, test} from 'vitest';
import type {FromDesktop, ToDesktop} from '../contracts';
import {BROKEN_SETTINGS, Supervisor, type Host} from '../shell/supervisor';

class World implements Host {
  time = 0;
  timers: {at: number; then: () => void}[] = [];
  runs: {
    sent: FromDesktop[];
    message(message: ToDesktop): void;
    exit(code: number | null): void;
    end: 'hung up' | 'killed' | null;
  }[] = [];
  told: string[] = [];
  readonly it = new Supervisor(this, {
    hello: () => [{schema_version: 1, type: 'Settings', observe: true, speak_first: true, speak_aloud: true}],
    message: (message) => this.told.push(message.type),
    lost: (kept) => this.told.push(kept ? 'lost, kept' : 'lost'),
    problem: (text) => this.told.push(text.slice(0, 7)),
  });

  now = () => this.time;

  after(milliseconds: number, then: () => void) {
    const timer = {at: this.time + milliseconds, then};
    this.timers.push(timer);
    return () => void (this.timers = this.timers.filter((other) => other !== timer));
  }

  start(on: {message(message: ToDesktop): void; exit(code: number | null): void}) {
    const run: World['runs'][number] = {sent: [], ...on, end: null};
    this.runs.push(run);
    return {
      write: (message: FromDesktop) => void run.sent.push(message),
      hangUp: () => void (run.end = 'hung up'),
      kill: () => void (run.end = 'killed'),
    };
  }

  pass(milliseconds: number) {
    this.time += milliseconds;
    for (const timer of this.timers.filter(({at}) => at <= this.time)) {
      this.timers = this.timers.filter((other) => other !== timer);
      timer.then();
    }
  }

  get last() {
    return this.runs.at(-1)!;
  }

  ready() {
    this.last.message({schema_version: 1, type: 'Ready', said: []});
  }

  /** What the running program was asked, without the greeting. */
  get heard() {
    return this.last.sent.filter((m) => m.type === 'UserInput').map((m) => m.text);
  }

  say(text: string) {
    this.it.say({schema_version: 1, type: 'UserInput', turn_id: text, text});
  }

  crash(code: number | null = 1) {
    this.last.exit(code);
    this.pass(1000);
  }
}

let world: World;
beforeEach(() => {
  world = new World();
  world.it.start();
});

test('nothing is sent before the program is ready', () => {
  world.say('嗨');
  world.it.send({schema_version: 1, type: 'Touched'});
  expect([world.last.sent, world.it.starting]).toEqual([[], true]);
  world.ready();
  expect(world.last.sent.map((m) => m.type)).toEqual(['Settings', 'UserInput']);
  expect(world.it.starting).toBe(false);
});

test('a crash repeats his sentence with its picture only until she answers', () => {
  world.ready();
  world.it.say({schema_version: 1, type: 'UserInput', turn_id: 't-1', text: '這是什麼？', image: 'QUJD'});
  world.crash();
  expect([world.runs.length, world.told]).toEqual([2, ['Ready', 'lost, kept']]);
  world.ready();
  expect(world.heard).toEqual(['這是什麼？']);
  expect(world.last.sent.at(-1)).toMatchObject({turn_id: 't-1', image: 'QUJD'});
  world.last.message({schema_version: 1, type: 'Reply', turn_id: 't-1', seq: 1, text: '貓', final: true, caption: null});
  world.crash();
  world.ready();
  expect(world.heard).toEqual([]);
});

test('a sentence that crashes the program twice is dropped', () => {
  world.ready();
  world.say('壞掉');
  world.crash();
  world.ready();
  world.crash();
  world.ready();
  expect(world.heard).toEqual([]);
  expect(world.told).toContain('剛剛那句一直弄');
});

test('a cancelled sentence does not come back', () => {
  world.ready();
  world.say('嗨');
  world.it.cancel({schema_version: 1, type: 'Cancel', turn_id: '嗨'});
  world.crash();
  world.ready();
  expect(world.heard).toEqual([]);
});

test('the fourth crash in five minutes waits for the user', () => {
  for (let i = 0; i < 4; i++) world.crash();
  expect([world.runs.length, world.told.at(-1), world.it.starting]).toEqual([4, '我這邊一直出錯', false]);
  world.pass(60_000);
  expect(world.runs.length).toBe(4);
  world.say('你還在嗎');
  world.ready();
  expect([world.runs.length, world.heard]).toEqual([5, ['你還在嗎']]);
});

test('rare crashes are always repaired', () => {
  for (let i = 0; i < 8; i++) {
    world.crash();
    world.pass(2 * 60_000);
  }
  expect(world.runs.length).toBe(9);
});

test('broken settings are not tried again and again', () => {
  world.crash(BROKEN_SETTINGS);
  world.pass(60_000);
  expect([world.runs.length, world.told]).toEqual([1, ['lost']]);
  world.say('修好了');
  expect(world.runs.length).toBe(2);
});

test('writing does not wait for the restart', () => {
  world.last.exit(1);
  world.say('嗨');
  expect(world.runs.length).toBe(2);
  world.pass(5000);
  expect(world.runs.length).toBe(2);
});

test('leaving hangs up, waits, and only kills a program that does not listen', async () => {
  const left = world.it.close();
  expect(world.last.end).toBe('hung up');
  world.last.exit(0);
  await left;
  expect([world.last.end, world.timers]).toEqual(['hung up', []]);

  world = new World();
  world.it.start();
  const stuck = world.it.close();
  world.pass(10_000);
  await stuck;
  expect(world.last.end).toBe('killed');
});

test('nothing restarts while leaving', async () => {
  world.last.exit(1);
  await world.it.close();
  world.pass(5000);
  world.say('嗨');
  expect(world.runs.length).toBe(1);
});
