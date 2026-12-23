import type {MenuItemConstructorOptions as Item} from 'electron';
import {beforeEach, describe, expect, test, vi} from 'vitest';
import type {Abilities, Bundle, ToChat, ToPet} from '../bridge';
import type {FromDesktop, Rect, Source, ToDesktop} from '../contracts';
import {Desk} from '../desk';
import {menu, type Shell} from '../shell/menu';
import {restore, type Saved} from '../shell/store';
import type {Attention} from '../shell/wander';

const RIG: Abilities = {version: 'v1', animations: ['wave'], emotions: [], outfits: ['coat'], worn: []};
const BUILD: Source = {source_id: 'window:7:0', kind: 'window', label: 'build'};
const settle = () => new Promise((resolve) => setImmediate(resolve));

class Room {
  sent: FromDesktop[] = [];
  pet: ToPet[] = [];
  chat: ToChat[] = [];
  calls: string[] = [];
  attention!: Attention;
  front: Rect | null = null;
  wander!: boolean;
  published: string[] = [];
  timers: (() => void)[] = [];
  on!: {message(message: ToDesktop): void; exit(code: number | null): void};
  readonly saved: Saved;
  readonly desk: Desk;

  constructor(saved: Partial<Saved> = {}) {
    this.saved = {...restore(''), ...saved};
    let id = 0;
    this.desk = new Desk({
      host: {
        now: () => 1_000_000,
        after: (_, then) => {
          this.timers.push(then);
          return () => void (this.timers = this.timers.filter((other) => other !== then));
        },
        start: (on) => {
          this.on = on;
          this.sent = [];
          return {write: (message) => void this.sent.push(message), hangUp() {}, kill() {}};
        },
      },
      store: {saved: this.saved, save: () => void this.calls.push('save')},
      pet: (message) => void this.pet.push(message),
      chat: (message) => void this.chat.push(message),
      appear: () => void this.calls.push('appear'),
      aside: (on) => void this.calls.push(on ? 'aside' : 'back'),
      wander: (attention, box) => {
        this.attention = attention;
        if (box !== undefined) this.front = box;
        this.wander = this.saved.wander;
      },
      walkAbout: () => void this.calls.push('walk'),
      capture: async () => 'QUJD',
      versions: async () => this.published,
      read: async (version) => ({version}) as Bundle,
      newId: () => `t-${++id}`,
      log: (text) => void this.calls.push(text),
    });
    this.desk.start();
  }

  python(message: Record<string, unknown>) {
    this.on.message({schema_version: 1, ...message} as unknown as ToDesktop);
  }

  ready() {
    this.python({type: 'Ready', said: []});
    return this;
  }

  say(text: string, image: string | null = null) {
    this.desk.fromChat({type: 'say', text, image});
  }

  reply(turn_id: string, seq: number, text: string, final = false, caption: string | null = null) {
    this.python({type: 'Reply', turn_id, seq, text, final, caption});
  }

  voice(turn_id: string, seq: number) {
    this.python({type: 'AudioChunk', turn_id, seq, audio: 'AAABAP//', rate: 24000, caption: '嗨'});
  }

  get types() {
    return this.sent.map((message) => message.type);
  }

  get status() {
    return this.chat.findLast((message) => message.type === 'status');
  }

  click(...path: string[]) {
    let items: Item[] = menu(this.desk, SHELL);
    let found: Item | undefined;
    for (const label of path) {
      found = items.find((item) => item.label?.startsWith(label));
      if (!found) throw new Error(`${label}? ${items.map((item) => item.label)}`);
      items = Array.isArray(found.submenu) ? found.submenu : [];
    }
    (found?.click as () => void)?.();
    return found;
  }
}

const SHELL: Shell = {
  name: '希亞', visible: true, now: 1_000_000,
  screens: [{source_id: 'screen:1', kind: 'screen', label: '螢幕 1'}],
  openChat: vi.fn(), toggle: vi.fn(), walkAbout: vi.fn(), pickWindow: vi.fn(), setOnTop: vi.fn(), quit: vi.fn(),
};

let room: Room;
beforeEach(() => {
  room = new Room();
});

describe('a turn', () => {
  test('goes from the chat to Python and back to both windows', () => {
    room.ready();
    room.say('揮個手');
    expect(room.sent.at(-1)).toMatchObject({type: 'UserInput', turn_id: 't-1', text: '揮個手'});
    expect(room.status).toMatchObject({busy: true});
    room.python({type: 'Activity', state: 'thinking', note: ''});
    expect(room.status).toMatchObject({text: '想一下…', busy: true});
    room.python({type: 'CharacterCue', turn_id: 't-1', seq: 0, intent: 'reply', emotion: 'happy', animation: 'wave', outfit: null});
    room.reply('t-1', 1, '嗨', true);
    room.python({type: 'Activity', state: 'idle', note: ''});
    expect(room.pet.map((message) => message.type)).toEqual(['begin', 'cue', 'say']);
    expect(room.chat.filter((m) => m.type === 'line').map((m) => m.line.text)).toEqual(['揮個手', '嗨']);
    expect(room.status).toMatchObject({text: '', busy: false});
  });

  test('shows his words and picture again when he reopens the chat', () => {
    room.ready();
    room.say(' 這是什麼？ ', 'QUJD');
    expect(room.sent.at(-1)).toMatchObject({type: 'UserInput', text: '這是什麼？', image: 'QUJD'});
    room.reply('t-1', 0, '橘貓！', true);
    room.desk.fromChat({type: 'ready'});
    expect(room.chat.findLast((m) => m.type === 'lines')?.lines).toMatchObject([
      {who: 'me', text: '這是什麼？', image: 'QUJD'}, {who: 'her', text: '橘貓！'},
    ]);
    expect(room.calls).toEqual([]);
  });

  test('that Python opens itself brings her out', () => {
    room.ready();
    room.python({type: 'TurnOpened', turn_id: 'n-1', source: 'reminder'});
    room.reply('n-1', 0, '關火，時間到了！', true);
    expect(room.calls).toEqual(['appear']);
    expect(room.pet).toEqual([{type: 'begin'}, {type: 'say', text: '關火，時間到了！', final: true, caption: null}]);
  });

  test('stops at once, also if Python never answers', () => {
    room.ready();
    room.say('說個故事');
    room.desk.fromChat({type: 'stop'});
    room.reply('t-1', 0, '從前');
    expect([room.types.at(-1), room.pet.at(-1), room.status?.busy]).toEqual(['Cancel', {type: 'quiet'}, false]);
  });

  test('survives a crash of Python', () => {
    room.ready();
    room.say('嗨');
    room.reply('t-1', 3, '嗯');
    room.python({type: 'ApprovalRequest', approval_id: 'a1', asked_by: 'pc', action: 'x', target: 'y', digest: 'd', expires_at: 'z'});
    room.on.exit(1);
    expect(room.pet.slice(-2)).toEqual([{type: 'quiet'}, {type: 'ask', question: null}]);
    expect(room.status).toMatchObject({text: '正在啟動…', busy: true});
    room.timers.shift()!();
    room.ready();
    expect(room.types).toEqual(['SourceGrants', 'Settings', 'UserInput']);
    room.reply('t-1', 0, '嗨', true);
    expect(room.pet.at(-1)).toEqual({type: 'say', text: '嗨', final: true, caption: null});
    expect(room.status).toMatchObject({text: '', busy: false});
  });
});

describe('while she speaks', () => {
  beforeEach(() => {
    room.ready();
    room.say('在嗎');
    room.reply('t-1', 1, '嗨，回來啦', true, '嗨');
    room.python({type: 'Activity', state: 'speaking', note: ''});
    room.voice('t-1', 2);
  });

  test('the chat already has the whole answer and Python hears how each piece went', () => {
    expect(room.status).toMatchObject({text: '正在說話…', busy: true});
    expect(room.chat.findLast((m) => m.type === 'line')?.line.text).toBe('嗨，回來啦');
    expect(room.pet.slice(-2)).toEqual([
      {type: 'say', text: '嗨，回來啦', final: true, caption: '嗨'},
      {type: 'voice', piece: {
        turn_id: 't-1', seq: 2, audio: new Uint8Array([0, 0, 1, 0, 255, 255]), rate: 24000, caption: '嗨',
      }},
    ]);
    for (const state of ['started', 'finished'] as const) {
      room.desk.fromPet({type: 'played', turn_id: 't-1', seq: 2, state});
      expect(room.sent.at(-1)).toEqual({schema_version: 1, type: 'PlaybackStatus', turn_id: 't-1', seq: 2, state});
    }
    room.python({type: 'Activity', state: 'idle', note: ''});
    expect(room.status?.busy).toBe(false);
  });

  test('typing cuts her off and a late piece cannot follow the new sentence', () => {
    room.say('等一下');
    room.voice('t-1', 3);
    room.desk.fromPet({type: 'played', turn_id: 't-1', seq: 2, state: 'finished'});
    expect(room.sent.at(-1)).toMatchObject({type: 'UserInput', turn_id: 't-2'});
    expect(room.pet.at(-1)).toEqual({type: 'begin'});
  });

  test('stop still works after the text is complete', () => {
    room.desk.fromChat({type: 'stop'});
    room.voice('t-1', 3);
    expect(room.pet.at(-1)).toEqual({type: 'quiet'});
    expect(room.sent.at(-1)).toMatchObject({type: 'Cancel', turn_id: 't-1'});
    expect(room.status).toMatchObject({text: '', busy: false});
  });

  test('a crash cuts off the sound and the restart does not repeat the answer', () => {
    room.on.exit(1);
    expect(room.pet).toContainEqual({type: 'quiet'});
    expect(room.status).toMatchObject({text: '正在啟動…', busy: false});
    room.timers.shift()!();
    room.ready();
    room.voice('t-1', 3);
    expect(room.types).toEqual(['SourceGrants', 'Settings']);
    expect(room.pet.filter((m) => m.type === 'voice')).toHaveLength(1);
  });
});

test('she answers a click aloud without leaving a chat line', () => {
  room.ready();
  room.python({type: 'TurnOpened', turn_id: 'n', source: 'touch'});
  room.reply('n', 1, '嗨', true, '嗨');
  room.voice('n', 2);
  expect(room.pet.map((m) => m.type)).toEqual(['begin', 'say', 'voice']);
  expect(room.chat.some((m) => m.type === 'line')).toBe(false);
});

describe('voice chat', () => {
  const button = () => room.desk.fromChat({type: 'listen'});
  const stop = () => room.desk.fromChat({type: 'stop'});
  const hear = () => room.desk.fromPet({
    type: 'heard', audio: new Uint8Array([0, 0, 1, 0, 255, 255]), problem: null,
  });
  const microphone = () => room.pet.filter((m) => m.type === 'listen').map((m) => m.on);

  test('the button brings her out and his words go to the chat and to Python', () => {
    room.ready();
    button();
    expect(room.calls).toEqual(['appear']);
    expect(room.status).toMatchObject({listening: true, busy: false, text: '在聽…停一下就會送出'});
    expect(room.desk.microphone).toBe(true);
    hear();
    expect(room.sent.at(-1)).toEqual({
      schema_version: 1, type: 'Recording', recording_id: 't-1', audio: 'AAABAP//',
    });
    expect(room.status).toMatchObject({listening: true, text: '聽寫中…'});
    expect(room.desk.microphone).toBe(false);
    room.python({type: 'Transcript', recording_id: 't-1', text: ' 嗨 ', problem: null});
    expect(room.sent.at(-1)).toMatchObject({type: 'UserInput', turn_id: 't-2', text: '嗨', spoken: true});
    room.reply('t-2', 0, '哈囉', true);
    room.python({type: 'Activity', state: 'speaking'});
    expect(room.chat.filter((m) => m.type === 'line').map((m) => m.line.text)).toEqual(['嗨', '哈囉']);
    expect(room.status).toMatchObject({listening: true, busy: true, text: '正在說話…'});
    expect(room.timers).toHaveLength(0);
    room.python({type: 'Activity', state: 'idle'});
    expect(microphone()).toEqual([true]);
    room.timers.shift()!();
    expect(microphone()).toEqual([true, true]);
    expect(room.status?.text).toBe('在聽…停一下就會送出');
  });

  test('the waiting picture goes with his next spoken sentence just once', () => {
    room.ready();
    room.desk.fromChat({type: 'preview', image: 'old'});
    room.desk.fromChat({type: 'preview', image: 'QUJD'});
    button();
    hear();
    room.python({type: 'Transcript', recording_id: 't-1', text: '這是哪裡？', problem: null});
    expect(room.sent.at(-1)).toMatchObject({text: '這是哪裡？', spoken: true, image: 'QUJD'});
    expect(room.chat.findLast((m) => m.type === 'line')?.line.image).toBe('QUJD');
    room.reply('t-2', 0, '淡水', true);
    room.timers.shift()!();
    hear();
    room.python({type: 'Transcript', recording_id: 't-3', text: '猜對了', problem: null});
    expect(room.sent.at(-1)).toMatchObject({text: '猜對了', spoken: true, image: null});
  });

  test('typing closes the microphone and Esc stops her first, then ends the conversation', () => {
    room.ready();
    button();
    room.say('說個故事');
    expect(microphone()).toEqual([true, false]);
    expect(room.sent.at(-1)).toMatchObject({type: 'UserInput', spoken: false});
    stop();
    expect([room.types.at(-1), room.status?.listening]).toEqual(['Cancel', true]);
    room.timers.shift()!();
    stop();
    expect([microphone(), room.status?.listening]).toEqual([[true, false, true, false], false]);
  });

  test('her reminder interrupts the microphone and hiding her prevents it from coming back', () => {
    room.ready();
    button();
    room.python({type: 'TurnOpened', turn_id: 'n-1', source: 'reminder'});
    expect(microphone()).toEqual([true, false]);
    room.reply('n-1', 0, '關火！', true);
    room.desk.listen(false);
    expect([room.status?.listening, room.timers]).toEqual([false, []]);
  });

  test('Esc while she transcribes drops the answer even if he begins again', () => {
    room.ready();
    button();
    hear();
    stop();
    button();
    room.python({type: 'Transcript', recording_id: 't-1', text: '上一句', problem: null});
    expect([room.types.at(-1), room.desk.microphone]).toEqual(['Recording', true]);
  });

  test('Python must be ready and a restart never opens the microphone', () => {
    button();
    expect(room.pet.at(-1)).toMatchObject({type: 'note', text: expect.stringContaining('等')});
    room.ready();
    expect(microphone()).toEqual([]);
    button();
    room.on.exit(1);
    expect(room.status?.listening).toBe(false);
    room.timers.shift()!();
    room.ready();
    expect(microphone()).toEqual([true, false]);
    room.on.exit(2);
    button();
    expect(room.desk.microphone).toBe(false);
  });
});

describe('her walks', () => {
  test('the window knows when she is answering, still audible or listening again', () => {
    room.ready();
    room.desk.listen();
    expect(room.attention).toEqual({busy: false, microphone: true, question: false});
    room.say('在嗎');
    expect(room.attention).toMatchObject({busy: true, microphone: false});
    room.reply('t-1', 1, '在呀', true, '在呀');
    room.python({type: 'Activity', state: 'speaking'});
    expect(room.attention.busy).toBe(true);
    room.python({type: 'Activity', state: 'idle'});
    expect(room.attention.busy).toBe(false);
    room.timers.shift()!();
    expect(room.attention.microphone).toBe(true);
    room.desk.listen(false);
    expect(room.attention.microphone).toBe(false);
  });

  test('the ledge and the question change independently and both disappear with Python', () => {
    room.ready();
    const box = {x: -1300, y: 800, width: 700, height: 320};
    const ask = {type: 'ApprovalRequest', approval_id: 'a', asked_by: 'pc', action: 'x',
      target: 'y', digest: 'd', expires_at: 'z'};
    room.python({type: 'FrontWindow', box});
    room.python(ask);
    expect([room.front, room.attention.question]).toEqual([box, true]);
    room.python({type: 'FrontWindow', box: null});
    expect([room.front, room.attention.question]).toEqual([null, true]);
    room.python({type: 'ApprovalClosed', approval_id: 'a'});
    expect(room.attention.question).toBe(false);
    room.python({type: 'FrontWindow', box});
    room.python(ask);
    room.on.exit(1);
    expect([room.front, room.attention.question]).toEqual([null, false]);
  });

  test('a walk is a gesture for the agent and a way for her window', () => {
    room.ready();
    room.desk.fromPet({type: 'loaded', abilities: RIG});
    expect(room.sent.findLast(({type}) => type === 'RigAbilities')).toMatchObject({animations: [...RIG.animations, 'walk']});
    room.say('走一走');
    room.python({type: 'CharacterCue', turn_id: 't-1', seq: 0, intent: 'reply', emotion: 'happy', animation: 'walk', outfit: null});
    expect(room.pet.at(-1)).toMatchObject({type: 'cue', cue: {emotion: 'happy', animation: null}});
    expect(room.calls.at(-1)).toBe('walk');
  });

  test('the menu tells her window at once and keeps the choice on the desktop', () => {
    room.ready();
    expect(room.click('設定', '到處走走')).toMatchObject({type: 'checkbox', checked: true});
    expect([room.wander, room.saved.wander, room.calls]).toEqual([false, false, ['save']]);
    expect(room.types).toEqual(['SourceGrants', 'Settings']);
    expect(room.click('設定', '到處走走')?.checked).toBe(false);
    expect(room.wander).toBe(true);
  });
});

describe('the character', () => {
  const answer = (ok: boolean, version: string) => {
    room.desk.fromPet(ok ? {type: 'loaded', abilities: {...RIG, version}} : {type: 'broken', version, problem: 'bad atlas'});
    return settle();
  };
  const shown = () => room.pet.filter((m) => m.type === 'load').map((m) => m.bundle?.version ?? 'built-in');

  test('is the built-in figure until something is published', async () => {
    room.ready();
    room.desk.fromPet({type: 'ready'});
    await settle();
    await answer(true, 'built-in');
    expect([shown(), room.types]).toEqual([['built-in'], ['SourceGrants', 'Settings', 'RigAbilities']]);
    room.published = ['b'];
    room.desk.published();
    await settle();
    await answer(true, 'b');
    room.desk.published();
    await settle();
    expect([shown(), room.desk.abilities?.version]).toEqual([['built-in', 'b'], 'b']);
  });

  test('stays the old one when the new version does not load', async () => {
    room.published = ['b', 'a'];
    room.desk.fromPet({type: 'ready'});
    await settle();
    await answer(true, 'b');
    room.published = ['c', 'b'];
    room.desk.published();
    await settle();
    await answer(false, 'c');
    room.desk.published();
    await settle();
    expect(shown()).toEqual(['b', 'c']);
    expect(room.pet.at(-1)).toMatchObject({type: 'note', text: expect.stringContaining('新版角色載入失敗')});
    room.published = ['b', null!];
    room.desk.published();
    await settle();
    expect(shown()).toEqual(['b', 'c']);
  });

  test('starts with the previous version when the current one is damaged', async () => {
    room.published = ['b', 'a'];
    room.desk.fromPet({type: 'ready'});
    await settle();
    await answer(false, 'b');
    await answer(true, 'a');
    expect([shown(), room.desk.abilities?.version]).toEqual([['b', 'a'], 'a']);
  });

  test('keeps her clothes for the next start and tells Python', () => {
    room.ready();
    room.desk.fromPet({type: 'loaded', abilities: RIG});
    room.desk.fromPet({type: 'worn', outfits: ['coat']});
    expect([room.saved.worn, room.calls]).toEqual([['coat'], ['save']]);
    expect(room.sent.at(-1)).toEqual({schema_version: 1, type: 'RigAbilities', ...RIG, animations: [...RIG.animations, 'walk'], worn: ['coat']});
  });
});

describe('the menu', () => {
  test('voice chat sits just below the chat and stays checked while she answers', () => {
    room.ready();
    expect(menu(room.desk, SHELL)[1]).toMatchObject({
      type: 'checkbox', checked: false, label: expect.stringContaining('Ctrl+Alt+K'),
    });
    room.click('語音聊天');
    room.say('在嗎');
    expect(room.click('語音聊天')?.checked).toBe(true);
    expect(room.status).toMatchObject({busy: true, listening: false});
  });

  test('grants and takes back a source', () => {
    room.ready();
    room.click('她可以看什麼', '正在用的程式');
    room.click('她可以看什麼', '螢幕 1');
    room.desk.sources.grant(BUILD);
    expect(room.sent.at(-1)).toMatchObject({type: 'SourceGrants', sources: [{kind: 'activity'}, {kind: 'screen'}, BUILD]});
    expect(room.click('她可以看什麼', 'build')?.checked).toBe(true);
    expect(room.sent.at(-1)).toMatchObject({sources: [{kind: 'activity'}, {kind: 'screen'}]});
    expect(room.saved.sources).toHaveLength(2);
    expect(new Room(room.saved).ready().sent[0]).toMatchObject({sources: [{kind: 'activity'}, {kind: 'screen'}]});
  });

  test('pauses every look at once', async () => {
    room.ready();
    room.desk.sources.grant(BUILD);
    room.click('她可以看什麼', '全部暫停');
    expect(room.sent.at(-1)).toMatchObject({type: 'Settings', observe: false});
    room.python({type: 'SampleRequest', observation_id: 'o-1', source_id: 'window:7:0', capture: true});
    await settle();
    expect(room.sent.at(-1)).toMatchObject({type: 'Sample', problem: 'paused'});
  });

  test('changes what she may do', () => {
    room.ready();
    room.click('設定', '可以替我操作遊戲');
    room.click('設定', '主動跟我說話');
    expect(room.sent.at(-1)).toMatchObject({type: 'Settings', speak_first: false, permissions: ['game.control']});
    room.click('設定', '可以替我操作遊戲');
    expect(room.sent.at(-1)).toMatchObject({permissions: []});
  });

  test('begins a time of silence, and it ends by itself', () => {
    room.ready();
    room.click('陪我專心', '25');
    expect(room.sent.at(-1)).toMatchObject({type: 'Settings', focus_until: new Date(2_500_000).toISOString()});
    expect(room.pet.at(-1)).toEqual({type: 'still', on: true});
    expect(room.click('專心中（剩 25 分鐘）')).toBeDefined();
    room.timers.shift()!();
    expect(room.sent.at(-1)).toMatchObject({type: 'Settings', focus_until: null});
    expect(room.calls).toEqual(['aside', 'back']);
    room.desk.focus(null);
    expect(room.calls).toEqual(['aside', 'back']);
  });

  test('lists the tasks and steers the ones that still run', () => {
    room.ready();
    expect(room.click('任務', '沒有任務')?.enabled).toBe(false);
    const task = {requester: 'pc', task_id: 't-9', title: '玩一局', executor: 'pc', state: 'paused', note: ''};
    const done = {...task, task_id: 't-8', title: '查行程', executor: 'muse', state: 'failed', note: '沒有權限'};
    room.python({type: 'Tasks', tasks: [task, done]});
    room.click('任務', '玩一局（暫停）', '繼續');
    expect(room.sent.at(-1)).toMatchObject({type: 'TaskControl', requester: 'pc', task_id: 't-9', action: 'resume'});
    expect(room.click('任務', '查行程（沒做成，在 MUSE 那邊）：沒有權限')?.enabled).toBe(false);
  });

  test('offers the clothes of the loaded character', () => {
    expect(room.click('換裝', '這個角色沒有')?.enabled).toBe(false);
    room.desk.fromPet({type: 'loaded', abilities: RIG});
    room.click('換裝', '外套');
    expect(room.pet.at(-1)).toEqual({type: 'wear', name: 'coat', on: true});
    room.desk.fromPet({type: 'worn', outfits: ['coat']});
    expect(room.click('換裝', '外套')?.checked).toBe(true);
    expect(room.pet.at(-1)).toEqual({type: 'wear', name: 'coat', on: false});
  });
});

test('a question goes to her and the answer to Python', () => {
  room.ready();
  room.python({type: 'ApprovalRequest', approval_id: 'a1', asked_by: 'pc', action: 'memory.share', target: '喜歡黑咖啡', digest: 'd', expires_at: 'z'});
  expect([room.calls, room.pet.at(-1)]).toMatchObject([['appear'], {type: 'ask', question: {id: 'a1', text: '喜歡黑咖啡'}}]);
  room.desk.fromPet({type: 'answer', id: 'a1', approved: true});
  expect(room.sent.at(-1)).toEqual({schema_version: 1, type: 'ApprovalAnswer', approval_id: 'a1', digest: 'd', approved: true});
  expect(room.pet.at(-1)).toEqual({type: 'ask', question: null});
});

test('a chat window that opens later gets everything said so far', () => {
  room.ready();
  room.say('嗨');
  room.python({type: 'Notice', text: '找不到聊天模型', level: 'problem'});
  room.desk.fromChat({type: 'ready'});
  expect(room.chat.findLast((m) => m.type === 'lines')?.lines.map((line) => [line.who, line.text])).toEqual([
    ['me', '嗨'], ['problem', '找不到聊天模型'],
  ]);
});
