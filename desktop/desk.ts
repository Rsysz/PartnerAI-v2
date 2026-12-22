/**
 * The desktop program without its windows. It connects Python, the conversation, the grants,
 * the questions and the character. main.ts gives it real windows, the tests give it lists.
 */
import type {Abilities, Bundle, FromChat, FromPet, ToChat, ToPet} from './bridge';
import {Casting} from './character/casting';
import type {
  Activity, FromDesktop, Rect, Settings, Source, TaskControl, TaskView, ToDesktop,
} from './contracts';
import {Conversation} from './input/conversation';
import {Listening} from './input/listening';
import {Questions} from './input/questions';
import {Sources} from './input/sources';
import type {Saved} from './shell/store';
import {Supervisor, type Host} from './shell/supervisor';
import type {Attention} from './shell/wander';

const STATUS: Record<Activity['state'], string> = {
  idle: '',
  thinking: '想一下…',
  loading: '正在載入模型…',
  speaking: '正在說話…',
  yielding: '顯示卡先讓給全螢幕的程式',
};

export interface Parts {
  host: Host;
  store: {readonly saved: Saved; save(): void};
  pet(message: ToPet): void;
  chat(message: ToChat): void;
  /** Bring the character out, because she has something to say or to ask. */
  appear(): void;
  /** Step aside while the user concentrates, and come back. */
  aside(on: boolean): void;
  /** An omitted box is unchanged. Null means there is no ledge. */
  wander(attention: Attention, box?: Rect | null): void;
  capture(source: Source): Promise<string | null>;
  versions(): Promise<string[]>;
  read(version: string): Promise<Bundle>;
  newId(): string;
  log(text: string): void;
}

export class Desk {
  readonly sources: Sources;
  tasks: TaskView[] = [];
  abilities: Abilities | null = null;
  focusUntil: number | null = null;
  private readonly agent: Supervisor;
  private readonly casting: Casting;
  private readonly conversation: Conversation;
  private readonly input: Listening;
  private preview: string | null = null;
  private ready = false;
  private readonly questions: Questions;
  private asking = false;
  private activity: Activity['state'] = 'idle';
  private endFocus: (() => void) | null = null;

  constructor(private readonly parts: Parts) {
    const {host, store, pet, chat, newId} = parts;
    this.agent = new Supervisor(host, {
      hello: () => this.hello(),
      message: (message) => this.take(message),
      lost: (kept) => this.lost(kept),
      problem: (text) => this.tell(text, true),
    });
    this.conversation = new Conversation({
      newId, now: host.now, show: (line) => chat({type: 'line', line}),
    });
    this.input = new Listening({
      newId, now: host.now, after: host.after,
      listen: (on) => pet({type: 'listen', on}),
      send: (recording) => this.agent.send(recording),
      say: (text) => this.say(text, true),
      tell: (text) => this.tell(text, true),
      changed: () => this.status(),
    });
    this.questions = new Questions({
      show: (question) => {
        this.asking = question !== null;
        this.wander();
        if (question) parts.appear();
        pet({type: 'ask', question});
      },
      answer: (answer) => this.agent.send(answer),
    });
    this.sources = new Sources({
      paused: () => !store.saved.observe,
      capture: parts.capture,
      changed: () => {
        store.saved.sources = this.sources.list;
        store.save();
        this.agent.send(this.sources.message);
      },
    });
    for (const source of store.saved.sources) this.sources.restore(source);
    this.casting = new Casting({
      versions: parts.versions,
      read: parts.read,
      show: (bundle) => pet({type: 'load', bundle, worn: store.saved.worn}),
      problem: (text) => this.tell(text, true),
    });
  }

  get saved(): Readonly<Saved> {
    return this.parts.store.saved;
  }

  start(): void {
    this.agent.start();
    this.status();
  }

  close(): Promise<void> {
    this.ready = false;
    this.input.end();
    this.endFocus?.();
    return this.agent.close();
  }

  // ── What the user does ──

  get listening(): boolean {
    return this.input.active;
  }

  get microphone(): boolean {
    return this.input.microphone;
  }

  listen(on = !this.listening): void {
    if (on === this.listening) return;
    if (on) {
      this.parts.appear();
      if (!this.ready) {
        return this.tell(this.agent.starting ? '等我一下，啟動好再按一次' : '先打字跟我說一句，讓我重新啟動');
      }
      this.input.start();
    } else {
      this.input.end();
    }
    this.status();
  }

  fromChat(message: FromChat): void {
    switch (message.type) {
      case 'ready':
        this.preview = null;
        this.showLines();
        return this.status();
      case 'preview':
        this.preview = message.image;
        return;
      case 'say':
        return this.say(message.text, false, message.image);
      case 'listen':
        return this.listen();
      case 'stop':
        return this.stop();
    }
  }

  /** The window itself handles everything that has to do with its place and size. */
  fromPet(message: FromPet): void {
    switch (message.type) {
      case 'ready':
        return void this.casting.restart();
      case 'loaded':
        this.knows(message.abilities);
        this.parts.pet({type: 'still', on: this.focusUntil !== null});
        return this.casting.loaded();
      case 'broken':
        this.parts.log(`version ${message.version} does not load: ${message.problem}`);
        return this.casting.broken(message.problem);
      case 'touched':
        return this.agent.send({schema_version: 1, type: 'Touched', animation: message.animation});
      case 'played': {
        const {turn_id, seq, state} = message;
        if (turn_id !== this.conversation.current) return;
        return this.agent.send({schema_version: 1, type: 'PlaybackStatus', turn_id, seq, state});
      }
      case 'worn':
        this.parts.store.saved.worn = message.outfits;
        this.parts.store.save();
        return this.knows({...this.abilities!, worn: message.outfits});
      case 'answer':
        return this.questions.reply(message.id, message.approved);
      case 'heard':
        return this.input.heard(message);
    }
  }

  /** D2 switched `current.json`. */
  published(): void {
    void this.casting.refresh();
  }

  set(change: Partial<Pick<Saved,
    'observe' | 'speakFirst' | 'speakAloud' | 'permissions' | 'onTop' | 'wander'>>): void {
    Object.assign(this.parts.store.saved, change);
    this.parts.store.save();
    if (change.wander !== undefined) this.wander();
    if (Object.keys(change).some((key) => key !== 'wander')) this.agent.send(this.settings);
  }

  /** Null ends it early. */
  focus(minutes: number | null): void {
    if (!minutes && this.focusUntil === null) return;
    this.endFocus?.();
    this.endFocus = this.focusUntil = null;
    if (minutes) {
      const time = minutes * 60_000;
      this.focusUntil = this.parts.host.now() + time;
      this.endFocus = this.parts.host.after(time, () => this.focus(null));
    }
    this.agent.send(this.settings);
    this.parts.pet({type: 'still', on: this.focusUntil !== null});
    this.parts.aside(this.focusUntil !== null);
  }

  control(task: TaskView, action: TaskControl['action']): void {
    const {requester, task_id} = task;
    this.agent.send({schema_version: 1, type: 'TaskControl', requester, task_id, action});
  }

  wear(name: string, on: boolean): void {
    this.parts.pet({type: 'wear', name, on});
  }

  // ── Turns ──

  private say(text: string, spoken: boolean, image = this.preview): void {
    const input = this.conversation.say(text, spoken, image);
    if (!input) return;
    this.preview = null;
    if (this.activity === 'speaking') this.activity = 'idle';
    this.parts.pet({type: 'begin'});
    this.agent.say(input);
    this.status();
  }

  private showLines(): void {
    this.parts.chat({type: 'lines', lines: this.conversation.lines});
  }

  private stop(): void {
    if (this.listening && !this.busy) return this.listen(false);
    const cancel = this.conversation.stop();
    if (cancel) this.agent.cancel(cancel);
    if (this.activity === 'speaking') this.activity = 'idle';
    this.parts.pet({type: 'quiet'});
    this.status();
  }

  private tell(text: string, problem = false): void {
    this.conversation.note(text, problem);
    this.parts.pet({type: 'note', text});
  }

  /** She answers, or her voice can still be heard. */
  private get busy(): boolean {
    return this.conversation.busy || this.activity === 'speaking';
  }

  private wander(box?: Rect | null): void {
    this.parts.wander({busy: this.busy, microphone: this.microphone, question: this.asking}, box);
  }

  private status(): void {
    this.input.setBusy(this.busy);
    this.wander();
    const text = this.agent.starting ? '正在啟動…' : this.input.status ?? STATUS[this.activity];
    this.parts.chat({type: 'status', text, busy: this.busy, listening: this.listening});
  }

  // ── What Python says ──

  private take(message: ToDesktop): void {
    switch (message.type) {
      case 'FrontWindow':
        return this.wander(message.box);
      case 'Transcript':
        return this.input.transcript(message);
      case 'TurnOpened':
        if (!this.conversation.receive(message)) return;
        this.parts.appear();
        this.parts.pet({type: 'begin'});
        return this.status();
      case 'Reply':
        if (!this.conversation.receive(message)) return;
        this.parts.pet({type: 'say', text: message.text, final: message.final, caption: message.caption});
        return this.status();
      case 'AudioChunk': {
        if (!this.conversation.receive(message)) return;
        const {turn_id, seq, rate, caption} = message;
        const audio = new Uint8Array(Buffer.from(message.audio, 'base64'));
        return this.parts.pet({type: 'voice', piece: {turn_id, seq, rate, caption, audio}});
      }
      case 'CharacterCue':
        if (this.conversation.receive(message)) this.parts.pet({type: 'cue', cue: message});
        return;
      case 'SampleRequest':
        return void this.sources.sample(message).then((sample) => this.agent.send(sample));
      case 'ApprovalRequest':
        return this.questions.ask(message);
      case 'ApprovalClosed':
        return this.questions.closed(message.approval_id);
      case 'Notice':
        return this.tell(message.text, message.level === 'problem');
      case 'Activity':
        if (message.state === 'speaking' && !this.conversation.current) return;
        this.activity = message.state;
        return this.status();
      case 'Tasks':
        this.tasks = message.tasks;
        return;
      case 'Ready':
        this.ready = true;
        if (this.conversation.earlier(message.said)) this.showLines();
        return this.status();
    }
  }

  private lost(kept: boolean): void {
    this.ready = false;
    this.wander(null);
    this.input.end();
    if (kept) this.conversation.restarted();
    else this.conversation.giveUp();
    this.parts.pet({type: 'quiet'});
    this.questions.clear();
    this.activity = 'idle';
    this.tasks = [];
    this.status();
  }

  private knows(abilities: Abilities): void {
    this.abilities = abilities;
    this.agent.send({schema_version: 1, type: 'RigAbilities', ...abilities});
  }

  private hello(): FromDesktop[] {
    const rig = this.abilities;
    return [
      ...(rig ? [{schema_version: 1, type: 'RigAbilities', ...rig} as const] : []),
      this.sources.message,
      this.settings,
    ];
  }

  private get settings(): Settings {
    const {observe, speakFirst, speakAloud, permissions} = this.saved;
    const focus_until = this.focusUntil === null ? null : new Date(this.focusUntil).toISOString();
    return {
      schema_version: 1, type: 'Settings',
      observe, speak_first: speakFirst, speak_aloud: speakAloud, focus_until, permissions,
    };
  }
}
