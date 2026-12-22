/** A4 · The two windows: the character on the desktop and the chat. */
import {BrowserWindow, screen, type WebContents} from 'electron';
import type {FromPet, ToChat, ToPet} from '../bridge';
import {
  aside, boundsAt, halting, LEAP, leaping, onScreen, walking, type Area, type Size, type Spot,
} from './place';
import type {Store} from './store';
import {Wander, type Attention} from './wander';

const FRAME = 16;
const TALL = 480;

function options(folder: string) {
  return {
    preload: `${folder}/preload.cjs`,
    sandbox: true,
    contextIsolation: true,
    nodeIntegration: false,
    backgroundThrottling: false,
  };
}

/** A window shows only its own page, whatever ends up in it. */
function closed(contents: WebContents, log: (text: string) => void): void {
  contents.setWindowOpenHandler(() => ({action: 'deny'}));
  contents.on('will-navigate', (event) => event.preventDefault());
  contents.on('console-message', ({level, message}) => {
    if (level === 'error') log(`page: ${message}`);
  });
}

/** Transparent, above everything, and only solid where the character is. It never takes focus. */
export class PetWindow {
  readonly window: BrowserWindow;
  private size: Size = {width: 300, height: 330};
  private tall = TALL;
  /** Only a drag or a change of screen can make a temporary place her home. */
  private away: Spot | null = null;
  private leap: {timer: NodeJS.Timeout; to: Spot} | null = null;
  /** `slow` lets her finish the step, `stop` is for a place that no longer counts. */
  private step: {slow(): void; stop(): void} | null = null;
  private grip: Spot | null = null;
  private touching = false;
  private focus = false;
  private attention: Attention = {busy: false, microphone: false, question: false};
  private front: Area | null = null;
  private plans = new Wander(performance.now(), Math.random);
  private timer: NodeJS.Timeout | null = null;

  constructor(
    private readonly store: Store,
    private readonly folder: string,
    log: (text: string) => void,
  ) {
    const {saved} = store;
    const {workArea: area} = screen.getPrimaryDisplay();
    saved.foot ??= {x: area.x + area.width - 220, y: area.y + area.height};
    this.window = new BrowserWindow({
      ...this.size,
      show: false,
      transparent: true,
      frame: false,
      resizable: false,
      maximizable: false,
      fullscreenable: false,
      skipTaskbar: true,
      hasShadow: false,
      focusable: false,
      title: 'PartnerAI',
      webPreferences: options(folder),
    });
    closed(this.window.webContents, log);
    this.window.setAlwaysOnTop(saved.onTop, 'screen-saver');
    this.window.webContents.on('render-process-gone', (_event, {reason}) => {
      log(`the character window stopped: ${reason}`);
      if (reason !== 'clean-exit') this.window.reload();
    });
    this.window.on('show', () => this.decide());
    this.window.on('hide', () => {
      this.stopLeap(true);
      this.decide();
    });
    const settle = () => this.settle();
    screen.on('display-removed', settle);
    screen.on('display-metrics-changed', settle);
    this.window.on('closed', () => {
      screen.off('display-removed', settle);
      screen.off('display-metrics-changed', settle);
      this.stopTimer();
      this.step?.stop();
      this.stopLeap();
    });
  }

  async load(): Promise<void> {
    const zoom = String(this.store.saved.zoom);
    await this.window.loadFile(`${this.folder}/pet.html`, {query: {zoom}});
    this.settle();
    this.window.showInactive();
  }

  send(message: ToPet): void {
    if (!this.window.isDestroyed()) this.window.webContents.send('desk', message);
  }

  /** Everything from the page that is only about the window. */
  take(message: FromPet): void {
    const {saved} = this.store;
    switch (message.type) {
      case 'loaded':
        this.tall = message.abilities.version === 'built-in' ? 240 : TALL;
        return this.step?.stop();
      case 'size':
        this.size = {width: message.width, height: message.height};
        if (this.away || this.leap || this.step) this.place();
        else this.stand(saved.foot!);
        return;
      case 'zoom':
        saved.zoom = message.zoom;
        return this.store.save();
      case 'through':
        this.touching = !message.on;
        this.decide();
        return this.window.setIgnoreMouseEvents(message.on, {forward: true});
      case 'drag':
        return this.drag(message.phase);
    }
  }

  appear(): void {
    if (!this.window.isVisible()) this.window.showInactive();
  }

  toggle(): void {
    if (this.window.isVisible()) this.window.hide();
    else this.window.showInactive();
  }

  setOnTop(on: boolean): void {
    this.window.setAlwaysOnTop(on, 'screen-saver');
  }

  wander(attention: Attention, front?: Area | null): void {
    this.attention = attention;
    if (front !== undefined) this.front = front;
    this.decide();
  }

  aside(on: boolean): void {
    if (this.window.isDestroyed()) return;
    this.focus = on;
    if (this.grip) return;
    if (!on) {
      if (this.away || this.leap) this.jump(this.store.saved.foot!);
      return;
    }
    this.decide();
    const rest = this.foot;
    const spot = aside(rest, this.area(rest), screen.getAllDisplays().map((d) => d.workArea));
    if (spot) this.jump(spot);
    else if (this.away || this.leap) this.jump(this.store.saved.foot!);
  }

  private get foot(): Spot {
    return this.away ?? this.store.saved.foot!;
  }

  private decide(): void {
    if (this.window.isDestroyed()) return;
    const {wander: enabled, foot, zoom} = this.store.saved;
    const hidden = !this.window.isVisible();
    if (hidden || (!enabled && !this.away)) this.stopTimer();
    else this.timer ??= setInterval(() => this.decide(), 250);

    const move = this.plans.next(performance.now(), {
      ...this.attention, enabled, hidden, home: foot!, foot: this.foot,
      front: this.front, area: this.area(this.foot), tall: this.tall * zoom,
      focus: this.focus, touching: this.touching, dragging: !!this.grip,
      walking: !!this.step, leaping: !!this.leap,
    });
    switch (move?.type) {
      case 'walk': return this.walk(move.to);
      case 'leap': return this.jump(move.to);
      case 'stop': return this.step?.slow();
    }
  }

  private stopTimer(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }

  private area(spot: Spot) {
    const point = {x: Math.round(spot.x), y: Math.round(spot.y)};
    return screen.getDisplayNearestPoint(point).workArea;
  }

  private place(): void {
    if (this.window.isDestroyed()) return;
    this.window.setBounds(boundsAt(this.foot, this.size));
  }

  private move(spot: Spot): void {
    const home = this.store.saved.foot!;
    this.away = spot.x === home.x && spot.y === home.y ? null : spot;
    this.place();
  }

  private stand(spot: Spot): void {
    this.store.saved.foot = onScreen(spot, this.area(spot), this.size);
    this.store.save();
    this.place();
  }

  /** She stays where she is now. Used when somebody grabs her or a screen changes. */
  private settle(): void {
    this.step?.stop();
    this.stopLeap();
    this.plans = new Wander(performance.now(), Math.random);
    const spot = this.foot;
    this.grip = this.away = null;
    this.stand(spot);
    this.decide();
  }

  private walk(to: Spot): void {
    const from = this.foot, begin = performance.now();
    const tall = this.tall * this.store.saved.zoom;
    let goal = to.x, legs = true;
    const rest = () => {
      if (legs) this.send({type: 'walk', way: 0});
      legs = false;
    };
    this.send({type: 'walk', way: to.x < from.x ? -1 : 1});
    const timer = setInterval(() => {
      const {x, stopping} = walking(from.x, goal, tall, performance.now() - begin);
      if (stopping) rest();
      this.move({x, y: from.y});
      if (x === goal) this.step?.stop();
    }, FRAME);
    this.step = {
      slow: () => {
        goal = halting(from.x, goal, tall, performance.now() - begin);
      },
      stop: () => {
        clearInterval(timer);
        this.step = null;
        rest();
      },
    };
  }

  private jump(to: Spot): void {
    this.step?.stop();
    this.stopLeap();
    if (!this.window.isVisible()) return this.move(to);
    const from = this.foot;
    const begin = performance.now();
    const timer = setInterval(() => {
      const part = Math.min(1, (performance.now() - begin) / 1000 / LEAP);
      if (part < 1) return this.move(leaping(from, to, part));
      this.stopLeap(true);
      this.decide();
    }, FRAME);
    this.leap = {timer, to};
  }

  private stopLeap(land = false): void {
    if (!this.leap) return;
    const {timer, to} = this.leap;
    clearInterval(timer);
    this.leap = null;
    if (land) this.move(to);
  }

  private drag(phase: 'start' | 'move' | 'end'): void {
    const cursor = screen.getCursorScreenPoint();
    if (phase === 'start') {
      this.settle();
      const foot = this.store.saved.foot!;
      this.grip = {x: foot.x - cursor.x, y: foot.y - cursor.y};
    } else if (this.grip) {
      this.stand({x: cursor.x + this.grip.x, y: cursor.y + this.grip.y});
    }
    if (phase === 'end') this.grip = null;
    if (phase !== 'move') this.decide();
  }
}

/** An ordinary window. Closing it ends nothing. */
export class ChatWindow {
  window: BrowserWindow | null = null;

  constructor(
    private readonly store: Store,
    private readonly folder: string,
    private readonly name: string,
    private readonly log: (text: string) => void,
  ) {}

  /** Beside the character, on her left if there is room. */
  async open(pet: BrowserWindow): Promise<void> {
    if (this.window) {
      this.window.show();
      return this.window.focus();
    }
    const beside = pet.getBounds();
    const {workArea: area} = screen.getDisplayMatching(beside);
    const width = Math.min(480, area.width - 40), height = Math.min(640, area.height - 80);
    const left = beside.x - width;
    const right = Math.min(beside.x + beside.width, area.x + area.width - width);
    const window = this.window = new BrowserWindow({
      width,
      height,
      minWidth: 320,
      minHeight: 320,
      x: left > area.x ? left : right,
      y: area.y + area.height - height - 40,
      title: `${this.name}的聊天室`,
      autoHideMenuBar: true,
      alwaysOnTop: this.store.saved.onTop,
      backgroundColor: '#17121f',
      webPreferences: options(this.folder),
    });
    window.on('closed', () => {
      this.window = null;
    });
    window.on('page-title-updated', (event) => event.preventDefault());
    closed(window.webContents, this.log);
    await window.loadFile(`${this.folder}/chat.html`);
  }

  send(message: ToChat): void {
    this.window?.webContents.send('desk', message);
  }
}
