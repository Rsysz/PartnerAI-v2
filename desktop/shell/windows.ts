/** A4 · The two windows: the character on the desktop and the chat. */
import {BrowserWindow, screen, type WebContents} from 'electron';
import type {FromPet, ToChat, ToPet} from '../bridge';
import {aside, boundsAt, LEAP, leaping, onScreen, type Size, type Spot} from './place';
import type {Store} from './store';

const FRAME = 16;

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
  /** Where she stands while she is not at her own place: during a leap, or stepped aside. */
  private away: Spot | null = null;
  private leap: NodeJS.Timeout | null = null;
  private grip: Spot | null = null;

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
    this.window.on('closed', () => this.stopLeap());
    screen.on('display-removed', () => this.settle());
    screen.on('display-metrics-changed', () => this.settle());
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
      case 'size':
        this.size = {width: message.width, height: message.height};
        if (this.away) this.place();
        else this.stand(saved.foot!);
        return;
      case 'zoom':
        saved.zoom = message.zoom;
        return this.store.save();
      case 'through':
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

  aside(on: boolean): void {
    const rest = this.store.saved.foot!;
    if (!on) return this.jump(rest, null);
    const spot = aside(rest, this.area(rest), screen.getAllDisplays().map((d) => d.workArea));
    if (spot) this.jump(spot, spot);
  }

  private area(spot: Spot) {
    const point = {x: Math.round(spot.x), y: Math.round(spot.y)};
    return screen.getDisplayNearestPoint(point).workArea;
  }

  private place(): void {
    if (this.window.isDestroyed()) return;
    this.window.setBounds(boundsAt(this.away ?? this.store.saved.foot!, this.size));
  }

  private stand(spot: Spot): void {
    this.store.saved.foot = onScreen(spot, this.area(spot), this.size);
    this.store.save();
    this.place();
  }

  /** She stays where she is now. Used when somebody grabs her or a screen changes. */
  private settle(): void {
    this.stopLeap();
    const spot = this.away ?? this.store.saved.foot!;
    this.away = null;
    this.stand(spot);
  }

  private jump(to: Spot, stay: Spot | null): void {
    this.stopLeap();
    const from = this.away ?? this.store.saved.foot!;
    const begin = Date.now();
    this.leap = setInterval(() => {
      const part = Math.min(1, (Date.now() - begin) / 1000 / LEAP);
      this.away = part < 1 ? leaping(from, to, part) : stay;
      if (part === 1) this.stopLeap();
      this.place();
    }, FRAME);
  }

  private stopLeap(): void {
    if (this.leap) clearInterval(this.leap);
    this.leap = null;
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
