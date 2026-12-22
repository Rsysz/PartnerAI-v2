/** The desktop entry point: it creates the windows and gives them to the desk. */
import {randomUUID} from 'node:crypto';
import {appendFileSync, mkdirSync, readFileSync, renameSync, statSync} from 'node:fs';
import {join} from 'node:path';
import {app, globalShortcut, ipcMain, Menu, nativeImage, screen, Tray} from 'electron';
import type {FromChat, FromPet} from './bridge';
import {Desk} from './desk';
import {Eye} from './shell/eye';
import {follow, published, read} from './shell/library';
import {menu, type Shell} from './shell/menu';
import {permissions} from './shell/permissions';
import {python} from './shell/python';
import {Store} from './shell/store';
import {ChatWindow, PetWindow} from './shell/windows';

const ROOT = join(__dirname, '..');
const DATA = process.env.PARTNERAI_DATA || join(ROOT, 'data');
const LIBRARY = join(DATA, 'library');
const CHAT_KEY = 'Control+Alt+L';
const LISTEN_KEY = 'Control+Alt+K';
/** `npm start -- --chat` also opens the chat of a program that already runs. */
const CHAT = '--chat';
const LOG = join(DATA, 'logs', 'desktop.log');
const LOG_LIMIT = 1_000_000;

/** Times, states and problems. What was said or seen never goes in here. */
function log(text: string): void {
  appendFileSync(LOG, `${new Date().toISOString()} ${text}\n`);
}

async function start(): Promise<void> {
  const {nickname} = JSON.parse(readFileSync(join(ROOT, 'character', 'profile.json'), 'utf8'));
  const store = new Store(join(DATA, 'desktop.json'));
  const pet = new PetWindow(store, __dirname, log);
  const chat = new ChatWindow(store, __dirname, nickname, log);
  const newId = () => randomUUID();
  const eye = new Eye((message) => pet.send(message), newId);
  const desk = new Desk({
    host: python(ROOT, DATA, log),
    store,
    pet: (message) => pet.send(message),
    chat: (message) => chat.send(message),
    appear: () => pet.appear(),
    aside: (on) => pet.aside(on),
    wander: (attention, box) => pet.wander(attention, box && screen.screenToDipRect(null, box)),
    capture: (source) => eye.capture(source),
    versions: () => published(LIBRARY),
    read: (version) => read(LIBRARY, version),
    newId,
    log,
  });
  permissions(pet.window.webContents, () => eye.looking, () => desk.microphone);
  pet.window.on('hide', () => desk.listen(false));
  pet.window.webContents.on('render-process-gone', () => desk.listen(false));

  ipcMain.on('window', (event, message) => {
    if (event.sender === chat.window?.webContents) desk.fromChat(message as FromChat);
    if (event.sender !== pet.window.webContents) return;
    const {type} = message as FromPet;
    if (type === 'menu') return open(state());
    if (type === 'seen') return eye.seen(message);
    pet.take(message);
    desk.fromPet(message);
  });

  const openChat = () => void chat.open(pet.window);
  const open = (shell: Shell) =>
    Menu.buildFromTemplate(menu(desk, shell)).popup({window: pet.window});
  const state = (): Shell => ({
    name: nickname,
    visible: pet.window.isVisible(),
    screens: screen.getAllDisplays().map(({id, size}, index) => ({
      source_id: `screen:${id}`, kind: 'screen', label: `螢幕 ${index + 1}（${size.width}×${size.height}）`,
    })),
    now: Date.now(),
    openChat,
    toggle: () => pet.toggle(),
    pickWindow: () => void pickWindow(),
    setOnTop: (on) => {
      desk.set({onTop: on});
      pet.setOnTop(on);
      chat.window?.setAlwaysOnTop(on);
    },
    quit: () => app.quit(),
  });
  /** A second menu, because the list takes half a second. */
  async function pickWindow(): Promise<void> {
    const windows = (await eye.windows()).filter(({source_id}) => !desk.sources.has(source_id));
    const items = windows.map((source) =>
      ({label: source.label.slice(0, 60), click: () => desk.sources.grant(source)}));
    const none = {label: '沒有其他視窗', enabled: false};
    Menu.buildFromTemplate(items.length ? items : [none]).popup({window: pet.window});
  }

  const icon = nativeImage.createFromPath(join(__dirname, 'icon.png'));
  const tray = new Tray(icon.resize({width: 32, height: 32}));
  tray.setToolTip(nickname);
  tray.on('click', () => pet.toggle());
  tray.on('right-click', () => tray.popUpContextMenu(Menu.buildFromTemplate(menu(desk, state()))));
  if (!globalShortcut.register(CHAT_KEY, openChat)) log(`${CHAT_KEY} belongs to another program`);
  if (!globalShortcut.register(LISTEN_KEY, () => desk.listen())) log(`${LISTEN_KEY} belongs to another program`);

  app.on('second-instance', (_event, words) => (words.includes(CHAT) ? openChat() : pet.appear()));
  let leaving = false;
  app.on('before-quit', (event) => {
    if (leaving) return;
    leaving = true;
    event.preventDefault(); // Python first unloads its models
    pet.window.hide();
    chat.window?.close();
    store.flush();
    void desk.close().then(() => app.quit());
  });

  desk.start();
  await pet.load();
  if (process.argv.includes(CHAT)) openChat();
  const stop = await follow(LIBRARY, () => desk.published());
  app.on('will-quit', stop);
}

mkdirSync(join(DATA, 'logs'), {recursive: true});
if ((statSync(LOG, {throwIfNoEntry: false})?.size ?? 0) > LOG_LIMIT) renameSync(LOG, `${LOG}.1`);
app.setPath('userData', join(DATA, 'electron'));
if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on('window-all-closed', () => {}); // the tray icon stays until the user leaves
  app.whenReady().then(start).catch((error: Error) => {
    log(`the desktop could not start: ${error.stack}`);
    app.exit(1);
  });
}
