/**
 * Runs the real program for tests/test_desktop.py: `electron drive.cjs <scenario> <data folder>`.
 *
 * Its windows are really open, because hidden ones are drawn late. But they are transparent, never
 * take the focus and let the mouse through, so they disturb nobody at this computer. Its sound is
 * muted, and its microphone is the file said.wav.
 */
const childProcess = require('node:child_process');
const {EventEmitter} = require('node:events');
const Module = require('node:module');
const {join} = require('node:path');
const electron = require('electron');

const {app, BrowserWindow, ipcMain, Menu, screen} = electron;
const ROOT = join(__dirname, '../..');
const LIMIT = 100_000;
const [scenario, data] = process.argv.slice(2);

if (scenario === 'window') {
  // Another program, which she may look at.
  app.setPath('userData', join(data, 'other'));
  app.whenReady().then(() => new BrowserWindow({
    width: 480, height: 320, focusable: false, skipTaskbar: true, title: 'PartnerAI test',
    backgroundColor: '#204060',
  }));
  return;
}

app.commandLine.appendSwitch('mute-audio');
app.commandLine.appendSwitch('use-fake-device-for-media-stream');
app.commandLine.appendSwitch('use-file-for-fake-audio-capture', join(data, 'said.wav'));

const wait = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

async function until(what, test, limit = 30_000) {
  for (const end = Date.now() + limit; Date.now() < end; await wait(50)) {
    const found = await test();
    if (found) return found;
  }
  throw new Error(`waited in vain for ${what}`);
}

// ── What the program gets instead of the real desktop ──

/** Every start of Python. */
const children = [];
/** What her window was told and what it said, oldest first. */
const sent = [], heard = [];
const cursor = {x: 1000, y: 700};
const keys = new Map();
let opened = null;
const tray = Object.assign(new EventEmitter(), {
  setToolTip() {},
  popUpContextMenu: (menu) => void (opened = menu),
});

function quiet(options) {
  const window = new BrowserWindow({...options, show: false, skipTaskbar: true});
  const showInactive = window.showInactive.bind(window);
  window.setOpacity(0);
  window.setIgnoreMouseEvents(true);
  window.show = window.showInactive = () => {
    showInactive();
    window.setOpacity(0);
  };
  window.focus = () => {};
  window.setIgnoreMouseEvents = (on) => void (window.through = on);
  const send = window.webContents.send.bind(window.webContents);
  window.webContents.send = (channel, message) => {
    sent.push(message);
    send(channel, message);
  };
  if (options.show !== false) window.show();
  return window;
}
Object.setPrototypeOf(quiet, BrowserWindow); // for getAllWindows

const desktop = Object.create(electron, Object.getOwnPropertyDescriptors({
  BrowserWindow: quiet,
  Tray: function () {
    return tray;
  },
  globalShortcut: {register: (key, act) => Boolean(keys.set(key, act))},
}));
const load = Module._load;
Module._load = (name, ...rest) => (name === 'electron' ? desktop : load(name, ...rest));
Menu.prototype.popup = function () {
  opened = this;
};
const {spawn} = childProcess;
childProcess.spawn = (...command) => {
  const child = spawn(...command);
  children.push(child);
  return child;
};
ipcMain.on('window', (_event, message) => heard.push(message));

// ── What a scenario can do ──

const page = (name) => BrowserWindow.getAllWindows()
  .find((window) => window.webContents.getURL().includes(`/${name}.html`));
const inside = (window, code) => window.webContents.executeJavaScript(code);

const clock = performance.now.bind(performance);
let skipped = 0;
performance.now = () => clock() + skipped;

const program = {
  data, children, sent, heard, cursor, keys, tray, wait, until, inside,

  /** Her walks and visits are minutes apart. Everything else keeps the real time. */
  later: (minutes) => void (skipped += minutes * 60_000),
  /** As if Python had said it. */
  python: (message) => void children.at(-1).stdout.emit('data',
    `${JSON.stringify({schema_version: 1, ...message})}\n`),

  get pet() {
    return page('pet');
  },
  get chat() {
    return page('chat');
  },
  /** The version that her window shows. */
  get version() {
    return heard.findLast(({type}) => type === 'loaded')?.abilities.version;
  },

  // The chat

  lines: () => inside(page('chat'),
    "[...document.querySelectorAll('#log p')].map((line) => [line.className, line.textContent])"),
  status: () => inside(page('chat'), "document.querySelector('#status').textContent"),
  write: (text) => inside(page('chat'), `{
    const box = document.querySelector('textarea');
    box.value = ${JSON.stringify(text)};
    box.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}));
  }`),
  /** Until she has finished. Returns the new lines. */
  async talk(text) {
    const before = (await program.lines()).length;
    await program.write(text);
    return until(`an answer to ${text}`, async () => {
      const lines = (await program.lines()).slice(before);
      const done = await inside(page('chat'), "document.querySelector('#stop').hidden");
      return done && lines.length > 1 && lines;
    });
  },

  // The menu

  menu() {
    tray.emit('right-click');
    return opened;
  },
  /** The menu that opens by itself after this. */
  popup(act) {
    act();
    opened = null;
    return until('a menu', () => opened);
  },
  entry(...labels) {
    let item = {submenu: program.menu()};
    for (const label of labels) {
      const {items} = item.submenu;
      item = items.find((candidate) => candidate.label.startsWith(label));
      if (!item) throw new Error(`no ${label} among ${items.map((other) => other.label)}`);
    }
    return item;
  },
  choose: (...labels) => program.entry(...labels).click(),
  /** The checked entries below one entry. */
  checked: (...labels) => program.entry(...labels).submenu.items
    .filter(({checked}) => checked).map(({label}) => label),

  // The character

  /** `type` is Moved, Pressed, Released or Wheel. The coordinates are those of her window. */
  async mouse(type, x, y, more = {}) {
    const tools = page('pet').webContents.debugger;
    if (!tools.isAttached()) tools.attach();
    void tools.sendCommand('Input.dispatchMouseEvent', {type: `mouse${type}`, x, y, ...more});
    await wait(80);
  },
  async click(x, y, button = 'left') {
    await program.mouse('Moved', x, y);
    await until('her to catch the mouse', () => page('pet').through === false);
    await program.mouse('Pressed', x, y, {button, clickCount: 1});
    await program.mouse('Released', x, y, {button, clickCount: 1});
  },
  /** The middle of her soles on the screen. */
  foot() {
    const {x, y, width, height} = page('pet').getBounds();
    return {x: x + width / 2, y: y + height};
  },
  /** What her window shows: the colour of a point, in the coordinates of the window. */
  async picture() {
    const window = page('pet'), {width, height} = window.getBounds();
    const take = () => window.webContents.capturePage(undefined, {stayHidden: true});
    await take(); // it is one frame behind
    await wait(100);
    const image = (await take()).resize({width, height}), pixels = image.toBitmap({scaleFactor: 1});
    return {width, height, at: (x, y) => pixels.subarray((y * width + x) * 4, (y * width + x) * 4 + 4)};
  },
  /** The first and the last column that she covers between two heights, from 0 (soles) to 1. */
  async outline(low = 0.45, high = 0.75, tall = 480) {
    const {width, height, at} = await program.picture();
    const covered = [];
    for (let x = 0; x < width; x++) {
      for (let y = Math.round(height - high * tall); y < height - low * tall; y += 2) {
        if (at(x, y)[3] > 128) {
          covered.push(x);
          break;
        }
      }
    }
    return {left: covered[0], right: covered.at(-1), width, height};
  },

  // Other programs

  /** The same program a second time. Returns its exit code. */
  again: (...words) => new Promise((resolve) => {
    spawn(process.execPath, [ROOT, ...words], {stdio: 'ignore'}).on('exit', resolve);
  }),
  other: () => spawn(process.execPath, [__filename, 'window', data], {stdio: 'ignore'}),
  /** A command of `python -m partnerai.spine`. Returns its exit code. */
  character: (...words) => new Promise((resolve) => {
    const python = join(ROOT, '.venv/Scripts/python.exe');
    spawn(python, ['-X', 'utf8', '-m', 'partnerai.spine', ...words], {cwd: ROOT, stdio: 'ignore'})
      .on('exit', resolve);
  }),
};

function fail(error) {
  process.stderr.write(`${error.stack}\n`);
  app.exit(1);
}

process.env.PARTNERAI_DATA = data;
process.argv.splice(1, Infinity, '.', '--chat');
setTimeout(() => fail(new Error('it took too long')), LIMIT);
app.on('will-quit', (event) => {
  const alive = children.filter(({exitCode, signalCode}) => exitCode === null && signalCode === null);
  if (!alive.length) return;
  event.preventDefault();
  fail(new Error(`${alive.length} Python programs are still running`));
});
app.whenReady().then(async () => {
  screen.getCursorScreenPoint = () => ({...cursor});
  await until('the chat', () => page('chat'));
  await until('Python', async () => (await program.status()) === '');
  await until('the character', () => program.version);
  await wait(300);
  await require('./scenarios.cjs')[scenario](program);
  app.quit();
}).catch(fail);
require(join(ROOT, 'dist/main.cjs'));
