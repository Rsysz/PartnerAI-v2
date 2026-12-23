/**
 * Runs the window to try a version for tests/test_desktop.py:
 * `electron trial.cjs <library> <version> <folder> <names>`. Nobody sees it, and it takes no focus.
 */
const {deepEqual, equal, notDeepEqual, ok} = require('node:assert/strict');
const {writeFileSync} = require('node:fs');
const Module = require('node:module');
const {join} = require('node:path');
const electron = require('electron');

const {app, BrowserWindow} = electron, folder = process.argv[4];
function quiet(options) {
  const window = new BrowserWindow({...options, focusable: false, skipTaskbar: true, opacity: 0});
  window.setIgnoreMouseEvents(true);
  return window;
}
const load = Module._load, hidden = Object.create(electron, {BrowserWindow: {value: quiet}});
Module._load = (name, ...rest) => (name === 'electron' ? hidden : load(name, ...rest));

const wait = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));
const inside = (code) => BrowserWindow.getAllWindows()[0].webContents.executeJavaScript(code);
const click = (name) => inside(`document.querySelector('button[title="${name}"]').click()`);
const pressed = () => inside(`[...document.querySelectorAll('[aria-pressed="true"]')].map((it) => it.title)`);
async function until(what, test) {
  for (const end = Date.now() + 20_000; Date.now() < end; await wait(50)) if (await test()) return;
  throw new Error(`waited in vain for ${what}`);
}
async function picture(name) {
  const [window] = BrowserWindow.getAllWindows();
  const image = await window.webContents.capturePage(undefined, {stayHidden: true});
  if (name) writeFileSync(join(folder, name), image.toPNG());
  return image.toBitmap();
}

async function play() {
  await until('the buttons', () => BrowserWindow.getAllWindows().length
    && inside(`document.querySelectorAll('button').length > 20`));
  await wait(300);
  const still = await picture();
  deepEqual(await pressed(), []);
  await click('slow');
  await click('wave');
  deepEqual(await pressed(), ['slow', 'wave']);
  await wait(900);
  await picture('trial.png');
  notDeepEqual(await picture(), still);
  await click('slow');
  await until('the end of the gesture', async () => !(await pressed()).length);
  await click('all');
  await until('all of them', async () => (await pressed()).length === 2);
  await click('coat');
  ok((await pressed()).includes('coat'));
  equal(await inside(`document.querySelector('#problem').textContent`), '');
  await click('coat');
  ok(!(await pressed()).includes('coat'));
  app.exit(0);
}
app.whenReady().then(play).catch((error) => {
  process.stderr.write(`${error.stack}\n`);
  app.exit(1);
});
require(join(__dirname, '../../dist/window.cjs'));
