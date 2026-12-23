/**
 * C3 · Opens a version to try by hand, before it is approved:
 * `electron dist/window.cjs <library> <version> <own folder> <names as JSON>`. It changes nothing.
 */
import {join} from 'node:path';
import {app, BrowserWindow, ipcMain} from 'electron';
import {read} from '../shell/library';
import type {FromTrial, ToTrial} from './trial';

const [library = '', version = '', folder = '', names = '{}'] = process.argv.slice(2);

async function start(): Promise<void> {
  const bundle = await read(library, version);
  const window = new BrowserWindow({
    width: 1100, height: 900, title: `試動作 ${version.slice(0, 12)}`, autoHideMenuBar: true,
    icon: join(__dirname, 'icon.png'), webPreferences: {preload: join(__dirname, 'preload.cjs')},
  });
  window.on('page-title-updated', (event) => event.preventDefault());
  const failed = (problem: string) => {
    process.stderr.write(`${problem}\n`);
    app.exit(1);
  };
  window.webContents.on('render-process-gone', (_event, {reason}) => failed(reason));
  ipcMain.on('window', (_event, message: FromTrial) => {
    if (message.type === 'broken') failed(message.problem);
    else window.webContents.send('desk', {bundle, names: JSON.parse(names)} satisfies ToTrial);
  });
  await window.loadFile(join(__dirname, 'trial.html'));
}

app.setPath('userData', join(folder, 'electron')); // it disappears with the folder
app.on('window-all-closed', () => app.exit(0));
app.whenReady().then(start).catch((error: Error) => {
  process.stderr.write(`${error.message}\n`);
  app.exit(1);
});
