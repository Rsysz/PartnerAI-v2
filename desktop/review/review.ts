/**
 * C3 · Draws one version in fixed poses, with the same code that shows it on the desktop:
 * `electron dist/review.cjs <library> <version> <folder>`. The window is never shown.
 */
import {writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {app, BrowserWindow, ipcMain} from 'electron';
import {read} from '../shell/library';
import type {FromPoses, ToPoses} from './poses';

const [library = '', version = '', folder = ''] = process.argv.slice(2);

async function start(): Promise<void> {
  const bundle = await read(library, version);
  const window = new BrowserWindow({
    show: false,
    webPreferences: {preload: join(__dirname, 'preload.cjs'), backgroundThrottling: false},
  });
  await new Promise<void>((resolve, reject) => {
    window.webContents.on('render-process-gone', (_event, {reason}) => reject(new Error(reason)));
    ipcMain.on('window', (_event, message: FromPoses) => {
      if (message.type === 'ready') window.webContents.send('desk', {bundle} satisfies ToPoses);
      if (message.type === 'broken') reject(new Error(message.problem));
      if (message.type === 'done') resolve();
      if (message.type !== 'picture') return;
      try {
        writeFileSync(join(folder, `${message.name}.png`), message.image, 'base64');
      } catch (error) {
        reject(error); // Electron would open a dialog and wait for a click
      }
    });
    void window.loadFile(join(__dirname, 'review.html'));
  });
}

app.setPath('userData', join(folder, 'electron')); // it disappears with the folder
app.whenReady().then(start).then(
  () => app.exit(0),
  (error: Error) => {
    process.stderr.write(`${error.message}\n`);
    app.exit(1);
  },
);
