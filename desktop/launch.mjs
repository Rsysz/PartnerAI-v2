// `npm start`: runs dist/ with Electron.
import {spawn} from 'node:child_process';
import electron from 'electron';

const env = {...process.env};
delete env.ELECTRON_RUN_AS_NODE; // VS Code's terminal sets it, and Electron would then be Node
const child = spawn(electron, ['.', ...process.argv.slice(2)], {env, stdio: 'inherit'});
child.once('exit', (code) => {
  process.exitCode = code ?? 1;
});
