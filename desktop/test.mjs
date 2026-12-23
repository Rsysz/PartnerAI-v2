import {spawnSync} from 'node:child_process';
import {realpathSync} from 'node:fs';

const vitest = realpathSync.native('node_modules/vitest/vitest.mjs');
const {status} = spawnSync(process.execPath, [vitest, 'run', ...process.argv.slice(2)], {
  cwd: realpathSync.native('.'),
  stdio: 'inherit',
});
process.exitCode = status ?? 1;
