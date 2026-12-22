// `npm run test:desktop`. VS Code opens terminals in `c:\` instead of `C:\`, and Vitest then
// loads itself twice and finds no tests. So it starts from the real path.
import {spawnSync} from 'node:child_process';
import {realpathSync} from 'node:fs';

const vitest = realpathSync.native('node_modules/vitest/vitest.mjs');
const {status} = spawnSync(process.execPath, [vitest, 'run', ...process.argv.slice(2)], {
  cwd: realpathSync.native('.'),
  stdio: 'inherit',
});
process.exitCode = status ?? 1;
