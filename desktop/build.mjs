// `npm run build`: bundles each program of the desktop into dist/.
import {copyFile, mkdir} from 'node:fs/promises';
import 'electron'; // downloads the program itself if it is missing, for the review and the tests
import {build} from 'esbuild';

const common = {bundle: true, outdir: 'dist', logLevel: 'warning', charset: 'utf8'};
await mkdir('dist', {recursive: true});
await Promise.all([
  build({
    ...common,
    entryPoints: {
      main: 'desktop/main.ts',
      preload: 'desktop/preload.ts',
      review: 'desktop/review/review.ts',
      window: 'desktop/review/window.ts',
    },
    platform: 'node',
    external: ['electron'],
    outExtension: {'.js': '.cjs'},
  }),
  build({
    ...common,
    entryPoints: {
      pet: 'desktop/pet/pet.ts',
      tap: 'desktop/pet/tap.ts',
      chat: 'desktop/chat/chat.ts',
      poses: 'desktop/review/poses.ts',
      trial: 'desktop/review/trial.ts',
    },
    platform: 'browser',
  }),
  copyFile('desktop/pet/pet.html', 'dist/pet.html'),
  copyFile('desktop/chat/chat.html', 'dist/chat.html'),
  copyFile('desktop/review/review.html', 'dist/review.html'),
  copyFile('desktop/review/trial.html', 'dist/trial.html'),
  copyFile('desktop/icon.png', 'dist/icon.png'),
]);
