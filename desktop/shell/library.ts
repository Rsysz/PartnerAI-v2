import {createHash} from 'node:crypto';
import {watch} from 'node:fs';
import {mkdir, readFile} from 'node:fs/promises';
import {join} from 'node:path';
import type {Bundle} from '../bridge';

const VERSION = /^[0-9a-f]{64}$/;
const WRITTEN_AFTER_MS = 300;

export async function published(library: string): Promise<string[]> {
  let pointer: {version?: unknown; previous?: unknown};
  try {
    pointer = Object(JSON.parse(await readFile(join(library, 'current.json'), 'utf8')));
  } catch {
    return [];
  }
  return [pointer.version, pointer.previous].filter(
    (id): id is string => typeof id === 'string' && VERSION.test(id),
  );
}

export async function read(library: string, version: string): Promise<Bundle> {
  const file = async (name: string, hash?: string) => {
    const content = await readFile(join(library, version, name));
    if (createHash('sha256').update(content).digest('hex') !== hash) {
      throw new Error(`${name} changed after it was published`);
    }
    return content;
  };
  const {files} = JSON.parse((await file('manifest.json', version)).toString('utf8'));
  const [skeleton, atlas, texture, sets] = await Promise.all(
    ['skeleton.json', 'skeleton.atlas', 'skeleton.png', 'sets.json'].map((name) =>
      file(name, files?.[name]),
    ) as [Promise<Buffer>, Promise<Buffer>, Promise<Buffer>, Promise<Buffer>],
  );
  const extra = JSON.parse(sets.toString('utf8'));
  return {
    version,
    skeleton: JSON.parse(skeleton.toString('utf8')),
    atlas: atlas.toString('utf8'),
    texture: new Uint8Array(texture),
    sets: extra.sets ?? {},
    bust: extra.bust?.size ?? 1,
    gestures: extra.gestures ?? [],
  };
}

export async function callAfterEachSwitch(library: string, changed: () => void): Promise<() => void> {
  await mkdir(library, {recursive: true});
  let timer: NodeJS.Timeout | undefined;
  const watcher = watch(library, (_event, name) => {
    if (name !== 'current.json') return;
    clearTimeout(timer);
    timer = setTimeout(changed, WRITTEN_AFTER_MS);
  });
  return () => {
    clearTimeout(timer);
    watcher.close();
  };
}
