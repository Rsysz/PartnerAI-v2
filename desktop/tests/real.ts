import {execFileSync} from 'node:child_process';
import {existsSync, readFileSync} from 'node:fs';
import {AtlasAttachmentLoader, SkeletonJson, TextureAtlas} from '@esotericsoftware/spine-webgl';
import {Rig} from '../character/rig';

const SOURCE = 'data/characters/毛衣短裙新版';
const BUILT = '.pytest_cache/desktop-character';

export const missing = !existsSync(SOURCE);

function load() {
  const python = process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python';
  execFileSync(python, ['-X', 'utf8', '-m', 'tests.character', BUILT], {windowsHide: true});
  const text = (name: string) => readFileSync(`${BUILT}/${name}`, 'utf8');
  const document = JSON.parse(text('skeleton.json'));
  const atlas = new TextureAtlas(text('skeleton.atlas'));
  const data = new SkeletonJson(new AtlasAttachmentLoader(atlas)).readSkeletonData(document);
  const {sets, gestures, bust} = JSON.parse(text('sets.json'));
  const made = {sets, gestures, bust: bust.size};
  const {frame} = new Rig(data, made);
  return () => new Rig(data, {...made, frame});
}

export const character = missing ? () => { throw new Error('missing character'); } : load();
