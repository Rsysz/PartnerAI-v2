import {existsSync, readFileSync} from 'node:fs';
import {AtlasAttachmentLoader, SkeletonJson, TextureAtlas} from '@esotericsoftware/spine-webgl';
import {Rig} from '../character/rig';

const SOURCE = 'data/characters/透膚連身衣外套';
const COMPILED = 'out/check/build/skeleton';

export const missing = !existsSync(SOURCE);

const text = (name: string) => readFileSync(`${SOURCE}/${name}`, 'utf8');

export function character(): Rig {
  const document = JSON.parse(text(`${COMPILED}.json`));
  Object.assign(document.animations, JSON.parse(text('motion-overrides.json')));
  const atlas = new TextureAtlas(text(`${COMPILED}.atlas`));
  const data = new SkeletonJson(new AtlasAttachmentLoader(atlas)).readSkeletonData(document);
  return new Rig(data, JSON.parse(text('out/rig/sets.json')));
}
