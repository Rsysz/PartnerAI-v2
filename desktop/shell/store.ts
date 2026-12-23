import {mkdirSync, readFileSync, renameSync, writeFileSync} from 'node:fs';
import {dirname} from 'node:path';
import type {Source} from '../contracts';
import type {Spot} from './place';

export interface Saved {
  foot: Spot | null;
  zoom: number;
  onTop: boolean;
  observe: boolean;
  speakFirst: boolean;
  wander: boolean;
  speakAloud: boolean;
  permissions: string[];
  sources: Source[];
  worn: string[];
}

const FIRST_START: Saved = {
  foot: null,
  zoom: 1,
  onTop: true,
  observe: true,
  speakFirst: true,
  wander: true,
  speakAloud: true,
  permissions: [],
  sources: [],
  worn: [],
};

const strings = (value: unknown) =>
  Array.isArray(value) && value.every((item) => typeof item === 'string');
const IS_VALID: Record<keyof Saved, (value: any) => boolean> = {
  foot: (value) => value === null || (Number.isFinite(value?.x) && Number.isFinite(value?.y)),
  zoom: (value) => value >= 0.5 && value <= 2,
  onTop: (value) => typeof value === 'boolean',
  observe: (value) => typeof value === 'boolean',
  speakFirst: (value) => typeof value === 'boolean',
  wander: (value) => typeof value === 'boolean',
  speakAloud: (value) => typeof value === 'boolean',
  permissions: strings,
  sources: (value) => Array.isArray(value) && value.every((source) => outlivesTheProgram(source)),
  worn: strings,
};

function outlivesTheProgram(source: Partial<Source> | null): boolean {
  return (
    typeof source?.source_id === 'string' &&
    typeof source.label === 'string' &&
    (source.kind === 'screen' || source.kind === 'activity')
  );
}

export function restore(text: string): Saved {
  let found: Record<string, unknown> = {};
  try {
    found = Object(JSON.parse(text));
  } catch {
  }
  const good = Object.entries(IS_VALID).filter(([key, fits]) => key in found && fits(found[key]));
  return {...structuredClone(FIRST_START), ...Object.fromEntries(good.map(([key]) => [key, found[key]]))};
}

export class Store {
  readonly saved: Saved;
  private timer: NodeJS.Timeout | null = null;

  constructor(private readonly file: string) {
    let text = '';
    try {
      text = readFileSync(file, 'utf8');
    } catch {
    }
    this.saved = restore(text);
  }

  save(): void {
    this.timer ??= setTimeout(() => this.flush(), 500);
  }

  flush(): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    mkdirSync(dirname(this.file), {recursive: true});
    const {sources} = this.saved;
    const kept = {...this.saved, sources: sources.filter(outlivesTheProgram)};
    writeFileSync(`${this.file}.new`, JSON.stringify(kept, null, 2));
    renameSync(`${this.file}.new`, this.file);
  }
}
