/** A4 · What the desktop remembers between two starts. Nothing from the conversation is in here. */
import {mkdirSync, readFileSync, renameSync, writeFileSync} from 'node:fs';
import {dirname} from 'node:path';
import type {Source} from '../contracts';
import type {Spot} from './place';

export interface Saved {
  /** Where he put her. Null until the first start has found a place. */
  foot: Spot | null;
  zoom: number;
  onTop: boolean;
  /** False pauses every look, also at granted sources. */
  observe: boolean;
  speakFirst: boolean;
  wander: boolean;
  /** False: she only writes. */
  speakAloud: boolean;
  permissions: string[];
  /** Screens and program names. A window is only granted until it closes or the desktop ends. */
  sources: Source[];
  worn: string[];
}

const START: Saved = {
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
const FITS: Record<keyof Saved, (value: any) => boolean> = {
  foot: (value) => value === null || (Number.isFinite(value?.x) && Number.isFinite(value?.y)),
  zoom: (value) => value >= 0.5 && value <= 2,
  onTop: (value) => typeof value === 'boolean',
  observe: (value) => typeof value === 'boolean',
  speakFirst: (value) => typeof value === 'boolean',
  wander: (value) => typeof value === 'boolean',
  speakAloud: (value) => typeof value === 'boolean',
  permissions: strings,
  sources: (value) => Array.isArray(value) && value.every((source) => lasting(source)),
  worn: strings,
};

function lasting(source: Partial<Source> | null): boolean {
  return (
    typeof source?.source_id === 'string' &&
    typeof source.label === 'string' &&
    (source.kind === 'screen' || source.kind === 'activity')
  );
}

/** A damaged value falls back alone, so one mistake does not reset everything. */
export function restore(text: string): Saved {
  let found: Record<string, unknown> = {};
  try {
    found = Object(JSON.parse(text));
  } catch {
    // an empty or broken file is a first start
  }
  const good = Object.entries(FITS).filter(([key, fits]) => key in found && fits(found[key]));
  return {...structuredClone(START), ...Object.fromEntries(good.map(([key]) => [key, found[key]]))};
}

export class Store {
  readonly saved: Saved;
  private timer: NodeJS.Timeout | null = null;

  constructor(private readonly file: string) {
    let text = '';
    try {
      text = readFileSync(file, 'utf8');
    } catch {
      // the first start
    }
    this.saved = restore(text);
  }

  /** Soon, because dragging changes the place many times a second. */
  save(): void {
    this.timer ??= setTimeout(() => this.flush(), 500);
  }

  flush(): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    mkdirSync(dirname(this.file), {recursive: true});
    const {sources} = this.saved;
    const kept = {...this.saved, sources: sources.filter(lasting)};
    writeFileSync(`${this.file}.new`, JSON.stringify(kept, null, 2));
    renameSync(`${this.file}.new`, this.file);
  }
}
