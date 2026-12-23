import type {AudioChunk, CharacterCue, PlaybackStatus, RigAbilities} from './contracts';
import type {Line} from './input/conversation';
import type {Question} from './input/questions';

export interface SlotSet {
  slots?: Record<string, string>;
  hides?: string[];
  covers?: string[];
  pieces?: string[];
}

export interface Bundle {
  version: string;
  skeleton: object;
  atlas: string;
  texture: Uint8Array;
  sets: Record<string, SlotSet>;
  bust: number;
  gestures: string[];
}

export type Cue = Pick<CharacterCue, 'emotion' | 'animation' | 'outfit'>;
export type Abilities = Omit<RigAbilities, 'type' | 'schema_version'>;
export type Piece = Pick<AudioChunk, 'turn_id' | 'seq' | 'rate' | 'caption'> & {audio: Uint8Array};

export type ToPet =
  | {type: 'load'; bundle: Bundle | null; worn: string[]}
  | {type: 'begin'}
  | {type: 'cue'; cue: Cue}
  | {type: 'say'; text: string; final: boolean; caption: string | null}
  | {type: 'voice'; piece: Piece}
  | {type: 'listen'; on: boolean}
  | {type: 'quiet'}
  | {type: 'note'; text: string}
  | {type: 'ask'; question: Question | null}
  | {type: 'wear'; name: string; on: boolean}
  | {type: 'still'; on: boolean}
  | {type: 'walk'; way: -1 | 0 | 1}
  | {type: 'look'; id: string; media: string};

export type FromPet =
  | {type: 'ready'}
  | {type: 'loaded'; abilities: Abilities}
  | {type: 'broken'; version: string; problem: string}
  | {type: 'touched'; animation: string | null}
  | {type: 'worn'; outfits: string[]}
  | {type: 'answer'; id: string; approved: boolean}
  | ({type: 'played'} & Pick<PlaybackStatus, 'turn_id' | 'seq' | 'state'>)
  | {type: 'heard'; audio: Uint8Array; problem: null}
  | {type: 'heard'; audio: null; problem: 'silence' | 'denied' | 'missing' | 'failed'}
  | {type: 'seen'; id: string; image: string | null; problem: string | null}
  | {type: 'size'; width: number; height: number}
  | {type: 'zoom'; zoom: number}
  | {type: 'through'; on: boolean}
  | {type: 'drag'; phase: 'start' | 'move' | 'end'}
  | {type: 'menu'};

export type ToChat =
  | {type: 'lines'; lines: Line[]}
  | {type: 'line'; line: Line}
  | {type: 'status'; text: string; busy: boolean; listening: boolean};

export type FromChat =
  | {type: 'ready'}
  | {type: 'say'; text: string; image: string | null}
  | {type: 'preview'; image: string | null}
  | {type: 'stop'}
  | {type: 'listen'};

export interface Partner<In, Out> {
  send(message: Out): void;
  listen(take: (message: In) => void): void;
}
