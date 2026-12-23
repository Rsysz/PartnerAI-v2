/** What the main process and its two windows tell each other. Python's messages are in contracts.ts. */
import type {AudioChunk, CharacterCue, PlaybackStatus, RigAbilities} from './contracts';
import type {Line} from './input/conversation';
import type {Question} from './input/questions';

export interface SlotSet {
  slots?: Record<string, string>;
  hides?: string[];
  /** A whole costume: these other sets together. */
  pieces?: string[];
}

/** The files of one published character. */
export interface Bundle {
  version: string;
  skeleton: object;
  atlas: string;
  texture: Uint8Array;
  sets: Record<string, SlotSet>;
  bust: number;
  /** Animations that Python wrote into the rig to be added on top of idling. */
  gestures: string[];
}

export type Cue = Pick<CharacterCue, 'emotion' | 'animation' | 'outfit'>;
export type Abilities = Omit<RigAbilities, 'type' | 'schema_version'>;
/** One piece of her voice, with its 16-bit mono samples. */
export type Piece = Pick<AudioChunk, 'turn_id' | 'seq' | 'rate' | 'caption'> & {audio: Uint8Array};

export type ToPet =
  /** Without a bundle the built-in figure appears. */
  | {type: 'load'; bundle: Bundle | null; worn: string[]}
  /** Somebody begins to speak, so whatever was going on is over. */
  | {type: 'begin'}
  | {type: 'cue'; cue: Cue}
  /** The reply so far. With a caption her voice follows, and the bubble shows only that part. */
  | {type: 'say'; text: string; final: boolean; caption: string | null}
  /** Plays after the pieces before it. */
  | {type: 'voice'; piece: Piece}
  /** Open the microphone until the user has said something, or close it and forget what it heard. */
  | {type: 'listen'; on: boolean}
  | {type: 'quiet'}
  /** Something the program has to tell. She does not say it herself. */
  | {type: 'note'; text: string}
  | {type: 'ask'; question: Question | null}
  | {type: 'wear'; name: string; on: boolean}
  | {type: 'still'; on: boolean}
  /** Her window begins to go to the left (-1) or right (1), or has stopped. Her legs follow. */
  | {type: 'walk'; way: -1 | 0 | 1}
  /** Take one picture of exactly this source. */
  | {type: 'look'; id: string; media: string};

export type FromPet =
  | {type: 'ready'}
  | {type: 'loaded'; abilities: Abilities}
  | {type: 'broken'; version: string; problem: string}
  | {type: 'touched'; animation: string | null}
  | {type: 'worn'; outfits: string[]}
  | {type: 'answer'; id: string; approved: boolean}
  | ({type: 'played'} & Pick<PlaybackStatus, 'turn_id' | 'seq' | 'state'>)
  /** What the user said, as 16-bit mono samples at 16 kHz, or null and the reason. */
  | {type: 'heard'; audio: Uint8Array; problem: null}
  | {type: 'heard'; audio: null; problem: 'silence' | 'denied' | 'missing' | 'failed'}
  /** A JPEG in Base64, or null when the source does not exist any more. */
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
  /** The waiting JPEG in Base64, in case he speaks instead of typing. */
  | {type: 'preview'; image: string | null}
  | {type: 'stop'}
  /** The microphone button. */
  | {type: 'listen'};

/** What the preload script gives a window. */
export interface Partner<In, Out> {
  send(message: Out): void;
  listen(take: (message: In) => void): void;
}
