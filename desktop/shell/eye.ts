/**
 * A1 · Takes the picture that `Sources` allowed. The page of the character captures the one
 * source by its ID, because Electron's own list would take a picture of every window.
 */
import {BrowserWindow, desktopCapturer, session, type WebContents} from 'electron';
import type {Source} from '../contracts';
import type {FromPet, ToPet} from '../bridge';

const LIMIT = 8_000;
/** Until Windows leaves this program's own windows out of a screen (v1). */
const FADE = 150;

type Seen = Extract<FromPet, {type: 'seen'}>;

export class Eye {
  private readonly waiting = new Map<string, (seen: Seen) => void>();

  constructor(
    private readonly page: WebContents,
    private readonly send: (message: ToPet) => void,
    private readonly newId: () => string,
  ) {
    session.defaultSession.setPermissionRequestHandler((contents, permission, respond) => {
      respond(permission === 'display-capture' && contents === page && this.waiting.size > 0);
    });
  }

  async capture(source: Source): Promise<string | null> {
    if (source.kind === 'window') return this.look(source.source_id);
    const display = source.source_id.split(':')[1];
    const thumbnailSize = {width: 0, height: 0}; // only the list
    const screens = await desktopCapturer.getSources({types: ['screen'], thumbnailSize});
    const found = screens.find((candidate) => candidate.display_id === display);
    if (!found) return null;
    const own = BrowserWindow.getAllWindows();
    for (const window of own) window.setContentProtection(true);
    try {
      await new Promise((resolve) => setTimeout(resolve, FADE));
      return await this.look(found.id);
    } finally {
      for (const window of own) if (!window.isDestroyed()) window.setContentProtection(false);
    }
  }

  seen(message: Seen): void {
    this.waiting.get(message.id)?.(message);
  }

  private async look(media: string): Promise<string | null> {
    const id = this.newId();
    try {
      const {image, problem} = await new Promise<Seen>((resolve, reject) => {
        this.waiting.set(id, resolve);
        setTimeout(() => reject(new Error('no picture in time')), LIMIT);
        this.send({type: 'look', id, media});
      });
      if (problem) throw new Error(problem);
      return image;
    } finally {
      this.waiting.delete(id);
    }
  }

  /** What the user may choose from. Only the names are read. */
  async windows(): Promise<Source[]> {
    const own = new Set(BrowserWindow.getAllWindows().map((window) => window.getMediaSourceId()));
    const thumbnailSize = {width: 0, height: 0};
    const found = await desktopCapturer.getSources({types: ['window'], thumbnailSize});
    return found
      .filter((window) => window.name && !own.has(window.id))
      .map(({id, name}) => ({source_id: id, kind: 'window', label: name.slice(0, 300)}));
  }
}
