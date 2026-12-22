/**
 * A3 · Chooses which version of the character is on the screen. The old one stays until the
 * window reports that the new one works.
 */
import type {Bundle} from '../bridge';

export const BUILT_IN = 'built-in';

export class Casting {
  private shown: string | null = null;
  private refused: string | null = null;
  private answer: ((problem: string | null) => void) | null = null;
  private work = Promise.resolve();

  constructor(
    private readonly parts: {
      /** The published version and the one before it. */
      versions(): Promise<string[]>;
      read(version: string): Promise<Bundle>;
      /** Null shows the built-in figure, which always works. */
      show(bundle: Bundle | null): void;
      problem(text: string): void;
    },
  ) {}

  /** At the start and after every switch. Calls run one after the other. */
  refresh(): Promise<void> {
    this.work = this.work.then(() => this.choose());
    return this.work;
  }

  /** The window lost everything and starts again. */
  restart(): Promise<void> {
    this.shown = this.refused = null;
    this.answer?.('the window was reloaded');
    return this.refresh();
  }

  /** What the window says about the last bundle. */
  loaded(): void {
    this.answer?.(null);
  }

  broken(problem: string): void {
    this.answer?.(problem);
  }

  private async choose(): Promise<void> {
    const [current, ...older] = await this.parts.versions();
    if (current && current !== this.shown && current !== this.refused) {
      if (await this.attempt(current)) return;
      this.refused = current;
      this.parts.problem('新版角色載入失敗，先用原來的樣子');
    }
    if (this.shown) return;
    for (const version of older) if (await this.attempt(version)) return;
    this.shown = BUILT_IN;
    this.parts.show(null);
  }

  private async attempt(version: string): Promise<boolean> {
    let bundle: Bundle;
    try {
      bundle = await this.parts.read(version);
    } catch {
      return false;
    }
    const problem = await new Promise<string | null>((resolve) => {
      this.answer = resolve;
      this.parts.show(bundle);
    });
    this.answer = null;
    if (problem === null) this.shown = version;
    return problem === null;
  }
}
