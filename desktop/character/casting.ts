import type {Bundle} from '../bridge';

export const BUILT_IN = 'built-in';

export class Casting {
  private shown: string | null = null;
  private refused: string | null = null;
  private answer: ((problem: string | null) => void) | null = null;
  private work = Promise.resolve();

  constructor(
    private readonly parts: {
      versions(): Promise<string[]>;
      read(version: string): Promise<Bundle>;
      show(bundle: Bundle | null): void;
      problem(text: string): void;
    },
  ) {}

  refresh(): Promise<void> {
    this.work = this.work.then(() => this.choose());
    return this.work;
  }

  restart(): Promise<void> {
    this.shown = this.refused = null;
    this.answer?.('the window was reloaded');
    return this.refresh();
  }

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
