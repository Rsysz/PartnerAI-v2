/**
 * A1 · What the agent may look at. Every read names one source, is checked before and after the
 * picture is taken, and never falls back to another source.
 */
import type {Sample, SampleRequest, Source, SourceGrants} from '../contracts';

export class Sources {
  private readonly granted = new Map<string, Source>();

  constructor(
    private readonly parts: {
      paused(): boolean;
      /** One base64 JPEG, or null when the source does not exist any more. */
      capture(source: Source): Promise<string | null>;
      changed(): void;
    },
  ) {}

  get list(): Source[] {
    return [...this.granted.values()];
  }

  get message(): SourceGrants {
    return {schema_version: 1, type: 'SourceGrants', sources: this.list};
  }

  has(id: string): boolean {
    return this.granted.has(id);
  }

  grant(source: Source): void {
    this.restore(source);
    this.parts.changed();
  }

  /** A grant from the last start, which nobody has to be told about. */
  restore(source: Source): void {
    this.granted.set(source.source_id, source);
  }

  revoke(id: string): void {
    if (this.granted.delete(id)) this.parts.changed();
  }

  async sample(request: SampleRequest): Promise<Sample> {
    const {observation_id, source_id, capture} = request;
    const answer = (result: Pick<Sample, 'image' | 'problem'>): Sample =>
      ({schema_version: 1, type: 'Sample', observation_id, source_id, ...result});
    const source = this.granted.get(source_id);
    if (!source) return answer({problem: 'not_granted'});
    if (this.parts.paused()) return answer({problem: 'paused'});
    if (!capture) return answer({});
    if (source.kind === 'activity') return answer({problem: 'failed'}); // it has no picture
    let image: string | null;
    try {
      image = await this.parts.capture(source);
    } catch {
      return answer({problem: 'failed'});
    }
    // The user may have taken it back meanwhile. The picture is then dropped here.
    if (this.granted.get(source_id) !== source) return answer({problem: 'not_granted'});
    if (this.parts.paused()) return answer({problem: 'paused'});
    if (image) return answer({image});
    if (source.kind === 'window') this.revoke(source_id); // Windows may give its number away
    return answer({problem: 'closed'});
  }
}
