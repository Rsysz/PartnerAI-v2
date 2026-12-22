/**
 * A3 · Face and clothes. A set replaces or hides slots. The whole combination is resolved before
 * the first slot changes, so a broken set never leaves the character half dressed.
 */
import type {SlotSet} from '../bridge';

interface Slot<T> {
  data: {attachmentName: string | null};
  pose: {setAttachment(attachment: T | null): void};
}

export interface Slots<T> {
  findSlot(name: string): Slot<T> | null;
  getAttachment(slot: string, name: string): T | null;
}

export class Outfits<T> {
  private face: string | null = null;
  private clothes: readonly string[] = [];
  private changed: ReadonlySet<string> = new Set();

  constructor(
    private readonly rig: Slots<T>,
    private readonly sets: Record<string, SlotSet>,
  ) {}

  get worn(): readonly string[] {
    return this.clothes;
  }

  has(name: string): boolean {
    return Object.hasOwn(this.sets, name);
  }

  /** A face without its own set shows the original one. */
  show(face: string): void {
    const next = this.has(face) ? face : null;
    if (next !== this.face) this.apply(next, this.clothes);
  }

  /** Throws and changes nothing when the pieces do not go together. */
  wear(name: string, on: boolean): void {
    if (on === this.clothes.includes(name)) return;
    const others = this.clothes.filter((piece) => piece !== name);
    this.apply(this.face, on ? [...others, name] : others);
  }

  private apply(face: string | null, clothes: readonly string[]): void {
    const wanted = new Map<string, string | null>();
    const claim = (slot: string, attachment: string | null) => {
      if (wanted.has(slot)) throw new Error(`two sets change ${slot}`);
      wanted.set(slot, attachment);
    };
    for (const name of face ? [face, ...clothes] : clothes) {
      if (!this.has(name)) throw new Error(`unknown set ${name}`);
      const {slots = {}, hides = []} = this.sets[name]!;
      for (const [slot, attachment] of Object.entries(slots)) claim(slot, attachment);
      for (const slot of hides) claim(slot, null);
    }
    const updates = [...new Set([...this.changed, ...wanted.keys()])].map((key) => {
      const slot = this.rig.findSlot(key);
      if (!slot) throw new Error(`missing slot ${key}`);
      const name = wanted.has(key) ? wanted.get(key) : slot.data.attachmentName;
      const attachment = name ? this.rig.getAttachment(key, name) : null;
      if (name && !attachment) throw new Error(`missing attachment ${key}/${name}`);
      return {slot, attachment};
    });
    for (const {slot, attachment} of updates) slot.pose.setAttachment(attachment);
    this.changed = new Set(wanted.keys());
    this.face = face;
    this.clothes = clothes;
  }
}
