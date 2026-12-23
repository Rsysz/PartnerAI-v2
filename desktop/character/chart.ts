/**
 * A3 · Which place on the head each pixel of her texture shows. The light needs it to look up how
 * deep that place is and where its surface points.
 *
 * Her texture holds two pictures of a square around the head (`partnerai/spine/shape.py`), one for
 * the skin and one for the hair in front. They hang in the skeleton, but no slot shows them. A
 * character without them is drawn as painted.
 */
import {
  MeshAttachment, RegionAttachment, Skeleton, type SkeletonData, type Slot, Vector2,
} from '@esotericsoftware/spine-webgl';

/** As in `shape.py`: side of the square, and how far below the eyes its middle lies. */
const SIDE = 1440, AXIS = 171.5;
/** Full turns to the side and up, as in `relief.py`. The controls reach them at this distance. */
const TURN = 24, NOD = 14, AIM = 100;
/** Of a region, in the order of Spine: lower left, upper left, upper right, lower right. */
const CORNERS = [0, 1, 0, 0, 1, 0, 1, 1];

/** x and y each as u, v and 1 times these. */
export type Map2 = readonly [number, number, number, number, number, number];

export interface Turn {
  /** Radians to the right of the viewer, upwards, and clockwise. */
  yaw: number;
  pitch: number;
  roll: number;
}

export class Chart {
  private constructor(
    /** From the square, 0 to 1 to the right and down, to where each picture lies on the texture. */
    readonly skin: Map2,
    readonly hair: Map2,
    /** One unit of the head in the world of the skeleton. */
    readonly unit: number,
    private readonly axis: {x: number; y: number},
    private readonly lean: number,
    private readonly maps: ReadonlyMap<object, Map2>,
  ) {}

  /** Null when she was never measured. */
  static of(data: SkeletonData): Chart | null {
    const pictures = data.findSlot('shape');
    if (!pictures) return null;
    const skeleton = new Skeleton(data);
    skeleton.setupPose();
    skeleton.updateWorldTransform(0);
    const slot = skeleton.slots[pictures.index]!, head = slot.bone.appliedPose;
    const [skin, hair] = ['shape_skin', 'shape_hair'].map((name) => skeleton.getAttachment(pictures.index, name));
    if (!(skin instanceof RegionAttachment && hair instanceof RegionAttachment)) return null;

    const square = corners(skeleton, slot, skin);
    const seat = fit(square.at, pairs(CORNERS).map(([x, y]) => [(x - 0.5) * SIDE, (y - 0.5) * SIDE + AXIS]));
    const middle = pairs(square.at).reduce(([x, y], [a, b]) => [x + a / 4, y + b / 4] as const, [0, 0] as const);
    const local = head.worldToLocal(new Vector2(middle[0], middle[1]));

    const maps = new Map<object, Map2>();
    for (const {slotIndex, attachment} of data.defaultSkin?.getAttachments() ?? []) {
      const its = skeleton.slots[slotIndex]!;
      if (!kind(its.data.name) || !(attachment instanceof MeshAttachment || attachment instanceof RegionAttachment)) continue;
      const {uvs, at} = corners(skeleton, its, attachment);
      maps.set(attachment, fit(uvs, pairs(at).map(([x, y]) => along(seat, x, y))));
    }
    const unit = 1 / Math.hypot(seat[0], seat[3]);
    const [on, over] = [square, corners(skeleton, slot, hair)].map(({uvs}) => fit(CORNERS, pairs(uvs)));
    return new Chart(on!, over!, unit, {x: local.x, y: local.y}, angle(head), maps);
  }

  /** From the texture to the head, or nothing for a part that does not belong to it. */
  map(attachment: object | null): Map2 | undefined {
    return attachment ? this.maps.get(attachment) : undefined;
  }

  /** The point that the head turns about, in the world. */
  middle(skeleton: Skeleton): {x: number; y: number} {
    const at = skeleton.findBone('head')!.appliedPose.localToWorld(new Vector2(this.axis.x, this.axis.y));
    return {x: at.x, y: at.y};
  }

  turn(skeleton: Skeleton): Turn {
    const aim = skeleton.findBone('head_aim')?.appliedPose, head = skeleton.findBone('head')!.appliedPose;
    const share = (way = 0) => Math.max(-1, Math.min(1, way / AIM)) * Math.PI / 180;
    return {yaw: TURN * share(aim?.x), pitch: NOD * share(aim?.y), roll: this.lean - angle(head)};
  }
}

/** What the light does with a part. */
export type Kind = 'skin' | 'hair' | 'eye' | 'neck' | 'cloth' | 'nape' | 'shine' | 'earring';
const KINDS: [RegExp, Kind][] = [
  [/^(face|mouth|ear)(_|$)/, 'skin'], [/^hair_front/, 'hair'], [/^(eyewhite|iris)_/, 'eye'],
  [/^neck$/, 'neck'], [/(^|_)(topwear|neckwear)$/, 'cloth'], [/^hair_back/, 'nape'], [/^shine$/, 'shine'],
  [/^earwear_/, 'earring'],
];
/** Lines, limbs and accessories only take the colour of the light. */
export const kind = (slot: string): Kind | undefined => KINDS.find(([test]) => test.test(slot))?.[1];

function corners(skeleton: Skeleton, slot: Slot, attachment: MeshAttachment | RegionAttachment) {
  slot.appliedPose.deform.length = 0; // the sliders left that of the usual face
  const uvs = attachment.sequence.getUVs(0), at = new Float32Array(uvs.length);
  if (attachment instanceof RegionAttachment) attachment.computeWorldVertices(slot, attachment.getOffsets(slot.appliedPose), at, 0, 2);
  else attachment.computeWorldVertices(skeleton, slot, 0, at.length, at, 0, 2);
  return {uvs, at};
}

const pairs = (flat: ArrayLike<number>) => Array.from({length: flat.length / 2}, (_, i) => [flat[2 * i]!, flat[2 * i + 1]!] as const);
const angle = ({a, c}: {a: number; c: number}) => Math.atan2(c, a);
const along = (m: Map2, x: number, y: number) => [m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]] as const;

/** The flat map that takes these points to those, with the least error. */
export function fit(from: ArrayLike<number>, to: readonly (readonly [number, number])[]): Map2 {
  const points = pairs(from), count = points.length;
  const [mu, mv, mx, my] = points.reduce((sum, [u, v], i) => [
    sum[0]! + u / count, sum[1]! + v / count, sum[2]! + to[i]![0] / count, sum[3]! + to[i]![1] / count,
  ], [0, 0, 0, 0]) as [number, number, number, number];
  let uu = 0, uv = 0, vv = 0, ux = 0, vx = 0, uy = 0, vy = 0;
  points.forEach(([u, v], i) => {
    const a = u - mu, b = v - mv, x = to[i]![0] - mx, y = to[i]![1] - my;
    uu += a * a; uv += a * b; vv += b * b; ux += a * x; vx += b * x; uy += a * y; vy += b * y;
  });
  const area = uu * vv - uv * uv || 1;
  const row = (p: number, q: number, middle: number) => {
    const a = (p * vv - q * uv) / area, b = (q * uu - p * uv) / area;
    return [a, b, middle - a * mu - b * mv] as const;
  };
  return [...row(ux, vx, mx), ...row(uy, vy, my)];
}
