import {
  MeshAttachment, RegionAttachment, Skeleton, type SkeletonData, type Slot, Vector2,
} from '@esotericsoftware/spine-webgl';

const SQUARE_SIDE = 1440, AXIS_BELOW_EYES = 171.5;
const FULL_TURN_DEGREES = 24, FULL_NOD_DEGREES = 14, AIM_AT_FULL_TURN = 100;
const CORNERS_IN_SPINE_ORDER = [0, 1, 0, 0, 1, 0, 1, 1];

export type AffineMap = readonly [number, number, number, number, number, number];

export interface Turn {
  yaw: number;
  pitch: number;
  roll: number;
}

export class Chart {
  private constructor(
    readonly skinPicture: AffineMap,
    readonly hairPicture: AffineMap,
    readonly worldPerHeadUnit: number,
    private readonly axis: {x: number; y: number},
    private readonly leanAtRest: number,
    private readonly maps: ReadonlyMap<object, AffineMap>,
  ) {}

  static of(data: SkeletonData): Chart | null {
    const pictures = data.findSlot('shape');
    if (!pictures) return null;
    const skeleton = new Skeleton(data);
    skeleton.setupPose();
    skeleton.updateWorldTransform(0);
    const slot = skeleton.slots[pictures.index]!, head = slot.bone.appliedPose;
    const [skin, hair] = ['shape_skin', 'shape_hair'].map((name) => skeleton.getAttachment(pictures.index, name));
    if (!(skin instanceof RegionAttachment && hair instanceof RegionAttachment)) return null;

    const square = cornersAtRest(skeleton, slot, skin);
    const seat = leastSquaresMap(square.at, pairs(CORNERS_IN_SPINE_ORDER).map(([x, y]) =>
      [(x - 0.5) * SQUARE_SIDE, (y - 0.5) * SQUARE_SIDE + AXIS_BELOW_EYES]));
    const center = pairs(square.at).reduce(([x, y], [a, b]) => [x + a / 4, y + b / 4] as const, [0, 0] as const);
    const local = head.worldToLocal(new Vector2(center[0], center[1]));

    const maps = new Map<object, AffineMap>();
    for (const {slotIndex, attachment} of data.defaultSkin?.getAttachments() ?? []) {
      const its = skeleton.slots[slotIndex]!;
      if (!kindOfSlot(its.data.name)) continue;
      if (!(attachment instanceof MeshAttachment || attachment instanceof RegionAttachment)) continue;
      const {uvs, at} = cornersAtRest(skeleton, its, attachment);
      maps.set(attachment, leastSquaresMap(uvs, pairs(at).map(([x, y]) => applyMap(seat, x, y))));
    }
    const unit = 1 / Math.hypot(seat[0], seat[3]);
    const [on, over] = [square, cornersAtRest(skeleton, slot, hair)]
      .map(({uvs}) => leastSquaresMap(CORNERS_IN_SPINE_ORDER, pairs(uvs)));
    return new Chart(on!, over!, unit, {x: local.x, y: local.y}, angleOf(head), maps);
  }

  mapToHead(attachment: object | null): AffineMap | undefined {
    return attachment ? this.maps.get(attachment) : undefined;
  }

  turningPoint(skeleton: Skeleton): {x: number; y: number} {
    const at = skeleton.findBone('head')!.appliedPose.localToWorld(new Vector2(this.axis.x, this.axis.y));
    return {x: at.x, y: at.y};
  }

  turn(skeleton: Skeleton): Turn {
    const aim = skeleton.findBone('head_aim')?.appliedPose, head = skeleton.findBone('head')!.appliedPose;
    const share = (way = 0) => Math.max(-1, Math.min(1, way / AIM_AT_FULL_TURN)) * Math.PI / 180;
    return {
      yaw: FULL_TURN_DEGREES * share(aim?.x),
      pitch: FULL_NOD_DEGREES * share(aim?.y),
      roll: this.leanAtRest - angleOf(head),
    };
  }
}

export type Kind = 'skin' | 'hair' | 'eye' | 'neck' | 'cloth' | 'nape' | 'shine' | 'earring';
const KIND_BY_SLOT: [RegExp, Kind][] = [
  [/^(face|mouth|ear)(_|$)/, 'skin'], [/^hair_front/, 'hair'], [/^(eyewhite|iris)_/, 'eye'],
  [/^neck$/, 'neck'], [/(^|_)(topwear|neckwear)$/, 'cloth'], [/^hair_back/, 'nape'], [/^shine$/, 'shine'],
  [/^earwear_/, 'earring'],
];
export const kindOfSlot = (slot: string): Kind | undefined => KIND_BY_SLOT.find(([test]) => test.test(slot))?.[1];

function cornersAtRest(skeleton: Skeleton, slot: Slot, attachment: MeshAttachment | RegionAttachment) {
  slot.appliedPose.deform.length = 0;
  const uvs = attachment.sequence.getUVs(0), at = new Float32Array(uvs.length);
  if (attachment instanceof RegionAttachment) {
    attachment.computeWorldVertices(slot, attachment.getOffsets(slot.appliedPose), at, 0, 2);
  } else attachment.computeWorldVertices(skeleton, slot, 0, at.length, at, 0, 2);
  return {uvs, at};
}

const pairs = (flat: ArrayLike<number>) =>
  Array.from({length: flat.length / 2}, (_, i) => [flat[2 * i]!, flat[2 * i + 1]!] as const);
const angleOf = ({a, c}: {a: number; c: number}) => Math.atan2(c, a);
const applyMap = (m: AffineMap, x: number, y: number) =>
  [m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]] as const;

export function leastSquaresMap(from: ArrayLike<number>, to: readonly (readonly [number, number])[]): AffineMap {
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
