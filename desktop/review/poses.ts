import type {Bundle, Partner} from '../bridge';
import type {Rig} from '../character/rig';
import {Stage} from '../character/stage';

export interface ToPoses {
  bundle: Bundle;
}

export type FromPoses =
  | {type: 'ready'}
  | {type: 'picture'; name: string; image: string}
  | {type: 'broken'; problem: string}
  | {type: 'done'};

declare const partner: Partner<ToPoses, FromPoses>;

const FRAME_S = 1 / 30;
const PICTURE_SCALE = 2;
const STANDING = 'rest';

interface Pose {
  name: string;
  clothes: readonly string[];
  face?: string;
  gesture?: string;
}

function poses(rig: Rig): Pose[] {
  const {animations, emotions, outfits} = rig.abilities;
  const groups: string[][] = [];
  for (const piece of outfits) {
    const group = groups.find((others) => goTogether(rig, [...others, piece]));
    if (group) group.push(piece);
    else groups.push([piece]);
  }
  const single = outfits.filter((piece) => !groups.some(([only, more]) => only === piece && !more));
  return [
    ...[[], ...groups].flatMap((clothes) =>
      [undefined, ...animations].map((gesture) => pose(clothes, gesture))),
    ...single.map((piece) => pose([piece])),
    ...emotions.map((face) => ({name: `face-${face}`, clothes: [], face})),
  ];
}

const pose = (clothes: readonly string[], gesture?: string): Pose =>
  ({name: [gesture ?? STANDING, ...[...clothes].sort()].join('+'), clothes, gesture});

function goTogether(rig: Rig, clothes: readonly string[]): boolean {
  try {
    for (const piece of clothes) rig.wear(piece, true);
    return true;
  } catch {
    return false;
  } finally {
    for (const piece of [...rig.worn]) rig.wear(piece, false);
  }
}

function framesToFarthest(rig: Rig, gesture: string): number {
  const {bones} = rig.skeleton;
  const rest = bones.map(({appliedPose: {worldX, worldY}}) => ({worldX, worldY}));
  let [best, most] = [0, 0];
  rig.play(gesture);
  for (let frame = 1; rig.busy(); frame++) {
    rig.update(FRAME_S);
    const far = bones.reduce((sum, {appliedPose: {worldX, worldY}}, i) =>
      sum + Math.hypot(worldX - rest[i]!.worldX, worldY - rest[i]!.worldY), 0);
    if (far > most) [best, most] = [frame, far];
  }
  return best;
}

async function drawAll(bundle: Bundle): Promise<void> {
  const canvas = document.querySelector('canvas')!;
  const stage = new Stage(canvas);
  const first = await stage.load(bundle);
  const {frame, abilities} = first, unit = (stage.actor!.tall * PICTURE_SCALE) / frame.figure;
  canvas.width = Math.ceil(2 * frame.reach * unit);
  canvas.height = Math.ceil(frame.rise * unit);
  const all = poses(first), frames = new Map<string, number>();
  for (const name of abilities.animations) {
    frames.set(name, framesToFarthest(await stage.load(bundle, frame), name));
  }
  for (const {name, clothes, face, gesture} of all) {
    const rig = await stage.load(bundle, frame);
    for (const piece of clothes) rig.wear(piece, true);
    if (face) rig.face(face, true);
    if (gesture) {
      rig.play(gesture);
      for (let i = frames.get(gesture)!; i > 0; i--) rig.update(FRAME_S);
    }
    stage.draw(0, PICTURE_SCALE);
    partner.send({type: 'picture', name, image: canvas.toDataURL('image/png').split(',')[1]!});
  }
}

partner.listen(({bundle}) => {
  drawAll(bundle).then(
    () => partner.send({type: 'done'}),
    (error: Error) => partner.send({type: 'broken', problem: error.message}),
  );
});
partner.send({type: 'ready'});
