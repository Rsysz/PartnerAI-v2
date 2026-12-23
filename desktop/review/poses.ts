/** C3 · The page that draws the poses. Each one starts from a freshly loaded character. */
import type {Bundle, Partner} from '../bridge';
import type {Rig} from '../character/rig';
import {Stage} from '../character/stage';

export interface ToPoses {
  bundle: Bundle;
}

export type FromPoses =
  | {type: 'ready'}
  /** A PNG in Base64. */
  | {type: 'picture'; name: string; image: string}
  | {type: 'broken'; problem: string}
  | {type: 'done'};

declare const partner: Partner<ToPoses, FromPoses>;

const FRAME = 1 / 30;
/** Twice the size on the desktop, so that a small gap is visible. */
const SCALE = 2;
const REST = 'rest';

interface Pose {
  name: string;
  clothes: readonly string[];
  face?: string;
  gesture?: string;
}

/** Everything alone, and every gesture both undressed and in all the clothes that fit together. */
function poses(rig: Rig): Pose[] {
  const {animations, emotions, outfits} = rig.abilities;
  const groups: string[][] = [];
  for (const piece of outfits) {
    const group = groups.find((others) => fits(rig, [...others, piece]));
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
  ({name: [gesture ?? REST, ...[...clothes].sort()].join('+'), clothes, gesture});

function fits(rig: Rig, clothes: readonly string[]): boolean {
  try {
    for (const piece of clothes) rig.wear(piece, true);
    return true;
  } catch {
    return false;
  } finally {
    for (const piece of [...rig.worn]) rig.wear(piece, false);
  }
}

/** The frames until a gesture has taken her farthest from how she stands. */
function fullSwing(rig: Rig, gesture: string): number {
  const {bones} = rig.skeleton;
  const rest = bones.map(({appliedPose: {worldX, worldY}}) => ({worldX, worldY}));
  let [best, most] = [0, 0];
  rig.play(gesture);
  for (let frame = 1; rig.busy(); frame++) {
    rig.update(FRAME);
    const far = bones.reduce((sum, {appliedPose: {worldX, worldY}}, i) =>
      sum + Math.hypot(worldX - rest[i]!.worldX, worldY - rest[i]!.worldY), 0);
    if (far > most) [best, most] = [frame, far];
  }
  return best;
}

async function draw(bundle: Bundle): Promise<void> {
  const canvas = document.querySelector('canvas')!;
  const stage = new Stage(canvas);
  const first = await stage.load(bundle);
  const {frame, abilities} = first, unit = (stage.actor!.tall * SCALE) / frame.figure;
  canvas.width = Math.ceil(2 * frame.reach * unit);
  canvas.height = Math.ceil(frame.rise * unit);
  const all = poses(first), frames = new Map<string, number>();
  for (const name of abilities.animations) {
    // Fresh each time, or a change of one gesture would move the moment of those after it.
    frames.set(name, fullSwing(await stage.load(bundle, frame), name));
  }
  for (const {name, clothes, face, gesture} of all) {
    const rig = await stage.load(bundle, frame);
    for (const piece of clothes) rig.wear(piece, true);
    if (face) rig.face(face, true);
    if (gesture) {
      rig.play(gesture);
      for (let i = frames.get(gesture)!; i > 0; i--) rig.update(FRAME);
    }
    stage.draw(0, SCALE);
    // toBlob would wait for an idle moment, which a hidden window may never have.
    partner.send({type: 'picture', name, image: canvas.toDataURL('image/png').split(',')[1]!});
  }
}

partner.listen(({bundle}) => {
  draw(bundle).then(
    () => partner.send({type: 'done'}),
    (error: Error) => partner.send({type: 'broken', problem: error.message}),
  );
});
partner.send({type: 'ready'});
