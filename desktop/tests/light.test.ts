import {
  AtlasAttachmentLoader, FakeTexture, Skeleton, SkeletonJson, TextureAtlas, type SkeletonData,
} from '@esotericsoftware/spine-webgl';
import {expect, it} from 'vitest';
import {Chart, fit, kind} from '../character/chart';

/** A head 100 to the right of the origin that leans, with a face of one unit per four pixels. */
function data(measured = true): SkeletonData {
  const regions = 'page.png\nsize: 1000, 1000\nfilter: Linear, Linear\npma: false\n'
    + 'face\nbounds: 0, 500, 100, 100\nshape_skin\nbounds: 100, 200, 300, 300\n'
    + 'shape_hair\nbounds: 500, 0, 300, 300\nrotate: 90\n';
  const atlas = new TextureAtlas(regions);
  for (const page of atlas.pages) page.setTexture(new FakeTexture({width: 1000, height: 1000} as never));
  const flat = {x: 0, y: 0, rotation: -90, width: 360, height: 360};
  const slots = [{name: 'face', bone: 'head', attachment: 'face'}];
  const skin: Record<string, object> = {face: {face: {...flat, width: 100, height: 100}}};
  if (measured) {
    slots.unshift({name: 'shape', bone: 'head'} as never);
    skin['shape'] = {shape_skin: flat, shape_hair: flat};
  }
  return new SkeletonJson(new AtlasAttachmentLoader(atlas)).readSkeletonData({
    skeleton: {spine: '4.3'},
    bones: [{name: 'root'}, {name: 'head', parent: 'root', x: 100, rotation: 90}, {name: 'head_aim', parent: 'root'}],
    slots,
    skins: [{name: 'default', attachments: skin}],
  });
}

it('finds the flat map through more points than it needs', () => {
  const map = fit([0, 0, 1, 0, 0, 1, 1, 1], [[3, 1], [5, 1], [3, 0], [5, 0]]);
  map.forEach((some, i) => expect(some).toBeCloseTo([2, 0, 3, 0, -1, 1][i]!));
});

it('says for the texture of the face which place on the head it shows', () => {
  const its = data(), chart = Chart.of(its)!;
  expect(chart.unit).toBeCloseTo(360 / 1440);
  const [a, b, c, d, e, f] = chart.map(its.defaultSkin!.getAttachment(1, 'face'))!;
  const at = (u: number, v: number) => [a * u + b * v + c, d * u + e * v + f];
  // The middle of the square lies below the eyes, and one unit of the rig is four of the head.
  expect(at(0.05, 0.55)[0]).toBeCloseTo(0);
  expect(at(0.05, 0.55)[1]).toBeCloseTo(171.5);
  expect(at(0.1, 0.5)[0]).toBeCloseTo(200);
  expect(at(0.1, 0.5)[1]).toBeCloseTo(171.5 - 200);
});

it('finds both pictures, also one that lies on its side', () => {
  const chart = Chart.of(data())!;
  const at = ([a, b, c, d, e, f]: Chart['skin'], x: number, y: number) => [a * x + b * y + c, d * x + e * y + f];
  expect(at(chart.skin, 0, 0).map((some) => some * 1000)).toEqual([100, 200].map((some) => expect.closeTo(some)));
  expect(at(chart.skin, 1, 1).map((some) => some * 1000)).toEqual([400, 500].map((some) => expect.closeTo(some)));
  const [left, top] = at(chart.hair, 0, 0), [right, low] = at(chart.hair, 1, 0);
  expect(Math.abs(right! - left!)).toBeCloseTo(0);
  expect(Math.abs(low! - top!)).toBeCloseTo(0.3);
});

it('follows the turn and the lean of the head', () => {
  const its = data(), chart = Chart.of(its)!, skeleton = new Skeleton(its);
  skeleton.setupPose();
  skeleton.updateWorldTransform(0);
  expect(chart.turn(skeleton)).toEqual({yaw: 0, pitch: 0, roll: expect.closeTo(0)});
  expect(chart.middle(skeleton)).toEqual({x: expect.closeTo(100), y: expect.closeTo(0)});
  skeleton.findBone('head_aim')!.pose.x = 50;
  skeleton.findBone('head_aim')!.pose.y = -300;
  skeleton.findBone('head')!.pose.rotation = 80;
  skeleton.updateWorldTransform(0);
  const {yaw, pitch, roll} = chart.turn(skeleton);
  expect(yaw * 180 / Math.PI).toBeCloseTo(12);
  expect(pitch * 180 / Math.PI).toBeCloseTo(-14);
  expect(roll * 180 / Math.PI).toBeCloseTo(10);
});

it('leaves a character alone that was never measured', () => {
  expect(Chart.of(data(false))).toBeNull();
});

it('tells skin, hair and clothes apart', () => {
  expect(['face', 'mouth', 'ear_l', 'hair_front', 'hair_back', 'iris_r', 'coat_topwear', 'shine', 'earwear_l'].map(kind))
    .toEqual(['skin', 'skin', 'skin', 'hair', 'nape', 'eye', 'cloth', 'shine', 'earring']);
  expect(['lash_l', 'brow_r', 'headwear', 'handwear_r', 'legwear'].some((name) => kind(name))).toBe(false);
});
