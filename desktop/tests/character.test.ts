import {
  AtlasAttachmentLoader, Skeleton, SkeletonJson, TextureAtlas,
} from '@esotericsoftware/spine-webgl';
import {describe, expect, test, vi} from 'vitest';
import type {Cue} from '../bridge';
import {Controller, type Player} from '../character/controller';
import {fixture} from '../character/fixture';
import {Motion} from '../character/motion';
import {HEIGHTS_PER_S, START_OR_STOP_S} from '../character/walking';
import {Outfits} from '../character/outfits';
import {Rig} from '../character/rig';
import {character, missing} from './real';

const read = (document: object) =>
  new SkeletonJson(new AtlasAttachmentLoader(new TextureAtlas(''))).readSkeletonData(document);

const BONES = ['hip', 'chest', 'head', 'sleeve_r0', 'sleeve_r1', 'sleeve_l0', 'sleeve_l1', 'boob_r', 'boob_l'];
const body = (more: object = {}) => read({
  skeleton: {spine: '4.3.13'},
  bones: [{name: 'root'}, ...BONES.map((name) => ({name, parent: 'root'}))],
  ...more,
});

describe('the feel of the springs, as approved on 20 December 2026', () => {
  const FRAME = 1 / 60;

  test('a push from the side', () => {
    const skeleton = new Skeleton(body()), motion = new Motion(skeleton, 1000, 1);
    const bone = skeleton.findBone('boob_r')!;
    motion.addOffsets(FRAME);
    skeleton.findBone('hip')!.pose.x = 12;
    const series = Array.from({length: 600}, () => {
      motion.takeBackOffsets();
      motion.addOffsets(FRAME);
      return Math.abs(bone.pose.x);
    });
    const peak = Math.max(...series);
    const seconds = series.findLastIndex((value) => value > peak * 0.1) * FRAME;
    expect(peak).toBeGreaterThan(0.5);
    expect(Math.abs(seconds - 2.2)).toBeLessThanOrEqual(FRAME);
  });

  test.each([1 / 60, 1 / 30, 1 / 20])('hips that sway to music do not swing it ever higher, %f', (frame) => {
    const skeleton = new Skeleton(body()), motion = new Motion(skeleton, 1000, 1);
    const [hip, bone] = [skeleton.findBone('hip')!, skeleton.findBone('boob_r')!];
    let most = 0;
    for (let time = 0; time < 12; time += frame) {
      motion.takeBackOffsets();
      hip.pose.x = 25 * Math.sin(time * 6.7);
      motion.addOffsets(frame);
      most = Math.max(most, Math.abs(bone.pose.x));
    }
    expect(most).toBeGreaterThan(8);
    expect(most).toBeLessThan(28);
  });

  test('the rig’s own physics leaves the chest to the springs', () => {
    const phys = (name: string, bone: string) => ({name, type: 'physics', bone, y: 1});
    const skeleton = new Skeleton(body({constraints: [phys('boob_r_phys', 'boob_r'), phys('hair_front_1_0', 'head')]}));
    new Motion(skeleton, 1000, 1);
    expect(skeleton.physics.map((constraint) => constraint.pose.mix)).toEqual([0, 1]);
  });
});

const FRAME = {center: 0, bottom: 0, width: 400, height: 1040, figure: 1000, reach: 200, rise: 1040};

describe('gestures', () => {
  test('each built-in gesture moves the character and leaves nothing behind', () => {
    for (const name of ['wave', 'nod', 'bow']) {
      const data = read(fixture);
      const rig = new Rig(data, {frame: FRAME}), idle = new Rig(data, {frame: FRAME});
      expect([rig.play(name), rig.playing]).toEqual([true, name]);
      const turns = () => rig.skeleton.bones.map(({pose}, i) =>
        Math.abs(pose.rotation - idle.skeleton.bones[i]!.pose.rotation));
      let most = 0;
      for (let i = 0; i < 90; i++) {
        rig.update(1 / 30);
        idle.update(1 / 30);
        most = Math.max(most, ...turns());
      }
      expect(most, name).toBeGreaterThan(1);
      expect([rig.busy(), Math.max(...turns())], name).toEqual([false, 0]);
    }
  });

  test('the window has room for the widest clothes', () => {
    const box = (width: number, height: number, x = 0) => ({path: 'box', width, height, x});
    const atlas = new TextureAtlas('doll.png\nsize: 8, 8\nbox\nbounds: 0, 0, 8, 8\n');
    const data = new SkeletonJson(new AtlasAttachmentLoader(atlas)).readSkeletonData({
      skeleton: {spine: '4.3.13'},
      bones: [{name: 'root'}, {name: 'chest', parent: 'root'}, {name: 'sleeve_r0', parent: 'chest', x: -90},
        {name: 'sleeve_r1', parent: 'sleeve_r0', rotation: -110}],
      animations: {reach: {bones: {sleeve_r1: {rotate: [{}, {time: 0.5, value: -70}, {time: 1}]}}}},
      slots: [['body', 'root'], ['arm', 'sleeve_r1']].map(([name, bone]) => ({name, bone, attachment: name})),
      skins: [{name: 'default', attachments: {
        body: {body: box(200, 1000)}, arm: {arm: box(200, 40, 100), wide: box(300, 90, 150)},
      }}],
    });
    const {reach, ...rest} = new Rig(data).frame;
    const {reach: dressed, ...same} = new Rig(data, {sets: {coat: {slots: {arm: 'wide'}}}}).frame;
    expect(reach).toBeGreaterThan(rest.width / 2);
    expect(dressed).toBeGreaterThan(reach * 1.2);
    expect(same).toEqual(rest);
  });

  test('a hand that became a fist opens again, also when the gesture is cut short', () => {
    const skin = Object.fromEntries(['hand_r', 'fist'].map((name) => [
      name === 'fist' ? 'hand_r_shape' : name, {[name]: {type: 'point'}},
    ]));
    const rig = new Rig(body({
      slots: [{name: 'hand_r', bone: 'sleeve_r1', attachment: 'hand_r'}, {name: 'hand_r_shape', bone: 'sleeve_r1'}],
      skins: [{name: 'default', attachments: skin}],
      animations: {idle: {}, nod: {bones: {head: {rotate: [{}, {time: 1, value: 4}]}}}, cheer: {
        slots: {
          hand_r: {alpha: [{value: 1, curve: 'stepped'}, {time: 0.2, value: 0, curve: 'stepped'}, {time: 1.8, value: 1}]},
          hand_r_shape: {attachment: [{name: null}, {time: 0.2, name: 'fist'}, {time: 1.8, name: null}]},
        },
        bones: {chest: {rotate: [{}, {time: 2, value: 1}]}},
      }},
    }));
    const hand = () => rig.skeleton.slots.map(({appliedPose: {color, attachment}}) => [color.a, attachment?.name]);
    const open = [[1, 'hand_r'], [1, undefined]], fist = [[0, 'hand_r'], [1, 'fist']];
    const run = (seconds: number) => {
      for (let time = 0; time < seconds; time += 1 / 30) rig.update(1 / 30);
    };
    for (const end of [() => rig.stop(), () => rig.play('nod'), () => run(1.5)]) {
      rig.play('cheer');
      run(1);
      expect(hand()).toEqual(fist);
      end();
      run(0.5);
      expect(hand()).toEqual(open);
    }
  });

  test('a new face comes while the lids are closed', () => {
    const rig = new Rig(body({
      bones: [{name: 'root'}, ...[...BONES, 'lids_aim'].map((name) => ({name, parent: 'root'}))],
      slots: [{name: 'mouth', bone: 'head', attachment: 'mouth'}],
      skins: [{name: 'default', attachments: {mouth: {
        mouth: {type: 'point'}, smile: {type: 'point'}, pout: {type: 'point'},
      }}}],
    }), {frame: FRAME, sets: {happy: {slots: {mouth: 'smile'}}, angry: {slots: {mouth: 'pout'}}}});
    const mouth = () => rig.skeleton.findSlot('mouth')!.pose.attachment?.name;
    const lids = () => rig.skeleton.findBone('lids_aim')!.pose.y;
    const watch = () => Array.from({length: 40}, () => {
      const before = mouth();
      rig.update(0.01);
      return {changed: mouth() !== before, closed: 0 - lids()};
    });
    rig.face('happy');
    const seen = watch();
    expect(mouth()).toBe('smile');
    expect(seen.filter(({changed}) => changed)).toEqual([{changed: true, closed: 100}]);
    expect([seen[0]!.closed < 20, seen.at(-1)!.closed]).toEqual([true, 0]);
    rig.face('happy');
    expect(watch().every(({closed}) => !closed)).toBe(true);
    rig.face('angry');
    rig.update(0.03);
    rig.face('calm');
    expect(watch().filter(({changed}) => changed)).toHaveLength(1);
    expect(mouth()).toBe('mouth');
    rig.face('angry', true);
    expect(mouth()).toBe('pout');
  });

  test('the built-in rig only offers its own gestures', () => {
    const rig = new Rig(read(fixture), {frame: FRAME});
    expect(rig.abilities.animations.sort()).toEqual(['bow', 'nod', 'wave']);
    expect([rig.play('jump'), rig.play('idle'), rig.play('constructor')]).toEqual([false, false, false]);
  });
});

describe.skipIf(missing)('the real character', () => {
  const FRAME = 1 / 30;
  const run = (rig: Rig, seconds: number) => {
    for (let time = 0; time < seconds; time += FRAME) rig.update(FRAME);
  };
  const perform = (rig: Rig, name: string, each: () => void) => {
    expect(rig.play(name), name).toBe(true);
    expect(rig.playing).toBe(name);
    for (let time = 0; rig.busy(); time += FRAME) {
      expect(time, name).toBeLessThan(12);
      rig.update(FRAME);
      each();
    }
  };
  const wearing = (rig: Rig) => Object.fromEntries(rig.skeleton.slots
    .filter(({data, pose}) => pose.attachment?.name !== data.attachmentName)
    .map(({data, pose}) => [data.name, pose.attachment?.name]));

  test('offers the book gestures and outfits, keeping loops and sliders private', () => {
    const {abilities: {animations, outfits, emotions}, skeleton} = character();
    expect(animations.toSorted()).toEqual([
      'bounce', 'bow', 'cheer', 'clap', 'dance', 'giggle', 'heart', 'idea', 'jump', 'look', 'nod',
      'okay', 'peace', 'praise', 'shake', 'shrug', 'shy', 'stretch', 'sulk', 'swaystep', 'think', 'tilt', 'wave',
    ]);
    for (const name of [...animations, 'idle', 'sway', 'alive', 'head_x', 'body_y', 'lids', 'mouth_y']) {
      expect(skeleton.data.findAnimation(name), name).not.toBeNull();
    }
    expect(outfits).toEqual(expect.arrayContaining(['antlers', 'coat', 'skirt']));
    expect(emotions).toContain('happy');
  });

  test.each(['jump', 'bounce'])('the chest stays small and settles soon after %s', (name) => {
    const rig = character(), idle = character();
    const chest = (it: Rig) => it.skeleton.findBone('boob_r')!.pose.y;
    expect(rig.play(name)).toBe(true);
    const series = Array.from({length: 600}, () => {
      rig.update(1 / 60);
      idle.update(1 / 60);
      return Math.abs(chest(rig) - chest(idle));
    });
    const peak = Math.max(...series);
    expect(peak).toBeGreaterThan(5);
    expect(peak / rig.frame.figure).toBeLessThan(0.025);
    expect(series.findLastIndex((value) => value > peak * 0.1) / 60).toBeLessThan(3.6);
  });

  function wave() {
    const rig = character(), idle = character();
    rig.play('wave');
    const turn = (name: string) =>
      rig.skeleton.findBone(name)!.pose.rotation - idle.skeleton.findBone(name)!.pose.rotation;
    const samples = Array.from({length: 180}, () => {
      rig.update(1 / 60);
      idle.update(1 / 60);
      return {arm: turn('sleeve_r1'), wrist: turn('sleeve_r2')};
    });
    expect(rig.playing).toBeNull();
    return samples;
  }

  function swings(turns: number[], atLeast: number): number {
    let count = 0, up = true, furthest = turns[0]!;
    for (const turn of turns) {
      if (up ? turn < furthest : turn > furthest) furthest = turn;
      else if (Math.abs(turn - furthest) >= atLeast) [count, up, furthest] = [count + 1, !up, turn];
    }
    return count + 1;
  }

  test('the forearm rises past 90°, waves at least three times and returns to rest', () => {
    const samples = wave();
    const raised = samples.map(({arm}) => arm).filter((arm) => arm < -90);
    expect(swings(raised, 15)).toBeGreaterThanOrEqual(6);
    expect(samples.at(-1)!.arm).toBeCloseTo(0, 9);
  });

  test('the wrist trails the forearm by 80 ms and bends no more than 16°', () => {
    const samples = wave();
    const peak = (part: 'arm' | 'wrist') => {
      const turns = samples.map((sample) => sample[part]);
      return turns.indexOf(Math.min(...turns));
    };
    expect(Math.abs((peak('wrist') - peak('arm')) / 60 - 0.08)).toBeLessThanOrEqual(1 / 60);
    expect(Math.max(...samples.map(({wrist}) => Math.abs(wrist)))).toBeLessThanOrEqual(16);
    expect(samples.at(-1)!.wrist).toBeCloseTo(0, 9);
  });

  test('the forearm stays at the elbow as the upper arm shortens during a wave', () => {
    const rig = character();
    const arm = rig.skeleton.findBone('sleeve_r0')!, elbow = rig.skeleton.findBone('sleeve_r1')!;
    let shortest = 1;
    perform(rig, 'wave', () => {
      shortest = Math.min(shortest, arm.pose.scaleX);
      const {worldX, worldY, a, b, c, d} = arm.appliedPose;
      const {x, y} = elbow.data.setupPose;
      expect(elbow.appliedPose.worldX).toBeCloseTo(worldX + a * x + b * y, 9);
      expect(elbow.appliedPose.worldY).toBeCloseTo(worldY + c * x + d * y, 9);
      expect(elbow.pose.scaleX).toBe(1);
    });
    expect(shortest).toBeCloseTo(0.84, 6);
  });

  test.each(['swaystep', 'bounce', 'jump'])('%s shortens both bones of a leg alike and on X only', (name) => {
    const rig = character();
    const legs = ['leg_r0', 'leg_r1', 'leg_l0', 'leg_l1'].map((part) => rig.skeleton.findBone(part)!);
    let shortest = 1;
    perform(rig, name, () => {
      legs.forEach(({pose, data}, i) => {
        const {x, y, rotation} = data.setupPose, {scaleX} = legs[i - i % 2]!.pose;
        expect(pose).toMatchObject({x, y, rotation, scaleX, scaleY: 1});
        shortest = Math.min(shortest, scaleX);
      });
    });
    expect(shortest).toBeLessThan(1);
  });

  test('every gesture moves her visibly and ends where idling would be', () => {
    const rig = character(), idle = character();
    const joints = (it: Rig) => [
      'root', 'hip', 'head', 'head_aim', 'body_aim', 'gaze_aim', 'eye_r',
      'sleeve_r0', 'sleeve_r1', 'sleeve_l0', 'sleeve_l1',
    ].flatMap((name) => {
      const {x, y, rotation} = it.skeleton.findBone(name)!.pose;
      return [x, y, rotation];
    });
    const apart = () => {
      const other = joints(idle);
      return Math.max(...joints(rig).map((value, i) => Math.abs(value - other[i]!)));
    };
    for (const name of rig.abilities.animations) {
      let most = 0;
      perform(rig, name, () => {
        idle.update(FRAME);
        most = Math.max(most, apart());
      });
      expect(most, name).toBeGreaterThan(3);
      run(rig, 1);
      run(idle, 1);
      expect(apart(), name).toBeLessThan(0.01);
    }
  });

  test('walking, she lifts one foot after the other, crosses her legs, and a foot on the ground does not slide', () => {
    const rig = character(), {figure} = rig.frame;
    const usual = rig.skeleton.drawOrder.pose.map(({data: {name}}) => name);
    const feet = ['foot_r', 'foot_l'].map((name) => rig.skeleton.findBone(name)!);
    const at = () => feet.map(({appliedPose: {worldX, worldY}}) => ({x: worldX, y: worldY}));
    for (const way of [1, -1] as const) {
      run(rig, 1);
      const rest = at();
      rig.walk(way);
      run(rig, START_OR_STOP_S);
      const lifted = [0, 0];
      let before = at(), crossed = false;
      for (let time = 0; time < 3; time += FRAME) {
        rig.update(FRAME);
        const now = at(), window = way * HEIGHTS_PER_S * figure * FRAME;
        const up = now.map(({y}, i) => y - rest[i]!.y > figure * 0.002);
        expect(Math.min(...now.map(({y}, i) => y - rest[i]!.y)), 'she never flies').toBeLessThan(figure * 0.011);
        crossed ||= now[0]!.x > now[1]!.x;
        up.forEach((is, i) => {
          if (is) lifted[i]!++;
          else if (before[i]!.y - rest[i]!.y < figure * 0.002) {
            expect(Math.abs(now[i]!.x - before[i]!.x + window)).toBeLessThan(figure * 0.002);
          }
        });
        before = now;
      }
      expect(Math.min(...lifted)).toBeGreaterThan(20);
      expect(crossed).toBe(true);
      const order = rig.skeleton.drawOrder.pose.map(({data: {name}}) => name);
      expect(order.indexOf('shin_r') > order.indexOf('thigh_l'), 'the near leg covers the far one').toBe(way > 0);
      rig.walk(0);
      run(rig, 1);
      at().forEach(({x}, i) => expect(Math.abs(x - rest[i]!.x)).toBeLessThan(figure * 0.002));
      expect(rig.skeleton.drawOrder.pose.map(({data: {name}}) => name)).toEqual(usual);
    }
  });

  test('stopping a gesture immediately returns control to the idle animation', () => {
    for (const name of ['wave', 'stretch']) {
      const rig = character(), idle = character();
      const angle = (it: Rig) => it.skeleton.findBone('sleeve_r1')!.pose.rotation;
      rig.play(name);
      run(rig, 1);
      run(idle, 1);
      expect(Math.abs(angle(rig) - angle(idle)), name).toBeGreaterThan(20);
      rig.stop();
      expect(rig.busy()).toBe(false);
      run(rig, 0.3);
      run(idle, 0.3);
      expect(Math.abs(angle(rig) - angle(idle)), name).toBeLessThan(5);
    }
  });

  test('the window is wide enough for every gesture in all her clothes', () => {
    const rig = character();
    const {center, width, reach} = rig.frame;
    let farthest = 0;
    for (const clothes of [[], ['antlers', 'coat', 'skirt']]) {
      for (const piece of clothes) rig.wear(piece, true);
      for (const name of rig.abilities.animations) {
        perform(rig, name, () => {
          const box = rig.skeleton.getBoundsRect();
          farthest = Math.max(farthest, center - box.x, box.x + box.width - center);
        });
      }
    }
    expect(farthest).toBeGreaterThan(width / 2);
    expect(reach).toBeGreaterThanOrEqual(farthest);
    expect(reach).toBeLessThan(farthest * 1.1);
  });

  test('her fringe swings after every gesture that moves her head', () => {
    for (const name of ['shake', 'tilt', 'jump', 'bounce', 'dance', 'bow', 'nod', 'look']) {
      const [rig, stiff] = [character(), character()];
      for (const constraint of stiff.skeleton.physics) constraint.pose.mix = 0;
      const lag = (strand: string) => {
        const angle = (it: Rig) => it.skeleton.findBone(strand)!.appliedPose.getWorldRotationX();
        return angle(rig) - angle(stiff);
      };
      const follow = () => {
        let swing = 0, spreading = 0, last = 0;
        for (let i = 0; i < 60; i++) {
          for (const each of [rig, stiff]) each.update(FRAME);
          const right = lag('hair_front_1_2'), left = lag('hair_front_2_2');
          swing = Math.max(swing, Math.abs(right), Math.abs(left));
          if (i) spreading = Math.max(spreading, Math.abs(right - left - last) / FRAME);
          last = right - left;
        }
        return name === 'nod' || name === 'bow' ? spreading : swing;
      };
      const idle = follow();
      for (const each of [rig, stiff]) each.play(name);
      expect(follow(), name).toBeGreaterThan(Math.max(2, idle * 1.5));
    }
  });

  test('her clothes go on over each other and come off again', () => {
    const rig = character();
    const coat = {
      forearm_l: 'coat_forearm_l', forearm_r: 'coat_forearm_r', topwear: 'coat_topwear',
      hand_l: 'coat_hand_l', hand_r: 'coat_hand_r', upperarm_l: 'coat_upperarm_l', upperarm_r: 'coat_upperarm_r',
    };
    const antlers = {
      earwear_l: expect.stringMatching(/^earwear_l_/), earwear_r: expect.stringMatching(/^earwear_r_/),
      headwear: expect.stringMatching(/^headwear_/),
    };
    rig.wear('coat', true);
    run(rig, 0.2);
    expect(wearing(rig)).toEqual(coat);
    rig.wear('antlers', true);
    expect(wearing(rig)).toEqual({...coat, ...antlers});
    rig.play('wave');
    run(rig, 3);
    rig.wear('coat', false);
    expect([wearing(rig), rig.worn]).toEqual([antlers, ['antlers']]);
    rig.wear('antlers', false);
    expect(wearing(rig)).toEqual({});
  });

  test('her mouth follows the voice and closes again', () => {
    const rig = character(), mouth = rig.skeleton.findBone('mouth_aim')!;
    const say = (open: number) => {
      for (let i = 0; i < 20; i++) {
        rig.speak(open);
        rig.update(FRAME);
      }
      return 0 - mouth.pose.y;
    };
    expect([say(1), say(0.5), say(0)]).toEqual([100, 50, 0]);
  });
});

test('new lips follow the voice, open faster than they close, and end closed', () => {
  const bones = ['mouth', 'mouth_aim'].map((name) => ({name, parent: 'root'}));
  const frame = {center: 0, bottom: 0, width: 1, height: 1, figure: 1000, reach: 1, rise: 1};
  const rig = new Rig(body({bones: [{name: 'root'}, ...bones]}), {frame});
  const mouth = rig.skeleton.findBone('mouth')!.pose, aim = rig.skeleton.findBone('mouth_aim')!.pose;
  const until = (open: number, there: () => boolean) => {
    let frames = 0;
    for (; !there() && frames < 60; frames++) {
      rig.speak(open);
      rig.update(1 / 60);
    }
    return frames;
  };
  const opening = until(1, () => aim.y < -90), first = aim.x;
  const closing = until(0, () => aim.y > -10);
  expect(opening).toBeLessThan(closing);
  expect(closing).toBeLessThan(10);
  until(1, () => aim.y < -90);
  expect(Math.abs(aim.x - first)).toBeGreaterThan(5);
  until(0, () => aim.y === 0);
  expect([aim.x, 0 - aim.y, mouth.scaleY]).toEqual([0, 0, 1]);
});

describe('clothes', () => {
  function wardrobe() {
    const now: Record<string, string | null> = {body: 'body', neck: 'neck', eye: 'eye'};
    const it = new Outfits<string>({
      findSlot: (key) => key in now
        ? {data: {attachmentName: key}, pose: {setAttachment: (name) => void (now[key] = name)}}
        : null,
      getAttachment: (_slot, name) => (name === 'lost' ? null : name),
    }, {
      happy: {slots: {eye: 'smile'}},
      coat: {slots: {body: 'coat_body'}},
      ribbon: {hides: ['neck']},
      robe: {hides: ['body']},
      gown: {slots: {body: 'gown_body'}, covers: ['neck']},
      scarf: {slots: {neck: 'scarf'}},
      santa: {pieces: ['robe', 'ribbon']},
      broken: {slots: {neck: 'lost'}},
      strange: {slots: {tail: 'tail'}},
      mask: {slots: {eye: 'mask'}},
    });
    return {it, now};
  }

  test('face and clothes change together and come off again', () => {
    const {it, now} = wardrobe();
    it.show('happy');
    it.wear('coat', true);
    it.wear('ribbon', true);
    expect(now).toEqual({body: 'coat_body', neck: null, eye: 'smile'});
    it.wear('coat', true);
    it.show('angry');
    it.wear('ribbon', false);
    expect([now, it.worn]).toEqual([{body: 'coat_body', neck: 'neck', eye: 'eye'}, ['coat']]);
  });

  test('what covers the same part takes its place', () => {
    const {it, now} = wardrobe();
    it.wear('coat', true);
    it.wear('ribbon', true);
    it.wear('robe', true);
    expect([now.body, it.worn]).toEqual([null, ['ribbon', 'robe', 'santa']]);
    it.wear('coat', true);
    expect([now.body, it.worn]).toEqual(['coat_body', ['ribbon', 'coat']]);
  });

  test('what lies under a long gown is not drawn, but she keeps wearing it', () => {
    const {it, now} = wardrobe();
    it.wear('scarf', true);
    it.wear('gown', true);
    expect([now.neck, it.worn]).toEqual([null, ['scarf', 'gown']]);
    it.wear('gown', false);
    expect([now.neck, it.worn]).toEqual(['scarf', ['scarf']]);
  });

  test('a costume goes on as a whole, and each piece of it comes off alone', () => {
    const {it, now} = wardrobe();
    it.wear('coat', true);
    it.wear('santa', true);
    expect([now, it.worn]).toEqual([{body: null, neck: null, eye: 'eye'}, ['robe', 'ribbon', 'santa']]);
    it.wear('ribbon', false);
    expect([now, it.worn]).toEqual([{body: null, neck: 'neck', eye: 'eye'}, ['robe']]);
    it.wear('santa', true);
    it.wear('santa', false);
    expect([now, it.worn]).toEqual([{body: 'body', neck: 'neck', eye: 'eye'}, []]);
  });

  test.each(['mask', 'broken', 'strange', 'constructor'])('%s keeps what she wears', (name) => {
    const {it, now} = wardrobe();
    it.wear('coat', true);
    it.show('happy');
    expect(() => it.wear(name, true)).toThrow();
    expect([now, it.worn]).toEqual([{body: 'coat_body', neck: 'neck', eye: 'smile'}, ['coat']]);
    it.wear('coat', false);
    expect(now.body).toBe('body');
  });
});

class Actor implements Player {
  orders: string[] = [];
  worn: string[] = [];
  now: string | null = null;
  abilities = {animations: ['wave', 'nod', 'bounce', 'tilt', 'jump', 'dance', 'stretch'], emotions: [], outfits: ['coat', 'accessories']};
  play(name: string) {
    if (!this.abilities.animations.includes(name)) return false;
    this.orders.push(this.now = name);
    return true;
  }
  stop() {
    if (this.now) this.orders.push('stop');
    this.now = null;
  }
  walk(way: -1 | 0 | 1) {
    this.orders.push(`walk ${way}`);
  }
  busy = () => this.now !== null;
  face(emotion: string) {
    this.orders.push(`:${emotion}`);
  }
  wear(name: string, on: boolean) {
    if (name === 'accessories') throw new Error('two sets change neck');
    this.worn = on ? [name] : [];
  }
}

describe('who decides', () => {
  const cue = (more: Partial<Cue> = {}): Cue => ({emotion: 'calm', animation: null, outfit: null, ...more});
  const stage = (random = () => 0) => {
    const actor = new Actor();
    return {actor, it: new Controller(actor, random)};
  };

  test('a cue names face and gesture, or the feeling chooses the gesture', () => {
    const {actor, it} = stage();
    it.cue(cue({emotion: 'happy', animation: 'wave'}));
    it.cue(cue({emotion: 'surprised'}));
    it.cue(cue({emotion: 'surprised'}));
    it.cue(cue({emotion: 'miss', animation: 'backflip'}));
    expect(actor.orders).toEqual([':happy', 'wave', ':surprised', 'jump', ':surprised', ':miss']);
  });

  test('a feeling takes one of the gestures that this rig has', () => {
    const played = (random: number, more: string[]) => {
      const {actor, it} = stage(() => random);
      actor.abilities.animations.push(...more);
      it.cue(cue({emotion: 'happy'}));
      it.cue(cue({emotion: 'angry'}));
      return actor.orders.filter((order) => !order.startsWith(':'));
    };
    expect(played(0.99, [])).toEqual(['bounce']);
    expect(played(0, ['giggle', 'cheer', 'sulk'])).toEqual(['bounce', 'sulk']);
    expect(played(0.5, ['giggle', 'cheer', 'sulk'])).toEqual(['giggle', 'sulk']);
    expect(played(0.99, ['giggle', 'cheer', 'sulk'])).toEqual(['cheer', 'sulk']);
  });

  test('a click plays through a cue, a new cue plays through the last one', () => {
    const {actor, it} = stage();
    expect(it.touch(0.5, 0.1)).toBe('tilt');
    it.begin();
    it.cue(cue({emotion: 'happy', animation: 'wave'}));
    expect(actor.orders).toEqual(['tilt', ':happy']);
    actor.now = null;
    it.update(0.1);
    it.cue(cue({emotion: 'happy', animation: 'nod'}));
    it.begin();
    expect(actor.orders.slice(2)).toEqual([':happy', 'nod', 'stop']);
  });

  test('where she is touched decides what happens', () => {
    const {actor, it} = stage();
    const does = (...spots: [x: number, y: number][]) => spots.map(([x, y]) => it.touch(x, y));
    expect(does([0.5, 0.05], [0.5, 0.17])).toEqual(['tilt', 'tilt']);
    expect(does([0.1, 0.1], [0.3, 0.2], [0.9, 0.25], [0.05, 0.44])).toEqual(Array(4).fill('wave'));
    expect(does([0.28, 0.44], [0.72, 0.44])).toEqual(['dance', 'dance']);
    expect(actor.worn).toEqual([]);
    expect(does([0.5, 0.2])).toEqual(['bounce']);
    expect(actor.worn).toEqual(['coat']);
    expect(does([0.4, 0.36], [0.5, 0.45], [0.35, 0.6], [0.5, 0.9])).toEqual(['bounce', 'dance', 'dance', 'jump']);
    expect(actor.worn).toEqual([]);
    actor.abilities.outfits.length = 0;
    expect(does([0.5, 0.25], [0.5, 0.34])).toEqual(['bounce', 'stretch']);
  });

  test('clothes that do not go together are refused', () => {
    const {actor, it} = stage();
    it.cue(cue({outfit: {name: 'coat', on: true}}));
    expect([it.wear('accessories', true), actor.worn]).toEqual([false, ['coat']]);
    it.cue(cue({outfit: {name: 'coat', on: true}}));
    expect(actor.worn).toEqual(['coat']);
  });

  test('a feeling fades eight seconds after the last word', () => {
    const {actor, it} = stage();
    it.keepStill(true);
    it.cue(cue({emotion: 'shy', animation: 'nod'}));
    actor.now = null;
    it.talk(true);
    it.update(30);
    expect(actor.orders.at(-1)).toBe('nod');
    it.talk(false);
    it.update(7);
    expect(actor.orders.at(-1)).toBe('nod');
    it.update(2);
    expect(actor.orders.at(-1)).toBe(':calm');
  });

  test('pastimes only fill a silence, and never while he concentrates', () => {
    const {actor, it} = stage();
    it.keepStill(true);
    for (let i = 0; i < 100; i++) it.update(1);
    expect(actor.orders).toEqual([]);
    it.keepStill(false);
    it.talk(true);
    it.update(1);
    expect(actor.orders).toEqual([]);
    it.talk(false);
    it.update(4);
    expect(actor.orders).toEqual([]);
    it.update(1);
    expect(actor.orders).toEqual(['wave']);
    actor.now = null;
    for (let i = 0; i < 17; i++) it.update(1);
    expect(actor.orders).toEqual(['wave']);
    it.update(1);
    expect(actor.orders).toEqual(['wave', 'wave']);
  });

  test('she begins no pastime while she walks', () => {
    const {actor, it} = stage();
    it.walk(1);
    for (let i = 0; i < 100; i++) it.update(1);
    it.walk(0);
    it.update(4);
    expect(actor.orders).toEqual(['walk 1', 'walk 0']);
    it.update(1);
    expect(actor.orders.at(-1)).toBe('wave');
  });

  test('stopping ends everything at once', () => {
    const {actor, it} = stage();
    it.touch(0.5, 0.1);
    it.stop();
    expect(actor.orders).toEqual(['tilt', 'stop', ':calm']);
  });

  test('a delay of Python never delays a click', () => {
    const {it} = stage();
    const heard = vi.fn();
    heard(it.touch(0.5, 0.9));
    expect(heard).toHaveBeenCalledWith('jump');
  });
});
