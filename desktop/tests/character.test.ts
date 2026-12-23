/** A2 and A3 with the real Spine runtime, but without a window or textures. */
import {
  AtlasAttachmentLoader, Skeleton, SkeletonJson, TextureAtlas,
} from '@esotericsoftware/spine-webgl';
import {describe, expect, test, vi} from 'vitest';
import type {Cue} from '../bridge';
import {Controller, type Player} from '../character/controller';
import {fixture} from '../character/fixture';
import {GESTURES, Motion, PACE, START} from '../character/motion';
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

  function swing(channel: 'x' | 'y', push: (motion: Motion, skeleton: Skeleton) => void) {
    const skeleton = new Skeleton(body());
    const motion = new Motion(skeleton, 1000, 1);
    const bone = skeleton.findBone('boob_r')!;
    push(motion, skeleton);
    const series = Array.from({length: 600}, () => {
      motion.takeBack();
      motion.add(FRAME);
      return Math.abs(bone.pose[channel]);
    });
    const peak = Math.max(...series);
    return {peak, seconds: series.findLastIndex((value) => value > peak * 0.1) * FRAME};
  }

  test.each([['jump', 3.58], ['bounce', 3.65]])('%s', (name, seconds) => {
    const {peak, ...rest} = swing('y', (motion) => motion.play(name));
    expect(peak).toBeGreaterThan(5);
    expect(Math.abs(rest.seconds - seconds)).toBeLessThanOrEqual(FRAME);
  });

  test('a push from the side', () => {
    const {peak, seconds} = swing('x', (motion, skeleton) => {
      motion.add(FRAME);
      skeleton.findBone('hip')!.pose.x = 12;
    });
    expect(peak).toBeGreaterThan(0.5);
    expect(Math.abs(seconds - 2.27)).toBeLessThanOrEqual(FRAME);
  });

  test.each([1 / 60, 1 / 30, 1 / 20])('hips that sway to music do not swing it ever higher, %f', (frame) => {
    const skeleton = new Skeleton(body()), motion = new Motion(skeleton, 1000, 1);
    const [hip, bone] = [skeleton.findBone('hip')!, skeleton.findBone('boob_r')!];
    let most = 0;
    for (let time = 0; time < 12; time += frame) {
      motion.takeBack();
      hip.pose.x = 25 * Math.sin(time * 6.7);
      motion.add(frame);
      most = Math.max(most, Math.abs(bone.pose.x));
    }
    expect(most).toBeGreaterThan(8);
    expect(most).toBeLessThan(28);
  });

  test('the rig’s own physics leaves the chest to the springs', () => {
    const phys = (name: string, bone: string) => ({name, type: 'physics', bone, y: 1});
    const skeleton = new Skeleton(body({constraints: [phys('boob_r_phys', 'boob_r'), phys('bang', 'head')]}));
    new Motion(skeleton, 1000, 1);
    expect(skeleton.physics.map((constraint) => constraint.pose.mix)).toEqual([0, 1]);
  });
});

const FRAME = {center: 0, bottom: 0, width: 400, height: 1040, figure: 1000, reach: 200, rise: 1040};

describe('gestures', () => {
  const height = 1234;
  const legs = ['leg_r0', 'leg_r1', 'leg_l0', 'leg_l1'];

  function start(name: string, hand = true) {
    const names = [...BONES, ...legs, ...(hand ? ['sleeve_r2', 'sleeve_l2'] : [])];
    const bones = names.map((name) => ({name, parent: 'root', length: 200}));
    const skeleton = new Skeleton(body({bones: [{name: 'root'}, ...bones]}));
    const motion = new Motion(skeleton, height, 1);
    expect(motion.play(name)).toBe(true);
    const pose = (name: string) => skeleton.findBone(name)!.pose;
    const step = (dt = 1 / 60) => {
      motion.takeBack();
      motion.add(dt);
    };
    return {motion, skeleton, pose, step};
  }

  test('the forearm rises past 90°, waves at least three times and returns to rest', () => {
    const {motion, skeleton, pose, step} = start('wave');
    let crossings = 0;
    for (let i = 0; i < 168; i++) {
      step();
      const angle = pose('sleeve_r1').rotation;
      if (crossings % 2 ? angle > -98 && angle < -90 : angle < -108) crossings++;
    }
    expect(crossings).toBeGreaterThanOrEqual(7); // the lift and three round trips
    expect(pose('sleeve_r1').rotation).toBeCloseTo(0, 9);
    step(); // The wrist still trails the elbow on the last key.
    expect(motion.playing).toBeNull();
    motion.takeBack();
    for (const {pose, data} of skeleton.bones) {
      for (const key of ['x', 'y', 'rotation', 'scaleX', 'scaleY'] as const) {
        expect(pose[key]).toBeCloseTo(data.setupPose[key], 9);
      }
    }
  });

  test('the hand trails by 70 ms but bends no more than 16°, and without it the upper arm turns a fifth as far', () => {
    const {step, pose} = start('wave'), old = start('wave', false);
    const arm = () => pose('sleeve_r0').rotation + pose('sleeve_r1').rotation;
    step(0.4);
    const before = arm();
    step(0.07);
    expect(before - arm()).toBeGreaterThan(20);
    expect(pose('sleeve_r2').rotation).toBe(16);
    old.step(0.47);
    expect(Math.abs(pose('sleeve_r0').rotation)).toBeGreaterThan(10);
    expect(old.pose('sleeve_r0').rotation).toBeCloseTo(pose('sleeve_r0').rotation / 5, 9);
    step(0.76);
    const waving = arm();
    step(0.07);
    expect(Math.abs(arm() - waving)).toBeGreaterThan(5);
    expect(arm() + pose('sleeve_r2').rotation).toBeCloseTo(waving, 9);
  });

  test('the shortened forearm slides back along its own axis to cover the elbow', () => {
    const {step, pose} = start('wave'), arm = pose('sleeve_r1');
    arm.rotation = -110;
    for (const dt of [0.44, 1.87]) {
      step(dt);
      expect(arm.scaleX).toBeLessThan(0.8);
      const back = -0.027 * height * (1 - arm.scaleX), angle = arm.rotation * Math.PI / 180;
      expect(arm.x).toBeCloseTo(back * Math.cos(angle), 9);
      expect(arm.y).toBeCloseTo(back * Math.sin(angle), 9);
    }
  });

  test.each(['swaystep', 'bounce', 'jump'])('%s shortens all four leg bones on X only', (name) => {
    const {step, pose} = start(name);
    const parts = legs.map(pose);
    let shortest = 1;
    for (let i = 0; i < 170; i++) {
      step();
      const {scaleX} = parts[0]!;
      shortest = Math.min(shortest, scaleX);
      for (const part of parts) {
        expect(part).toMatchObject({x: 0, y: 0, rotation: 0, scaleX, scaleY: 1});
      }
    }
    expect(shortest).toBeLessThan(1);
  });

  test('each one moves the character and leaves nothing behind', () => {
    for (const [name, {seconds}] of Object.entries(GESTURES)) {
      const rig = new Rig(body(), {frame: FRAME}), idle = new Rig(body(), {frame: FRAME});
      const head = rig.skeleton.findBone('head')!, hip = rig.skeleton.findBone('hip')!;
      const resting = idle.skeleton.findBone('head')!;
      const arm = rig.skeleton.findBone('sleeve_r1')!;
      expect([rig.play(name), rig.playing], name).toEqual([true, name]);
      let moved = 0;
      for (let t = 0; t < seconds / 2; t += 1 / 30) {
        rig.update(1 / 30);
        idle.update(1 / 30);
        const {pose} = hip;
        const turn = head.pose.rotation - resting.pose.rotation;
        moved = Math.max(moved, Math.abs(turn), Math.abs(head.pose.y),
          Math.abs(arm.pose.rotation), Math.abs(pose.x), Math.abs(pose.y));
      }
      expect(moved, name).toBeGreaterThan(1);
      for (let t = 0; t < seconds; t += 1 / 30) rig.update(1 / 30);
      expect([rig.busy(), arm.pose.rotation], name).toEqual([false, 0]);
    }
  });

  test('the fringe swings after them, while its sides stay at the temples', () => {
    const strands = ['bang_r0', 'bang_c0', 'bang_l0'];
    const document = {
      bones: [{name: 'root'}, ...BONES.map((name) => ({name, parent: 'root'})),
        ...strands.map((name) => ({name, parent: 'head', y: 90, rotation: -90, length: 60}))],
      constraints: strands.map((bone) => ({type: 'physics', name: `${bone}_physics`, bone, rotate: 1, strength: 50})),
    };
    const [rig, stiff] = [body(document), body(document)].map((data) => new Rig(data, {frame: FRAME}));
    for (const constraint of stiff!.skeleton.physics) constraint.pose.mix = 0;
    /** How far each strand hangs from where it would be without physics, in degrees. */
    const swing = (seconds: number) => {
      const most = strands.map(() => 0);
      for (let time = 0; time < seconds; time += 1 / 30) {
        rig!.update(1 / 30);
        stiff!.update(1 / 30);
        strands.forEach((name, i) => {
          const [a, b] = [rig!, stiff!].map(({skeleton}) => skeleton.findBone(name)!.appliedPose.getWorldRotationX());
          most[i] = Math.max(most[i]!, Math.abs(a! - b!));
        });
      }
      return most;
    };
    const [, idle] = swing(2);
    rig!.play('shake');
    stiff!.play('shake');
    const [right, middle, left] = swing(1.8);
    expect(middle).toBeGreaterThan(0.4);
    expect(middle).toBeGreaterThan(5 * idle!);
    expect([right, left]).toEqual([0, 0]);
  });

  test('the window has room for the widest clothes', () => {
    const box = (width: number, height: number, x = 0) => ({path: 'box', width, height, x});
    const atlas = new TextureAtlas('doll.png\nsize: 8, 8\nbox\nbounds: 0, 0, 8, 8\n');
    const data = new SkeletonJson(new AtlasAttachmentLoader(atlas)).readSkeletonData({
      skeleton: {spine: '4.3.13'},
      bones: [{name: 'root'}, {name: 'chest', parent: 'root'}, {name: 'sleeve_r0', parent: 'chest', x: -90},
        {name: 'sleeve_r1', parent: 'sleeve_r0', rotation: -110}],
      slots: [['body', 'root'], ['arm', 'sleeve_r1']].map(([name, bone]) => ({name, bone, attachment: name})),
      skins: [{name: 'default', attachments: {
        body: {body: box(200, 1000)}, arm: {arm: box(200, 40, 100), wide: box(300, 90, 150)},
      }}],
    });
    const {reach, ...rest} = new Rig(data).frame;
    const {reach: dressed, ...same} = new Rig(data, {sets: {coat: {slots: {arm: 'wide'}}}}).frame;
    expect(reach).toBeGreaterThan(rest.width / 2); // the raised arm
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
      animations: {idle: {}, cheer: {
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
    const make = (lids: string[]) => new Rig(body({
      bones: [{name: 'root'}, ...[...BONES, ...lids].map((name) => ({name, parent: 'root'}))],
      slots: [{name: 'mouth', bone: 'head', attachment: 'mouth'}],
      skins: [{name: 'default', attachments: {mouth: {
        mouth: {type: 'point'}, smile: {type: 'point'}, pout: {type: 'point'},
      }}}],
    }), {frame: FRAME, sets: {happy: {slots: {mouth: 'smile'}}, angry: {slots: {mouth: 'pout'}}}});
    const mouth = (rig: Rig) => rig.skeleton.findSlot('mouth')!.pose.attachment?.name;
    const rig = make(['lids_aim']), lids = () => rig.skeleton.findBone('lids_aim')!.pose.y;
    const watch = () => Array.from({length: 40}, () => {
      const before = mouth(rig);
      rig.update(0.01);
      return {changed: mouth(rig) !== before, closed: 0 - lids()};
    });
    rig.face('happy');
    const seen = watch();
    expect(mouth(rig)).toBe('smile');
    expect(seen.filter(({changed}) => changed)).toEqual([{changed: true, closed: 100}]);
    expect([seen[0]!.closed < 20, seen.at(-1)!.closed]).toEqual([true, 0]);
    rig.face('happy'); // nothing new
    expect(watch().every(({closed}) => !closed)).toBe(true);
    rig.face('angry');
    rig.update(0.03);
    rig.face('calm'); // he said something else before her eyes were closed
    expect(watch().filter(({changed}) => changed)).toHaveLength(1);
    expect(mouth(rig)).toBe('mouth');
    rig.face('angry', true);
    expect(mouth(rig)).toBe('pout');
    const old = make([]);
    old.face('happy');
    expect(mouth(old)).toBe('smile');
  });

  test('a rig without the bones does not offer the gesture', () => {
    const rig = new Rig(read(fixture), {frame: FRAME});
    expect(rig.abilities.animations.sort()).toEqual(['bow', 'look', 'nod', 'shake', 'tilt', 'wave']);
    expect([rig.play('jump'), rig.play('idle'), rig.play('constructor')]).toEqual([false, false, false]);
  });
});

describe.skipIf(missing)('the real character', () => {
  const FRAME = 1 / 30;
  const DRAWN = ['tilt', 'shake', 'stretch', 'bounce', 'jump', 'dance'];
  const OWN = ['hello', 'wave', 'bow', 'nod', 'look', 'shrug', 'swaystep'];
  const run = (rig: Rig, seconds: number) => {
    for (let time = 0; time < seconds; time += FRAME) rig.update(FRAME);
  };
  /** From the start of a gesture to its end. */
  const perform = (rig: Rig, name: string, each: () => void) => {
    rig.play(name);
    for (let time = 0; rig.busy(); time += FRAME) {
      expect(time, name).toBeLessThan(12);
      rig.update(FRAME);
      each();
    }
  };
  const wearing = (rig: Rig) => Object.fromEntries(rig.skeleton.slots
    .filter(({data, pose}) => pose.attachment?.name !== data.attachmentName)
    .map(({data, pose}) => [data.name, pose.attachment?.name]));

  test('offers what was made for it, and the gestures of the program', () => {
    const {animations, outfits} = character().abilities;
    expect(animations).toEqual(expect.arrayContaining([...OWN, ...DRAWN]));
    expect(animations).not.toContain('idle');
    expect(outfits).toEqual(expect.arrayContaining(['coat', 'accessories']));
  });

  test('every gesture moves her visibly and ends where idling would be', () => {
    const rig = character(), idle = character();
    const joints = (it: Rig) => ['hip', 'head', 'eye_r', 'sleeve_r0', 'sleeve_r1', 'sleeve_l0', 'sleeve_l1']
      .flatMap((name) => {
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

  test('walking, she lifts one foot after the other, and the one on the ground does not slide', () => {
    const rig = character(), {figure} = rig.frame;
    const feet = ['foot_r', 'foot_l'].map((name) => rig.skeleton.findBone(name)!);
    const at = () => feet.map(({appliedPose: {worldX, worldY}}) => ({x: worldX, y: worldY}));
    for (const way of [1, -1] as const) {
      run(rig, 1);
      const rest = at();
      rig.walk(way);
      run(rig, START);
      const lifted = [0, 0];
      let before = at();
      for (let time = 0; time < 3; time += FRAME) {
        rig.update(FRAME);
        const now = at(), window = way * PACE * figure * FRAME;
        const up = now.map(({y}, i) => y - rest[i]!.y > figure * 0.002);
        expect(up, 'she never flies').not.toEqual([true, true]);
        up.forEach((is, i) => {
          if (is) lifted[i]!++;
          else if (before[i]!.y - rest[i]!.y < figure * 0.002) {
            expect(Math.abs(now[i]!.x - before[i]!.x + window)).toBeLessThan(figure * 0.002);
          }
        });
        before = now;
      }
      expect(Math.min(...lifted)).toBeGreaterThan(20);
      rig.walk(0);
      run(rig, 1);
      at().forEach(({x}, i) => expect(Math.abs(x - rest[i]!.x)).toBeLessThan(figure * 0.002));
    }
  });

  test('stopping ends her own animations and the gestures of the program at once', () => {
    const rig = character();
    for (const name of ['wave', 'stretch']) {
      rig.play(name);
      run(rig, 1);
      const {pose} = rig.skeleton.findBone('sleeve_r1')!;
      expect(Math.abs(pose.rotation), name).toBeGreaterThan(20);
      rig.stop();
      expect(rig.busy()).toBe(false);
      run(rig, 0.3);
      expect(Math.abs(pose.rotation), name).toBeLessThan(5);
    }
  });

  test('the window is wide enough for every gesture in all her clothes', () => {
    const rig = character();
    const {center, width, reach} = rig.frame;
    let farthest = 0;
    for (const clothes of [[], ['coat', 'accessories']]) {
      for (const piece of clothes) rig.wear(piece, true);
      for (const name of rig.abilities.animations) {
        perform(rig, name, () => {
          const box = rig.skeleton.getBoundsRect();
          farthest = Math.max(farthest, center - box.x, box.x + box.width - center);
        });
      }
    }
    expect(farthest).toBeGreaterThan(width / 2); // the outline while idling would cut a hand off
    expect(reach).toBeGreaterThanOrEqual(farthest);
    expect(reach).toBeLessThan(farthest * 1.1);
  });

  test('her fringe swings after every gesture that moves her head', () => {
    for (const name of ['shake', 'tilt', 'jump', 'bounce', 'dance', 'bow', 'nod', 'look']) {
      const [rig, stiff] = [character(), character()];
      for (const constraint of stiff.skeleton.physics) constraint.pose.mix = 0;
      let most = 0;
      const follow = (seconds: number) => {
        for (let time = 0; time < seconds; time += FRAME) {
          for (const each of [rig, stiff]) each.update(FRAME);
          const [a, b] = [rig, stiff].map(({skeleton}) => skeleton.findBone('bang_c1')!.appliedPose.getWorldRotationX());
          most = Math.max(most, Math.abs(a! - b!));
        }
        return most;
      };
      const idle = follow(2);
      for (const each of [rig, stiff]) each.play(name);
      expect(follow(2), name).toBeGreaterThan(Math.max(2, idle * 1.5));
    }
  });

  test('her clothes go on over each other and come off again', () => {
    const rig = character();
    const coat = {
      handwear_l: 'coat_handwear_l', handwear_r: 'coat_handwear_r', topwear: 'coat_topwear',
    };
    const accessories = {neckwear: 'accessories_neckwear'};
    rig.wear('coat', true);
    run(rig, 0.2);
    expect(wearing(rig)).toEqual(coat);
    rig.wear('accessories', true);
    expect(wearing(rig)).toEqual({...coat, ...accessories});
    rig.play('wave');
    run(rig, 3);
    rig.wear('coat', false);
    expect([wearing(rig), rig.worn]).toEqual([accessories, ['accessories']]);
    rig.wear('accessories', false);
    expect(wearing(rig)).toEqual({});
  });

  test('her mouth opens in steps and closes again', () => {
    const rig = character(), mouth = rig.skeleton.findBone('mouth')!;
    const say = (open: number) => {
      for (let i = 0; i < 20; i++) {
        rig.speak(open);
        rig.update(FRAME);
      }
      return Number((mouth.pose.scaleY / mouth.data.setupPose.scaleY).toFixed(2));
    };
    expect([say(1), say(0.5), say(0)]).toEqual([1.9, 1.6, 1]);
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
  expect(Math.abs(aim.x - first)).toBeGreaterThan(5); // no two syllables are quite the same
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
    it.wear('coat', true); // she already wears it
    it.show('angry'); // no such face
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

/** Notes every order and plays each gesture until the test ends it. */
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
    it.cue(cue({emotion: 'surprised'})); // the feeling stays, so nothing new happens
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
    expect(played(0.99, [])).toEqual(['bounce']); // nothing for anger yet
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
    expect(does([0.5, 0.05], [0.5, 0.17])).toEqual(['tilt', 'tilt']); // face and necklace
    expect(does([0.1, 0.1], [0.3, 0.2], [0.9, 0.25], [0.05, 0.44])).toEqual(Array(4).fill('wave')); // arms, also raised
    expect(does([0.28, 0.44], [0.72, 0.44])).toEqual(['dance', 'dance']); // the sides of her hips
    expect(actor.worn).toEqual([]); // the accessories did not fit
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
    heard(it.touch(0.5, 0.9)); // no message is involved at all
    expect(heard).toHaveBeenCalledWith('jump');
  });
});
