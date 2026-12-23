/** C3 · The page to try a version by hand: every gesture, face and piece of clothing as a button. */
import type {Bundle, Partner} from '../bridge';
import type {Rig} from '../character/rig';
import {Stage} from '../character/stage';

export interface ToTrial {
  bundle: Bundle;
  /** What each of them is called in Chinese. */
  names: Record<'animations' | 'emotions' | 'outfits', Record<string, string>>;
}

export type FromTrial = {type: 'ready'} | {type: 'broken'; problem: string};

declare const partner: Partner<ToTrial, FromTrial>;

const SLOW = 0.3;
/** Seconds between two gestures while all of them are shown. */
const BREAK = 0.6;
const canvas = document.querySelector('canvas')!, panel = document.querySelector('aside')!;

/** A row of buttons. `press` returns which of them are on. */
function row(title: string, words: readonly string[], press: (word: string) => readonly string[],
    names: Record<string, string>): (on: readonly string[]) => void {
  const box = document.createElement('div');
  box.className = 'many';
  const buttons = words.map((word) => {
    const button = document.createElement('button');
    button.textContent = names[word] ?? word;
    button.title = word;
    button.onclick = () => light(press(word));
    return button;
  });
  const light = (on: readonly string[]) => buttons.forEach((button, i) =>
    button.setAttribute('aria-pressed', String(on.includes(words[i]!))));
  box.append(...buttons);
  if (words.length) panel.append(Object.assign(document.createElement('h2'), {textContent: title}), box);
  light([]);
  return light;
}

function controls(rig: Rig, names: ToTrial['names']): (delta: number) => number {
  const {animations, emotions, outfits} = rig.abilities;
  const problem = Object.assign(document.createElement('p'), {id: 'problem'});
  const modes = new Set<string>();
  let [current, face] = ['', ''], [next, pause] = [0, 0];
  row('怎麼播', ['all', 'again', 'slow', 'talk'], (mode) => {
    if (!modes.delete(mode)) modes.add(mode);
    [next, pause] = [0, 0];
    return [...modes];
  }, {all: '全部輪流', again: '一直重複', slow: '慢動作', talk: '說話'});
  const show = row('動作', animations, (name) => {
    rig.play(current = name);
    return [name];
  }, names.animations);
  row('表情', emotions, (name) => {
    rig.face(face = face === name ? '' : name);
    return [face];
  }, names.emotions);
  row('穿搭', outfits, (piece) => {
    try {
      rig.wear(piece, !rig.worn.includes(piece));
      problem.textContent = '';
    } catch {
      problem.textContent = `「${names.outfits[piece] ?? piece}」不能和現在身上的一起穿`;
    }
    return rig.worn;
  }, names.outfits);
  panel.append(problem);
  return (delta) => {
    const now = performance.now() / 1000;
    rig.speak(modes.has('talk') ? Math.abs(Math.sin(now * 9) * Math.sin(now * 2.3)) : 0);
    if (!rig.busy()) {
      pause += delta;
      if (modes.has('all') && pause > BREAK && animations.length) {
        current = animations[next++ % animations.length]!;
        rig.play(current);
      } else if (modes.has('again') && current && !modes.has('all')) rig.play(current);
      show(rig.busy() ? [current] : []);
    } else pause = 0;
    return modes.has('slow') ? delta * SLOW : delta;
  };
}

partner.listen(({bundle, names}) => {
  const stage = new Stage(canvas);
  stage.load(bundle).then((rig) => {
    const step = controls(rig, names), {reach, rise, figure} = rig.frame, tall = stage.actor!.tall;
    let last = performance.now();
    const frame = (time: number) => {
      const {clientWidth, clientHeight} = canvas, ratio = devicePixelRatio;
      const [width, height] = [clientWidth, clientHeight].map((n) => Math.max(1, Math.round(n * ratio)));
      if (canvas.width !== width || canvas.height !== height) [canvas.width, canvas.height] = [width!, height!];
      // As large as the window allows, with room for the widest and the highest gesture.
      const unit = Math.min(canvas.width / (2 * reach), canvas.height / rise);
      const delta = Math.min(0.1, (time - last) / 1000);
      last = time;
      stage.draw(step(delta), (unit * figure) / tall);
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  }).catch((error: Error) => partner.send({type: 'broken', problem: error.message}));
});
partner.send({type: 'ready'});
