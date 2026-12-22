/** The character window: draws her, shows what she says, and reacts to the mouse without Python. */
import type {FromPet, Partner, ToPet} from '../bridge';
import {Controller} from '../character/controller';
import type {Rig} from '../character/rig';
import {Stage} from '../character/stage';
import type {Question} from '../input/questions';
import {listen} from './ear';
import {look} from './look';
import {Reading} from './reading';
import {Voice} from './voice';
import {styled} from './words';

declare const partner: Partner<ToPet, FromPet>;

const ROOM = 200; // above her head, for the bubble
const ROOM_FOR_A_QUESTION = 320;
const NARROWEST = 300;
const WIDEST_BOX = 300;
const FRAME = 1 / 40; // a browser frame that comes sooner is skipped, which gives about 30 a second
const DRAG = 5;
/** A click that was meant for something else must not answer a question. */
const THINK = 600;

const find = <E extends HTMLElement>(selector: string) => document.querySelector<E>(selector)!;
const canvas = find<HTMLCanvasElement>('canvas');
const bubble = find('#bubble'), ask = find('#ask');
const mic = find('#mic');
const yes = find<HTMLButtonElement>('#yes'), no = find<HTMLButtonElement>('#no');

const stage = new Stage(canvas);
const reading = new Reading();
let scene: {rig: Rig; controller: Controller; tall: number} | null = null;
/** The clothes that the main process knows about. */
let told = '';
let still = false;
let zoom = Number(new URLSearchParams(location.search).get('zoom')) || 1;
let question: Question | null = null;
let ratio = 0;
let last = 0;
let shown = '';
let refresh: number | undefined;
let pointer: {x: number; y: number} | null = null;
let press: {x: number; y: number; dragging: boolean} | null = null;
let through: boolean | null = null;
let closeEar: (() => void) | null = null;

const seconds = () => performance.now() / 1000;
const voice = new Voice({
  create: () => new AudioContext(),
  now: seconds,
  after(delay, then) {
    const timer = setTimeout(then, delay * 1000);
    return () => clearTimeout(timer);
  },
  played({turn_id, seq, caption}, state) {
    partner.send({type: 'played', turn_id, seq, state});
    reading.played(caption, state, seconds());
    speak();
  },
});

/** Pixels per skeleton unit. */
const scale = () => (scene ? (scene.tall * zoom) / scene.rig.frame.figure : 1);

// ── Messages ──

async function load({bundle, worn}: Extract<ToPet, {type: 'load'}>): Promise<void> {
  const version = bundle?.version ?? 'built-in';
  try {
    const rig = await stage.load(bundle);
    const controller = new Controller(rig);
    controller.keepStill(still);
    for (const name of worn) controller.wear(name, true);
    scene = {rig, controller, tall: stage.actor!.tall};
    layout();
    speak();
    told = rig.worn.join();
    partner.send({type: 'loaded', abilities: {version, ...rig.abilities, worn: [...rig.worn]}});
  } catch (error) {
    partner.send({type: 'broken', version, problem: (error as Error).message});
  }
}

async function capture({id, media}: Extract<ToPet, {type: 'look'}>): Promise<void> {
  try {
    partner.send({type: 'seen', id, image: await look(media), problem: null});
  } catch (error) {
    partner.send({type: 'seen', id, image: null, problem: (error as Error).name});
  }
}

partner.listen((message) => {
  switch (message.type) {
    case 'load':
      return void load(message);
    case 'begin':
      voice.stop();
      reading.begin();
      scene?.controller.begin();
      return speak();
    case 'cue':
      scene?.controller.cue(message.cue);
      return tellClothes();
    case 'say':
      if (message.caption === null) voice.stop();
      reading.say(message, seconds());
      return speak();
    case 'voice':
      return voice.play(message.piece);
    case 'quiet':
      voice.stop();
      reading.begin();
      scene?.controller.stop();
      return speak();
    case 'note':
      reading.note(message.text, seconds());
      return speak();
    case 'ask':
      return put(message.question);
    case 'wear':
      if (scene?.controller.wear(message.name, message.on)) return tellClothes();
      reading.note('這兩件不能一起穿，先維持原本的樣子', seconds());
      return speak();
    case 'still':
      still = message.on;
      return scene?.controller.keepStill(still);
    case 'walk':
      return scene?.controller.walk(message.way);
    case 'look':
      return void capture(message);
    case 'listen':
      closeEar?.();
      closeEar = message.on ? listen(badge, (heard) => partner.send(heard)) : null;
      return;
  }
});

function tellClothes(): void {
  const outfits = [...(scene?.rig.worn ?? [])];
  if (outfits.join() === told) return;
  told = outfits.join();
  partner.send({type: 'worn', outfits});
}

// ── Questions ──

function put(next: Question | null): void {
  question = next;
  ask.classList.toggle('show', next !== null);
  if (next) {
    find('#title').textContent = next.title;
    const words = find('#ask .words');
    words.textContent = next.text;
    words.scrollTop = 0;
    yes.textContent = next.yes;
    no.textContent = next.no;
    yes.disabled = no.disabled = true;
    setTimeout(() => {
      if (question === next) yes.disabled = no.disabled = false;
    }, THINK);
  }
  layout();
  speak();
}

function answer(approved: boolean): void {
  if (question) partner.send({type: 'answer', id: question.id, approved});
}
yes.addEventListener('click', () => answer(true));
no.addEventListener('click', () => answer(false));

// ── Drawing ──

function layout(): void {
  if (!scene) return;
  const {frame} = scene.rig;
  const room = question ? ROOM_FOR_A_QUESTION : ROOM;
  const width = Math.ceil(Math.max(NARROWEST, 2 * frame.reach * scale()));
  const height = Math.ceil(Math.max(frame.height * scale() + room, frame.rise * scale()));
  ratio = devicePixelRatio;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  partner.send({type: 'size', width, height});
}

function draw(): void {
  requestAnimationFrame(draw);
  const now = seconds(), delta = now - last;
  if (delta < FRAME || !scene) return;
  last = now;
  if (ratio !== devicePixelRatio) layout(); // she is on another screen now
  const step = Math.min(delta, 0.1);
  scene.controller.update(step);
  scene.rig.speak(reading.mouth(now, voice.mouth()));
  stage.draw(step, zoom * ratio);
  if (!mic.hidden) placeBadge();
  mouse();
}

/** A hidden window gets no drawing frames, but her words go on. */
function speak(): void {
  clearTimeout(refresh);
  if (!scene) return;
  const now = seconds();
  scene.controller.talk(reading.talking(now));
  const visible = reading.visible(now) && question === null;
  const words = bubble.firstElementChild as HTMLElement;
  if (visible && reading.text !== shown) {
    shown = reading.text;
    words.replaceChildren(...styled(shown));
  }
  if (!visible) shown = '';
  bubble.classList.toggle('note', reading.isNote);
  bubble.classList.toggle('show', visible);
  if (visible) {
    place(bubble);
    words.scrollTop = (words.scrollHeight - words.clientHeight) * reading.scrolled(now, voice.progress);
  }
  if (question) place(ask);
  if (visible || question) refresh = window.setTimeout(speak, 1000 / 30);
}

function onScreen() {
  const {availLeft, availTop, availWidth} = screen as Screen & {availLeft: number; availTop: number};
  const left = Math.max(0, availLeft - screenX);
  const right = Math.min(innerWidth, availLeft + availWidth - screenX);
  const top = Math.max(0, availTop - screenY);
  const bottom = Math.min(innerHeight, availTop + screen.availHeight - screenY);
  return {left, right, top, bottom};
}

/** Above her head, but always on the part of the window that is on a screen (v1). */
function place(box: HTMLElement): void {
  const {left, right, top: edge} = onScreen();
  box.style.maxWidth = `${Math.min(WIDEST_BOX, right - left) - 12}px`;
  const half = box.offsetWidth / 2 + 4;
  const middle = Math.min(right - half, Math.max(left + half, innerWidth / 2));
  const head = innerHeight - scene!.tall * zoom;
  const top = Math.max(edge, head - box.offsetHeight - 6);
  box.style.transform = `translate(${middle - box.offsetWidth / 2}px, ${top}px)`;
  const tail = box.offsetWidth / 2 + innerWidth / 2 - middle;
  box.style.setProperty('--tail', `${Math.min(box.offsetWidth - 18, Math.max(18, tail))}px`);
}

/** The stream itself turns the badge on and off, even between frames. */
function badge(level: number | null): void {
  mic.hidden = level === null;
  if (level === null) return;
  mic.style.setProperty('--level', String(Math.min(1, Math.sqrt(level * 5))));
  placeBadge();
}

function placeBadge(): void {
  const {left, right, top, bottom} = onScreen();
  const middle = innerWidth / 2, size = mic.offsetWidth;
  const tall = scene ? scene.tall * zoom : innerHeight;
  const side = right - middle >= middle - left ? 1 : -1;
  const beside = middle + side * Math.max(60, tall * 0.21) - size / 2;
  const x = Math.min(right - size - 4, Math.max(left + 4, beside));
  let y = Math.max(top + 4, innerHeight - tall * 0.88 - size / 2);
  for (const box of [bubble, ask]) {
    if (box.classList.contains('show') || getComputedStyle(box).opacity !== '0') {
      y = Math.max(y, box.getBoundingClientRect().bottom + 12);
    }
  }
  mic.style.transform = `translate(${x}px, ${Math.min(bottom - size - 4, y)}px)`;
}

// ── Mouse. Only her body and an open question catch it ──

function mouse(): void {
  const pass = !press && !touching();
  if (pass !== through) partner.send({type: 'through', on: (through = pass)});
  document.body.style.cursor = pass ? '' : 'pointer';
}

function touching(): boolean {
  if (!pointer) return false;
  const {x, y} = pointer;
  if (question) {
    const box = ask.getBoundingClientRect();
    if (x >= box.left && x <= box.right && y >= box.top && y <= box.bottom) return true;
  }
  if (!mic.hidden) {
    const box = mic.getBoundingClientRect();
    if (x >= box.left && x <= box.right && y >= box.top && y <= box.bottom) return false;
  }
  return stage.solid(x * ratio, y * ratio);
}

function touch({clientX, clientY}: MouseEvent): void {
  if (!scene) return;
  const {rig, controller, tall} = scene;
  const width = rig.frame.width * scale();
  const x = (clientX - (innerWidth - width) / 2) / width;
  const y = 1 - (innerHeight - clientY) / (tall * zoom);
  partner.send({type: 'touched', animation: controller.touch(x, y)});
  tellClothes();
}

function release(): void {
  if (press?.dragging) partner.send({type: 'drag', phase: 'end'});
  press = null;
}

addEventListener('mousemove', (event) => {
  pointer = {x: event.clientX, y: event.clientY};
  if (!press) return;
  if (!(event.buttons & 1)) return release(); // let go outside the window
  if (!press.dragging && Math.hypot(event.screenX - press.x, event.screenY - press.y) > DRAG) {
    press.dragging = true;
    partner.send({type: 'drag', phase: 'start'});
  }
  if (press.dragging) partner.send({type: 'drag', phase: 'move'});
});
addEventListener('mousedown', (event) => {
  if (event.button !== 0 || through || ask.contains(event.target as Node)) return;
  press = {x: event.screenX, y: event.screenY, dragging: false};
});
addEventListener('mouseup', (event) => {
  if (event.button !== 0 || !press) return;
  if (!press.dragging) touch(event);
  release();
});
document.addEventListener('mouseleave', () => {
  if (!press) pointer = null;
});
addEventListener('contextmenu', (event) => {
  event.preventDefault();
  if (!through) partner.send({type: 'menu'});
});
addEventListener('wheel', (event) => {
  if (through || ask.contains(event.target as Node)) return;
  zoom = Math.min(2, Math.max(0.5, Number((zoom - Math.sign(event.deltaY) * 0.1).toFixed(1))));
  partner.send({type: 'zoom', zoom});
  layout();
});

partner.send({type: 'ready'});
draw();
