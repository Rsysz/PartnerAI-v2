/** The chat window. The main process keeps the conversation. */
import type {FromChat, Partner, ToChat} from '../bridge';
import type {Line} from '../input/conversation';
import {styled} from '../pet/words';
import {JPEG, pictures} from './picture';

declare const partner: Partner<ToChat, FromChat>;

const GAP = 30 * 60_000; // a time is only shown after a longer pause

const find = <E extends HTMLElement>(selector: string) => document.querySelector<E>(selector)!;
const log = find('#log'), status = find('#status'), stop = find('#stop');
const listen = find('#listen');
const form = find<HTMLFormElement>('form'), text = find<HTMLTextAreaElement>('textarea');
const preview = find('#preview'), thumbnail = find<HTMLImageElement>('#preview img');
const problem = find('#problem');

const rows = new Map<string, HTMLElement>();
let latest = 0;
let image: string | null = null;
let reading: Promise<string | null> | null = null;

function show(line: Line): void {
  const low = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
  let row = rows.get(line.id);
  const follow = low || (!row && line.who === 'me');
  if (!row) {
    if (line.at - latest > GAP) log.append(stamp(line.at));
    latest = line.at;
    row = document.createElement('p');
    row.className = line.who;
    rows.set(line.id, row);
    log.append(row);
  }
  row.replaceChildren(...styled(line.text));
  if (line.image) {
    const picture = document.createElement('img');
    picture.alt = '附圖';
    picture.draggable = false;
    if (follow) picture.onload = () => { log.scrollTop = log.scrollHeight; };
    picture.src = JPEG + line.image;
    row.prepend(picture);
  }
  if (follow) log.scrollTop = log.scrollHeight; // or he is reading further up
}

function stamp(at: number): HTMLElement {
  const time = document.createElement('time');
  const day = {month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false} as const;
  time.textContent = new Date(at).toLocaleString('zh-TW', day);
  return time;
}

/** One line at first, and higher as he writes more. */
function fit(): void {
  text.style.height = 'auto';
  text.style.height = `${text.scrollHeight}px`;
}

function clear(): void {
  image = reading = null;
  preview.hidden = true;
  thumbnail.removeAttribute('src');
  problem.textContent = '';
}

function remove(): void {
  if (image) partner.send({type: 'preview', image: null});
  clear();
}

pictures(find('#choose'), async (next) => {
  remove();
  text.focus();
  reading = next;
  const ready = await next;
  if (reading !== next) return; // He already chose another one.
  reading = null;
  if (!ready) {
    problem.textContent = '讀不到這張圖片，換一張試試。';
    return;
  }
  image = ready;
  thumbnail.src = JPEG + image;
  preview.hidden = false;
  partner.send({type: 'preview', image});
});
find('#remove').addEventListener('click', () => {
  remove();
  text.focus();
});
addEventListener('pagehide', remove);

async function send(): Promise<void> {
  if (reading) {
    const ready = await reading;
    if (!ready || image !== ready) return;
  }
  if (!text.value.trim() && !image) return;
  partner.send({type: 'say', text: text.value, image});
  clear();
  text.value = '';
  fit();
}

partner.listen((message) => {
  switch (message.type) {
    case 'lines':
      log.replaceChildren();
      rows.clear();
      latest = 0;
      return message.lines.forEach(show);
    case 'line':
      if (image && message.line.image === image) clear(); // He spoke about it.
      return show(message.line);
    case 'status':
      status.textContent = message.text;
      listen.setAttribute('aria-pressed', String(message.listening));
      stop.hidden = !message.busy && !message.listening;
  }
});

text.addEventListener('input', fit);
text.addEventListener('keydown', (event) => {
  // While he chooses a character of the input method, Enter does not send.
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  void send();
});
form.addEventListener('submit', (event) => {
  event.preventDefault();
  void send();
});
listen.addEventListener('click', () => partner.send({type: 'listen'}));
stop.addEventListener('click', () => partner.send({type: 'stop'}));
addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !event.isComposing) partner.send({type: 'stop'});
});

partner.send({type: 'ready'});
