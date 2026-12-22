/** The chat window. It shows lines and sends words. The main process keeps the conversation. */
import type {FromChat, Partner, ToChat} from '../bridge';
import type {Line} from '../input/conversation';
import {styled} from '../pet/words';

declare const partner: Partner<ToChat, FromChat>;

const GAP = 30 * 60_000; // a time is only shown after a longer pause

const find = <E extends HTMLElement>(selector: string) => document.querySelector<E>(selector)!;
const log = find('#log'), status = find('#status'), stop = find('#stop');
const listen = find('#listen');
const form = find<HTMLFormElement>('form'), text = find<HTMLTextAreaElement>('textarea');

const rows = new Map<string, HTMLElement>();
let latest = 0;

function show(line: Line): void {
  const low = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
  let row = rows.get(line.id);
  if (!row) {
    if (line.at - latest > GAP) log.append(stamp(line.at));
    latest = line.at;
    row = document.createElement('p');
    row.className = line.who;
    rows.set(line.id, row);
    log.append(row);
  }
  row.replaceChildren(...styled(line.text));
  if (low || line.who === 'me') log.scrollTop = log.scrollHeight; // or he is reading further up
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

function send(): void {
  if (!text.value.trim()) return;
  partner.send({type: 'say', text: text.value});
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
  send();
});
form.addEventListener('submit', (event) => {
  event.preventDefault();
  send();
});
listen.addEventListener('click', () => partner.send({type: 'listen'}));
stop.addEventListener('click', () => partner.send({type: 'stop'}));
addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !event.isComposing) partner.send({type: 'stop'});
});

partner.send({type: 'ready'});
