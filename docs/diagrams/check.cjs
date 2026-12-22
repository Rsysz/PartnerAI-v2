// npm run docs:check [-- <folder>]: opens the sheets and the page in hidden Electron windows and reports overlapping
// text, lines through cards, loose arrows and broken steps. With a folder it also saves each sheet there as a PNG at double size.
const {mkdirSync, writeFileSync} = require('node:fs');
const {join, resolve} = require('node:path');
const {pathToFileURL} = require('node:url');
const electron = require('electron');

const folder = process.argv[2];

/** Runs in the browser on one SVG file. Boxes are [left, top, right, bottom]. */
function checkSheet() {
  const svg = document.documentElement, view = svg.viewBox.baseVal, problems = [];
  const report = (what, ...where) => problems.push(`${what}: ${where.join(' | ')}`);
  const all = selector => [...svg.querySelectorAll(selector)];
  const label = el => el.textContent.trim().slice(0, 60);
  const box = el => { const b = el.getBBox(); return [b.x, b.y, b.x + b.width, b.y + b.height]; };
  const grow = ([l, t, r, b], dx, dy = dx) => [l - dx, t - dy, r + dx, b + dy];
  const hit = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
  const inside = (a, b) => a[0] >= b[0] && a[1] >= b[1] && a[2] <= b[2] && a[3] <= b[3];

  const texts = all('text').map(el => ({el, name: label(el), box: box(el)}));
  const pills = all('[data-pill]').map(el => ({text: el.nextElementSibling, name: label(el.nextElementSibling), box: box(el)}));
  const frames = all('[data-node],[data-box]').map(el => ({el, name: el.dataset.node || label(el.querySelector('text')), box: box(el.querySelector('rect'))}));
  const outer = frames.filter(f => !f.el.parentNode.closest('[data-node]'));
  const panels = all('svg > rect').map(box).filter(b => b[2] - b[0] < view.width && b[3] - b[1] > 60);

  texts.forEach((a, i) => {
    const frame = frames.find(f => f.el === a.el.closest('[data-node],[data-box]'));
    if (frame && !inside(grow(a.box, 10, 2), frame.box)) report('Text leaves its card', frame.name, a.name);
    if (!inside(a.box, [20, 0, view.width - 20, view.height - 4])) report('Text leaves the sheet', a.name);
    for (const b of texts.slice(i + 1)) {
      const sameLine = Math.abs(a.box[1] - b.box[1]) < 4;
      if (hit(grow(a.box, sameLine ? 9 : -1, -1), b.box)) report('Texts too close', a.name, b.name);
    }
    for (const p of pills) if (p.text !== a.el && hit(grow(a.box, 4, 0), p.box)) report('Text on a label', a.name, p.name);
    if (frame) return;
    for (const f of outer) if (hit(grow(a.box, 3, 2), f.box)) report('Text on a card', a.name, f.name);
    for (const p of panels) if (hit(a.box, p) && (a.box[0] < p[0] || a.box[2] > p[2])) report('Text on a panel edge', a.name);
  });

  const lines = all('path').filter(el => !el.closest('marker')).map(el => {
    const points = [];
    for (const [, command, rest] of el.getAttribute('d').matchAll(/([MHVL])([-\d. ]+)/g)) {
      const [a, b] = rest.trim().split(' ').map(Number), last = points.at(-1);
      points.push(command === 'H' ? [a, last[1]] : command === 'V' ? [last[0], a] : [a, b]);
    }
    const parts = points.slice(1).map(([x, y], i) => {
      const [px, py] = points[i];
      return [Math.min(x, px), Math.min(y, py), Math.max(x, px), Math.max(y, py)];
    });
    return {el, name: el.getAttribute('d'), points, parts, join: 'join' in el.dataset};
  });
  const legend = Math.max(...panels.map(p => p[3])); // the sample arrows below the panels point at nothing
  lines.forEach((line, i) => {
    for (const part of line.parts) {
      for (const t of texts) if (hit(part, grow(t.box, 2, -2.5))) report('Line through text', line.name, t.name);
      for (const p of pills) if (hit(part, p.box)) report('Line through a label', line.name, p.name);
      for (const f of outer) if (hit(part, grow(f.box, -2))) report('Line through a card', line.name, f.name);
      for (const other of lines.slice(i + 1)) if (!line.join && !other.join && other.parts.some(o => hit(grow(part, 0.5), o))) report('Lines meet', line.name, other.name);
    }
    for (const [end, [x, y]] of [['start', line.points[0]], ['end', line.points.at(-1)]]) {
      if (!line.el.hasAttribute('marker-' + end) || y > legend) continue;
      const tip = [x, y, x, y];
      if (![...frames.map(f => f.box), ...panels].some(b => hit(grow(tip, 7), b) && !inside(tip, grow(b, -7)))) report('Arrow points at nothing', line.name);
    }
  });
  return problems;
}

/** Runs in the browser on the interactive page. Follows every view and walkthrough with its real buttons. */
function checkPage() {
  const el = id => document.getElementById(id), problems = [];
  const visible = () => [...document.querySelectorAll('.sheet')].filter(sheet => !sheet.hidden);
  let steps = 0;
  for (const button of document.querySelectorAll('[data-flow]')) {
    button.click();
    if (location.hash !== '#' + button.dataset.flow) problems.push(`${button.textContent}: the address did not change`);
    for (;; el('next').click()) {
      const where = `${button.textContent}, ${el('progress').textContent}`;
      const [card, ...more] = document.querySelectorAll('g.selected'), open = visible();
      steps++;
      if (!card || more.length || open.length !== 1 || !open[0].contains(card)) { problems.push(`${where}: no single visible card`); break; }
      const c = card.getBoundingClientRect(), m = document.querySelector('.map').getBoundingClientRect();
      if (c.left < m.left - 1 || c.right > m.right + 1 || c.top < m.top - 1 || c.bottom > m.bottom + 1) problems.push(`${where}: the card is outside the map`);
      if (el('code').textContent !== card.dataset.node || !el('title').textContent || !el('intro').textContent) problems.push(`${where}: the side panel is wrong`);
      if (document.documentElement.scrollWidth > innerWidth) problems.push(`${where}: the page scrolls sideways`);
      if (el('next').textContent.startsWith('Restart')) break;
    }
  }
  for (const key of ['system', 'local', 'spine']) {
    document.querySelector(`[data-flow=${key}]`).click();
    for (const card of visible()[0].querySelectorAll('[data-node]')) {
      const b = card.getBoundingClientRect();
      const top = document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2);
      if (top?.closest('[data-node]') !== card) problems.push(`${key}: a click on ${card.dataset.node} does not reach it`);
    }
  }
  return {steps, problems};
}

async function open(file, width, height) {
  const win = new electron.BrowserWindow({show: false, width, height, useContentSize: true, webPreferences: {offscreen: {deviceScaleFactor: 2}}});
  const run = check => win.webContents.executeJavaScript(`(${check})()`);
  const problems = [];
  win.webContents.on('console-message', event => { if (event.level === 'error') problems.push(event.message); });
  await win.loadURL(pathToFileURL(join(__dirname, '..', file)).href);
  return {win, run, problems};
}

async function sheet(name) {
  const {win, run, problems} = await open(name + '.svg', 1600, 1000);
  problems.push(...await run(checkSheet));
  if (folder) {
    const [width, height] = await run(() => [document.documentElement.width.baseVal.value, document.documentElement.height.baseVal.value]);
    win.setContentSize(width, height);
    await new Promise(done => setTimeout(done, 400)); // let the new size paint
    const image = await win.webContents.capturePage({x: 0, y: 0, width, height}), size = image.getSize();
    if (size.width !== width * 2 || size.height !== height * 2) problems.push(`The PNG has ${size.width} x ${size.height} pixels instead of ${width * 2} x ${height * 2}`);
    mkdirSync(folder, {recursive: true});
    writeFileSync(join(folder, name + '.png'), image.toPNG());
  }
  return problems.map(problem => `${name}.svg  ${problem}`);
}

async function main() {
  const outside = [];
  electron.session.defaultSession.webRequest.onBeforeRequest((request, reply) => {
    if (!request.url.startsWith('file:')) outside.push(`The page asks for ${request.url}`);
    reply({});
  });
  const sheets = await Promise.all(['architecture', 'local-runtime', 'spine-production'].map(sheet));
  const page = await open('architecture.html', 1920, 1080);
  const result = await page.run(checkPage);
  const problems = [...sheets.flat(), ...page.problems, ...result.problems, ...outside];
  const text = problems.length ? problems.join('\n') : `docs ok: 3 sheets, ${result.steps} page steps${folder ? `, PNG files in ${resolve(folder)}` : ''}`;
  process.stdout.write(text + '\n', () => electron.app.exit(problems.length ? 1 : 0));
}

if (typeof electron === 'string') {
  // Started by Node: run this file again inside Electron. IDE terminals can ask Electron to act as Node.
  const env = {...process.env};
  delete env.ELECTRON_RUN_AS_NODE;
  require('node:child_process').spawn(electron, process.argv.slice(1), {env, stdio: 'inherit'})
    .once('exit', code => { process.exitCode = code ?? 1; });
} else {
  electron.app.on('window-all-closed', () => {});
  electron.app.whenReady().then(main).catch(error => { console.error(error); electron.app.exit(1); });
}
