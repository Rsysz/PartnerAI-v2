// npm run docs: draws the three sheets and writes the interactive page into docs/.
import {readFileSync, writeFileSync} from 'node:fs';
import {flows, sources, views, walkthroughs} from './flows.mjs';
import {modules} from './modules.mjs';
import {sheets} from './sheets.mjs';

const viewNames = {system: 'System overview', local: 'Local runtime', spine: 'Spine production'};
const files = {system: 'architecture.svg', local: 'local-runtime.svg', spine: 'spine-production.svg'};
const drawn = Object.entries(sheets());

// Write nothing while the drawings and the texts disagree.
const problems = [];
const need = (ok, problem) => { if (!ok) problems.push(problem); };
const cards = Object.fromEntries(drawn.map(([key, sheet]) => [key, sheet.cards]));
const ids = new Set(Object.values(cards).flat());
const steps = Object.values(flows).flat();
for (const key in cards) need([...cards[key]].sort().join() === [...views[key]].sort().join(), `views.${key} and the sheet list different cards`);
for (const id of new Set([...ids, ...Object.keys(modules)])) {
  need(ids.has(id), `${id} is not drawn`);
  need(modules[id], `${id} has no text`);
  need(steps.some(step => step[0] === id), `${id} is in no walkthrough`);
}
for (const [key] of walkthroughs) need(flows[key], `${key} has no steps`);
for (const [key, list] of Object.entries(flows)) for (const [id, , view] of list) {
  need(view ? cards[view]?.includes(id) : ids.has(id), `${key} uses ${id}, which is not on ${view ?? 'any sheet'}`);
}
if (problems.length) {
  console.error(problems.join('\n'));
  process.exit(1);
}

const save = (name, text) => writeFileSync(new URL('../' + name, import.meta.url), text);
for (const [key, sheet] of drawn) save(files[key], sheet.render());

const buttons = list => list.map(([key, label]) => `<button data-flow="${key}">${label}</button>`).join('');
const parts = {
  views: buttons(Object.entries(viewNames)),
  walkthroughs: buttons(walkthroughs),
  sheets: drawn.map(([key, sheet]) => `<div id="${key}-map" class="sheet" hidden>${sheet.render({inline: true})}</div>`).join('\n'),
  data: JSON.stringify({viewNames, views, modules, flows, sources}, null, 1).replaceAll('<', '\\u003c'),
};
const page = readFileSync(new URL('page.html', import.meta.url), 'utf8');
save('architecture.html', page.replace(/<!--(\w+)-->/g, (_, name) => parts[name]));
console.log(`docs updated: ${ids.size} modules, ${walkthroughs.length} walkthroughs, ${steps.length} steps`);
