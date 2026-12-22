// SVG helpers shared by the three sheets.
export const INK = {
  rose: '#ff93aa', blue: '#85bbff', teal: '#54dfc5', amber: '#ffc278', purple: '#c9abff', gray: '#a7bed6',
};
const PANEL = {
  rose: '#301d2c', blue: '#13263e', teal: '#0d2b2e', amber: '#302619', purple: '#261f39',
};
const BADGE = {M: 'purple', X: 'blue', T: 'gray', S: 'amber', L: 'teal', P: 'rose', A: 'blue', B: 'teal', C: 'amber', D: 'purple'};
const colorOf = id => BADGE[id[0]];

const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const n = v => String(+v.toFixed(2));

const STYLE = `text{font-family:Arial,"Segoe UI",sans-serif;fill:#f0f5fd}
.en{font-family:Arial,sans-serif;letter-spacing:1.4px;font-weight:bold}
.cap{font-size:15px;font-weight:700;letter-spacing:.3px}
.head{font-weight:700;font-size:24px}
.label{font-weight:700;font-size:21px}
.example{font-size:16px;font-weight:600}
.body{font-size:17px;fill:#c9d5e5}
.note{font-size:16px;fill:#a9bcd1}`;

export class Sheet {
  constructor({key, w, h, title, desc}) {
    Object.assign(this, {key, w, h, title, desc});
    this.out = [];
    this.cards = [];
  }

  add(line) { this.out.push(line); return this; }

  rect(x, y, w, h, {rx = 0, fill = 'none', stroke = 'none', sw = 1, dash, extra = ''} = {}) {
    return this.add(`<rect x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" rx="${rx}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"${dash ? ` stroke-dasharray="${dash}"` : ''}${extra}/>`);
  }

  text(str, x, y, {cls = 'body', size, fill, anchor} = {}) {
    const style = [fill && `fill:${fill}`, size && `font-size:${size}px`].filter(Boolean).join(';');
    return this.add(`<text class="${cls}" x="${n(x)}" y="${n(y)}"${anchor ? ` text-anchor="${anchor}"` : ''}${style ? ` style="${style}"` : ''}>${esc(str)}</text>`);
  }

  /** points: corners of the route from edge to edge. The path stops 5px short of a box that has an arrowhead.
   *  join: the line meets another one on purpose, so check.cjs accepts it. */
  arrow(points, {color = 'gray', dash = false, both = false, head = true, join = false} = {}) {
    const pts = points.map(p => [...p]);
    const trim = (from, to) => {
      const len = Math.hypot(to[0] - from[0], to[1] - from[1]);
      to[0] += (from[0] - to[0]) / len * 5; to[1] += (from[1] - to[1]) / len * 5;
    };
    if (head) trim(pts.at(-2), pts.at(-1));
    if (both) trim(pts[1], pts[0]);
    let d = `M${n(pts[0][0])} ${n(pts[0][1])}`;
    for (let i = 1; i < pts.length; i++) {
      const [x, y] = pts[i], [px, py] = pts[i - 1];
      d += Math.abs(y - py) < 0.01 ? `H${n(x)}` : Math.abs(x - px) < 0.01 ? `V${n(y)}` : `L${n(x)} ${n(y)}`;
    }
    return this.add(`<path d="${d}" fill="none" stroke="${INK[color]}" stroke-width="2.25" stroke-linejoin="round"${head ? ` marker-end="url(#${this.key}-end-${color})"` : ''}${both ? ` marker-start="url(#${this.key}-start-${color})"` : ''}${dash ? ' stroke-dasharray="6 6"' : ''}${join ? ' data-join=""' : ''}/>`);
  }

  cap(str, x, y, color, anchor) { return this.text(str, x, y, {cls: 'cap', fill: INK[color], anchor}); }

  header(sheetName, index, heading, sub) {
    this.rect(0, 0, this.w, this.h, {fill: '#0b1019'});
    this.rect(0, 0, this.w, 112, {fill: '#101c2d'});
    this.text(`PARTNERAI    /    V2     +     ${sheetName}     /     0${index} OF 03`, 36, 28, {cls: 'en', fill: '#9ddcdc', size: 16});
    this.text(heading, 34, 69, {cls: 'head', fill: '#fff', size: 38});
    this.text(sub, 36, 99, {size: 19});
    this.text('BASELINE 05    /    DECISIONS ADOPTED', this.w - 36, 42, {cls: 'en', fill: '#bcebe6', size: 16, anchor: 'end'});
    return this.text('22 DEC 2026     ·     Based on 9ad7936', this.w - 36, 82, {cls: 'note', fill: '#d3e1ee', size: 18, anchor: 'end'});
  }

  panel(x, y, w, h, color, heading, note) {
    this.rect(x, y, w, h, {rx: 20, fill: PANEL[color]});
    if (heading) {
      this.rect(x + 22, y + 20, 5, 24, {rx: 2, fill: INK[color]});
      this.text(heading, x + 41, y + 40, {cls: 'head', fill: INK[color]});
    }
    if (note) this.text(note, x + w - 24, y + 40, {cls: 'note', anchor: 'end'});
    return this;
  }

  /** B5 = uses a model, S0 = follows the contract, T = route, X/D = continues on another sheet. */
  pill(label, right, y) {
    const w = 36, h = 23, x = right - w, color = INK[colorOf(label)];
    this.rect(x, y, w, h, {rx: 6, stroke: color, sw: 1.5, extra: ' data-pill=""'});
    this.text(label, x + w / 2, y + 16.5, {cls: 'cap', fill: color, size: 14, anchor: 'middle'});
    return x - 7;
  }

  badge(id, x, y, {w = 45, h = 27, size = 15} = {}) {
    this.rect(x, y, w, h, {rx: 7, fill: INK[colorOf(id)]});
    return this.text(id, x + w / 2 + 0.7, y + h / 2 + size * 0.36, {cls: 'en', fill: '#091320', size, anchor: 'middle'});
  }

  /** Card with an ID badge, a title, short body lines and one example line. */
  card({id, x, y, w, h, title, body = [], example, status = 'built', pills = [], size = {}, inner}) {
    const s = {title: 21, body: 17, example: 16, top: 31, first: 56, step: 22, last: 25, ...size};
    const color = INK[colorOf(id)];
    this.cards.push(id);
    this.add(`<g id="${id}" data-node="${id}" data-status="${status}">`);
    const planned = status === 'planned';
    this.rect(x, y, w, h, {rx: 14, fill: '#151f2e', stroke: planned ? '#8fa6bf' : '#40546c', sw: planned ? 1.7 : 1.4, dash: planned && '8 6'});
    this.badge(id, x + 18, y + s.top - 20.5);
    this.text(title, x + 76, y + s.top, {cls: 'label', size: s.title});
    let right = x + w - 16;
    for (const p of [...pills].reverse()) right = this.pill(p, right, y + 13);
    let line = y + s.first;
    for (const t of body) { this.text(t, x + 19, line, {size: s.body}); line += s.step; }
    if (inner) inner(this);
    if (example) this.text(example, x + 19, inner ? y + h - 14 : line - s.step + s.last, {cls: 'example', fill: color, size: s.example});
    this.add('</g>');
    return this;
  }

  /** A named box inside a card. */
  box(x, y, w, h, title, lines, {id, dash} = {}) {
    this.add('<g data-box="">');
    this.rect(x, y, w, h, {rx: 10, fill: '#1b293b', stroke: '#33475f', sw: 1.2, dash: dash && '6 5'});
    let tx = x + 14;
    if (id) { this.badge(id, tx, y + 11, {w: 36, h: 23, size: 13.5}); tx += 46; }
    this.text(title, tx, y + 28, {cls: 'label', size: 18});
    lines.forEach((t, i) => this.text(t, x + 14, y + 55 + i * 22, {size: 17}));
    return this.add('</g>');
  }

  render({inline = false} = {}) {
    const markers = Object.entries(INK).map(([c, hex]) =>
      `<marker id="${this.key}-end-${c}" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto" viewBox="0 0 8 8"><path d="M0 0 L8 4 L0 8 Z" fill="${hex}"/></marker>\n`
      + `<marker id="${this.key}-start-${c}" markerWidth="8" markerHeight="8" refX="1" refY="4" orient="auto" viewBox="0 0 8 8"><path d="M8 0 L0 4 L8 8 Z" fill="${hex}"/></marker>`).join('\n');
    // Only keep the markers this sheet uses.
    const used = this.out.join('\n');
    const kept = markers.split('\n').filter(m => used.includes(`url(#${m.match(/id="([^"]+)"/)[1]})`)).join('\n');
    const body = inline ? used.replace(/<g id="([^"]+)" data-node/g, `<g id="${this.key}-$1" data-node`) : used;
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${this.w}" height="${this.h}" viewBox="0 0 ${this.w} ${this.h}" role="${inline ? 'group' : 'img'}" aria-labelledby="${this.key}-title ${this.key}-description">
<title id="${this.key}-title">${esc(this.title)}</title>
<desc id="${this.key}-description">${esc(this.desc)}</desc>
<defs>
<style>
${STYLE}
</style>
${kept}
</defs>
${body}
</svg>
`;
  }
}
