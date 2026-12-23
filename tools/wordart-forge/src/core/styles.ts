// The 15 visual styles a letter can be rendered as. Each draws one letter as SVG markup
// centered on 0,0, roughly 100 units high.
// Four groups: A solid 3D without a frame, B lines of light, C objects, D cut paper and pixels.
import type { Glyph } from './index.js';
import type { Palette, Stop, Style } from './tokens.js';

export interface Drawn {
  w: number;
  h: number;
  body: string;
  defs?: string;
}

interface Ctx {
  g: Glyph;
  t: Palette;
  id: string;
  ch: string;
  next: () => number;
}

type Draw = (c: Ctx) => Drawn;

const WHITE = '#FFFFFF';
const NIGHT = '#050B3A';

/** Letters that are one upright stroke turn into the object itself; 이 is a ring beside one. */
export const UPRIGHT = /^[Iil1|ㅣ!]$/;
const RING = '이';
export const isUpright = (ch: string): boolean => UPRIGHT.test(ch) || ch === RING;

/* ------------------------------------------------------------ helpers */
export const n = (v: number): string => String(Math.round(v * 10) / 10);

const path = (d: string, attrs: string): string => `<path d="${d}" ${attrs}/>`;

const mix = (a: string, b: string, k: number): string =>
  `#${[1, 3, 5]
    .map((i) =>
      Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - k) + parseInt(b.slice(i, i + 2), 16) * k)
        .toString(16)
        .padStart(2, '0'),
    )
    .join('')}`;

/** Perceived brightness, 0 to 1. */
const light = (c: string): number =>
  [1, 3, 5].reduce(
    (sum, i, k) => sum + (parseInt(c.slice(i, i + 2), 16) / 255) * ([0.3, 0.59, 0.11][k] ?? 0),
    0,
  );

const stops = (s: readonly Stop[]): string => s.map(([o, c]) => `<stop offset="${o}" stop-color="${c}"/>`).join('');

const down = (id: string, s: readonly Stop[], slant = 0): string =>
  `<linearGradient id="${id}" x1="0" y1="0" x2="${slant}" y2="1">${stops(s)}</linearGradient>`;

const ball = (id: string, s: readonly Stop[]): string =>
  `<radialGradient id="${id}" cx=".36" cy=".3" r=".78">${stops(s)}</radialGradient>`;

/** Region is in letter units so flat strokes like ー keep their full glow. */
const blur = (id: string, by: number, from = -36, size = 190): string =>
  `<filter id="${id}" filterUnits="userSpaceOnUse" x="${from}" y="${from}" width="${size}" height="${size}"><feGaussianBlur stdDeviation="${by}"/></filter>`;

const move = (x: number, y: number, body: string, more = ''): string =>
  `<g transform="translate(${n(x)} ${n(y)})${more}">${body}</g>`;

/** A four-point glint with a soft halo. */
const spark = (x: number, y: number, r: number, colour = WHITE, halo = WHITE): string => {
  const q = r * 0.1;
  return `<g transform="translate(${n(x)} ${n(y)})"><circle r="${n(r * 0.5)}" fill="${halo}" fill-opacity=".35"/><path d="M0 ${n(-r)}Q${n(q)} ${n(-q)} ${n(r * 0.72)} 0Q${n(q)} ${n(q)} 0 ${n(r)}Q${n(-q)} ${n(q)} ${n(-r * 0.72)} 0Q${n(-q)} ${n(-q)} 0 ${n(-r)}Z" fill="${colour}"/></g>`;
};

/** The letter's outermost point towards a corner, from its middle. */
const corner = ({ d, w, h }: Glyph, sx: number, sy: number): [number, number] => {
  let x = 0;
  let y = 0;
  let best = -Infinity;
  let at: [number, number] = [0, 0];
  for (const match of d.matchAll(/([A-Z])([^A-Z]*)/g)) {
    const cmd = match[1];
    const args = match[2] ?? '';
    const v = (args.match(/-?[\d.]+/g) ?? []).map(Number);
    if (cmd === 'H' && v.length > 0) {
      x = v[v.length - 1] ?? x;
    } else if (cmd === 'V' && v.length > 0) {
      y = v[v.length - 1] ?? y;
    } else if (v.length > 1) {
      x = v[v.length - 2] ?? x;
      y = v[v.length - 1] ?? y;
    }
    if (sx * x + sy * y > best) {
      best = sx * x + sy * y;
      at = [x - w / 2, y - h / 2];
    }
  }
  return at;
};

/** One outline reused via <use> so SVG markup stays compact. */
const letter = ({ g, id }: Ctx, own = g.d) => {
  const u = (attrs: string) => `<use href="#${id}g" ${attrs}/>`;
  let defs = `<path id="${id}g" d="${own}"/>`;
  let made = 0;
  const def = (make: (id: string) => string) => {
    const suffix = 'abcdefghijk'[made++] ?? String(made);
    const name = `${id}${suffix}`;
    defs += make(name);
    return `url(#${name})`;
  };
  return {
    u,
    def,
    defs: () => defs,
    ring: (colour: string, w: number, more = '') => u(`fill="${colour}" stroke="${colour}" stroke-width="${n(w)}" ${more}`),
    inside: (body: string, fat = 0) => {
      const m = fat
        ? def((i) => `<mask id="${i}">${u(`fill="#fff" stroke="#fff" stroke-width="${fat}"`)}</mask>`)
        : def((i) => `<clipPath id="${i}">${u('')}</clipPath>`);
      return `<g ${fat ? 'mask' : 'clip-path'}="${m}">${body}</g>`;
    },
    band: (from: number, to: number, colour: string) => {
      const m = def((i) => `<mask id="${i}">${u(`fill="#fff" stroke="#000" stroke-width="${2 * from}"`)}</mask>`);
      return `<g mask="${m}">${u(`fill="none" stroke="${colour}" stroke-width="${2 * to}"`)}</g>`;
    },
    gloss: (inset: number, dx: number, dy: number, attrs = `fill="${WHITE}"`, fat = 0) => {
      const edge = fat - 2 * inset;
      const kept =
        edge >= 0
          ? u(`fill="#fff" stroke="#fff" stroke-width="${edge}"`)
          : u(`fill="#fff" stroke="#000" stroke-width="${-edge}"`);
      const m = def(
        (i) =>
          `<mask id="${i}">${kept}${u(`fill="#000" ${fat ? `stroke="#000" stroke-width="${fat}"` : ''} transform="translate(${dx} ${dy})"`)}</mask>`,
      );
      return `<g mask="${m}">${u(`${attrs} ${fat ? `stroke="${WHITE}" stroke-width="${fat}"` : ''}`)}</g>`;
    },
    centre: (body: string, k = 1, more = '') =>
      `<g transform="${more}translate(${n((-g.w * k) / 2)} ${n((-g.h * k) / 2)}) scale(${Math.round(k * 1000) / 1000})">${body}</g>`,
  };
};

/* ------------------------------------------------------------ pixel shapes */
const disc = (rx: number, ry: number, deep = 0): number[] => {
  const half = (y: number) => Math.round(rx * Math.sqrt(Math.max(0, 1 - ((y + 0.5 - ry) / ry) ** 2)));
  return [...Array(ry).keys()]
    .map(half)
    .concat(Array<number>(deep).fill(rx), [...Array(ry).keys()].map((y) => half(y + ry)));
};

const rows = (half: number[], top: number): string => {
  let d = '';
  for (let y = 0; y < half.length; ) {
    let y2 = y + 1;
    while (y2 < half.length && half[y2] === half[y]) y2++;
    const hw = half[y] ?? 0;
    if (hw > 0) d += `M${-hw} ${top + y}h${2 * hw}v${y2 - y}h${-2 * hw}z`;
    y = y2;
  }
  return d;
};

/* ------------------------------------------------------------ shared props */
const stick = (id: string, t: Palette) => ({
  defs:
    ball(`${id}s`, [
      [0, t.hi],
      [0.3, t.base],
      [0.72, t.lo],
      [1, mix(t.lo, t.deep, 0.6)],
    ]) +
    `<linearGradient id="${id}t">${stops([
      [0, '#9FB0E8'],
      [0.35, WHITE],
      [0.6, '#DCE5FF'],
      [1, '#7C8BC4'],
    ])}</linearGradient>`,
  body:
    `<path d="M-33 44C-30 34 -14 32 0 32S30 34 33 44C36 54 18 60 0 60S-36 54 -33 44Z" fill="#6C7CC0"/>` +
    `<path d="M-31 41C-28 32 -14 29 0 29S28 32 31 41C33 50 16 54 0 54S-33 50 -31 41Z" fill="url(#${id}t)"/>` +
    `<ellipse cy="38" rx="13" ry="4.5" fill="#5263B8"/>` +
    `<path d="M-6 -20H6V38Q0 41 -6 38Z" fill="url(#${id}t)"/>` +
    `<circle cy="-36" r="29" fill="${mix(t.lo, t.deep, 0.5)}"/>` +
    `<circle cy="-37" r="27.5" fill="url(#${id}s)"/>` +
    `<path d="M-19 -43C-17 -55 -7 -61 3 -59C-6 -55 -11 -49 -13 -40Q-17 -37 -19 -43Z" fill="${WHITE}"/>` +
    `<circle cx="-14" cy="-31" r="2.6" fill="${WHITE}"/>` +
    `<path d="M8 -15C17 -18 22 -25 23 -34" fill="none" stroke="${t.hi}" stroke-opacity=".7" stroke-width="3"/>`,
});

const ARROW = 'M0 -72L31 -36H14V36H31L0 72L-31 36H-14V-36H-31Z';
const arrow = (t: Palette) =>
  path(ARROW, `fill="${t.deep}" fill-opacity=".34" stroke="${t.lo}" stroke-width="10"`) +
  path(ARROW, `fill="none" stroke="${t.hi}" stroke-width="4.5"`) +
  path('M0 -58L16 -40M0 58L-16 40', `fill="none" stroke="${t.base}" stroke-width="3"`) +
  [-24, -8, 8]
    .map(
      (y) =>
        `<path d="M-5 ${y}h10v10h-10z" fill="${NIGHT}" fill-opacity=".5" stroke="${t.base}" stroke-width="3" stroke-linejoin="miter"/>`,
    )
    .join('');

const ZAP = 'M20 -76L-24 2L-3 -2L-20 40L36 -26L11 -22L46 -76Z';
const pointy = (r: number, inner: number, turn = 0): string =>
  `M${Array.from({ length: 10 }, (_, i) => {
    const a = (i * Math.PI) / 5 - Math.PI / 2 + turn;
    const q = i % 2 ? inner : r;
    return `${n(q * Math.cos(a))} ${n(q * Math.sin(a))}`;
  }).join('L')}Z`;

const zap = (id: string, t: Palette) => ({
  defs:
    down(`${id}z`, [
      [0, WHITE],
      [0.28, t.hi],
      [0.55, t.base],
      [1, t.lo],
    ]) +
    ball(`${id}y`, [
      [0, '#FFFBC2'],
      [0.45, '#FFD21F'],
      [1, '#FF7A00'],
    ]),
  body:
    path(ZAP, `fill="${t.lo}" stroke="${mix(t.lo, t.deep, 0.45)}" stroke-width="11"`) +
    path(ZAP, `fill="url(#${id}z)" stroke="${t.hi}" stroke-width="4"`) +
    path('M25 -70L-10 -10L2 -13L40 -70Z', `fill="${WHITE}" fill-opacity=".72"`) +
    path('M27 -22L-2 16L4 -2Z', `fill="${WHITE}" fill-opacity=".5"`) +
    move(
      -14,
      54,
      path(pointy(20, 10.5, 0.2), 'fill="#A83C00" stroke="#A83C00" stroke-width="10"') +
        path(pointy(20, 10.5, 0.2), `fill="url(#${id}y)" stroke="#FFC21A" stroke-width="4"`) +
        `<path d="M-9 -5Q-6 -11 0 -13" fill="none" stroke="${WHITE}" stroke-width="3.5"/>`,
    ),
});

const hoop = (id: string, t: Palette) => ({
  defs: down(`${id}o`, t.stops),
  body:
    `<circle r="32" fill="none" stroke="${t.deep}" stroke-width="31"/>` +
    `<circle r="32" fill="none" stroke="${t.hi}" stroke-width="27"/>` +
    `<circle r="32" fill="none" stroke="url(#${id}o)" stroke-width="22"/>` +
    `<path d="M-37 -7A38 38 0 0 1 -9 -37" fill="none" stroke="${WHITE}" stroke-width="6"/>` +
    `<circle cx="1" cy="-38.5" r="2.8" fill="${WHITE}"/>` +
    `<path d="M24 24A34 34 0 0 1 -6 33" fill="none" stroke="${t.hi}" stroke-opacity=".55" stroke-width="4"/>`,
});

const upright = ({ ch, id, t }: Ctx, prop: { defs: string; body: string }, w: number, h: number): Drawn => {
  if (ch !== RING) return { w, h, ...prop };
  const o = hoop(id, t);
  return {
    w: w + 82,
    h,
    defs: prop.defs + o.defs,
    body: move(-w / 2 + 3, 4, o.body) + move(44, 0, prop.body),
  };
};

/* ------------------------------------------------------------ A: solid 3D, no frame */
const extrude3d: Draw = (c) => {
  const { g, t } = c;
  const l = letter(c);
  const N = 13;
  const wall = [0.95, 0.62, 0.3].map((k) => mix(t.lo, t.deep, k));
  const at = (i: number) => `transform="translate(${n(i * 1.05)} ${n(i * 1.2)})"`;
  const soft = l.def((i) => blur(i, 4));
  const face = l.def((i) => down(i, t.stops));
  const body =
    [N, N * 0.5, 0].map((i) => l.ring(t.deep, 8, at(i))).join('') +
    Array.from({ length: N }, (_, i) => l.ring(wall[Math.floor((i * 3) / N)] ?? t.deep, 1.6, at(N - i))).join('') +
    l.ring(t.hi, 2.6) +
    l.u(`fill="${face}"`) +
    l.inside(
      l.u(
        `fill="none" stroke="${mix(t.lo, t.deep, 0.35)}" stroke-width="13" stroke-opacity=".5" transform="translate(-2.5 -4.5)" filter="${soft}"`,
      ),
    ) +
    l.gloss(2.2, 2.7, 3.6);
  return { w: g.w + 18, h: g.h + 20, defs: l.defs(), body: move(-7, -8, l.centre(body)) };
};

const chrome80s: Draw = (c) => {
  const { g, t } = c;
  const l = letter(c);
  const steel = l.def((i) =>
    down(
      i,
      [
        [0, WHITE],
        [0.4, '#A9B9F0'],
        [0.55, '#3A478F'],
        [0.8, '#B9C6F7'],
        [1, WHITE],
      ],
      0.25,
    ),
  );
  const fill = l.def((i) => down(i, t.stops));
  const body =
    l.ring(mix(t.deep, t.lo, 0.4), 15) +
    l.ring(t.deep, 12.5) +
    l.u(`fill="${steel}" stroke="${steel}" stroke-width="9"`) +
    l.ring(t.deep, 2.4) +
    l.u(`fill="${fill}"`) +
    l.inside(
      l.u(`fill="none" stroke="${t.deep}" stroke-width="5" stroke-opacity=".55" transform="translate(-1.4 -1.6)"`) +
        l.u(`fill="none" stroke="${WHITE}" stroke-width="3.4" transform="translate(1.2 1.4)"`),
    );
  const [sx1, sy1] = corner(g, 0.6, -1);
  const [sx2, sy2] = corner(g, -1, 1);
  return {
    w: g.w + 24,
    h: g.h + 14,
    defs: l.defs(),
    body: l.centre(body, 1, 'skewX(-10) ') + `<g transform="skewX(-10)">${spark(sx1, sy1, 27, WHITE, t.lo)}${spark(sx2, sy2, 13, WHITE, t.lo)}</g>`,
  };
};

const gelBalloon: Draw = (c) => {
  const { g, t } = c;
  const l = letter(c);
  const fat = g.h > 90 && g.w > 74 ? 6 : 10;
  const rim = mix(t.lo, t.deep, 0.28);
  const soft = l.def((i) => blur(i, 3.6));
  const fill = l.def((i) =>
    down(
      i,
      t.stops.map(([o, colour], k) => [o, k ? colour : mix(colour, t.hi, 0.35)] as const),
    ),
  );
  const body =
    l.ring(rim, fat + 7) +
    l.u(`fill="${fill}" stroke="${fill}" stroke-width="${fat + 2.4}"`) +
    l.inside(
      l.u(
        `fill="none" stroke="${rim}" stroke-width="${fat + 9}" stroke-opacity=".62" transform="translate(-3 -5.5)" filter="${soft}"`,
      ) +
        l.u(`fill="none" stroke="${t.hi}" stroke-width="3" stroke-opacity=".85" transform="translate(-1 -1.5)"`),
      fat + 2,
    ) +
    l.gloss(2.4, 3.8, 5.6, `fill="${WHITE}"`, fat);
  return { w: g.w + fat + 4, h: g.h + fat + 4, defs: l.defs(), body: l.centre(body) };
};

const baroqueGold: Draw = (c) => {
  const { g, t } = c;
  const l = letter(c);
  const r = g.w / 2;
  const leaf = `M${n(-r + 6)} 44C${n(-r - 16)} 56 ${n(-r - 30)} 40 ${n(-r - 22)} 27C${n(-r - 16)} 18 ${n(-r - 4)} 24 ${n(-r - 9)} 33C${n(-r - 12)} 38 ${n(-r - 18)} 35 ${n(-r - 16)} 31`;
  const vine = `M${n(r - 8)} -45C${n(r + 12)} -58 ${n(r + 30)} -44 ${n(r + 23)} -30C${n(r + 17)} -20 ${n(r + 4)} -25 ${n(r + 9)} -35C${n(r + 12)} -40 ${n(r + 19)} -37 ${n(r + 16)} -32M${n(r + 24)} -36Q${n(r + 32)} -26 ${n(r + 22)} -14Q${n(r + 14)} -20 ${n(r + 20)} -29`;
  const curls = (colour: string, w: number) => path(leaf + vine, `fill="none" stroke="${colour}" stroke-width="${w}"`);
  const gilt = l.def((i) => down(i, t.stops, 0.22));
  const edge = l.def((i) =>
    down(
      i,
      [
        [0, WHITE],
        [0.35, t.hi],
        [0.7, t.base],
        [1, t.hi],
      ],
      0.3,
    ),
  );
  const at = (b: string) => l.centre(b);
  const body =
    move(6, 7, curls(NIGHT, 10) + at(l.ring(NIGHT, 9))) +
    curls(t.deep, 11) +
    at(l.ring(t.deep, 10)) +
    curls(t.hi, 6.5) +
    curls(t.base, 3) +
    at(
      l.u(`fill="${edge}" stroke="${edge}" stroke-width="6.5"`) +
        l.ring(t.lo, 1.4) +
        l.inside(
          l.u(`fill="${gilt}"`) +
            l.u(`fill="none" stroke="${t.deep}" stroke-opacity=".75" stroke-width="7.6"`) +
            l.u(`fill="none" stroke="${edge}" stroke-width="5.2"`),
        ) +
        l.gloss(3.6, 1.8, 2.4, `fill="${WHITE}" fill-opacity=".9"`),
    );
  const [sx1, sy1] = corner(g, -1, -1);
  const [sx2, sy2] = corner(g, 1, 1);
  return {
    w: g.w + 30,
    h: g.h + 16,
    defs: l.defs(),
    body: body + spark(sx1, sy1, 17, WHITE, t.hi) + spark(sx2, sy2, 11, WHITE, t.hi),
  };
};

const graffitiSlash: Draw = (c) => {
  const { g, t, next } = c;
  const l = letter(c);
  const r = g.w / 2;
  const fat = 6;
  const shard = `M${n(-r - 22)} 24L${n(-r + 16)} 4L${n(-r + 14)} 19ZM${n(r + 24)} -34L${n(r - 14)} -14L${n(r - 12)} -29Z`;
  const seam = `M-20 ${n(g.h * 0.62)}L${n(g.w * 0.2)} ${n(g.h * 0.5)}L${n(g.w * 0.3)} ${n(g.h * 0.64)}L${n(g.w * 0.55)} ${n(g.h * 0.42)}L${n(g.w * 0.62)} ${n(g.h * 0.58)}L${n(g.w + 20)} ${n(g.h * 0.32)}V${n(g.h + 20)}H-20Z`;
  const s0 = t.stops[0][1];
  const s1 = t.stops[1][1];
  const s2 = t.stops[2]?.[1] ?? t.lo;
  const top = l.def((i) =>
    down(i, [
      [0, s0],
      [0.75, mix(s0, s1, 0.7)],
    ]),
  );
  const low = l.def((i) =>
    down(i, [
      [0.2, s1],
      [1, s2],
    ]),
  );
  const dots = Array.from({ length: 6 }, (_, i) => {
    const a = next() * 6.28;
    const q = 58 + next() * 16;
    return `<circle cx="${n(Math.cos(a) * (q + r - 46))}" cy="${n(Math.sin(a) * q)}" r="${n(1.8 + next() * 3.2)}" fill="${i % 2 ? s0 : t.lo}"/>`;
  }).join('');
  const at = (b: string) => l.centre(b);
  const body =
    move(6, 7, path(shard, `fill="${t.deep}" stroke="${t.deep}" stroke-width="7"`) + at(l.ring(t.deep, fat + 9))) +
    path(shard, `fill="${t.deep}" stroke="${t.deep}" stroke-width="7"`) +
    at(l.ring(t.deep, fat + 8)) +
    path(shard, `fill="${t.lo}" stroke="${t.hi}" stroke-width="2.4" stroke-linejoin="miter"`) +
    at(
      l.ring(t.hi, fat + 3) +
        l.u(`fill="${top}" stroke="${top}" stroke-width="${fat}"`) +
        l.inside(
          path(seam, `fill="${low}"`) +
            path(seam, `fill="none" stroke="${WHITE}" stroke-width="2"`) +
            path(
              `M${n(g.w * 0.1)} ${n(g.h + 8)}L${n(g.w * 0.5)} ${n(g.h * 0.55)}L${n(g.w * 0.18)} ${n(g.h + 8)}ZM${n(g.w * 0.74)} -8L${n(g.w * 0.55)} ${n(g.h * 0.36)}L${n(g.w * 0.84)} -8Z`,
              `fill="${WHITE}" fill-opacity=".5"`,
            ),
          fat,
        ),
    );
  return { w: g.w + 18, h: g.h + 16, defs: l.defs(), body: `<g transform="skewX(-9)">${dots}${body}</g>` };
};

const speedWing: Draw = (c) => {
  const { g, t } = c;
  const l = letter(c);
  const r = g.w / 2;
  const fat = 5;
  const wingSpec: readonly [number, number, number][] = [
    [-50, 58, 19],
    [-31, 47, 17],
    [-13, 35, 15],
    [4, 22, 12],
  ];
  const wing = wingSpec
    .map(
      ([y, long, thick]) =>
        `M${n(r - 26)} ${y}C${n(r)} ${y - 1} ${n(r + long * 0.6)} ${y - 1} ${n(r + long)} ${y - 9}C${n(r + long - 8)} ${y + thick * 0.7} ${n(r + long * 0.35)} ${y + thick} ${n(r - 26)} ${y + thick}Z`,
    )
    .join('');
  const s0 = t.stops[0][1];
  const s1 = t.stops[1][1];
  const sLast = t.stops[t.stops.length - 1]?.[1] ?? t.lo;
  const fill = l.def((i) =>
    down(i, [
      [0, t.hi],
      [0.18, s0],
      [0.46, s1],
      [0.5, WHITE],
      [0.56, s1],
      [1, sLast],
    ]),
  );
  const plume = l.def(
    (i) =>
      `<linearGradient id="${i}">${stops([
        [0, t.lo],
        [0.45, t.base],
        [1, t.hi],
      ])}</linearGradient>`,
  );
  const at = (b: string) => l.centre(b);
  const body =
    path(wing, `fill="${t.deep}" stroke="${t.deep}" stroke-width="9"`) +
    at(l.ring(t.deep, fat + 10)) +
    path(wing, `fill="${plume}" stroke="${t.hi}" stroke-width="3"`) +
    at(
      l.ring(t.hi, fat + 4.5) +
        l.ring(t.lo, fat + 0.8) +
        l.u(`fill="${fill}" stroke="${fill}" stroke-width="${fat - 2}"`) +
        l.gloss(0.6, 2, 2.6, `fill="${WHITE}" fill-opacity=".95"`),
    );
  return { w: g.w + 52, h: g.h + 12, defs: l.defs(), body: `<g transform="translate(-20 0) skewX(-14)">${body}</g>` };
};

/* ------------------------------------------------------------ B: lines of light */
const neonTube: Draw = (c) => {
  const { g, t } = c;
  const l = letter(c);
  const glow = l.def((i) => blur(i, 5.5));
  const line = (colour: string, w: number, more = '') => l.u(`fill="none" stroke="${colour}" stroke-width="${w}" ${more}`);
  const body =
    line(t.base, 20, `stroke-opacity=".85" filter="${glow}"`) +
    l.u(`fill="${t.base}" fill-opacity=".16"`) +
    line(mix(t.lo, t.deep, 0.2), 12) +
    line(t.base, 8.6) +
    line(mix(t.hi, WHITE, 0.6), 3) +
    l.band(7.4, 10.4, t.lo) +
    l.band(7.9, 9.7, t.hi);
  return { w: g.w + 14, h: g.h + 14, defs: l.defs(), body: l.centre(body) };
};

const glassArrow: Draw = (c) => {
  const { g, t, ch } = c;
  if (isUpright(ch)) return upright(c, { defs: '', body: arrow(t) }, 70, 150);
  const l = letter(c);
  const r = g.w / 2;
  const bars = [0.1, 0.62]
    .map((o) => `M${n(g.w * (o + 0.3))} -6H${n(g.w * (o + 0.46))}L${n(g.w * (o + 0.02))} 106H${n(g.w * (o - 0.14))}Z`)
    .join('');
  const body =
    l.ring(t.lo, 11) +
    l.ring(t.hi, 6.5) +
    l.u(`fill="${mix(t.deep, '#0B24D6', 0.45)}"`) +
    l.inside(
      path(bars, `fill="${t.hi}" fill-opacity=".34"`) +
        l.u(`fill="none" stroke="${t.base}" stroke-width="13"`) +
        l.u(`fill="none" stroke="${mix(t.deep, '#0B24D6', 0.3)}" stroke-width="8.5"`) +
        l.u(`fill="none" stroke="${t.hi}" stroke-width="3"`),
    );
  return {
    w: g.w + 34,
    h: g.h + 34,
    defs: l.defs(),
    body: move(-10, 0, move(r + 8, 0, arrow(t), ' rotate(14) scale(.92)') + l.centre(body)),
  };
};

/* ------------------------------------------------------------ C: objects */
const arcadeButton: Draw = (c) => {
  const { g, t } = c;
  const l = letter(c);
  const k = 4.05;
  const cap = disc(14, 12, 6);
  const top = disc(14, 12);
  const step = (rx: number, ry: number, deep: number, y: number, colour: string) =>
    path(rows(disc(rx, ry, deep), y), `fill="${colour}"`);
  const px = g.h > 20 ? 12 / g.h : g.h > 13 ? 13 / g.h : g.h < 9 ? 1.6 : 1;
  const lit = top.map((h, y) => (y > 0 && y < 10 ? Math.max(0, h - 2) : 0));
  const core = top.map((h, y) => (y > 1 ? Math.min(h - 2, (top[y - 1] ?? 0) - 1) : 0));
  const body =
    step(18, 12, 5, -9, '#5263B8') +
    step(18, 12, 3, -9, '#9FB0E8') +
    step(18, 12, 1, -9, WHITE) +
    step(16, 11, 0, -8, '#C7D4FF') +
    step(15, 11, 2, -9, '#7C8BC4') +
    path(rows(cap, -16), `fill="${mix(t.lo, t.deep, 0.35)}"`) +
    path(rows(disc(14, 12, 3), -16), `fill="${t.lo}"`) +
    path(rows(top, -16), `fill="${t.hi}"`) +
    path(rows(lit.map((h, y) => (y ? h + 1 : 0)), -16), `fill="${t.hi}"`) +
    path(rows(core.map((h) => Math.max(0, h + 1)), -16), `fill="${t.base}"`) +
    path('M-9 -11h2v-1h2v-1h3v1h-2v1h-2v1h-2v2h-1z', `fill="${WHITE}"`) +
    `<g transform="translate(${n((-g.w * px) / 2)} ${n(-3.6 - (g.h * px) / 2)}) scale(${Math.round(px * 1000) / 1000})">${l.u(`fill="${NIGHT}"`)}</g>`;
  return {
    w: 37 * k,
    h: 36 * k,
    defs: l.defs(),
    body: `<g transform="translate(0 4) scale(${k})" shape-rendering="crispEdges">${body}</g>`,
  };
};

const plushStar: Draw = (c) => {
  const { g, t } = c;
  const l = letter(c);
  const d = pointy(70, 44);
  const k = Math.min(0.78, 80 / g.w);
  const puff = l.def((i) =>
    ball(i, [
      [0, t.hi],
      [0.3, mix(t.hi, t.base, 0.6)],
      [0.78, t.base],
      [1, mix(t.base, t.lo, 0.3)],
    ]),
  );
  const soft = l.def((i) => blur(i, 5, -100, 200));
  const shape = l.def((i) => `<mask id="${i}">${path(d, 'fill="#fff" stroke="#fff" stroke-width="20"')}</mask>`);
  const wet = l.def(
    (i) =>
      `<mask id="${i}">${path(d, 'fill="#fff" stroke="#fff" stroke-width="10"')}${path(d, 'fill="#000" stroke="#000" stroke-width="12" transform="translate(4.5 6)"')}</mask>`,
  );
  const pale = light(t.base) > 0.55;
  const ink = l.def((i) =>
    down(
      i,
      pale
        ? [
            [0, mix(t.deep, t.lo, 0.3)],
            [1, t.deep],
          ]
        : [
            [0, WHITE],
            [1, t.hi],
          ],
    ),
  );
  const all = '<path d="M-100 -100H100V100H-100Z"';
  const body =
    path(d, `fill="${mix(t.lo, t.deep, 0.5)}" stroke="${mix(t.lo, t.deep, 0.5)}" stroke-width="28" transform="translate(1 3)"`) +
    path(d, `fill="${t.lo}" stroke="${t.lo}" stroke-width="25"`) +
    path(d, `fill="${puff}" stroke="${puff}" stroke-width="20"`) +
    `<g mask="${shape}">${path(d, `fill="none" stroke="${t.lo}" stroke-width="15" stroke-opacity=".38" transform="translate(-4 -7)" filter="${soft}"`)}${path('M0 -70V-20M-66 -22L-26 -6M66 -22L26 -6', `stroke="${WHITE}" stroke-width="12" stroke-opacity=".5" filter="${soft}"`)}</g>` +
    `${all} fill="${WHITE}" mask="${wet}"/><circle cx="-54" cy="-9" r="3.5" fill="${WHITE}"/>` +
    move(
      0,
      7,
      l.centre(
        (pale ? l.ring(t.hi, 9, 'stroke-opacity=".7" fill-opacity=".7"') : l.ring(t.deep, 13)) +
          l.ring(pale ? t.deep : WHITE, 3) +
          l.u(`fill="${ink}"`) +
          (pale ? l.gloss(2.4, 2.6, 3.4, `fill="${t.hi}" fill-opacity=".65"`) : ''),
        k,
      ),
    );
  return { w: 150, h: 146, defs: l.defs(), body };
};

const joystickProp: Draw = (c) => {
  const { g, t, ch, id } = c;
  if (isUpright(ch)) return upright(c, stick(id, t), 68, 128);
  const l = letter(c);
  const s = stick(id, t);
  const k = Math.min(0.6, 66 / g.w);
  const orb =
    `<circle cy="-14" r="54" fill="${mix(t.lo, t.deep, 0.5)}"/>` +
    `<circle cy="-15" r="51.5" fill="url(#${id}s)"/>` +
    `<path d="M-37 -27C-33 -47 -16 -59 4 -57C-13 -50 -24 -40 -28 -24Q-33 -19 -37 -27Z" fill="${WHITE}"/>` +
    `<path d="M18 27C32 20 40 9 43 -6" fill="none" stroke="${t.hi}" stroke-opacity=".7" stroke-width="5"/>`;
  return {
    w: 112,
    h: 140,
    defs: l.defs() + s.defs,
    body: move(0, 14, s.body) + orb + move(1, -12, l.centre(l.ring(t.deep, 13) + l.ring(WHITE, 4) + l.u(`fill="${WHITE}"`), k)),
  };
};

const boltProp: Draw = (c) => {
  const { g, t, ch, id } = c;
  const z = zap(id, t);
  if (isUpright(ch)) return upright(c, z, 84, 152);
  const l = letter(c);
  const r = g.w / 2;
  const glass = l.def((i) =>
    down(i, [
      [0, WHITE],
      [0.3, t.hi],
      [0.62, t.base],
      [1, t.lo],
    ]),
  );
  const bars = [0.02, 0.5]
    .map((o) => `M${n(g.w * (o + 0.34))} -6H${n(g.w * (o + 0.54))}L${n(g.w * (o + 0.1))} 106H${n(g.w * (o - 0.02))}Z`)
    .join('');
  const body =
    l.ring(mix(t.lo, t.deep, 0.55), 12) +
    l.ring(t.hi, 5.5) +
    l.u(`fill="${glass}"`) +
    l.inside(
      path(bars, `fill="${WHITE}" fill-opacity=".6"`) +
        l.u(`fill="none" stroke="${t.lo}" stroke-width="5" stroke-opacity=".7" transform="translate(-1.5 -2)"`),
    );
  return {
    w: g.w + 40,
    h: g.h + 36,
    defs: l.defs() + z.defs,
    body: move(-10, 0, move(r + 6, -2, z.body, ' scale(.98)') + l.centre(body, 1, 'skewX(-6) ')),
  };
};

const enamelBadge: Draw = (c) => {
  const { g, t } = c;
  const l = letter(c);
  const k = Math.min(0.68, 70 / g.w);
  const metal = l.def((i) =>
    down(
      i,
      [
        [0, WHITE],
        [0.3, '#FFE79A'],
        [0.5, '#B06A10'],
        [0.62, '#FFF1B8'],
        [1, '#C98A1E'],
      ],
      0.5,
    ),
  );
  const pool = l.def((i) =>
    ball(i, [
      [0, mix(t.base, t.hi, 0.35)],
      [0.5, t.base],
      [1, t.lo],
    ]),
  );
  const body =
    `<circle cx="3" cy="6" r="56" fill="${NIGHT}" fill-opacity=".6"/>` +
    `<circle r="56" fill="#5A2E00"/>` +
    `<circle r="54.5" fill="${metal}"/>` +
    `<circle r="46.5" fill="#6B3A00"/>` +
    `<circle r="45" fill="${pool}"/>` +
    move(
      0,
      1,
      l.centre(l.ring(mix(t.lo, t.deep, 0.7), 11, 'transform="translate(2 4)"') + l.ring(WHITE, 5) + l.u(`fill="${WHITE}"`), k),
    ) +
    `<path d="M-38 -14C-34 -34 -16 -44 4 -42C20 -41 32 -32 37 -19C20 -30 -14 -30 -38 -14Z" fill="${WHITE}" fill-opacity=".5"/>` +
    spark(36, -38, 15);
  return { w: 114, h: 114, defs: l.defs(), body };
};

/* ------------------------------------------------------------ D: cut paper and pixels */
const ransomCutout: Draw = (c) => {
  const { g, t, next } = c;
  const l = letter(c);
  const a = g.w / 2 + 15;
  const b = g.h / 2 + 12;
  const j = () => (next() - 0.5) * 17;
  const basePts: readonly [number, number][] = [
    [-a, -b + 6],
    [-a * 0.2, -b],
    [a, -b + 3],
    [a + 3, 0],
    [a - 4, b],
    [a * 0.1, b + 2],
    [-a + 2, b - 4],
    [-a - 2, 4],
  ];
  const pts = basePts.map(([x, y]) => [x + j() * 0.6, y + j() * 0.6] as const);
  const cut = (by: number) => `M${pts.map(([x, y]) => `${n(x * by)} ${n(y * by)}`).join('L')}Z`;
  const dots = l.def(
    (i) =>
      `<pattern id="${i}" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(32)"><circle cx="4.5" cy="4.5" r="2.9" fill="${t.lo}"/></pattern>`,
  );
  const fade = l.def(
    (i) =>
      `<linearGradient id="${i}m" x1="0" y1="0" x2=".7" y2="1"><stop offset=".25" stop-color="#000"/><stop offset="1" stop-color="#fff"/></linearGradient><mask id="${i}"><path d="M-140 -140H140V140H-140Z" fill="url(#${i}m)"/></mask>`,
  );
  const paper = l.def((i) => down(i, t.stops));
  const turned = next() < 0.5 ? -1 : 1;
  const body =
    path(cut(1.05), `fill="${NIGHT}" fill-opacity=".55" stroke="none" transform="translate(6 8)"`) +
    path(cut(1.05), `fill="${WHITE}" stroke="none"`) +
    path(cut(0.97), `fill="${paper}" stroke="none"`) +
    `<g mask="${fade}">${path(cut(0.97), `fill="${dots}" stroke="none"`)}</g>` +
    l.centre(l.u(`fill="${t.lo}" transform="translate(4 3.5)"`) + l.ring(t.deep, 2.5)) +
    `<path d="M-23 -8L22 -10L24 8L-21 10Z" fill="#FFF6B8" fill-opacity=".72" transform="translate(${n(turned * a * 0.72)} ${n(-b + 2)}) rotate(${turned * 34})"/>`;
  return { w: 2 * a + 6, h: 2 * b + 4, defs: l.defs(), body };
};

const pixelMosaic: Draw = (c) => {
  const { g, t } = c;
  const l = letter(c);
  const cell = g.h > 20 ? 1 : 100 / Math.max(g.h, g.w);
  const tile = g.h > 20 ? 100 / 12 : 1;
  const bevel = l.def(
    (i) =>
      `<pattern id="${i}" width="${tile}" height="${tile}" patternUnits="userSpaceOnUse"><g transform="scale(${tile})"><path d="M0 0H1L.8 .2H.2V.8L0 1Z" fill="#fff" fill-opacity=".72"/><path d="M1 0V1H0L.2 .8H.8V.2Z" fill="${t.deep}" fill-opacity=".48"/></g></pattern>`,
  );
  const fill = l.def((i) => down(i, t.stops));
  const sharp = 'stroke-linejoin="miter" stroke-miterlimit="8"';
  const step = (i: number, colour: string, w: number) =>
    l.ring(colour, w * tile, `${sharp} transform="translate(${n(i * tile)} ${n(i * tile)})"`);
  const body =
    step(1, NIGHT, 1.6) +
    step(0.5, t.deep, 1.6) +
    step(0, t.hi, 1.1) +
    step(0, mix(t.deep, t.lo, 0.3), 0.36) +
    l.u(`fill="${fill}"`) +
    l.u(`fill="${bevel}"`);
  return { w: g.w * cell + 14, h: g.h * cell + 14, defs: l.defs(), body: move(-3, -3, l.centre(body, cell)) };
};

export const draw: Record<Style, Draw> = {
  extrude3d,
  chrome80s,
  gelBalloon,
  baroqueGold,
  graffitiSlash,
  speedWing,
  neonTube,
  glassArrow,
  arcadeButton,
  plushStar,
  joystickProp,
  boltProp,
  enamelBadge,
  ransomCutout,
  pixelMosaic,
};
