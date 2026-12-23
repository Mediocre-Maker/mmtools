// Pure TypeScript contour tracing (Marching Squares + Douglas-Peucker) and pixel-grid extraction.
// Shared by the browser Canvas tracer (src/browser/trace.ts) and the Node CLI tracer (src/cli/node-glyphs.ts).
import type { Glyph } from './index.js';
import type { Face, Lang } from './tokens.js';

export type Point = readonly [number, number];
export type AlphaAt = (x: number, y: number) => number;

export const TRACE_SIZE = 400;
export const TRACE_ROOM = 640;
export const TRACE_EDGE = 128;

/** Ordered local bundled font families for each face slot and target script. */
export function getFontStack(face: Face, lang: Lang = 'en'): readonly string[] {
  const stacks: Record<Face, Record<'ko' | 'en' | 'ja' | 'zh', string>> = {
    bubble: { ko: 'WF Bubble KO', en: 'WF Bubble EN', ja: 'WF Mochiy JA', zh: 'WF KuaiLe ZH' },
    heavy: { ko: 'WF Heavy KO', en: 'WF Heavy EN', ja: 'WF Heavy JA', zh: 'WF Heavy ZH' },
    brush: { ko: 'WF Brush KO', en: 'WF Brush EN', ja: 'WF Brush JA', zh: 'WF Brush ZH' },
    slash: { ko: 'WF Slash KO', en: 'WF Slash EN', ja: 'WF Slash JA', zh: 'WF Slash ZH' },
    serif: { ko: 'WF Serif KO', en: 'WF Serif EN', ja: 'WF Serif JA', zh: 'WF Serif ZH' },
    italic: { ko: 'WF Italic KO', en: 'WF Italic EN', ja: 'WF Italic JA', zh: 'WF Italic ZH' },
    sign: { ko: 'WF Sign KO', en: 'WF Sign EN', ja: 'WF Mochiy JA', zh: 'WF KuaiLe ZH' },
    pixel: { ko: 'MM Galmuri KO', en: 'WF Pixel EN', ja: 'WF Pixel JAZH', zh: 'WF Pixel JAZH' },
  };
  const s = stacks[face];
  if (lang === 'ko') return [s.ko, s.en, s.ja, s.zh];
  if (lang === 'ja') return [s.ja, s.zh, s.ko, s.en];
  if (lang === 'zh') return [s.zh, s.ja, s.ko, s.en];
  return [s.en, s.ko, s.ja, s.zh];
}

export function getCliFontStack(face: Face, lang: Lang = 'en'): readonly string[] {
  return getFontStack(face, lang).map((name) => (name === 'MM Galmuri KO' ? 'WF Pixel KO' : name));
}

export function getGenericFallback(face: Face): string {
  if (face === 'brush') return 'cursive';
  if (face === 'serif' || face === 'italic') return 'serif';
  return 'sans-serif';
}

export function faceCssFamily(face: Face, lang: Lang = 'en', cli = false): string {
  const names = cli ? getCliFontStack(face, lang) : getFontStack(face, lang);
  const quoted = names.map((n) => `"${n}"`);
  quoted.push(getGenericFallback(face));
  return quoted.join(', ');
}

/** Marching squares: closed loops with ink on one side, vertices interpolated by alpha coverage. */
export function traceLoops(at: AlphaAt, room = TRACE_ROOM, edge = TRACE_EDGE): Point[][] {
  const next = new Map<string, [Point, string]>();
  const cut = (a: number, b: number) => (b === a ? 0.5 : (edge - a) / (b - a));
  for (let y = -1; y < room; y++) {
    for (let x = -1; x < room; x++) {
      const a = at(x, y);
      const b = at(x + 1, y);
      const c = at(x + 1, y + 1);
      const d = at(x, y + 1);
      const kind = (a >= edge ? 8 : 0) | (b >= edge ? 4 : 0) | (c >= edge ? 2 : 0) | (d >= edge ? 1 : 0);
      if (kind === 0 || kind === 15) continue;
      const top = (): [Point, string] => [[x + cut(a, b), y], `h${x},${y}`];
      const bottom = (): [Point, string] => [[x + cut(d, c), y + 1], `h${x},${y + 1}`];
      const left = (): [Point, string] => [[x, y + cut(a, d)], `v${x},${y}`];
      const right = (): [Point, string] => [[x + 1, y + cut(b, c)], `v${x + 1},${y}`];
      const go = (from: [Point, string], to: [Point, string]) => {
        next.set(from[1], [from[0], to[1]]);
      };
      if (kind === 1) go(bottom(), left());
      else if (kind === 2) go(right(), bottom());
      else if (kind === 3) go(right(), left());
      else if (kind === 4) go(top(), right());
      else if (kind === 5) {
        go(top(), left());
        go(bottom(), right());
      } else if (kind === 6) go(top(), bottom());
      else if (kind === 7) go(top(), left());
      else if (kind === 8) go(left(), top());
      else if (kind === 9) go(bottom(), top());
      else if (kind === 10) {
        go(left(), bottom());
        go(right(), top());
      } else if (kind === 11) go(right(), top());
      else if (kind === 12) go(left(), right());
      else if (kind === 13) go(bottom(), right());
      else if (kind === 14) go(left(), bottom());
    }
  }
  const out: Point[][] = [];
  while (next.size) {
    const loop: Point[] = [];
    const first = next.keys().next();
    if (first.done) break;
    let key: string = first.value;
    for (let step = next.get(key); step; step = next.get(key)) {
      next.delete(key);
      loop.push(step[0]);
      key = step[1];
    }
    if (loop.length > 8) out.push(loop);
  }
  return out;
}

/** Douglas-Peucker polyline simplification. */
export function simplifyLoop(p: readonly Point[], slack: number): Point[] {
  if (p.length <= 2) return [...p];
  const keep = new Uint8Array(p.length);
  keep[0] = 1;
  keep[p.length - 1] = 1;
  const stack: [number, number][] = [[0, p.length - 1]];
  while (stack.length) {
    const pair = stack.pop();
    if (!pair) break;
    const [a, b] = pair;
    const pa = p[a];
    const pb = p[b];
    if (!pa || !pb) continue;
    const [ax, ay] = pa;
    const [bx, by] = pb;
    const len = Math.hypot(bx - ax, by - ay);
    let far = slack;
    let at = -1;
    for (let i = a + 1; i < b; i++) {
      const pi = p[i];
      if (!pi) continue;
      const [x, y] = pi;
      const d = len < 1e-6 ? Math.hypot(x - ax, y - ay) : Math.abs((bx - ax) * (ay - y) - (ax - x) * (by - ay)) / len;
      if (d > far) {
        far = d;
        at = i;
      }
    }
    if (at > 0) {
      keep[at] = 1;
      stack.push([a, at], [at, b]);
    }
  }
  return p.filter((_, i) => keep[i] === 1);
}

const fmt = (v: number): string => String(Math.round(v * 100) / 100);

/** Trace a smooth glyph outline normalized to height 100 (or width <= 112). */
export function traceOutlineFromAlpha(at: AlphaAt, room = TRACE_ROOM, edge = TRACE_EDGE): Glyph | undefined {
  const found = traceLoops(at, room, edge);
  if (!found.length) return undefined;
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const loop of found) {
    for (const [x, y] of loop) {
      if (x < x0) x0 = x;
      if (y < y0) y0 = y;
      if (x > x1) x1 = x;
      if (y > y1) y1 = y;
    }
  }
  const wRaw = x1 - x0;
  const hRaw = y1 - y0;
  if (wRaw <= 0 || hRaw <= 0) return undefined;
  const k = Math.min(100 / hRaw, 112 / wRaw);
  const d = found
    .map((loop) => {
      const first = loop[0];
      if (!first) return '';
      const pts = simplifyLoop([...loop, first], 0.45).slice(0, -1);
      return `M${pts.map(([x, y]) => `${fmt((x - x0) * k)} ${fmt((y - y0) * k)}`).join('L')}Z`;
    })
    .filter(Boolean)
    .join('');
  return d ? { d, w: wRaw * k, h: hRaw * k } : undefined;
}

/** Sample a pixel-font glyph cell by cell on its native pixel grid. */
export function tracePixelCellsFromAlpha(
  at: AlphaAt,
  em: number,
  room = TRACE_ROOM,
  size = TRACE_SIZE,
  edge = TRACE_EDGE,
): Glyph | undefined {
  const px = size / em;
  let left = room;
  let top = room;
  for (let y = 0; y < room; y++) {
    for (let x = 0; x < room; x++) {
      if (at(x, y) >= edge) {
        if (x < left) left = x;
        if (y < top) top = y;
      }
    }
  }
  if (left === room) return undefined;
  let d = '';
  let w = 0;
  let h = 0;
  for (let r = 0; r < em + 2; r++) {
    for (let c = 0; c < em + 2; c++) {
      if (at(Math.round(left + (c + 0.5) * px), Math.round(top + (r + 0.5) * px)) >= edge) {
        d += `M${c} ${r}h1v1h-1z`;
        if (c + 1 > w) w = c + 1;
        if (r + 1 > h) h = r + 1;
      }
    }
  }
  return d ? { d, w, h } : undefined;
}
