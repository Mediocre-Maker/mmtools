// Deterministic scrapbook SVG WordArt engine (pure TypeScript, zero DOM or Node globals).
// compose(text, options) -> Model
// toSvg(model, options)  -> SVG string
import { draw, isUpright, n, UPRIGHT } from './styles.js';
import {
  COBALT_HEX,
  FACE,
  FACE_META,
  FACES,
  GROUP,
  GROUP_LABELS,
  GROUPS,
  PALETTE,
  RHYTHM,
  STYLE_SPEC,
  STYLES,
  TONE_LABELS,
  TONES,
  type Face,
  type Group,
  type Lang,
  type LangOption,
  type Palette,
  type Style,
  type Tone,
} from './tokens.js';

export {
  COBALT_HEX,
  FACE,
  FACE_META,
  FACES,
  GROUP,
  GROUP_LABELS,
  GROUPS,
  PALETTE,
  RHYTHM,
  STYLE_SPEC,
  STYLES,
  TONE_LABELS,
  TONES,
  UPRIGHT,
  isUpright,
};
export type { Face, Group, Lang, LangOption, Palette, Style, Tone };

/** A letter's outline with its ink box at 0,0: 100 high (pixel face: 1 unit = 1 art pixel). */
export interface Glyph {
  d: string;
  w: number;
  h: number;
}

export type GlyphSource = (face: Face, ch: string) => Glyph | undefined;

/** Per-letter override. Anything omitted is dealt deterministically while preserving contrast rules. */
export interface Pick {
  style?: Style;
  tone?: Tone;
  /** Alias for `tone` used by CLI and external recipe consumers. */
  palette?: Tone;
  face?: Face;
  /** Rotation in degrees, clockwise. */
  tilt?: number;
  scale?: number;
  /** Vertical offset, down (+) or up (-), in hundredths of a letter height. */
  lift?: number;
  /** Fractional horizontal overlap against the preceding letter. */
  overlap?: number;
  /** Stacking order (higher renders on top). */
  z?: number;
  /** Joining word (e.g., &, 과, と, 和): smaller enamel badge pin. */
  join?: boolean;
}

export interface Options {
  /** Same text, seed, and picks always yield the same composition. */
  seed?: number;
  /** Fixed overrides indexed by non-whitespace character position. */
  picks?: readonly Pick[];
  glyphs: GlyphSource;
}

export interface Sticker {
  ch: string;
  style: Style;
  tone: Tone;
  face: Face;
  x: number;
  y: number;
  z: number;
  tilt: number;
  scale: number;
  lift: number;
  overlap: number;
  join: boolean;
  w: number;
  h: number;
  body: string;
}

export interface Model {
  text: string;
  id: string;
  seed: number;
  stickers: Sticker[];
  box: [number, number, number, number];
}

export interface ToSvgOptions {
  standalone?: boolean;
  /** Explicit pixel width for standalone SVG output. */
  width?: number;
  /** Resolved CSS hex background color (e.g. '#0B24D6'). Omit for transparent. */
  background?: string;
  /** Add data-sticker-index attributes for interactive glyph picking. */
  interactive?: boolean;
}

const LOW = /^[.,_:;'"~·…-]$/;
/** Small kana are set smaller and lower, like joining words. */
const SMALL = /^[ぁぃぅぇぉっゃゅょァィゥェォッャュョ]$/;

export const hashString = (s: string): number => {
  let h = 2166136261;
  for (const c of s) h = Math.imul(h ^ (c.codePointAt(0) ?? 0), 16777619);
  return h >>> 0;
};

export const createRng = (seed: number): (() => number) => {
  let state = seed | 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};

export const lettersOf = (text: string): string[] => [...text].filter((c) => c.trim().length > 0);

/** Infer dominant display script for font-stack prioritization when --lang is auto. */
export const detectLang = (text: string): Lang => {
  if (/[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]/.test(text)) return 'ko';
  if (/[\u3040-\u309f\u30a0-\u30ff]/.test(text)) return 'ja';
  if (/[\u4e00-\u9fff]/.test(text)) return 'zh';
  return 'en';
};

export const resolvePickTone = (pick?: Pick): Tone | undefined => pick?.tone ?? pick?.palette;

const FALLBACK_GLYPH: Glyph = { d: 'M0 0H80V100H0ZM12 12V88H68V12Z', w: 80, h: 100 };

/** Neighbours never share a group, typeface, or palette; least-used options come first. */
const createDealer = (next: () => number) => {
  const used = new Map<string, number>();
  let last: { style: Style; tone: Tone; face: Face } | undefined;

  const least = <T extends string>(of: readonly T[]): T => {
    const counts = of.map((k) => used.get(k) ?? 0);
    const few = Math.min(...counts);
    const left = of.filter((k) => (used.get(k) ?? 0) === few);
    return left[Math.floor(next() * left.length)] as T;
  };

  return {
    style: (ch: string, join: boolean, ahead?: Style): Style => {
      const near = [
        last ? { group: GROUP[last.style], face: last.face } : undefined,
        ahead ? { group: GROUP[ahead], face: FACE[ahead] } : undefined,
      ];
      const apart = STYLES.filter((s) =>
        near.every((one) => !one || (GROUP[s] !== one.group && FACE[s] !== one.face)),
      );
      const one = UPRIGHT.test(ch);
      const fits = apart.filter((s) =>
        ch === '!'
          ? s === 'boltProp'
          : one
            ? /joystick|Arrow/.test(s)
            : join
              ? s === 'enamelBadge'
              : !/joystick|enamel/.test(s),
      );
      return least(fits.length ? fits : apart.length ? apart : STYLES);
    },
    tone: (s: Style, aheadTone?: Tone): Tone => {
      const own = STYLE_SPEC[s].tones;
      const apart = own.filter((t) => t !== last?.tone && t !== aheadTone);
      if (apart.length) return least(apart);
      const noLast = own.filter((t) => t !== last?.tone);
      return least(noLast.length ? noLast : own);
    },
    keep: (s: { style: Style; tone: Tone; face: Face }) => {
      last = s;
      used.set(s.style, (used.get(s.style) ?? 0) + 1);
      used.set(s.tone, (used.get(s.tone) ?? 0) + 1);
    },
  };
};

export const compose = (text: string, { seed = 1, picks = [], glyphs }: Options): Model => {
  const { tilt, lift, scale, overlap, space, join } = RHYTHM;
  const next = createRng(hashString(text) ^ Math.imul(seed, 2654435761));
  const between = ([lo, hi]: readonly [number, number]) => lo + next() * (hi - lo);
  const deal = createDealer(next);
  const id = `wa${hashString(`${text}/${seed}/${JSON.stringify(picks)}`).toString(36)}`;
  const letters = lettersOf(text);
  let x = 0;
  let i = 0;
  let side = next() < 0.5 ? -1 : 1;
  const stickers: Sticker[] = [];

  for (const ch of text) {
    if (!ch.trim()) {
      x += space;
      continue;
    }
    const pick = picks[i] ?? {};
    const small = !!pick.join || SMALL.test(ch);
    const low = LOW.test(ch);
    const nextPick = picks[i + 1];
    const nextLetter = letters[i + 1];
    const aheadStyle =
      nextPick?.style ?? (nextLetter === '!' ? 'boltProp' : nextPick?.join ? 'enamelBadge' : undefined);
    const style = pick.style ?? deal.style(ch, !!pick.join, aheadStyle);
    const explicitTone = resolvePickTone(pick);
    const aheadTone = resolvePickTone(nextPick);
    const tone = explicitTone ?? deal.tone(style, aheadTone);
    const face = pick.face ?? FACE[style];
    const g = glyphs(face, ch) ?? glyphs('heavy', ch) ?? glyphs('serif', ch) ?? FALLBACK_GLYPH;
    const drawn = draw[style]({ g, t: PALETTE[tone], id: `${id}${i}`, ch, next });
    const size = pick.scale ?? (low ? 0.4 : between(small ? join : scale));
    const turn = pick.tilt ?? side * between(tilt);
    const rawLift = pick.lift ?? side * between(lift);
    const drop = low ? 34 : rawLift + (small ? 50 * (1 - size) * 0.6 : 0);
    const w = drawn.w * size;
    const over = pick.overlap ?? between(overlap);
    if (stickers.length && x > 0) x -= w * over;
    const made: Sticker = {
      ch,
      style,
      tone,
      face,
      x: x + w / 2,
      y: drop,
      z: pick.z ?? (small ? 2 : next()),
      tilt: turn,
      scale: size,
      lift: rawLift,
      overlap: over,
      join: small,
      w: drawn.w,
      h: drawn.h,
      body: `${drawn.defs ? `<defs>${drawn.defs}</defs>` : ''}${drawn.body}`,
    };
    stickers.push(made);
    deal.keep(made);
    x += w;
    side = -side;
    i++;
  }

  let x0 = 0;
  let y0 = 0;
  let x1 = 1;
  let y1 = 1;
  stickers.forEach((s, at) => {
    const a = (Math.abs(s.tilt) * Math.PI) / 180;
    const hw = ((s.w * Math.cos(a) + s.h * Math.sin(a) * 0.8) * s.scale) / 2;
    const hh = ((s.h * Math.cos(a) + s.w * Math.sin(a) * 0.8) * s.scale) / 2;
    const bx0 = s.x - hw;
    const by0 = s.y - hh;
    const bx1 = s.x + hw;
    const by1 = s.y + hh;
    if (at === 0) {
      x0 = bx0;
      y0 = by0;
      x1 = bx1;
      y1 = by1;
    } else {
      x0 = Math.min(x0, bx0);
      y0 = Math.min(y0, by0);
      x1 = Math.max(x1, bx1);
      y1 = Math.max(y1, by1);
    }
  });
  const pad = 8;
  return { text, id, seed, stickers, box: [x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad] };
};

const escapeXml = (s: string): string => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);

export const toSvg = (
  { text, stickers, box }: Model,
  { standalone = false, width, background, interactive = false }: ToSvgOptions = {},
): string => {
  const [x, y, w, h] = box.map(n);
  const svgW = width ?? Math.round(box[2] * 2);
  const svgH = Math.max(1, Math.round((svgW * box[3]) / box[2]));
  const head = standalone
    ? `xmlns="http://www.w3.org/2000/svg" width="${svgW}" height="${svgH}" role="img" aria-label="${escapeXml(text)}"`
    : 'aria-hidden="true" focusable="false"';
  const bgRect = background ? `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${background}"/>` : '';
  const parts = stickers
    .map((s, i) => {
      const idxAttr = interactive ? ` data-sticker-index="${i}"` : '';
      return [
        s.z,
        `<g transform="translate(${n(s.x)} ${n(s.y)}) rotate(${n(s.tilt)}) scale(${Math.round(s.scale * 1000) / 1000})"><g class="mm-wa-letter" style="--i:${i}" data-style="${s.style}" data-tone="${s.tone}"${idxAttr}>${s.body}</g></g>`,
      ] as const;
    })
    .sort((a, b) => a[0] - b[0])
    .map(([, part]) => part);
  return `<svg ${head} viewBox="${x} ${y} ${w} ${h}" stroke-linejoin="round" stroke-linecap="round">${standalone ? `<title>${escapeXml(text)}</title>` : ''}${bgRect}${parts.join('')}</svg>`;
};

/** Shuffle palette colors across stickers while preserving style, face, tilt, scale, and geometry. */
export const shuffleColors = (stickers: readonly Sticker[], seed: number): Pick[] => {
  const next = createRng(seed | 0);
  const used = new Map<Tone, number>();
  const picked: Tone[] = [];
  return stickers.map((s, i) => {
    const prev = picked[i - 1];
    const own = STYLE_SPEC[s.style].tones;
    const pool = own.length > 1 ? own : TONES;
    const noPrev = pool.filter((t) => t !== prev);
    const fresh = noPrev.filter((t) => t !== s.tone);
    const candidates = fresh.length ? fresh : noPrev.length ? noPrev : pool;
    const few = Math.min(...candidates.map((t) => used.get(t) ?? 0));
    const least = candidates.filter((t) => (used.get(t) ?? 0) === few);
    const tone = least[Math.floor(next() * least.length)] as Tone;
    picked.push(tone);
    used.set(tone, (used.get(tone) ?? 0) + 1);
    return {
      style: s.style,
      tone,
      face: s.face,
      tilt: s.tilt,
      scale: s.scale,
      lift: s.lift,
      overlap: s.overlap,
      z: s.z,
      ...(s.join ? { join: true } : {}),
    };
  });
};

/** Shuffle art styles across stickers while preserving tone, tilt, scale, and geometry. */
export const shuffleStyles = (stickers: readonly Sticker[], seed: number): Pick[] => {
  const next = createRng(seed | 0);
  const used = new Map<Style, number>();
  const chosen: Style[] = [];
  return stickers.map((s, i) => {
    const prev = chosen[i - 1];
    const apart = STYLES.filter((cand) => {
      if (!prev) return true;
      if (GROUP[cand] === GROUP[prev]) return false;
      if (!isUpright(s.ch) && !isUpright(stickers[i - 1]?.ch ?? '') && FACE[cand] === FACE[prev]) return false;
      return true;
    });
    const one = UPRIGHT.test(s.ch);
    const fits = apart.filter((cand) =>
      s.ch === '!'
        ? cand === 'boltProp'
        : one
          ? /joystick|Arrow/.test(cand)
          : s.join
            ? cand === 'enamelBadge'
            : !/joystick|enamel/.test(cand),
    );
    const diff = (fits.length ? fits : apart.length ? apart : STYLES).filter((cand) => cand !== s.style);
    const candidates = diff.length ? diff : fits.length ? fits : apart.length ? apart : STYLES;
    const few = Math.min(...candidates.map((cand) => used.get(cand) ?? 0));
    const least = candidates.filter((cand) => (used.get(cand) ?? 0) === few);
    const style = least[Math.floor(next() * least.length)] as Style;
    chosen.push(style);
    used.set(style, (used.get(style) ?? 0) + 1);
    return {
      style,
      tone: s.tone,
      tilt: s.tilt,
      scale: s.scale,
      lift: s.lift,
      overlap: s.overlap,
      z: s.z,
      ...(s.join ? { join: true } : {}),
    };
  });
};
