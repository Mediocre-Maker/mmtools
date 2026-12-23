// Browser-only glyph tracing using HTML5 Canvas + bundled local @font-face subsets.
// Keeps src/core/ completely free of DOM globals.
import {
  faceCssFamily,
  TRACE_EDGE,
  TRACE_ROOM,
  TRACE_SIZE,
  traceOutlineFromAlpha,
  tracePixelCellsFromAlpha,
  type AlphaAt,
} from '../core/contour.js';
import type { Face, Glyph, GlyphSource, Lang } from '../core/index.js';

let ctx: CanvasRenderingContext2D | undefined;

function getCtx(): CanvasRenderingContext2D {
  if (!ctx) {
    const canvas = document.createElement('canvas');
    canvas.width = TRACE_ROOM;
    canvas.height = TRACE_ROOM;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Could not acquire 2D canvas context for glyph tracing.');
    ctx = context;
  }
  return ctx;
}

function alphaSampler(ch: string, families: string): AlphaAt {
  const c = getCtx();
  c.clearRect(0, 0, TRACE_ROOM, TRACE_ROOM);
  c.font = `400 ${TRACE_SIZE}px ${families}`;
  c.textAlign = 'center';
  c.textBaseline = 'middle';
  c.fillStyle = '#000000';
  c.fillText(ch, TRACE_ROOM / 2, TRACE_ROOM / 2);
  const px = c.getImageData(0, 0, TRACE_ROOM, TRACE_ROOM).data;
  return (x: number, y: number) =>
    x < 0 || y < 0 || x >= TRACE_ROOM || y >= TRACE_ROOM ? 0 : (px[(y * TRACE_ROOM + x) * 4 + 3] ?? 0);
}

function hasFontGlyph(ch: string, family: string): boolean {
  const print = (back: string): string => {
    const at = alphaSampler(ch, `"${family}", ${back}`);
    let sig = '';
    for (let i = 0; i < TRACE_ROOM; i += 7) {
      for (let j = 0; j < TRACE_ROOM; j += 7) {
        sig += at(j, i) >> 7;
      }
    }
    return sig;
  };
  const a = print('serif');
  const b = print('sans-serif');
  return a === b && a.includes('1');
}

function tracePixel(ch: string): Glyph | undefined {
  if (/[가-힣]/.test(ch)) {
    const at = alphaSampler(ch, '"MM Galmuri KO", sans-serif');
    return tracePixelCellsFromAlpha(at, 12, TRACE_ROOM, TRACE_SIZE, TRACE_EDGE);
  }
  if (/[\x20-\x7e]/.test(ch) && hasFontGlyph(ch, 'WF Pixel EN')) {
    const at = alphaSampler(ch, '"WF Pixel EN", sans-serif');
    return tracePixelCellsFromAlpha(at, 8, TRACE_ROOM, TRACE_SIZE, TRACE_EDGE);
  }
  if (hasFontGlyph(ch, 'WF Pixel JAZH')) {
    const at = alphaSampler(ch, '"WF Pixel JAZH", sans-serif');
    return tracePixelCellsFromAlpha(at, 16, TRACE_ROOM, TRACE_SIZE, TRACE_EDGE);
  }
  return undefined;
}

export interface BrowserGlyphSource {
  get: GlyphSource;
  ready: (wanted: readonly { face: Face; ch: string }[], lang?: Lang) => Promise<void>;
}

/** Load local @font-face subsets for any unbaked glyphs, trace them once, and return a GlyphSource. */
export const traced = (known: GlyphSource): BrowserGlyphSource => {
  const made = new Map<string, Glyph | undefined>();
  let activeLang: Lang = 'en';

  const keyOf = (lang: Lang, face: Face, ch: string) => `${lang}:${face}:${ch}`;
  const get: GlyphSource = (face, ch) => known(face, ch) ?? made.get(keyOf(activeLang, face, ch));

  const ready = async (wanted: readonly { face: Face; ch: string }[], lang: Lang = 'en'): Promise<void> => {
    activeLang = lang;
    const missing = (list: readonly { face: Face; ch: string }[]) =>
      list.filter(({ face, ch }) => !known(face, ch) && !made.has(keyOf(lang, face, ch)));
    const loadFonts = (list: readonly { face: Face; ch: string }[]) =>
      Promise.allSettled(
        list.map(({ face, ch }) => document.fonts.load(`400 40px ${faceCssFamily(face, lang, false)}`, ch)),
      );

    const first = missing(wanted);
    if (first.length) {
      await loadFonts(first);
      for (const { face, ch } of first) {
        const g =
          face === 'pixel'
            ? tracePixel(ch)
            : traceOutlineFromAlpha(alphaSampler(ch, faceCssFamily(face, lang, false)), TRACE_ROOM, TRACE_EDGE);
        made.set(keyOf(lang, face, ch), g);
      }
    }

    const fallbackWanted = wanted
      .filter(({ face, ch }) => !get(face, ch))
      .map(({ ch }) => ({ face: 'heavy' as const, ch }));
    const second = missing(fallbackWanted);
    if (second.length) {
      await loadFonts(second);
      for (const { ch } of second) {
        const g = traceOutlineFromAlpha(alphaSampler(ch, faceCssFamily('heavy', lang, false)), TRACE_ROOM, TRACE_EDGE);
        made.set(keyOf(lang, 'heavy', ch), g);
      }
    }
  };

  return { get, ready };
};
