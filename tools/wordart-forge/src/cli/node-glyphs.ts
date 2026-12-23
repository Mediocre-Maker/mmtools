// Node CLI glyph tracer backed by @resvg/resvg-js (MPL-2.0) and bundled local TTF fonts.
// Uses baked outlines first and traces unbaked glyphs deterministically with src/core/contour.ts.
import { existsSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Resvg } from '@resvg/resvg-js';
import { baked } from '../core/baked.js';
import {
  faceCssFamily,
  TRACE_EDGE,
  TRACE_ROOM,
  TRACE_SIZE,
  traceOutlineFromAlpha,
  tracePixelCellsFromAlpha,
} from '../core/contour.js';
import type { Face, Glyph, GlyphSource, Lang } from '../core/index.js';

const here = dirname(fileURLToPath(import.meta.url));

function resolveFontsDir(): string {
  const candidates = [
    resolve(here, '../../assets/fonts'),
    resolve(here, '../../../assets/fonts'),
  ];
  for (const dir of candidates) {
    if (existsSync(dir)) return dir;
  }
  return candidates[0] as string;
}

export const BUNDLED_FONTS_DIR = resolveFontsDir();

let cachedFontFiles: string[] | undefined;

export function getBundledFontFiles(): string[] {
  if (!cachedFontFiles) {
    cachedFontFiles = existsSync(BUNDLED_FONTS_DIR)
      ? readdirSync(BUNDLED_FONTS_DIR)
          .filter((f) => f.toLowerCase().endsWith('.ttf') || f.toLowerCase().endsWith('.otf'))
          .sort()
          .map((f) => join(BUNDLED_FONTS_DIR, f))
      : [];
  }
  return cachedFontFiles;
}

const escapeXml = (s: string): string =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

function renderGlyphAlpha(ch: string, fontFamily: string, size: number, loadSystemFonts: boolean) {
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" width="${TRACE_ROOM}" height="${TRACE_ROOM}" viewBox="0 0 ${TRACE_ROOM} ${TRACE_ROOM}">` +
    `<text x="${TRACE_ROOM / 2}" y="430" text-anchor="middle" font-family='${fontFamily.replace(/'/g, '')}' font-size="${size}" fill="#000000">${escapeXml(ch)}</text>` +
    `</svg>`;
  const resvg = new Resvg(svg, {
    fitTo: { mode: 'width', value: TRACE_ROOM },
    font: {
      fontFiles: getBundledFontFiles(),
      loadSystemFonts,
    },
    logLevel: 'off',
  });
  const rendered = resvg.render();
  const px = rendered.pixels;
  const w = rendered.width;
  const h = rendered.height;
  return (x: number, y: number): number => (x < 0 || y < 0 || x >= w || y >= h ? 0 : (px[(y * w + x) * 4 + 3] ?? 0));
}

function traceNodePixel(ch: string): Glyph | undefined {
  if (/[가-힣]/.test(ch)) {
    const at = renderGlyphAlpha(ch, '"WF Pixel KO"', TRACE_SIZE, false);
    return tracePixelCellsFromAlpha(at, 12, TRACE_ROOM, TRACE_SIZE, TRACE_EDGE);
  }
  if (/[\x20-\x7e]/.test(ch)) {
    const at = renderGlyphAlpha(ch, '"WF Pixel EN"', TRACE_SIZE, false);
    return tracePixelCellsFromAlpha(at, 8, TRACE_ROOM, TRACE_SIZE, TRACE_EDGE);
  }
  const at = renderGlyphAlpha(ch, '"WF Pixel JAZH"', TRACE_SIZE, false);
  return tracePixelCellsFromAlpha(at, 16, TRACE_ROOM, TRACE_SIZE, TRACE_EDGE);
}

/** Return a GlyphSource that serves baked outlines immediately and traces unbaked glyphs via resvg. */
export function createNodeGlyphSource(lang: Lang): GlyphSource {
  const cache = new Map<string, Glyph | undefined>();
  return (face: Face, ch: string): Glyph | undefined => {
    const hit = baked(face, ch);
    if (hit) return hit;

    const key = `${lang}:${face}:${ch}`;
    if (cache.has(key)) return cache.get(key);

    let traced: Glyph | undefined;
    if (face === 'pixel') {
      traced = traceNodePixel(ch);
      if (!traced) {
        const heavyStack = faceCssFamily('heavy', lang, true);
        traced = traceOutlineFromAlpha(renderGlyphAlpha(ch, heavyStack, TRACE_SIZE, true), TRACE_ROOM, TRACE_EDGE);
      }
    } else {
      const stack = faceCssFamily(face, lang, true);
      traced = traceOutlineFromAlpha(renderGlyphAlpha(ch, stack, TRACE_SIZE, true), TRACE_ROOM, TRACE_EDGE);
    }

    cache.set(key, traced);
    return traced;
  };
}
