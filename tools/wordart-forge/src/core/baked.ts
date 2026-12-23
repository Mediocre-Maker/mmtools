// Baked vector glyph outlines loaded from glyphs.json.
// Lowercase Latin characters fall back to their uppercase baked outlines.
import table from './glyphs.json' with { type: 'json' };
import type { GlyphSource } from './index.js';
import type { Face } from './tokens.js';

type GlyphTuple = readonly [string, number, number];
const faces = table as unknown as Record<Face, Record<string, GlyphTuple>>;

export const baked: GlyphSource = (face, ch) => {
  const bucket = faces[face];
  const g = bucket[ch] ?? bucket[ch.toUpperCase()];
  return g ? { d: g[0], w: g[1], h: g[2] } : undefined;
};
