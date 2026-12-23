// Strict validation and serialization for CLI picks and Web <-> CLI JSON recipes.
import {
  COBALT_HEX,
  FACES,
  STYLES,
  TONES,
  type Face,
  type LangOption,
  type Style,
  type Tone,
} from './tokens.js';
import type { Pick } from './index.js';

export const RECIPE_SCHEMA = 'wordart-forge.recipe.v1';
export const MIN_WIDTH = 64;
export const MAX_WIDTH = 8192;
export const DEFAULT_PNG_WIDTH = 2400;

export class RecipeValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'RecipeValidationError';
  }
}

export interface WordArtRecipe {
  schema: typeof RECIPE_SCHEMA;
  version: 1;
  text: string;
  seed: number;
  lang: LangOption;
  bg: string;
  width: number;
  picks: Pick[];
}

export interface ParsedPicksOrRecipe {
  text?: string;
  seed?: number;
  lang?: LangOption;
  bg?: string;
  width?: number;
  picks: Pick[];
  source: 'array' | 'map' | 'recipe';
}

const STYLE_SET = new Set<string>(STYLES);
const TONE_SET = new Set<string>(TONES);
const FACE_SET = new Set<string>(FACES);
const LANG_SET = new Set<string>(['ko', 'en', 'ja', 'zh', 'auto']);
const HEX_RE = /^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/;

export function normalizeBg(bg: string): { bg: string; bgHex: string | undefined } {
  const trimmed = bg.trim();
  const lower = trimmed.toLowerCase();
  if (lower === 'transparent' || lower === 'none') {
    return { bg: 'transparent', bgHex: undefined };
  }
  if (lower === 'cobalt') {
    return { bg: 'cobalt', bgHex: COBALT_HEX };
  }
  if (HEX_RE.test(trimmed)) {
    const raw = trimmed.slice(1);
    const hex =
      raw.length === 3
        ? `#${raw[0]}${raw[0]}${raw[1]}${raw[1]}${raw[2]}${raw[2]}`.toUpperCase()
        : `#${raw.toUpperCase()}`;
    return { bg: hex, bgHex: hex };
  }
  throw new RecipeValidationError(`Invalid --bg "${bg}". Expected "transparent", "cobalt", or #RGB/#RRGGBB hex.`);
}

function asFiniteNumber(val: unknown, field: string, min: number, max: number): number {
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    throw new RecipeValidationError(`Invalid ${field}: expected finite number.`);
  }
  if (val < min || val > max) {
    throw new RecipeValidationError(`Invalid ${field}: ${val} is outside [${min}, ${max}].`);
  }
  return val;
}

export function validatePick(raw: unknown, label: string): Pick {
  if (raw === null || raw === undefined) return {};
  if (typeof raw !== 'object' || Array.isArray(raw)) {
    throw new RecipeValidationError(`Invalid pick at ${label}: expected object.`);
  }
  const obj = raw as Record<string, unknown>;
  const out: Pick = {};

  if (obj['style'] !== undefined) {
    if (typeof obj['style'] !== 'string' || !STYLE_SET.has(obj['style'])) {
      throw new RecipeValidationError(`Invalid style "${String(obj['style'])}" at ${label}.`);
    }
    out.style = obj['style'] as Style;
  }

  const rawTone = obj['tone'] !== undefined ? obj['tone'] : obj['palette'];
  if (rawTone !== undefined) {
    if (typeof rawTone !== 'string' || !TONE_SET.has(rawTone)) {
      throw new RecipeValidationError(`Invalid palette/tone "${String(rawTone)}" at ${label}.`);
    }
    out.tone = rawTone as Tone;
  }

  if (obj['face'] !== undefined) {
    if (typeof obj['face'] !== 'string' || !FACE_SET.has(obj['face'])) {
      throw new RecipeValidationError(`Invalid face "${String(obj['face'])}" at ${label}.`);
    }
    out.face = obj['face'] as Face;
  }

  if (obj['tilt'] !== undefined) {
    out.tilt = asFiniteNumber(obj['tilt'], `${label}.tilt`, -180, 180);
  }
  if (obj['scale'] !== undefined) {
    out.scale = asFiniteNumber(obj['scale'], `${label}.scale`, 0.1, 5);
  }
  if (obj['lift'] !== undefined) {
    out.lift = asFiniteNumber(obj['lift'], `${label}.lift`, -200, 200);
  }
  if (obj['overlap'] !== undefined) {
    out.overlap = asFiniteNumber(obj['overlap'], `${label}.overlap`, -1, 1);
  }
  if (obj['z'] !== undefined) {
    out.z = asFiniteNumber(obj['z'], `${label}.z`, -1000, 1000);
  }
  if (obj['join'] !== undefined) {
    if (typeof obj['join'] !== 'boolean') {
      throw new RecipeValidationError(`Invalid ${label}.join: expected boolean.`);
    }
    out.join = obj['join'];
  }
  return out;
}

function parsePicksContainer(val: unknown): Pick[] {
  if (Array.isArray(val)) {
    return val.map((item, idx) => validatePick(item, `picks[${idx}]`));
  }
  if (val && typeof val === 'object') {
    const entries = Object.entries(val as Record<string, unknown>);
    const out: Pick[] = [];
    for (const [k, v] of entries) {
      if (!/^\d+$/.test(k)) {
        throw new RecipeValidationError(`Invalid pick map key "${k}": expected non-negative integer index.`);
      }
      const idx = Number(k);
      if (idx > 256) {
        throw new RecipeValidationError(`Pick index ${idx} exceeds maximum supported position (256).`);
      }
      out[idx] = validatePick(v, `picks["${k}"]`);
    }
    for (let i = 0; i < out.length; i++) {
      if (!out[i]) out[i] = {};
    }
    return out;
  }
  throw new RecipeValidationError('Invalid picks value: expected array or index-keyed object.');
}

/**
 * Parse any of:
 *   1. Direct override array: `[{ style: "neonTube", palette: "pink", tilt: -4 }]`
 *   2. Index-keyed override map: `{ "0": { style: "chrome80s", tone: "sunset" } }`
 *   3. Full Web UI JSON recipe: `{ schema, version, text, seed, lang, bg, width, picks }`
 */
export function parsePicksOrRecipe(rawJson: string): ParsedPicksOrRecipe {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch (err) {
    throw new RecipeValidationError(`Invalid JSON for picks/recipe: ${err instanceof Error ? err.message : String(err)}`);
  }

  if (Array.isArray(parsed)) {
    return {
      picks: parsePicksContainer(parsed),
      source: 'array',
    };
  }

  if (!parsed || typeof parsed !== 'object') {
    throw new RecipeValidationError('Picks/recipe JSON must be an array or object.');
  }

  const obj = parsed as Record<string, unknown>;
  const keys = Object.keys(obj);
  const looksLikeMap = keys.length > 0 && keys.every((k) => /^\d+$/.test(k));
  if (looksLikeMap) {
    return {
      picks: parsePicksContainer(obj),
      source: 'map',
    };
  }

  const result: ParsedPicksOrRecipe = {
    picks: obj['picks'] !== undefined ? parsePicksContainer(obj['picks']) : [],
    source: 'recipe',
  };

  if (obj['schema'] !== undefined && obj['schema'] !== RECIPE_SCHEMA) {
    throw new RecipeValidationError(`Unsupported recipe schema "${String(obj['schema'])}". Expected "${RECIPE_SCHEMA}".`);
  }
  if (obj['version'] !== undefined && obj['version'] !== 1) {
    throw new RecipeValidationError(`Unsupported recipe version "${String(obj['version'])}". Expected 1.`);
  }
  if (obj['text'] !== undefined) {
    if (typeof obj['text'] !== 'string') {
      throw new RecipeValidationError('Recipe "text" must be a string.');
    }
    result.text = obj['text'];
  }
  if (obj['seed'] !== undefined) {
    const seed = asFiniteNumber(obj['seed'], 'seed', -2147483648, 2147483647);
    if (!Number.isInteger(seed)) {
      throw new RecipeValidationError('Recipe "seed" must be an integer.');
    }
    result.seed = seed;
  }
  if (obj['lang'] !== undefined) {
    if (typeof obj['lang'] !== 'string' || !LANG_SET.has(obj['lang'])) {
      throw new RecipeValidationError(`Invalid recipe "lang": "${String(obj['lang'])}".`);
    }
    result.lang = obj['lang'] as LangOption;
  }
  if (obj['bg'] !== undefined) {
    if (typeof obj['bg'] !== 'string') {
      throw new RecipeValidationError('Recipe "bg" must be a string.');
    }
    result.bg = normalizeBg(obj['bg']).bg;
  }
  if (obj['width'] !== undefined) {
    const w = asFiniteNumber(obj['width'], 'width', MIN_WIDTH, MAX_WIDTH);
    if (!Number.isInteger(w)) {
      throw new RecipeValidationError('Recipe "width" must be an integer.');
    }
    result.width = w;
  }
  return result;
}

export function cleanPickForRecipe(pick: Pick | undefined): Pick {
  const out: Pick = {};
  if (!pick) return out;
  if (pick.style !== undefined) out.style = pick.style;
  const tone = pick.tone ?? pick.palette;
  if (tone !== undefined) out.tone = tone;
  if (pick.face !== undefined) out.face = pick.face;
  if (pick.tilt !== undefined) out.tilt = Math.round(pick.tilt * 10) / 10;
  if (pick.scale !== undefined) out.scale = Math.round(pick.scale * 1000) / 1000;
  if (pick.lift !== undefined) out.lift = Math.round(pick.lift * 10) / 10;
  if (pick.overlap !== undefined) out.overlap = Math.round(pick.overlap * 1000) / 1000;
  if (pick.z !== undefined) out.z = Math.round(pick.z * 1000) / 1000;
  if (pick.join) out.join = true;
  return out;
}

export function buildRecipe(input: {
  text: string;
  seed: number;
  lang: LangOption;
  bg: string;
  width: number;
  picks: readonly Pick[];
}): WordArtRecipe {
  return {
    schema: RECIPE_SCHEMA,
    version: 1,
    text: input.text,
    seed: input.seed,
    lang: input.lang,
    bg: normalizeBg(input.bg).bg,
    width: input.width,
    picks: input.picks.map((p) => cleanPickForRecipe(p)),
  };
}

export function serializeRecipe(recipe: WordArtRecipe, pretty = true): string {
  return JSON.stringify(recipe, null, pretty ? 2 : undefined);
}
