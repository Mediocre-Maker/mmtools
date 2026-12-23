import {
  COBALT_HEX,
  FACES,
  GROUPS,
  RHYTHM,
  STYLES,
  TONES,
} from '../core/index.js';
import { DEFAULT_PNG_WIDTH, MAX_WIDTH, MIN_WIDTH, RECIPE_SCHEMA } from '../core/recipe.js';

export const EXIT_CODES = {
  0: 'Success',
  1: 'Runtime or render error (e.g. filesystem write failure or rasterization error)',
  2: 'Input or usage error (unknown command/flag, missing required value, invalid JSON/recipe/range)',
} as const;

export function buildCliSchema() {
  return {
    name: 'wordart-forge',
    version: '0.1.0',
    description: 'Deterministic scrapbook SVG/PNG WordArt CLI with 15 styles, 12 palettes, and 8 display font slots.',
    counts: {
      styles: STYLES.length,
      groups: GROUPS.length,
      palettes: TONES.length,
      faces: FACES.length,
    },
    exitCodes: EXIT_CODES,
    recipeSchema: RECIPE_SCHEMA,
    rhythm: RHYTHM,
    commands: {
      help: {
        usage: 'wordart-forge --help',
        description: 'Print CLI usage summary and exit codes.',
        flags: {},
      },
      schema: {
        usage: 'wordart-forge schema --json',
        description: 'Emit self-describing machine-readable schema for commands, flags, types, defaults, ranges, and exit codes.',
        flags: {
          '--json': { type: 'boolean', default: true, description: 'Emit one compact JSON object on stdout.' },
        },
      },
      styles: {
        usage: 'wordart-forge styles --json',
        description: 'List all 15 WordArt styles with group, default face slot, compatible palettes, and EN/KO labels.',
        flags: {
          '--json': { type: 'boolean', default: false, description: 'Emit one compact JSON object on stdout.' },
        },
      },
      palettes: {
        usage: 'wordart-forge palettes --json',
        description: 'List all 12 color palettes with hi/base/lo/deep colors, gradient stops, and EN/KO labels.',
        flags: {
          '--json': { type: 'boolean', default: false, description: 'Emit one compact JSON object on stdout.' },
        },
      },
      render: {
        usage:
          'wordart-forge render --text <text|-> [--seed <n>] [--lang ko|en|ja|zh|auto] [--picks <json|path|->] [--format svg|png] [--width <px>] [--bg transparent|cobalt|#hex] [--out <path|->] [--json]',
        description: 'Compose and render WordArt deterministically as standalone SVG or PNG.',
        flags: {
          '--text': {
            type: 'string',
            required: 'Required unless provided inside a --picks JSON recipe file/payload.',
            stdin: "Pass '-' to read UTF-8 text from stdin (cannot be combined with '--picks -').",
          },
          '--seed': {
            type: 'integer',
            default: 1,
            range: [-2147483648, 2147483647],
            description: 'Deterministic seed controlling style, palette, tilt, scale, lift, overlap, and stacking.',
          },
          '--lang': {
            type: 'enum',
            enum: ['ko', 'en', 'ja', 'zh', 'auto'],
            default: 'auto',
            description: 'Script hint for unbaked CJK/Latin font fallback prioritization.',
          },
          '--picks': {
            type: 'json|path|-',
            default: [],
            acceptedFormats: [
              'Direct Pick[] array: [{"style":"neonTube","palette":"pink","tilt":-4,"scale":1.1}]',
              'Index-keyed Pick map: {"0":{"style":"chrome80s","tone":"sunset"}}',
              `Full Web UI recipe JSON (${RECIPE_SCHEMA}): {"schema":"${RECIPE_SCHEMA}","version":1,"text":"...","seed":6,"lang":"en","bg":"cobalt","width":2400,"picks":[...]}`,
            ],
            description: 'Per-glyph overrides or full Web UI JSON recipe. Accepts inline JSON, file path, or "-" for stdin.',
          },
          '--format': {
            type: 'enum',
            enum: ['svg', 'png'],
            default: 'svg',
            description: 'Output format. PNG uses @resvg/resvg-js (MPL-2.0) with bundled local TTF fonts.',
          },
          '--width': {
            type: 'integer',
            default: DEFAULT_PNG_WIDTH,
            range: [MIN_WIDTH, MAX_WIDTH],
            description: 'Output pixel width (defaults to 2400 for PNG; for SVG defaults to 2x viewBox width unless set).',
          },
          '--bg': {
            type: 'string',
            default: 'transparent',
            examples: ['transparent', 'cobalt', COBALT_HEX, '#07168A', '#FFF'],
            description: 'Background fill: "transparent", "cobalt" (#0B24D6), or #RGB/#RRGGBB hex.',
          },
          '--out': {
            type: 'path|-',
            default: '-',
            description:
              'Output file path, or "-" for stdout. With --json and --out -, SVG is embedded in "svg" and PNG in "pngBase64".',
          },
          '--json': {
            type: 'boolean',
            default: false,
            description: 'Always emit exactly one compact valid JSON line on stdout (both on success and on error). Diagnostics go to stderr.',
          },
        },
      },
    },
    ioContract: {
      jsonMode: 'When --json is supplied, stdout is always exactly one compact JSON object on success or failure; logs go to stderr.',
      stdoutDefault: 'Without --json, render writes raw SVG text or raw PNG bytes when --out is omitted or "-".',
      recipeRoundTrip: 'Exported Web UI recipe JSON passes directly to `wordart-forge render --picks recipe.json` with identical stickers.',
    },
  };
}
