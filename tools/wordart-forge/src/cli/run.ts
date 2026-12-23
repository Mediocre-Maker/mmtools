// Command runner for the wordart-forge CLI.
// Exit codes: 0 = success, 1 = runtime/render error, 2 = input/usage error.
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  compose,
  detectLang,
  GROUP_LABELS,
  PALETTE,
  STYLE_SPEC,
  STYLES,
  TONE_LABELS,
  TONES,
  toSvg,
  type Lang,
  type LangOption,
  type Pick,
} from '../core/index.js';
import {
  DEFAULT_PNG_WIDTH,
  MAX_WIDTH,
  MIN_WIDTH,
  normalizeBg,
  parsePicksOrRecipe,
  RecipeValidationError,
} from '../core/recipe.js';
import { createNodeGlyphSource } from './node-glyphs.js';
import { renderSvgToPng } from './raster.js';
import { buildCliSchema } from './schema.js';

export interface CliStreams {
  stdout: (chunk: string | Uint8Array) => void;
  stderr: (chunk: string) => void;
  readStdin: () => string;
}

class UsageError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'UsageError';
  }
}

const HELP_TEXT = [
  'wordart-forge — Deterministic scrapbook SVG/PNG WordArt CLI',
  '',
  'Usage:',
  '  wordart-forge --help',
  '  wordart-forge schema --json',
  '  wordart-forge styles --json',
  '  wordart-forge palettes --json',
  '  wordart-forge render --text <text|-> [--seed <n>] [--lang ko|en|ja|zh|auto]',
  '                       [--picks <json|path|->] [--format svg|png] [--width <px>]',
  '                       [--bg transparent|cobalt|#hex] [--out <path|->] [--json]',
  '',
  'Exit codes:',
  '  0  Success',
  '  1  Runtime or render error',
  '  2  Input or usage error',
  '',
  'Notes:',
  '  With --json, stdout is always one compact JSON object on success and error.',
  '  --picks accepts a Pick[] array, an index-keyed Pick map, or a full Web UI recipe JSON.',
  '  With --out - and --json, SVG is returned in "svg" and PNG in "pngBase64".',
  '',
].join('\n');

const FLAG_VALUES = new Set(['--text', '--seed', '--lang', '--picks', '--format', '--width', '--bg', '--out']);
const BOOL_FLAGS = new Set(['--json', '--help', '-h']);
const VALID_LANGS = new Set<string>(['ko', 'en', 'ja', 'zh', 'auto']);
const VALID_FORMATS = new Set<string>(['svg', 'png']);

function parseFlags(args: readonly string[]): { flags: Map<string, string>; json: boolean; help: boolean } {
  const flags = new Map<string, string>();
  let json = false;
  let help = false;
  for (let i = 0; i < args.length; i++) {
    const token = args[i] ?? '';
    if (token === '--json') {
      json = true;
      continue;
    }
    if (token === '--help' || token === '-h') {
      help = true;
      continue;
    }
    const eqIdx = token.indexOf('=');
    if (eqIdx > 0) {
      const name = token.slice(0, eqIdx);
      const val = token.slice(eqIdx + 1);
      if (!FLAG_VALUES.has(name)) {
        throw new UsageError(`Unknown flag "${name}".`);
      }
      flags.set(name, val);
      continue;
    }
    if (FLAG_VALUES.has(token)) {
      const val = args[i + 1];
      if (val === undefined) {
        throw new UsageError(`Missing value for flag "${token}".`);
      }
      flags.set(token, val);
      i++;
      continue;
    }
    if (!BOOL_FLAGS.has(token)) {
      throw new UsageError(`Unknown argument "${token}".`);
    }
  }
  return { flags, json, help };
}

function parseIntStrict(raw: string, label: string, min: number, max: number): number {
  if (!/^-?\d+$/.test(raw.trim())) {
    throw new UsageError(`Invalid ${label} "${raw}": expected integer.`);
  }
  const value = Number(raw.trim());
  if (!Number.isSafeInteger(value) || value < min || value > max) {
    throw new UsageError(`Invalid ${label} "${raw}": must be within [${min}, ${max}].`);
  }
  return value;
}

function loadPicksRaw(spec: string, readStdin: () => string): string {
  const trimmed = spec.trim();
  if (trimmed === '-') {
    return readStdin();
  }
  if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
    return trimmed;
  }
  try {
    return readFileSync(trimmed, 'utf8');
  } catch (err) {
    throw new UsageError(`Could not read --picks file "${spec}": ${err instanceof Error ? err.message : String(err)}`);
  }
}

export function runCli(argv: readonly string[], streams: CliStreams): number {
  const wantJson = argv.includes('--json');

  const emitError = (message: string, exitCode: 1 | 2): number => {
    const code = exitCode === 2 ? 'USAGE_ERROR' : 'RUNTIME_ERROR';
    if (wantJson) {
      streams.stdout(`${JSON.stringify({ ok: false, error: message, code, exitCode })}\n`);
    } else {
      streams.stderr(`Error: ${message}\n`);
    }
    return exitCode;
  };

  try {
    if (argv.length === 0 || argv[0] === '--help' || argv[0] === '-h') {
      if (wantJson) {
        streams.stdout(`${JSON.stringify({ ok: true, command: 'help', help: HELP_TEXT, exitCodes: buildCliSchema().exitCodes })}\n`);
      } else {
        streams.stdout(HELP_TEXT);
      }
      return 0;
    }

    const command = argv[0] ?? '';
    const rest = argv.slice(1);
    const { flags, json, help } = parseFlags(rest);

    if (help) {
      if (json) {
        streams.stdout(`${JSON.stringify({ ok: true, command: 'help', help: HELP_TEXT, exitCodes: buildCliSchema().exitCodes })}\n`);
      } else {
        streams.stdout(HELP_TEXT);
      }
      return 0;
    }

    if (command === 'schema') {
      if (flags.size > 0) {
        throw new UsageError('The "schema" command does not accept value flags.');
      }
      const schema = buildCliSchema();
      streams.stdout(`${JSON.stringify({ ok: true, ...schema })}\n`);
      return 0;
    }

    if (command === 'styles') {
      if (flags.size > 0) {
        throw new UsageError('The "styles" command does not accept value flags.');
      }
      const items = STYLES.map((id) => ({
        id,
        group: STYLE_SPEC[id].group,
        groupLabel: GROUP_LABELS[STYLE_SPEC[id].group],
        face: STYLE_SPEC[id].face,
        palettes: STYLE_SPEC[id].tones,
        label: STYLE_SPEC[id].label,
      }));
      if (json) {
        streams.stdout(`${JSON.stringify({ ok: true, count: items.length, styles: items })}\n`);
      } else {
        streams.stdout(items.map((s) => `${s.id}\t${s.group}\t${s.face}\t${s.palettes.join(',')}`).join('\n') + '\n');
      }
      return 0;
    }

    if (command === 'palettes') {
      if (flags.size > 0) {
        throw new UsageError('The "palettes" command does not accept value flags.');
      }
      const items = TONES.map((id) => ({
        id,
        label: TONE_LABELS[id],
        hi: PALETTE[id].hi,
        base: PALETTE[id].base,
        lo: PALETTE[id].lo,
        deep: PALETTE[id].deep,
        stops: PALETTE[id].stops,
      }));
      if (json) {
        streams.stdout(`${JSON.stringify({ ok: true, count: items.length, palettes: items })}\n`);
      } else {
        streams.stdout(items.map((p) => `${p.id}\t${p.base}\t${p.label.en}`).join('\n') + '\n');
      }
      return 0;
    }

    if (command === 'render') {
      const textFlag = flags.get('--text');
      const picksFlag = flags.get('--picks');
      if (textFlag === '-' && picksFlag === '-') {
        throw new UsageError('Cannot read both --text and --picks from stdin simultaneously.');
      }

      let recipeText: string | undefined;
      let recipeSeed: number | undefined;
      let recipeLang: LangOption | undefined;
      let recipeBg: string | undefined;
      let recipeWidth: number | undefined;
      let picks: Pick[] = [];

      if (picksFlag !== undefined) {
        const rawPicks = loadPicksRaw(picksFlag, streams.readStdin);
        const parsed = parsePicksOrRecipe(rawPicks);
        picks = parsed.picks;
        recipeText = parsed.text;
        recipeSeed = parsed.seed;
        recipeLang = parsed.lang;
        recipeBg = parsed.bg;
        recipeWidth = parsed.width;
      }

      let text: string;
      if (textFlag !== undefined) {
        text = textFlag === '-' ? streams.readStdin().replace(/\r?\n$/, '') : textFlag;
      } else if (recipeText !== undefined) {
        text = recipeText;
      } else {
        throw new UsageError('Missing required flag --text <text|-> (or a --picks recipe containing "text").');
      }

      if (!text.trim()) {
        throw new UsageError('Text must contain at least one non-whitespace character.');
      }

      const seed =
        flags.has('--seed')
          ? parseIntStrict(flags.get('--seed') ?? '', '--seed', -2147483648, 2147483647)
          : (recipeSeed ?? 1);

      const rawLang = flags.get('--lang') ?? recipeLang ?? 'auto';
      if (!VALID_LANGS.has(rawLang)) {
        throw new UsageError(`Invalid --lang "${rawLang}". Expected ko, en, ja, zh, or auto.`);
      }
      const langOption = rawLang as LangOption;
      const effectiveLang: Lang = langOption === 'auto' ? detectLang(text) : langOption;

      const format = flags.get('--format') ?? 'svg';
      if (!VALID_FORMATS.has(format)) {
        throw new UsageError(`Invalid --format "${format}". Expected svg or png.`);
      }

      const hasExplicitWidth = flags.has('--width');
      const widthInput = hasExplicitWidth
        ? parseIntStrict(flags.get('--width') ?? '', '--width', MIN_WIDTH, MAX_WIDTH)
        : (recipeWidth ?? DEFAULT_PNG_WIDTH);

      const bgInfo = normalizeBg(flags.get('--bg') ?? recipeBg ?? 'transparent');
      const outSpec = flags.get('--out') ?? '-';

      const glyphs = createNodeGlyphSource(effectiveLang);
      const model = compose(text, { seed, picks, glyphs });
      const svgWidth = hasExplicitWidth ? widthInput : format === 'png' ? widthInput : undefined;
      const svg = toSvg(model, {
        standalone: true,
        width: svgWidth,
        background: bgInfo.bgHex,
      });

      const resolvedSvgW = svgWidth ?? Math.round(model.box[2] * 2);
      const resolvedSvgH = Math.max(1, Math.round((resolvedSvgW * model.box[3]) / model.box[2]));

      const metaBase = {
        ok: true,
        command: 'render',
        format,
        text,
        seed,
        lang: effectiveLang,
        bg: bgInfo.bg,
        bgHex: bgInfo.bgHex ?? null,
        stickerCount: model.stickers.length,
        styles: model.stickers.map((s) => s.style),
        palettes: model.stickers.map((s) => s.tone),
        viewBox: model.box.map((v) => Math.round(v * 10) / 10),
      };

      if (format === 'svg') {
        const bytes = Buffer.byteLength(svg, 'utf8');
        if (outSpec === '-') {
          if (json) {
            streams.stdout(
              `${JSON.stringify({ ...metaBase, width: resolvedSvgW, height: resolvedSvgH, bytes, out: '-', svg })}\n`,
            );
          } else {
            streams.stdout(svg);
          }
          return 0;
        }
        const outPath = resolve(outSpec);
        writeFileSync(outPath, svg, 'utf8');
        if (json) {
          streams.stdout(
            `${JSON.stringify({ ...metaBase, width: resolvedSvgW, height: resolvedSvgH, bytes, out: outPath })}\n`,
          );
        }
        return 0;
      }

      const raster = renderSvgToPng(svg, { width: widthInput, bgHex: bgInfo.bgHex });
      if (outSpec === '-') {
        if (json) {
          streams.stdout(
            `${JSON.stringify({
              ...metaBase,
              width: raster.width,
              height: raster.height,
              bytes: raster.png.length,
              out: '-',
              pngBase64: raster.png.toString('base64'),
            })}\n`,
          );
        } else {
          streams.stdout(raster.png);
        }
        return 0;
      }

      const outPath = resolve(outSpec);
      writeFileSync(outPath, raster.png);
      if (json) {
        streams.stdout(
          `${JSON.stringify({
            ...metaBase,
            width: raster.width,
            height: raster.height,
            bytes: raster.png.length,
            out: outPath,
          })}\n`,
        );
      }
      return 0;
    }

    throw new UsageError(`Unknown command "${command}". Run "wordart-forge --help" for usage.`);
  } catch (err) {
    if (err instanceof UsageError || err instanceof RecipeValidationError) {
      return emitError(err.message, 2);
    }
    return emitError(err instanceof Error ? err.message : String(err), 1);
  }
}
