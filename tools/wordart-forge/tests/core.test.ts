import test from 'node:test';
import assert from 'node:assert/strict';
import {
  COBALT_HEX,
  compose,
  detectLang,
  FACES,
  GROUPS,
  PALETTE,
  shuffleColors,
  shuffleStyles,
  STYLES,
  TONES,
  toSvg,
  type Pick,
} from '../src/core/index.js';
import { baked } from '../src/core/baked.js';
import { traceOutlineFromAlpha, tracePixelCellsFromAlpha } from '../src/core/contour.js';
import {
  buildRecipe,
  normalizeBg,
  parsePicksOrRecipe,
  RECIPE_SCHEMA,
  RecipeValidationError,
  serializeRecipe,
} from '../src/core/recipe.js';

test('token counts match reference spec (15 styles, 4 groups, 12 palettes, 8 faces)', () => {
  assert.equal(STYLES.length, 15);
  assert.equal(GROUPS.length, 4);
  assert.equal(TONES.length, 12);
  assert.equal(FACES.length, 8);
});

test('compose and toSvg are strictly deterministic for identical inputs', () => {
  const m1 = compose('MAKE IT!', { seed: 6, glyphs: baked });
  const m2 = compose('MAKE IT!', { seed: 6, glyphs: baked });
  assert.deepEqual(m1, m2);
  assert.equal(toSvg(m1, { standalone: true }), toSvg(m2, { standalone: true }));

  const m3 = compose('MAKE IT!', { seed: 7, glyphs: baked });
  assert.notEqual(toSvg(m1, { standalone: true }), toSvg(m3, { standalone: true }));
});

test('all 15 styles render valid standalone SVG for Latin and upright glyphs', () => {
  for (const style of STYLES) {
    const m = compose('A!I', {
      seed: 3,
      picks: [
        { style, tone: 'ice' },
        { style, tone: 'pink' },
        { style, tone: 'acid' },
      ],
      glyphs: baked,
    });
    const svg = toSvg(m, { standalone: true, width: 1200, background: COBALT_HEX });
    assert.ok(svg.startsWith('<svg xmlns="http://www.w3.org/2000/svg" width="1200"'));
    assert.ok(svg.includes(`fill="${COBALT_HEX}"`));
    assert.ok(svg.includes(`data-style="${style}"`));
    assert.ok(svg.endsWith('</svg>'));
    assert.equal(m.stickers.length, 3);
  }
});

test('all 12 palettes and all 8 faces produce distinct non-empty output', () => {
  for (const tone of TONES) {
    const m = compose('M', { seed: 1, picks: [{ style: 'extrude3d', tone }], glyphs: baked });
    assert.equal(m.stickers[0]?.tone, tone);
    const body = m.stickers[0]?.body ?? '';
    assert.ok(body.includes(PALETTE[tone].hi) && body.includes(PALETTE[tone].deep) && body.includes(PALETTE[tone].stops[0][1]));
  }
  for (const face of FACES) {
    const g = baked(face, 'A');
    assert.ok(g && g.d.length > 10 && g.w > 0 && g.h > 0, `baked glyph missing for ${face}/A`);
  }
});

test('KO, EN, JA, ZH, and arbitrary fallback text compose cleanly', () => {
  const samples = [
    ['MAKE IT!', 'en'],
    ['게임과로봇!', 'ko'],
    ['ゲーム実験室', 'ja'],
    ['游戏和机器人', 'zh'],
    ['안녕Ω★', 'ko'],
  ] as const;
  for (const [text, expectedLang] of samples) {
    assert.equal(detectLang(text), expectedLang);
    const model = compose(text, { seed: 5, glyphs: baked });
    assert.equal(model.stickers.length, [...text].filter((c) => c.trim()).length);
    const svg = toSvg(model, { standalone: true, interactive: true });
    assert.ok(svg.includes('data-sticker-index="0"'));
    assert.ok(model.box[2] > 0 && model.box[3] > 0);
  }
});

test('per-glyph overrides respect style, palette alias, face, tilt, and scale', () => {
  const picks: Pick[] = [
    { style: 'neonTube', palette: 'pink', face: 'sign', tilt: -12.5, scale: 1.35 },
    { style: 'pixelMosaic', tone: 'crt', tilt: 8, scale: 0.85 },
  ];
  const m = compose('AB', { seed: 2, picks, glyphs: baked });
  assert.equal(m.stickers[0]?.style, 'neonTube');
  assert.equal(m.stickers[0]?.tone, 'pink');
  assert.equal(m.stickers[0]?.face, 'sign');
  assert.equal(m.stickers[0]?.tilt, -12.5);
  assert.equal(m.stickers[0]?.scale, 1.35);
  assert.equal(m.stickers[1]?.style, 'pixelMosaic');
  assert.equal(m.stickers[1]?.tone, 'crt');
});

test('shuffleColors keeps styles/geometry; shuffleStyles keeps tones/geometry', () => {
  const base = compose('FORGE', { seed: 6, glyphs: baked });

  const colorPicks = shuffleColors(base.stickers, 42);
  const recolored = compose('FORGE', { seed: 6, picks: colorPicks, glyphs: baked });
  assert.deepEqual(
    recolored.stickers.map((s) => s.style),
    base.stickers.map((s) => s.style),
  );
  assert.notDeepEqual(
    recolored.stickers.map((s) => s.tone),
    base.stickers.map((s) => s.tone),
  );
  assert.deepEqual(
    recolored.stickers.map((s) => [s.tilt, s.scale]),
    base.stickers.map((s) => [s.tilt, s.scale]),
  );

  const stylePicks = shuffleStyles(base.stickers, 99);
  const restyled = compose('FORGE', { seed: 6, picks: stylePicks, glyphs: baked });
  assert.deepEqual(
    restyled.stickers.map((s) => s.tone),
    base.stickers.map((s) => s.tone),
  );
  assert.notDeepEqual(
    restyled.stickers.map((s) => s.style),
    base.stickers.map((s) => s.style),
  );
});

test('shared contour tracer extracts smooth outline and pixel cells', () => {
  const rect = (x: number, y: number) => (x >= 10 && x < 40 && y >= 15 && y < 55 ? 255 : 0);
  const g = traceOutlineFromAlpha(rect, 64, 128);
  assert.ok(g && g.d.startsWith('M') && g.d.endsWith('Z') && g.h > 90);

  const block = (x: number, y: number) => (x >= 10 && x < 50 && y >= 10 && y < 50 ? 255 : 0);
  const p = tracePixelCellsFromAlpha(block, 8, 64, 40, 128);
  assert.ok(p && p.d.includes('h1v1h-1z') && p.w > 0 && p.h > 0);
});

test('recipe validation supports arrays, maps, full recipes, and rejects invalid input', () => {
  const arr = parsePicksOrRecipe('[{"style":"neonTube","palette":"pink","tilt":-4,"scale":1.2}]');
  assert.equal(arr.source, 'array');
  assert.equal(arr.picks[0]?.tone, 'pink');

  const map = parsePicksOrRecipe('{"1":{"style":"chrome80s","tone":"sunset"}}');
  assert.equal(map.source, 'map');
  assert.equal(map.picks[1]?.style, 'chrome80s');

  const recipe = buildRecipe({
    text: 'PLAY!',
    seed: 12,
    lang: 'en',
    bg: 'cobalt',
    width: 2400,
    picks: [{ style: 'arcadeButton', tone: 'acid', tilt: -3, scale: 1.05 }],
  });
  const json = serializeRecipe(recipe);
  const parsed = parsePicksOrRecipe(json);
  assert.equal(parsed.source, 'recipe');
  assert.equal(parsed.text, 'PLAY!');
  assert.equal(parsed.seed, 12);
  assert.equal(parsed.bg, 'cobalt');
  assert.equal(parsed.width, 2400);
  assert.equal(JSON.parse(json).schema, RECIPE_SCHEMA);

  assert.equal(normalizeBg('transparent').bgHex, undefined);
  assert.equal(normalizeBg('cobalt').bgHex, COBALT_HEX);
  assert.equal(normalizeBg('#0af').bgHex, '#00AAFF');

  assert.throws(() => normalizeBg('magenta'), RecipeValidationError);
  assert.throws(() => parsePicksOrRecipe('[{"style":"unknown"}]'), RecipeValidationError);
  assert.throws(() => parsePicksOrRecipe('[{"tone":"invalid"}]'), RecipeValidationError);
  assert.throws(() => parsePicksOrRecipe('[{"scale":99}]'), RecipeValidationError);
  assert.throws(() => parsePicksOrRecipe('{bad json'), RecipeValidationError);
});
