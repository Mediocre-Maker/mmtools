import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { inflateSync } from 'node:zlib';

const BIN = resolve(process.cwd(), 'dist/cli/bin.js');

function runBin(args: string[], input?: string) {
  return spawnSync(process.execPath, [BIN, ...args], {
    input: input !== undefined ? Buffer.from(input, 'utf8') : undefined,
    maxBuffer: 32 * 1024 * 1024,
  });
}

function decodePngMetaAndPixel(png: Buffer): { width: number; height: number; topLeft: [number, number, number, number] } {
  assert.equal(png.subarray(0, 8).toString('hex'), '89504e470d0a1a0a', 'Invalid PNG signature');
  let offset = 8;
  let width = 0;
  let height = 0;
  let colorType = 0;
  let bitDepth = 0;
  const idatParts: Buffer[] = [];
  while (offset < png.length) {
    const len = png.readUInt32BE(offset);
    const type = png.subarray(offset + 4, offset + 8).toString('ascii');
    const data = png.subarray(offset + 8, offset + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8] ?? 0;
      colorType = data[9] ?? 0;
    } else if (type === 'IDAT') {
      idatParts.push(data);
    } else if (type === 'IEND') {
      break;
    }
    offset += 12 + len;
  }
  assert.equal(bitDepth, 8, `Expected 8-bit PNG, got ${bitDepth}`);
  const channels = colorType === 6 ? 4 : colorType === 2 ? 3 : 0;
  assert.ok(channels >= 3, `Unsupported colorType ${colorType}`);
  const raw = inflateSync(Buffer.concat(idatParts));
  const filterType = raw[0] ?? 255;
  assert.ok(filterType <= 4, `Unexpected PNG filter type on row 0: ${filterType}`);
  // For pixel (0, 0), left/up/up-left predictors are all 0 under every PNG filter type (0..4).
  const r = raw[1] ?? 0;
  const g = raw[2] ?? 0;
  const b = raw[3] ?? 0;
  const a = channels === 4 ? (raw[4] ?? 255) : 255;
  return { width, height, topLeft: [r, g, b, a] };
}

function assertSingleCompactJsonLine(buf: Buffer): Record<string, unknown> {
  const txt = buf.toString('utf8').trim();
  assert.equal(txt.includes('\n'), false, `Expected single compact JSON line, got:\n${txt}`);
  const parsed = JSON.parse(txt) as Record<string, unknown>;
  assert.equal(txt, JSON.stringify(parsed), 'JSON output is not compact');
  return parsed;
}

test('CLI --help, schema --json, styles --json, palettes --json', () => {
  const helpRes = runBin(['--help']);
  assert.equal(helpRes.status, 0);
  assert.ok(helpRes.stdout.toString('utf8').includes('wordart-forge'));
  assert.ok(helpRes.stdout.toString('utf8').includes('Exit codes:'));

  const schemaRes = runBin(['schema', '--json']);
  assert.equal(schemaRes.status, 0);
  const schema = assertSingleCompactJsonLine(schemaRes.stdout);
  assert.equal(schema['ok'], true);
  assert.deepEqual(schema['counts'], { styles: 15, groups: 4, palettes: 12, faces: 8 });
  assert.ok((schema['exitCodes'] as Record<string, string>)['0']);
  assert.ok((schema['exitCodes'] as Record<string, string>)['1']);
  assert.ok((schema['exitCodes'] as Record<string, string>)['2']);

  const stylesRes = runBin(['styles', '--json']);
  assert.equal(stylesRes.status, 0);
  const styles = assertSingleCompactJsonLine(stylesRes.stdout);
  assert.equal(styles['count'], 15);
  assert.equal((styles['styles'] as unknown[]).length, 15);

  const palettesRes = runBin(['palettes', '--json']);
  assert.equal(palettesRes.status, 0);
  const palettes = assertSingleCompactJsonLine(palettesRes.stdout);
  assert.equal(palettes['count'], 12);
  assert.equal((palettes['palettes'] as unknown[]).length, 12);
});

test('CLI render supports stdin -, --out file and -, SVG and PNG with width/bg checks', () => {
  const workDir = mkdtempSync(join(tmpdir(), 'wf-cli-test-'));
  try {
    // Stdin text -> compact JSON with embedded SVG
    const stdinSvgRes = runBin(['render', '--text', '-', '--seed', '7', '--format', 'svg', '--out', '-', '--json'], 'FORGE!');
    assert.equal(stdinSvgRes.status, 0);
    const stdinSvgJson = assertSingleCompactJsonLine(stdinSvgRes.stdout);
    assert.equal(stdinSvgJson['ok'], true);
    assert.equal(stdinSvgJson['text'], 'FORGE!');
    assert.ok(String(stdinSvgJson['svg']).startsWith('<svg xmlns="http://www.w3.org/2000/svg"'));

    // PNG transparent @ 1200px
    const pngTransPath = join(workDir, 'trans.png');
    const pngTransRes = runBin([
      'render',
      '--text',
      'PLAY!',
      '--seed',
      '5',
      '--format',
      'png',
      '--width',
      '1200',
      '--bg',
      'transparent',
      '--out',
      pngTransPath,
      '--json',
    ]);
    assert.equal(pngTransRes.status, 0);
    const pngTransJson = assertSingleCompactJsonLine(pngTransRes.stdout);
    assert.equal(pngTransJson['width'], 1200);
    const transDecoded = decodePngMetaAndPixel(readFileSync(pngTransPath));
    assert.equal(transDecoded.width, 1200);
    assert.equal(transDecoded.topLeft[3], 0, 'Expected transparent top-left pixel alpha === 0');

    // PNG cobalt @ 640px
    const pngCobaltPath = join(workDir, 'cobalt.png');
    const pngCobaltRes = runBin([
      'render',
      '--text',
      '안녕!',
      '--seed',
      '4',
      '--lang',
      'ko',
      '--format',
      'png',
      '--width',
      '640',
      '--bg',
      'cobalt',
      '--out',
      pngCobaltPath,
      '--json',
    ]);
    assert.equal(pngCobaltRes.status, 0);
    const cobaltDecoded = decodePngMetaAndPixel(readFileSync(pngCobaltPath));
    assert.equal(cobaltDecoded.width, 640);
    assert.deepEqual(cobaltDecoded.topLeft, [11, 36, 214, 255], 'Expected #0B24D6 cobalt background');

    // Unbaked JA & ZH PNG via --bg #hex and --out - --json (pngBase64)
    const cjkRes = runBin([
      'render',
      '--text',
      '東京!',
      '--seed',
      '3',
      '--lang',
      'ja',
      '--format',
      'png',
      '--width',
      '480',
      '--bg',
      '#112233',
      '--out',
      '-',
      '--json',
    ]);
    assert.equal(cjkRes.status, 0);
    const cjkJson = assertSingleCompactJsonLine(cjkRes.stdout);
    const cjkBuf = Buffer.from(String(cjkJson['pngBase64']), 'base64');
    const cjkDecoded = decodePngMetaAndPixel(cjkBuf);
    assert.equal(cjkDecoded.width, 480);
    assert.deepEqual(cjkDecoded.topLeft, [0x11, 0x22, 0x33, 255]);
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('CLI --picks accepts override array, index map, and full Web UI JSON recipe round-trip', () => {
  const workDir = mkdtempSync(join(tmpdir(), 'wf-picks-test-'));
  try {
    const arrRes = runBin([
      'render',
      '--text',
      'AB',
      '--picks',
      '[{"style":"neonTube","palette":"pink","tilt":-5,"scale":1.1}]',
      '--format',
      'svg',
      '--json',
    ]);
    assert.equal(arrRes.status, 0);
    const arrJson = assertSingleCompactJsonLine(arrRes.stdout);
    assert.equal((arrJson['styles'] as string[])[0], 'neonTube');
    assert.equal((arrJson['palettes'] as string[])[0], 'pink');

    const mapRes = runBin([
      'render',
      '--text',
      'AB',
      '--picks',
      '-',
      '--format',
      'svg',
      '--json',
    ], '{"1":{"style":"pixelMosaic","tone":"crt"}}');
    assert.equal(mapRes.status, 0);
    const mapJson = assertSingleCompactJsonLine(mapRes.stdout);
    assert.equal((mapJson['styles'] as string[])[1], 'pixelMosaic');
    assert.equal((mapJson['palettes'] as string[])[1], 'crt');

    const recipePath = join(workDir, 'recipe.json');
    const recipe = {
      schema: 'wordart-forge.recipe.v1',
      version: 1,
      text: 'HI!',
      seed: 9,
      lang: 'en',
      bg: 'cobalt',
      width: 800,
      picks: [
        { style: 'baroqueGold', tone: 'gold', tilt: -4, scale: 1.08 },
        { style: 'arcadeButton', tone: 'pink', tilt: 3, scale: 0.96 },
        { style: 'boltProp', tone: 'ice', tilt: 5, scale: 1.02 },
      ],
    };
    writeFileSync(recipePath, JSON.stringify(recipe), 'utf8');

    const recRes = runBin(['render', '--picks', recipePath, '--format', 'svg', '--json']);
    assert.equal(recRes.status, 0);
    const recJson = assertSingleCompactJsonLine(recRes.stdout);
    assert.equal(recJson['text'], 'HI!');
    assert.equal(recJson['seed'], 9);
    assert.equal(recJson['bg'], 'cobalt');
    assert.deepEqual(recJson['styles'], ['baroqueGold', 'arcadeButton', 'boltProp']);
    assert.deepEqual(recJson['palettes'], ['gold', 'pink', 'ice']);
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('CLI deterministic exit codes 2 (usage/input error) and 1 (runtime write error) with compact JSON', () => {
  // Unknown command -> exit 2
  const unknownCmd = runBin(['nope', '--json']);
  assert.equal(unknownCmd.status, 2);
  const unknownJson = assertSingleCompactJsonLine(unknownCmd.stdout);
  assert.equal(unknownJson['ok'], false);
  assert.equal(unknownJson['exitCode'], 2);

  // Missing --text -> exit 2
  const missingText = runBin(['render', '--json']);
  assert.equal(missingText.status, 2);
  assertSingleCompactJsonLine(missingText.stdout);

  // Invalid --bg -> exit 2
  const badBg = runBin(['render', '--text', 'A', '--bg', 'notacolor', '--json']);
  assert.equal(badBg.status, 2);
  assertSingleCompactJsonLine(badBg.stdout);

  // Both --text - and --picks - -> exit 2
  const dualStdin = runBin(['render', '--text', '-', '--picks', '-', '--json']);
  assert.equal(dualStdin.status, 2);
  assertSingleCompactJsonLine(dualStdin.stdout);

  // Invalid --width -> exit 2
  const badWidth = runBin(['render', '--text', 'A', '--width', '99999', '--json']);
  assert.equal(badWidth.status, 2);
  assertSingleCompactJsonLine(badWidth.stdout);

  // Invalid JSON --picks -> exit 2
  const badPicks = runBin(['render', '--text', 'A', '--picks', '{oops', '--json']);
  assert.equal(badPicks.status, 2);
  assertSingleCompactJsonLine(badPicks.stdout);

  // Runtime filesystem error (--out pointing to an existing directory -> EISDIR) -> exit 1
  const outDirErr = runBin(['render', '--text', 'A', '--out', tmpdir(), '--json']);
  assert.equal(outDirErr.status, 1);
  const rtJson = assertSingleCompactJsonLine(outDirErr.stdout);
  assert.equal(rtJson['ok'], false);
  assert.equal(rtJson['exitCode'], 1);

  // Sanity check that bin is executable directly via shebang
  const direct = execFileSync(BIN, ['styles', '--json'], { encoding: 'utf8' });
  assert.equal(JSON.parse(direct.trim()).count, 15);
});
