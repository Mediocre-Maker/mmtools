import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createReadStream, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import { extname, join, resolve } from 'node:path';
import { inflateSync } from 'node:zlib';
import { chromium } from 'playwright-core';

const TOOL_ROOT = resolve(import.meta.dirname, '..');
const DIST_ROOT = join(TOOL_ROOT, 'web/dist');
const STAGE_ROOT = '/tmp/wordart-forge-deploy/mm-play-bundle';
const OUT_DIR = '/tmp/wordart-forge-e2e';
const CLI_BIN = join(TOOL_ROOT, 'dist/cli/bin.js');

const CHROMIUM_CANDIDATES = [
  '/opt/chromium.org/thorium/thorium',
  '/snap/bin/chromium',
  '/usr/bin/chromium-browser',
];

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.woff2': 'font/woff2',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.json': 'application/json',
};

function decodePngMetaAndPixel(png) {
  assert.equal(png.subarray(0, 8).toString('hex'), '89504e470d0a1a0a', 'Invalid PNG signature');
  let offset = 8;
  let width = 0;
  let height = 0;
  let colorType = 0;
  const idatParts = [];
  while (offset < png.length) {
    const len = png.readUInt32BE(offset);
    const type = png.subarray(offset + 4, offset + 8).toString('ascii');
    const data = png.subarray(offset + 8, offset + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      colorType = data[9];
    } else if (type === 'IDAT') {
      idatParts.push(data);
    } else if (type === 'IEND') {
      break;
    }
    offset += 12 + len;
  }
  const channels = colorType === 6 ? 4 : 3;
  const raw = inflateSync(Buffer.concat(idatParts));
  assert.ok(raw[0] <= 4, `Unexpected PNG row 0 filter type: ${raw[0]}`);
  // Reconstruct row 0 pixels for filter 0 (None) or 1 (Sub); Up/Avg/Paeth also depend only on left on row 0.
  const stride = width * channels;
  const row0 = Buffer.alloc(stride);
  for (let i = 0; i < stride; i++) {
    const x = raw[1 + i] ?? 0;
    const left = raw[0] === 0 ? 0 : i >= channels ? row0[i - channels] : 0;
    row0[i] = (x + left) & 0xff;
  }
  const px = (col) => [
    row0[col * channels],
    row0[col * channels + 1],
    row0[col * channels + 2],
    channels === 4 ? row0[col * channels + 3] : 255,
  ];
  return {
    width,
    height,
    topLeft: px(0),
    row0Sample: px(2),
  };
}

function startStaticServer() {
  return new Promise((resolvePromise) => {
    const server = http.createServer((req, res) => {
      const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
      const pathname = decodeURIComponent(reqUrl.pathname);

      let baseDir;
      let relPath;
      if (pathname === '/play/wordart-forge') {
        res.writeHead(302, { Location: '/play/wordart-forge/' });
        res.end();
        return;
      }
      if (pathname.startsWith('/play/wordart-forge/')) {
        baseDir = STAGE_ROOT;
        relPath = pathname.slice('/play/wordart-forge/'.length) || 'index.html';
      } else if (pathname.startsWith('/root/')) {
        baseDir = DIST_ROOT;
        relPath = pathname.slice('/root/'.length) || 'index.html';
      } else if (pathname === '/root') {
        res.writeHead(302, { Location: '/root/' });
        res.end();
        return;
      } else {
        // Return 404 for any unexpected root-absolute asset requests to catch broken base: './'.
        res.writeHead(404);
        res.end(`Not Found: ${pathname}`);
        return;
      }

      const target = resolve(baseDir, relPath);
      if (!target.startsWith(resolve(baseDir)) || !existsSync(target) || statSync(target).isDirectory()) {
        res.writeHead(404);
        res.end(`Not Found: ${pathname}`);
        return;
      }
      const ext = extname(target);
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
      createReadStream(target).pipe(res);
    });
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolvePromise({ server, baseUrl: `http://127.0.0.1:${addr.port}` });
    });
  });
}

async function waitForReady(page) {
  await page.waitForFunction(() => {
    const svg = document.querySelector('[data-stage] svg');
    const st = document.querySelector('[data-state]');
    return Boolean(svg && st && st.textContent && !st.textContent.includes('…'));
  }, { timeout: 15000 });
}

async function main() {
  mkdirSync(OUT_DIR, { recursive: true });
  const executablePath = CHROMIUM_CANDIDATES.find((p) => existsSync(p));
  assert.ok(executablePath, 'No local Chromium binary found');
  console.log(`[e2e] using browser: ${executablePath}`);

  const { server, baseUrl } = await startStaticServer();
  let browser;
  const consoleErrors = [];
  const pageErrors = [];
  const failedRequests = [];
  const externalRequests = [];
  const badResponses = [];

  const attachMonitors = (page, label) => {
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(`[${label}] ${msg.text()}`);
    });
    page.on('pageerror', (err) => pageErrors.push(`[${label}] ${err.message}`));
    page.on('requestfailed', (req) => failedRequests.push(`[${label}] ${req.url()} (${req.failure()?.errorText})`));
    page.on('response', (res) => {
      const url = res.url();
      if (url.startsWith('http://') || url.startsWith('https://')) {
        const host = new URL(url).hostname;
        if (host !== '127.0.0.1') externalRequests.push(`[${label}] ${url}`);
      }
      if (res.status() >= 400) badResponses.push(`[${label}] ${res.status()} ${url}`);
    });
  };

  try {
    browser = await chromium.launch({
      executablePath,
      headless: true,
      args: ['--no-sandbox', '--disable-setuid-sandbox', '--disable-dev-shm-usage', '--disable-gpu'],
    });

    // 1. Desktop 1440x900 against web/dist/ mount
    const desktopCtx = await browser.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
    const page = await desktopCtx.newPage();
    attachMonitors(page, 'desktop');

    await page.goto(`${baseUrl}/root/`, { waitUntil: 'load' });
    await waitForReady(page);
    await page.waitForTimeout(550);

    // Default EN verification
    assert.equal(await page.evaluate(() => document.documentElement.lang), 'en');
    const desktopOverflow = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);
    assert.equal(desktopOverflow, true, 'Desktop EN horizontal overflow detected');
    assert.equal(await page.locator('[data-styles] button').count(), 15);
    assert.equal(await page.locator('[data-tones] button').count(), 12);
    assert.equal(await page.locator('[data-shelf] button').count(), 6);
    await page.screenshot({ path: join(OUT_DIR, 'desktop-en.png'), fullPage: true });
    console.log('[e2e] saved desktop-en.png');

    // URL query restoration (?text=...&seed=...)
    await page.goto(`${baseUrl}/root/?text=FORGE%20AI!&seed=42`, { waitUntil: 'load' });
    await waitForReady(page);
    assert.equal(await page.locator('[data-text]').inputValue(), 'FORGE AI!');
    assert.equal(await page.locator('[data-seed-input]').inputValue(), '42');
    console.log('[e2e] URL query restoration OK');

    // 1-click presets across EN / KO / JA / ZH
    for (const presetText of ['망치 데모!', 'ゲーム実験!', '游戏实验室!', 'MAKE IT!']) {
      await page.locator(`[data-preset-text="${presetText}"]`).click();
      await waitForReady(page);
      assert.equal(await page.locator('[data-text]').inputValue(), presetText);
    }
    console.log('[e2e] 1-click presets EN/KO/JA/ZH OK');

    // Custom unbaked KO / JA / ZH input (offline font tracing check)
    for (const sample of ['안녕 포지!', '東京ラボ!', '你好工坊!']) {
      await page.locator('[data-text]').fill(sample);
      await waitForReady(page);
      const count = await page.locator('[data-stage] .mm-wa-letter').count();
      assert.equal(count, [...sample].filter((c) => c.trim()).length);
    }
    console.log('[e2e] custom unbaked KO/JA/ZH tracing OK');

    // Restore preset for deterministic shuffle and edit tests
    await page.locator('[data-preset-text="MAKE IT!"]').click();
    await waitForReady(page);
    const initialSig = await page.evaluate(() =>
      [...document.querySelectorAll('[data-stage] .mm-wa-letter')]
        .sort((a, b) => Number(a.getAttribute('data-sticker-index')) - Number(b.getAttribute('data-sticker-index')))
        .map((el) => [el.getAttribute('data-style'), el.getAttribute('data-tone')]),
    );

    // Shuffle Colors: styles stay identical, tones change
    await page.locator('[data-shuffle="colors"]').click();
    await waitForReady(page);
    const afterColors = await page.evaluate(() =>
      [...document.querySelectorAll('[data-stage] .mm-wa-letter')]
        .sort((a, b) => Number(a.getAttribute('data-sticker-index')) - Number(b.getAttribute('data-sticker-index')))
        .map((el) => [el.getAttribute('data-style'), el.getAttribute('data-tone')]),
    );
    assert.deepEqual(afterColors.map((x) => x[0]), initialSig.map((x) => x[0]));
    assert.notDeepEqual(afterColors.map((x) => x[1]), initialSig.map((x) => x[1]));

    // Shuffle Styles: tones stay identical, styles change
    await page.locator('[data-shuffle="styles"]').click();
    await waitForReady(page);
    const afterStyles = await page.evaluate(() =>
      [...document.querySelectorAll('[data-stage] .mm-wa-letter')]
        .sort((a, b) => Number(a.getAttribute('data-sticker-index')) - Number(b.getAttribute('data-sticker-index')))
        .map((el) => [el.getAttribute('data-style'), el.getAttribute('data-tone')]),
    );
    assert.deepEqual(afterStyles.map((x) => x[1]), afterColors.map((x) => x[1]));
    assert.notDeepEqual(afterStyles.map((x) => x[0]), afterColors.map((x) => x[0]));

    // Shuffle All: seed updates
    const seedBeforeAll = await page.locator('[data-seed-input]').inputValue();
    await page.locator('[data-shuffle="all"]').click();
    await waitForReady(page);
    assert.notEqual(await page.locator('[data-seed-input]').inputValue(), seedBeforeAll);
    console.log('[e2e] Shuffle All / Colors / Styles OK');

    // Per-glyph click edit (both canvas glyph click and letter button, plus style, palette, tilt, scale)
    await page.locator('[data-stage] [data-sticker-index="0"]').click({ force: true });
    await page.locator('[data-letter-index="0"]').click();
    await page.locator('[data-styles] [data-style="neonTube"]').click();
    await waitForReady(page);
    await page.locator('[data-tones] [data-tone="pink"]').click();
    await waitForReady(page);
    await page.locator('[data-tilt]').fill('-11.5');
    await page.locator('[data-tilt]').dispatchEvent('input');
    await waitForReady(page);
    await page.locator('[data-scale]').fill('1.28');
    await page.locator('[data-scale]').dispatchEvent('input');
    await waitForReady(page);

    const g0 = await page.evaluate(() => {
      const el = document.querySelector('[data-sticker-index="0"]');
      return { style: el?.getAttribute('data-style'), tone: el?.getAttribute('data-tone') };
    });
    assert.deepEqual(g0, { style: 'neonTube', tone: 'pink' });
    console.log('[e2e] per-glyph click edit OK');

    // SVG copy & SVG download
    await page.locator('[data-copy="svg"]').click();
    await page.waitForFunction(() => document.querySelector('[data-composer]')?.getAttribute('data-copied')?.startsWith('svg:'));
    const [svgDownload] = await Promise.all([
      page.waitForEvent('download'),
      page.locator('[data-save="svg"]').click(),
    ]);
    const svgPath = join(OUT_DIR, 'exported.svg');
    await svgDownload.saveAs(svgPath);
    const svgText = readFileSync(svgPath, 'utf8');
    assert.ok(svgText.startsWith('<svg xmlns="http://www.w3.org/2000/svg"'));
    console.log(`[e2e] SVG copy & download OK (${svgText.length} bytes)`);

    // 2400px PNG download — cobalt background
    await page.locator('[data-png-bg="cobalt"]').click();
    const [pngCobaltDl] = await Promise.all([
      page.waitForEvent('download'),
      page.locator('[data-save="png"]').click(),
    ]);
    const pngCobaltPath = join(OUT_DIR, 'exported-cobalt-2400.png');
    await pngCobaltDl.saveAs(pngCobaltPath);
    const cobaltMeta = decodePngMetaAndPixel(readFileSync(pngCobaltPath));
    assert.equal(cobaltMeta.width, 2400);
    assert.deepEqual(cobaltMeta.topLeft, [11, 36, 214, 255]);
    assert.deepEqual(cobaltMeta.row0Sample, [11, 36, 214, 255]);

    // 2400px PNG download — transparent background
    await page.locator('[data-png-bg="transparent"]').click();
    const [pngTransDl] = await Promise.all([
      page.waitForEvent('download'),
      page.locator('[data-save="png"]').click(),
    ]);
    const pngTransPath = join(OUT_DIR, 'exported-transparent-2400.png');
    await pngTransDl.saveAs(pngTransPath);
    const transMeta = decodePngMetaAndPixel(readFileSync(pngTransPath));
    assert.equal(transMeta.width, 2400);
    assert.equal(transMeta.topLeft[3], 0);
    console.log(`[e2e] 2400px PNG cobalt (${cobaltMeta.width}x${cobaltMeta.height}) & transparent (${transMeta.width}x${transMeta.height}) OK`);

    // CLI JSON recipe copy, load, and exact Web <-> CLI round-trip
    await page.locator('[data-copy="recipe"]').click();
    await page.waitForFunction(() => document.querySelector('[data-composer]')?.getAttribute('data-copied')?.startsWith('recipe:'));
    const exportedRecipe = await page.locator('[data-recipe-json]').inputValue();
    const recipeFile = join(OUT_DIR, 'exported-recipe.json');
    writeFileSync(recipeFile, exportedRecipe, 'utf8');

    const cliRaw = execFileSync(process.execPath, [CLI_BIN, 'render', '--picks', recipeFile, '--format', 'svg', '--json'], {
      encoding: 'utf8',
    });
    const cliJson = JSON.parse(cliRaw.trim());
    assert.equal(cliJson.ok, true);
    assert.equal(cliJson.styles[0], 'neonTube');
    assert.equal(cliJson.palettes[0], 'pink');

    // Load recipe back into Web UI after switching to a different word
    await page.locator('[data-preset-text="게임과로봇"]').click();
    await waitForReady(page);
    await page.locator('[data-recipe-json]').fill(exportedRecipe);
    await page.locator('[data-load="recipe"]').click();
    await waitForReady(page);
    assert.equal(await page.locator('[data-text]').inputValue(), JSON.parse(exportedRecipe).text);
    console.log('[e2e] Web <-> CLI JSON recipe round-trip OK');

    // Switch to KO UI toggle and capture desktop-ko.png
    await page.locator('[data-ui-lang="ko"]').click();
    await page.locator('[data-png-bg="cobalt"]').click();
    await page.locator('[data-preset-text="망치 데모!"]').click();
    await waitForReady(page);
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForTimeout(550);
    assert.equal(await page.evaluate(() => document.documentElement.lang), 'ko');
    const koOverflow = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);
    assert.equal(koOverflow, true, 'Desktop KO horizontal overflow detected');
    await page.screenshot({ path: join(OUT_DIR, 'desktop-ko.png'), fullPage: true });
    console.log('[e2e] saved desktop-ko.png');

    await desktopCtx.close();

    // 2. Non-root subpath mount + mobile 390x844 against /tmp/wordart-forge-deploy/mm-play-bundle/
    const mobileCtx = await browser.newContext({
      viewport: { width: 390, height: 844 },
      isMobile: true,
      hasTouch: true,
    });
    const mPage = await mobileCtx.newPage();
    attachMonitors(mPage, 'mobile-subpath');

    await mPage.goto(`${baseUrl}/play/wordart-forge/`, { waitUntil: 'load' });
    await waitForReady(mPage);
    await mPage.waitForTimeout(550);
    const mobileOverflow = await mPage.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    }));
    assert.ok(
      mobileOverflow.scrollWidth <= mobileOverflow.innerWidth,
      `Mobile horizontal overflow: scrollWidth=${mobileOverflow.scrollWidth} > innerWidth=${mobileOverflow.innerWidth}`,
    );
    await mPage.screenshot({ path: join(OUT_DIR, 'mobile-390.png'), fullPage: true });
    console.log(`[e2e] subpath /play/wordart-forge/ mobile-390.png OK (scrollWidth=${mobileOverflow.scrollWidth}/${mobileOverflow.innerWidth})`);

    await mobileCtx.close();

    assert.deepEqual(consoleErrors, [], `Console errors: ${consoleErrors.join('; ')}`);
    assert.deepEqual(pageErrors, [], `Page errors: ${pageErrors.join('; ')}`);
    assert.deepEqual(failedRequests, [], `Failed requests: ${failedRequests.join('; ')}`);
    assert.deepEqual(externalRequests, [], `External requests: ${externalRequests.join('; ')}`);
    assert.deepEqual(badResponses, [], `HTTP >= 400 responses: ${badResponses.join('; ')}`);

    console.log('[e2e] PASS: 0 console errors, 0 page errors, 0 failed/external/4xx requests, 0 horizontal overflow.');
  } finally {
    if (browser) await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error('[e2e] FAIL:', err);
  process.exit(1);
});
