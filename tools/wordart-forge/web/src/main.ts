import './styles/fonts.css';
import './styles/mm-tokens.css';
import './styles/app.css';
import {
  COBALT_HEX,
  compose,
  detectLang,
  GROUP,
  lettersOf,
  PALETTE,
  shuffleColors,
  shuffleStyles,
  STYLES,
  TONES,
  toSvg,
  type Lang,
  type Model,
  type Pick,
} from '../../src/core/index.js';
import { baked } from '../../src/core/baked.js';
import { buildRecipe, parsePicksOrRecipe, serializeRecipe } from '../../src/core/recipe.js';
import { traced } from '../../src/browser/trace.js';
import { UI_STRINGS, type UiLang } from './i18n.js';
import { burstFrom } from './kinetic.js';

const PNG_WIDTH = 2400;

interface Preset {
  text: string;
  seed: number;
  lang: Lang;
  tag: string;
}

const PRESETS: readonly Preset[] = [
  { text: 'MAKE IT!', seed: 6, lang: 'en', tag: 'EN' },
  { text: 'FORGE 02', seed: 11, lang: 'en', tag: 'EN' },
  { text: '망치 데모!', seed: 7, lang: 'ko', tag: 'KO' },
  { text: '게임과로봇', seed: 9, lang: 'ko', tag: 'KO' },
  { text: 'ゲーム実験!', seed: 5, lang: 'ja', tag: 'JA' },
  { text: '游戏实验室!', seed: 8, lang: 'zh', tag: 'ZH' },
];

const rootMount = document.getElementById('app');
if (!rootMount) throw new Error('Missing #app root element.');
const app: HTMLElement = rootMount;

let uiLang: UiLang = 'en';
let text = 'MAKE IT!';
let seed = 6;
let picks: Pick[] = [];
let selected = 0;
let pngBg: 'transparent' | 'cobalt' = 'cobalt';
let model: Model | undefined;
let renderSeq = 0;
let colorShuffleCount = 1;
let styleShuffleCount = 1;

const params = new URLSearchParams(window.location.search);
const qText = params.get('text');
const qSeed = params.get('seed');
if (qText && qText.trim().length > 0) {
  text = qText.trim().slice(0, 24);
}
if (qSeed && /^-?\d+$/.test(qSeed.trim())) {
  const parsedSeed = Number(qSeed.trim());
  if (Number.isSafeInteger(parsedSeed)) seed = parsedSeed;
}

const glyphSource = traced(baked);

app.innerHTML = `
  <header class="wf-bar">
    <div class="wf-wrap wf-bar__in">
      <div class="wf-brand">
        <img class="mm-icon" src="./hammer.png" alt="" width="32" height="32" />
        <span class="wf-brand__title">WordArt Forge</span>
        <span class="mm-tag">v0.1</span>
      </div>
      <div class="wf-bar__right">
        <span class="wf-badge" data-i18n="badge"></span>
        <div class="mm-tabs" role="group" aria-label="UI language">
          <button type="button" data-ui-lang="en" aria-pressed="true">EN</button>
          <button type="button" data-ui-lang="ko" aria-pressed="false">KO</button>
        </div>
      </div>
    </div>
  </header>

  <main class="wf-wrap wf-main" data-composer>
    <div class="wf-intro">
      <h1 data-i18n="headline"></h1>
      <p data-i18n="subtitle"></p>
    </div>

    <div class="wf-grid">
      <section class="wf-left">
        <div class="wf-stage-shell">
          <div class="wf-stage" data-stage role="img" aria-live="polite"></div>
          <div class="wf-stage-meta">
            <span data-i18n="stageHint"></span>
            <span class="mm-data"><strong data-svg-metrics></strong></span>
          </div>
        </div>

        <div class="wf-shelf-box">
          <div class="wf-section-label"><span data-i18n="presetsLabel"></span></div>
          <div class="wf-shelf" data-shelf></div>
        </div>
      </section>

      <section class="wf-panel mm-rpg-frame">
        <div class="wf-row">
          <label class="wf-field">
            <span data-i18n="textLabel"></span>
            <span class="mm-px-well"><input class="mm-focus" type="text" maxlength="24" autocomplete="off" spellcheck="false" data-text /></span>
          </label>
          <label class="wf-field wf-field--seed">
            <span data-i18n="seedLabel"></span>
            <span class="mm-px-well"><input class="mm-focus" type="number" step="1" data-seed-input /></span>
          </label>
        </div>

        <div class="wf-shuffles">
          <button class="mm-btn mm-btn-primary" type="button" data-shuffle="all"></button>
          <button class="mm-btn mm-btn-secondary mm-btn--sm" type="button" data-shuffle="colors"></button>
          <button class="mm-btn mm-btn-secondary mm-btn--sm" type="button" data-shuffle="styles"></button>
        </div>

        <div class="wf-group-block">
          <span class="wf-section-label"><span data-i18n="lettersLabel"></span></span>
          <div class="wf-letters" role="group" data-letters></div>
        </div>

        <div class="wf-group-block">
          <span class="wf-section-label"><span data-i18n="stylesLabel"></span></span>
          <div class="wf-styles mm-tabs" role="group" data-styles></div>
        </div>

        <div class="wf-group-block">
          <span class="wf-section-label"><span data-i18n="palettesLabel"></span></span>
          <div class="wf-tones" role="group" data-tones></div>
        </div>

        <div class="wf-sliders">
          <label class="wf-slider">
            <span class="wf-slider__head"><span data-i18n="tiltLabel"></span><strong data-tilt-val>0°</strong></span>
            <input type="range" min="-25" max="25" step="0.5" value="0" data-tilt />
          </label>
          <label class="wf-slider">
            <span class="wf-slider__head"><span data-i18n="scaleLabel"></span><strong data-scale-val>1.00×</strong></span>
            <input type="range" min="0.5" max="1.6" step="0.02" value="1" data-scale />
          </label>
          <button class="mm-btn mm-btn-secondary mm-btn--sm" type="button" data-reset-glyph></button>
        </div>

        <div class="wf-exports">
          <div class="wf-export-row">
            <button class="mm-btn mm-btn-secondary mm-btn--sm" type="button" data-copy="svg"></button>
            <button class="mm-btn mm-btn-secondary mm-btn--sm" type="button" data-save="svg"></button>
          </div>
          <div class="wf-export-row">
            <div class="wf-bg-toggle">
              <span class="wf-bg-toggle__label" data-i18n="pngBgLabel"></span>
              <div class="mm-tabs" role="group" data-png-bg-group>
                <button type="button" data-png-bg="transparent" aria-pressed="false"></button>
                <button type="button" data-png-bg="cobalt" aria-pressed="true"></button>
              </div>
            </div>
            <button class="mm-btn mm-btn-primary mm-btn--sm" type="button" data-save="png"></button>
          </div>
          <div class="wf-state" role="status" aria-live="polite" data-state></div>
        </div>
      </section>
    </div>

    <section class="wf-recipe mm-rpg-frame">
      <div class="wf-recipe__head">
        <span class="wf-section-label"><span data-i18n="recipeTitle"></span></span>
        <div class="wf-recipe__actions">
          <button class="mm-btn mm-btn-secondary mm-btn--sm" type="button" data-copy="recipe"></button>
          <button class="mm-btn mm-btn-secondary mm-btn--sm" type="button" data-load="recipe"></button>
          <label class="mm-btn mm-btn-secondary mm-btn--sm wf-file-label">
            <span data-i18n="importRecipe"></span>
            <input class="wf-file-input" type="file" accept=".json,application/json" data-import-recipe />
          </label>
        </div>
      </div>
      <textarea class="mm-focus" rows="5" spellcheck="false" aria-label="CLI JSON recipe" data-recipe-json></textarea>
      <p class="wf-cli-hint"><span data-i18n="cliHintPrefix"></span> <code>wordart-forge render --picks recipe.json --format png --width 2400 --out wordart.png</code></p>
    </section>
  </main>

  <footer class="wf-foot">
    <div class="wf-wrap wf-foot__in">
      <span data-i18n="footerLeft"></span>
      <span data-i18n="footerRight"></span>
    </div>
  </footer>
`;

const q = <T extends HTMLElement>(sel: string): T => {
  const el = app.querySelector<T>(sel);
  if (!el) throw new Error(`Missing element: ${sel}`);
  return el;
};

const rootEl = q<HTMLElement>('[data-composer]');
const stageEl = q<HTMLElement>('[data-stage]');
const shelfEl = q<HTMLElement>('[data-shelf]');
const textInput = q<HTMLInputElement>('[data-text]');
const seedInput = q<HTMLInputElement>('[data-seed-input]');
const lettersEl = q<HTMLElement>('[data-letters]');
const stylesEl = q<HTMLElement>('[data-styles]');
const tonesEl = q<HTMLElement>('[data-tones]');
const tiltInput = q<HTMLInputElement>('[data-tilt]');
const scaleInput = q<HTMLInputElement>('[data-scale]');
const tiltValEl = q<HTMLElement>('[data-tilt-val]');
const scaleValEl = q<HTMLElement>('[data-scale-val]');
const stateEl = q<HTMLElement>('[data-state]');
const metricsEl = q<HTMLElement>('[data-svg-metrics]');
const recipeArea = q<HTMLTextAreaElement>('[data-recipe-json]');
const importInput = q<HTMLInputElement>('[data-import-recipe]');

textInput.value = text;
seedInput.value = String(seed);

const s = () => UI_STRINGS[uiLang];

function setStatus(msg: string, isError = false): void {
  stateEl.textContent = msg;
  stateEl.dataset.error = String(isError);
}

function syncUrl(): void {
  const url = new URL(window.location.href);
  url.searchParams.set('text', text);
  url.searchParams.set('seed', String(seed));
  window.history.replaceState(null, '', url.toString());
}

function currentRecipeJson(): string {
  const effectiveLang = detectLang(text);
  const fullPicks = model
    ? model.stickers.map((st, idx) => ({
        ...(picks[idx] ?? {}),
        style: st.style,
        tone: st.tone,
        face: st.face,
        tilt: st.tilt,
        scale: st.scale,
        lift: st.lift,
        overlap: st.overlap,
        z: st.z,
        ...(st.join ? { join: true } : {}),
      }))
    : picks;
  const recipe = buildRecipe({
    text,
    seed,
    lang: effectiveLang,
    bg: pngBg,
    width: PNG_WIDTH,
    picks: fullPicks,
  });
  return serializeRecipe(recipe, true);
}

function syncStaticControls(): void {
  const str = s();
  document.documentElement.lang = uiLang;
  document.title = str.pageTitle;
  for (const el of app.querySelectorAll<HTMLElement>('[data-i18n]')) {
    const key = el.dataset.i18n as keyof typeof str;
    const val = str[key];
    if (typeof val === 'string') el.textContent = val;
  }
  q('[data-shuffle="all"]').textContent = str.shuffleAll;
  q('[data-shuffle="colors"]').textContent = str.shuffleColors;
  q('[data-shuffle="styles"]').textContent = str.shuffleStyles;
  q('[data-reset-glyph]').textContent = str.resetGlyph;
  q('[data-copy="svg"]').textContent = str.copySvg;
  q('[data-save="svg"]').textContent = str.downloadSvg;
  q('[data-png-bg="transparent"]').textContent = str.bgTransparent;
  q('[data-png-bg="cobalt"]').textContent = str.bgCobalt;
  q('[data-save="png"]').textContent = str.downloadPng;
  q('[data-copy="recipe"]').textContent = str.copyRecipe;
  q('[data-load="recipe"]').textContent = str.loadRecipe;

  for (const btn of app.querySelectorAll<HTMLButtonElement>('[data-ui-lang]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.uiLang === uiLang));
  }
  for (const btn of app.querySelectorAll<HTMLButtonElement>('[data-png-bg]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.pngBg === pngBg));
  }
  stageEl.classList.toggle('wf-stage--transparent', pngBg === 'transparent');

  stylesEl.replaceChildren(
    ...STYLES.map((styleId) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.style = styleId;
      b.setAttribute('aria-pressed', 'false');
      const grp = document.createElement('span');
      grp.className = 'wf-style-grp';
      grp.textContent = GROUP[styleId];
      b.append(grp, str.styleName(styleId));
      b.addEventListener('click', () => {
        if (!model) return;
        const nextPick: Pick = {
          ...(picks[selected] ?? {}),
          style: styleId,
          face: undefined,
          tone: undefined,
        };
        picks[selected] = nextPick;
        void render(false);
      });
      return b;
    }),
  );

  tonesEl.replaceChildren(
    ...TONES.map((toneId) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'mm-focus';
      b.dataset.tone = toneId;
      b.setAttribute('aria-pressed', 'false');
      b.setAttribute('aria-label', str.toneName(toneId));
      b.title = str.toneName(toneId);
      const grad = PALETTE[toneId].stops.map(([at, c]) => `${c} ${Math.round(at * 100)}%`).join(',');
      b.style.setProperty('--g', `linear-gradient(${grad})`);
      b.addEventListener('click', () => {
        if (!model) return;
        const cur = model.stickers[selected];
        if (!cur) return;
        picks[selected] = {
          ...(picks[selected] ?? {}),
          style: picks[selected]?.style ?? cur.style,
          tone: toneId,
        };
        void render(false);
      });
      return b;
    }),
  );

  renderSelection();
}

function renderSelection(): void {
  if (!model || !model.stickers.length) return;
  selected = Math.max(0, Math.min(selected, model.stickers.length - 1));
  const cur = model.stickers[selected];
  if (!cur) return;

  [...lettersEl.children].forEach((node, idx) => {
    node.setAttribute('aria-pressed', String(idx === selected));
  });
  for (const el of stageEl.querySelectorAll<SVGElement>('[data-sticker-index]')) {
    el.dataset.selected = String(Number(el.dataset.stickerIndex) === selected);
  }
  for (const b of stylesEl.querySelectorAll<HTMLButtonElement>('[data-style]')) {
    b.setAttribute('aria-pressed', String(b.dataset.style === cur.style));
  }
  for (const b of tonesEl.querySelectorAll<HTMLButtonElement>('[data-tone]')) {
    b.setAttribute('aria-pressed', String(b.dataset.tone === cur.tone));
  }
  tiltInput.value = String(Math.round(cur.tilt * 10) / 10);
  tiltValEl.textContent = `${(Math.round(cur.tilt * 10) / 10).toFixed(1)}°`;
  scaleInput.value = String(Math.round(cur.scale * 100) / 100);
  scaleValEl.textContent = `${cur.scale.toFixed(2)}×`;
}

function renderLetterButtons(): void {
  if (!model) return;
  const str = s();
  lettersEl.replaceChildren(
    ...model.stickers.map((st, idx) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'wf-letter-btn mm-focus';
      b.dataset.letterIndex = String(idx);
      b.setAttribute('aria-pressed', String(idx === selected));
      const chEl = document.createElement('b');
      chEl.textContent = st.ch;
      const lbl = document.createElement('span');
      lbl.textContent = str.styleName(st.style);
      b.append(chEl, lbl);
      b.addEventListener('click', () => {
        selected = idx;
        renderSelection();
      });
      return b;
    }),
  );
}

async function renderPresets(): Promise<void> {
  const wanted = PRESETS.flatMap((p) => {
    const preview = compose(p.text, { seed: p.seed, glyphs: glyphSource.get });
    return preview.stickers.map((st) => ({ face: st.face, ch: st.ch, lang: p.lang }));
  });
  // Group trace loads per language so JA and ZH prioritize their own CJK font slot.
  const byLang = new Map<Lang, { face: typeof wanted[number]['face']; ch: string }[]>();
  for (const item of wanted) {
    const list = byLang.get(item.lang) ?? [];
    list.push({ face: item.face, ch: item.ch });
    byLang.set(item.lang, list);
  }
  for (const [lang, list] of byLang) {
    await glyphSource.ready(list, lang);
  }
  shelfEl.replaceChildren(
    ...PRESETS.map((p) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'wf-preset mm-focus';
      btn.dataset.presetText = p.text;
      btn.dataset.presetSeed = String(p.seed);
      btn.setAttribute('aria-label', `${p.tag}: ${p.text}`);
      const m = compose(p.text, { seed: p.seed, glyphs: glyphSource.get });
      const art = document.createElement('span');
      art.className = 'mm-wordart';
      art.innerHTML = toSvg(m);
      const meta = document.createElement('span');
      meta.className = 'wf-preset__meta';
      meta.textContent = `${p.tag} · ${p.text} #${p.seed}`;
      btn.append(art, meta);
      btn.addEventListener('click', () => {
        text = p.text;
        seed = p.seed;
        picks = [];
        selected = 0;
        textInput.value = text;
        seedInput.value = String(seed);
        void render(true);
      });
      return btn;
    }),
  );
}

async function render(animate = true): Promise<void> {
  const mine = ++renderSeq;
  const activeText = text.trim() || 'MM';
  const lang = detectLang(activeText);
  setStatus(s().statusTracing);

  const preview = compose(activeText, { seed, picks, glyphs: glyphSource.get });
  await glyphSource.ready(preview.stickers, lang);
  if (mine !== renderSeq) return;

  model = compose(activeText, { seed, picks, glyphs: glyphSource.get });
  const svgMarkup = toSvg(model, { interactive: true });
  stageEl.setAttribute('aria-label', activeText);
  stageEl.innerHTML = `<span class="mm-wordart${animate ? ' is-struck' : ''}">${svgMarkup}</span>`;

  for (const el of stageEl.querySelectorAll<SVGElement>('[data-sticker-index]')) {
    el.addEventListener('click', () => {
      selected = Number(el.dataset.stickerIndex);
      renderSelection();
    });
  }

  renderLetterButtons();
  renderSelection();
  recipeArea.value = currentRecipeJson();
  recipeArea.scrollTop = 0;
  const kb = (toSvg(model, { standalone: true }).length / 1024).toFixed(1);
  metricsEl.textContent = `${activeText} · #${seed} · ${kb} KB`;
  setStatus(s().statusReady(kb, model.stickers.length));
  syncUrl();
}

async function copyText(content: string): Promise<void> {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(content);
      return;
    } catch {
      // Fall back to hidden textarea when clipboard permission is unavailable.
    }
  }
  const helper = document.createElement('textarea');
  helper.value = content;
  helper.style.cssText = 'position:fixed;left:-9999px;top:0;opacity:0';
  document.body.append(helper);
  helper.select();
  document.execCommand('copy');
  helper.remove();
}

function downloadBlob(blob: Blob, ext: string): void {
  const slug = text.replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-|-$/g, '') || 'wordart';
  const filename = `wordart-${slug}-${seed}.${ext}`;
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  rootEl.dataset.saved = `${ext}:${blob.size}`;
  setStatus(s().statusSaved(filename, (blob.size / 1024).toFixed(0)));
}

function applyRecipeJson(raw: string): void {
  try {
    const parsed = parsePicksOrRecipe(raw);
    if (parsed.text && parsed.text.trim()) {
      text = parsed.text.trim().slice(0, 24);
      textInput.value = text;
    }
    if (parsed.seed !== undefined) {
      seed = parsed.seed;
      seedInput.value = String(seed);
    }
    if (parsed.bg === 'transparent' || parsed.bg === 'cobalt') {
      pngBg = parsed.bg;
      for (const btn of app.querySelectorAll<HTMLButtonElement>('[data-png-bg]')) {
        btn.setAttribute('aria-pressed', String(btn.dataset.pngBg === pngBg));
      }
      stageEl.classList.toggle('wf-stage--transparent', pngBg === 'transparent');
    }
    picks = parsed.picks;
    selected = 0;
    void render(true).then(() => {
      setStatus(s().statusLoadedRecipe);
    });
  } catch (err) {
    setStatus(s().statusError(err instanceof Error ? err.message : String(err)), true);
  }
}

// Event wiring
for (const btn of app.querySelectorAll<HTMLButtonElement>('[data-ui-lang]')) {
  btn.addEventListener('click', () => {
    uiLang = btn.dataset.uiLang === 'ko' ? 'ko' : 'en';
    syncStaticControls();
    renderLetterButtons();
    renderSelection();
    if (model) {
      const kb = (toSvg(model, { standalone: true }).length / 1024).toFixed(1);
      setStatus(s().statusReady(kb, model.stickers.length));
    }
  });
}

textInput.addEventListener('input', () => {
  text = textInput.value.trim() || 'MM';
  picks = picks.slice(0, lettersOf(text).length);
  void render(false);
});

seedInput.addEventListener('change', () => {
  const v = Number(seedInput.value);
  if (Number.isSafeInteger(v)) {
    seed = v;
    void render(true);
  }
});

q<HTMLButtonElement>('[data-shuffle="all"]').addEventListener('click', (ev) => {
  burstFrom(ev.currentTarget as HTMLElement, 12);
  seed = (Math.floor(Math.random() * 999999) + 1) | 0;
  seedInput.value = String(seed);
  picks = [];
  void render(true);
});

q<HTMLButtonElement>('[data-shuffle="colors"]').addEventListener('click', (ev) => {
  if (!model) return;
  burstFrom(ev.currentTarget as HTMLElement, 8);
  colorShuffleCount++;
  picks = shuffleColors(model.stickers, seed * 97 + colorShuffleCount * 1315423911);
  void render(false);
});

q<HTMLButtonElement>('[data-shuffle="styles"]').addEventListener('click', (ev) => {
  if (!model) return;
  burstFrom(ev.currentTarget as HTMLElement, 8);
  styleShuffleCount++;
  picks = shuffleStyles(model.stickers, seed * 131 + styleShuffleCount * 2654435761);
  void render(true);
});

tiltInput.addEventListener('input', () => {
  if (!model) return;
  const val = Number(tiltInput.value);
  tiltValEl.textContent = `${val.toFixed(1)}°`;
  picks[selected] = { ...(picks[selected] ?? {}), tilt: val };
  void render(false);
});

scaleInput.addEventListener('input', () => {
  if (!model) return;
  const val = Number(scaleInput.value);
  scaleValEl.textContent = `${val.toFixed(2)}×`;
  picks[selected] = { ...(picks[selected] ?? {}), scale: val };
  void render(false);
});

q<HTMLButtonElement>('[data-reset-glyph]').addEventListener('click', () => {
  if (!model) return;
  picks[selected] = {};
  void render(false).then(() => setStatus(s().statusResetGlyph));
});

for (const btn of app.querySelectorAll<HTMLButtonElement>('[data-png-bg]')) {
  btn.addEventListener('click', () => {
    pngBg = btn.dataset.pngBg === 'transparent' ? 'transparent' : 'cobalt';
    for (const other of app.querySelectorAll<HTMLButtonElement>('[data-png-bg]')) {
      other.setAttribute('aria-pressed', String(other.dataset.pngBg === pngBg));
    }
    stageEl.classList.toggle('wf-stage--transparent', pngBg === 'transparent');
    recipeArea.value = currentRecipeJson();
  });
}

q<HTMLButtonElement>('[data-copy="svg"]').addEventListener('click', async () => {
  if (!model) return;
  const bgHex = pngBg === 'cobalt' ? COBALT_HEX : undefined;
  const svg = toSvg(model, { standalone: true, background: bgHex });
  await copyText(svg);
  rootEl.dataset.copied = `svg:${svg.length}`;
  setStatus(s().statusCopiedSvg);
});

q<HTMLButtonElement>('[data-save="svg"]').addEventListener('click', () => {
  if (!model) return;
  const bgHex = pngBg === 'cobalt' ? COBALT_HEX : undefined;
  const svg = toSvg(model, { standalone: true, background: bgHex });
  downloadBlob(new Blob([svg], { type: 'image/svg+xml' }), 'svg');
});

q<HTMLButtonElement>('[data-save="png"]').addEventListener('click', async () => {
  if (!model) return;
  const bgHex = pngBg === 'cobalt' ? COBALT_HEX : undefined;
  const height = Math.max(1, Math.round((PNG_WIDTH * model.box[3]) / model.box[2]));
  // Draw transparent SVG over an explicit solid fillRect to avoid SVG rect sRGB rounding drift.
  const svg = toSvg(model, { standalone: true, width: PNG_WIDTH });
  const img = new Image();
  img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
  await img.decode();
  const canvas = document.createElement('canvas');
  canvas.width = PNG_WIDTH;
  canvas.height = height;
  const ctx2d = canvas.getContext('2d');
  if (!ctx2d) throw new Error('Could not acquire 2D canvas context.');
  if (bgHex) {
    ctx2d.fillStyle = bgHex;
    ctx2d.fillRect(0, 0, canvas.width, canvas.height);
  }
  ctx2d.drawImage(img, 0, 0, canvas.width, canvas.height);
  await new Promise<void>((resolve) => {
    canvas.toBlob((blob) => {
      if (blob) downloadBlob(blob, 'png');
      resolve();
    }, 'image/png');
  });
});

q<HTMLButtonElement>('[data-copy="recipe"]').addEventListener('click', async () => {
  const jsonText = currentRecipeJson();
  recipeArea.value = jsonText;
  await copyText(jsonText);
  rootEl.dataset.copied = `recipe:${jsonText.length}`;
  setStatus(s().statusCopiedRecipe);
});

q<HTMLButtonElement>('[data-load="recipe"]').addEventListener('click', () => {
  applyRecipeJson(recipeArea.value);
});

importInput.addEventListener('change', async () => {
  const file = importInput.files?.[0];
  if (!file) return;
  const raw = await file.text();
  recipeArea.value = raw;
  applyRecipeJson(raw);
  importInput.value = '';
});

syncStaticControls();
void renderPresets();
void render(true);
