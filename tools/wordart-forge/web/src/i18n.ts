import { GROUP_LABELS, STYLE_SPEC, TONE_LABELS, type Group, type Style, type Tone } from '../../src/core/index.js';

export type UiLang = 'en' | 'ko';

export interface UiStrings {
  pageTitle: string;
  headline: string;
  subtitle: string;
  badge: string;
  textLabel: string;
  seedLabel: string;
  shuffleAll: string;
  shuffleColors: string;
  shuffleStyles: string;
  lettersLabel: string;
  stylesLabel: string;
  palettesLabel: string;
  tiltLabel: string;
  scaleLabel: string;
  resetGlyph: string;
  copySvg: string;
  downloadSvg: string;
  pngBgLabel: string;
  bgTransparent: string;
  bgCobalt: string;
  downloadPng: string;
  presetsLabel: string;
  stageHint: string;
  recipeTitle: string;
  copyRecipe: string;
  loadRecipe: string;
  importRecipe: string;
  cliHintPrefix: string;
  footerLeft: string;
  footerRight: string;
  statusCopiedSvg: string;
  statusCopiedRecipe: string;
  statusLoadedRecipe: string;
  statusResetGlyph: string;
  statusSaved: (file: string, kb: string) => string;
  statusReady: (kb: string, count: number) => string;
  statusTracing: string;
  statusError: (msg: string) => string;
  groupName: (g: Group) => string;
  styleName: (s: Style) => string;
  toneName: (t: Tone) => string;
}

const en: UiStrings = {
  pageTitle: 'WordArt Forge — Mediocre Maker',
  headline: 'A different typeface and material for every letter',
  subtitle: '100% offline vector engine · zero external font requests · Web <-> CLI JSON recipes',
  badge: '15 STYLES · 12 PALETTES · 8 FACES',
  textLabel: 'Word / phrase',
  seedLabel: 'Seed',
  shuffleAll: 'Shuffle All',
  shuffleColors: 'Shuffle Colors',
  shuffleStyles: 'Shuffle Styles',
  lettersLabel: 'Click a letter (or on stage)',
  stylesLabel: 'Art style (15)',
  palettesLabel: 'Palette (12)',
  tiltLabel: 'Tilt',
  scaleLabel: 'Scale',
  resetGlyph: 'Reset glyph',
  copySvg: 'Copy SVG',
  downloadSvg: 'Download SVG',
  pngBgLabel: 'PNG bg',
  bgTransparent: 'Transparent',
  bgCobalt: 'Cobalt',
  downloadPng: 'Download 2400px PNG',
  presetsLabel: 'One-click presets (EN / KO / JA / ZH)',
  stageHint: 'Click any letter on the canvas to edit its style, palette, tilt, or scale.',
  recipeTitle: 'CLI-compatible JSON recipe',
  copyRecipe: 'Copy Recipe',
  loadRecipe: 'Load Recipe',
  importRecipe: 'Import JSON',
  cliHintPrefix: 'Render identically from CLI:',
  footerLeft: 'WordArt Forge · MIT License · Local offline SVG & 2400px PNG export',
  footerRight: 'OFL-1.1 & Apache-2.0 display fonts bundled locally',
  statusCopiedSvg: 'SVG copied to clipboard.',
  statusCopiedRecipe: 'CLI JSON recipe copied to clipboard.',
  statusLoadedRecipe: 'Recipe loaded and applied.',
  statusResetGlyph: 'Reset glyph overrides.',
  statusSaved: (file, kb) => `Saved ${file} (${kb} KB)`,
  statusReady: (kb, count) => `${count} glyphs · ${kb} KB SVG`,
  statusTracing: 'Tracing glyphs…',
  statusError: (msg) => `Error: ${msg}`,
  groupName: (g) => GROUP_LABELS[g].en,
  styleName: (s) => STYLE_SPEC[s].label.en,
  toneName: (t) => TONE_LABELS[t].en,
};

const ko: UiStrings = {
  pageTitle: 'WordArt Forge — 워드아트 합성기',
  headline: '글자마다 다른 글꼴, 다른 재질',
  subtitle: '100% 오프라인 벡터 엔진 · 외부 폰트 요청 0건 · Web <-> CLI JSON 레시피 호환',
  badge: '15 스타일 · 12 팔레트 · 8 글자꼴',
  textLabel: '낱말 / 문구',
  seedLabel: '시드',
  shuffleAll: '전체 섞기',
  shuffleColors: '색상만 섞기',
  shuffleStyles: '스타일만 섞기',
  lettersLabel: '글자 선택 (캔버스 클릭 가능)',
  stylesLabel: '아트 스타일 (15)',
  palettesLabel: '팔레트 (12)',
  tiltLabel: '기울기',
  scaleLabel: '크기',
  resetGlyph: '글자 초기화',
  copySvg: 'SVG 복사',
  downloadSvg: 'SVG 저장',
  pngBgLabel: 'PNG 배경',
  bgTransparent: '투명',
  bgCobalt: '코발트',
  downloadPng: '2400px PNG 저장',
  presetsLabel: '원클릭 프리셋 (EN / KO / JA / ZH)',
  stageHint: '캔버스에서 글자를 클릭해 스타일, 팔레트, 기울기, 크기를 바로 편집할 수 있습니다.',
  recipeTitle: 'CLI 호환 JSON 레시피',
  copyRecipe: '레시피 복사',
  loadRecipe: '레시피 불러오기',
  importRecipe: 'JSON 가져오기',
  cliHintPrefix: 'CLI에서 동일하게 렌더링:',
  footerLeft: 'WordArt Forge · MIT 라이선스 · 로컬 오프라인 SVG 및 2400px PNG 내보내기',
  footerRight: 'OFL-1.1 / Apache-2.0 표시 서체 로컬 번들',
  statusCopiedSvg: 'SVG를 클립보드에 복사했습니다.',
  statusCopiedRecipe: 'CLI JSON 레시피를 클립보드에 복사했습니다.',
  statusLoadedRecipe: '레시피를 불러와 적용했습니다.',
  statusResetGlyph: '선택한 글자 재정의를 초기화했습니다.',
  statusSaved: (file, kb) => `${file} 저장 완료 (${kb} KB)`,
  statusReady: (kb, count) => `${count}자 · ${kb} KB SVG`,
  statusTracing: '글자 윤곽 추출 중…',
  statusError: (msg) => `오류: ${msg}`,
  groupName: (g) => GROUP_LABELS[g].ko,
  styleName: (s) => STYLE_SPEC[s].label.ko,
  toneName: (t) => TONE_LABELS[t].ko,
};

export const UI_STRINGS: Record<UiLang, UiStrings> = { en, ko };
