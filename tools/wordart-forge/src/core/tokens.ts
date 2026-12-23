export type Style =
  | 'extrude3d'
  | 'chrome80s'
  | 'gelBalloon'
  | 'baroqueGold'
  | 'graffitiSlash'
  | 'speedWing'
  | 'neonTube'
  | 'glassArrow'
  | 'arcadeButton'
  | 'plushStar'
  | 'joystickProp'
  | 'boltProp'
  | 'enamelBadge'
  | 'ransomCutout'
  | 'pixelMosaic';

export type Group = 'A' | 'B' | 'C' | 'D';

export type Face =
  | 'bubble'
  | 'heavy'
  | 'brush'
  | 'slash'
  | 'serif'
  | 'italic'
  | 'sign'
  | 'pixel';

export type Tone =
  | 'sunset'
  | 'acid'
  | 'cherry'
  | 'jelly'
  | 'gold'
  | 'fire'
  | 'pink'
  | 'ice'
  | 'violet'
  | 'press'
  | 'rainbow'
  | 'crt';

export type Lang = 'en' | 'ko' | 'ja' | 'zh';
export type LangOption = Lang | 'auto';

export type Stop = readonly [number, string];

export interface Palette {
  hi: string;
  base: string;
  lo: string;
  deep: string;
  stops: readonly [Stop, Stop, ...Stop[]];
}

export interface StyleMeta {
  group: Group;
  face: Face;
  tones: readonly Tone[];
  label: { en: string; ko: string };
}

export interface FaceFontMeta {
  ko: string;
  en: string;
  ja: string;
  zh: string;
  licenses: { ko: string; en: string; ja: string; zh: string };
}

export const COBALT_HEX = '#0B24D6';

export const RHYTHM = {
  tilt: [2, 11] as const,
  lift: [0, 6] as const,
  scale: [0.9, 1.16] as const,
  overlap: [0.06, 0.14] as const,
  space: 22,
  join: [0.68, 0.76] as const,
};

export const GROUP_LABELS: Record<Group, { en: string; ko: string }> = {
  A: { en: 'Solid 3D', ko: '프레임 없는 입체' },
  B: { en: 'Lines of light', ko: '발광선' },
  C: { en: 'Objects', ko: '오브젝트' },
  D: { en: 'Cutout & pixel', ko: '콜라주와 픽셀' },
};

export const TONE_LABELS: Record<Tone, { en: string; ko: string }> = {
  sunset: { en: 'Sunset chrome', ko: '석양 크롬' },
  acid: { en: 'Neon lime', ko: '네온 라임' },
  cherry: { en: 'Cherry candy', ko: '체리 캔디' },
  jelly: { en: 'Gold jelly', ko: '황금 젤리' },
  gold: { en: 'Antique gold', ko: '앤티크 골드' },
  fire: { en: 'Flame', ko: '불꽃' },
  pink: { en: 'Hot pink', ko: '핫핑크' },
  ice: { en: 'Ice', ko: '아이스' },
  violet: { en: 'Gothic purple', ko: '고딕 퍼플' },
  press: { en: 'Halftone paper', ko: '망점 종이' },
  rainbow: { en: 'Rainbow', ko: '무지개' },
  crt: { en: 'CRT', ko: 'CRT' },
};

export const PALETTE: Record<Tone, Palette> = {
  sunset: {
    hi: '#E9FBFF',
    base: '#8FD8FF',
    lo: '#FF5FC8',
    deep: '#2A0F5C',
    stops: [
      [0, '#6FC9FF'],
      [0.3, '#DDF7FF'],
      [0.47, '#FFFFFF'],
      [0.5, '#1C2560'],
      [0.62, '#5B4AA8'],
      [0.82, '#FF5FC8'],
      [1, '#FFD9F2'],
    ],
  },
  acid: {
    hi: '#E9FF9C',
    base: '#6BFF1A',
    lo: '#12A53A',
    deep: '#00431C',
    stops: [
      [0, '#D9FF5A'],
      [0.42, '#6BFF1A'],
      [1, '#00A53C'],
    ],
  },
  cherry: {
    hi: '#FFC2C9',
    base: '#FF2A4B',
    lo: '#B80028',
    deep: '#560013',
    stops: [
      [0, '#FF6A7C'],
      [0.4, '#FF2A4B'],
      [1, '#C4002C'],
    ],
  },
  jelly: {
    hi: '#FFF9B0',
    base: '#FFD21F',
    lo: '#FF6B00',
    deep: '#6B2600',
    stops: [
      [0, '#FFF066'],
      [0.5, '#FFC21A'],
      [1, '#FF7A00'],
    ],
  },
  gold: {
    hi: '#FFF7B2',
    base: '#F2B82E',
    lo: '#9E5A00',
    deep: '#3E1D00',
    stops: [
      [0, '#FFF7B2'],
      [0.3, '#F6C33C'],
      [0.5, '#A96306'],
      [0.56, '#FFE98C'],
      [0.8, '#D9931C'],
      [1, '#9E5A00'],
    ],
  },
  fire: {
    hi: '#FFF8A8',
    base: '#FF7A00',
    lo: '#FF1A75',
    deep: '#4A0030',
    stops: [
      [0, '#FFF22B'],
      [0.5, '#FF7A00'],
      [1, '#FF1A75'],
    ],
  },
  pink: {
    hi: '#FFD3F0',
    base: '#FF3EB5',
    lo: '#D1128F',
    deep: '#5E0648',
    stops: [
      [0, '#FFA6E0'],
      [0.45, '#FF4FBC'],
      [1, '#E0149A'],
    ],
  },
  ice: {
    hi: '#F2FEFF',
    base: '#86E4FF',
    lo: '#2C93F0',
    deep: '#0A3488',
    stops: [
      [0, '#D6F8FF'],
      [0.45, '#6CD8FF'],
      [1, '#2E8DF2'],
    ],
  },
  violet: {
    hi: '#F6CCFF',
    base: '#D86BFF',
    lo: '#7A1BE0',
    deep: '#240066',
    stops: [
      [0, '#E58CFF'],
      [0.45, '#9A35F2'],
      [1, '#4A07B0'],
    ],
  },
  press: {
    hi: '#FFFFFF',
    base: '#FFF3D0',
    lo: '#FF4438',
    deep: '#15131F',
    stops: [
      [0, '#FFFBEB'],
      [1, '#FFE9B8'],
    ],
  },
  rainbow: {
    hi: '#FFFFFF',
    base: '#FFD93B',
    lo: '#FF4FA3',
    deep: '#3A0A66',
    stops: [
      [0, '#FF4FA3'],
      [0.22, '#FF8A3D'],
      [0.42, '#FFE43B'],
      [0.62, '#4CF07A'],
      [0.82, '#3CC8FF'],
      [1, '#B06BFF'],
    ],
  },
  crt: {
    hi: '#E4FFF6',
    base: '#2FF5C2',
    lo: '#0B9C96',
    deep: '#062B4A',
    stops: [
      [0, '#B9FF6A'],
      [0.5, '#2FF5C2'],
      [1, '#14B7E8'],
    ],
  },
};

export const STYLE_SPEC: Record<Style, StyleMeta> = {
  extrude3d: {
    group: 'A',
    face: 'heavy',
    tones: ['acid', 'cherry', 'fire', 'violet', 'ice'],
    label: { en: '3D block', ko: '압출 3D' },
  },
  chrome80s: {
    group: 'A',
    face: 'slash',
    tones: ['sunset', 'gold', 'ice'],
    label: { en: 'Chrome', ko: '크롬' },
  },
  gelBalloon: {
    group: 'A',
    face: 'bubble',
    tones: ['ice', 'cherry', 'pink', 'rainbow', 'acid'],
    label: { en: 'Gel balloon', ko: '젤 벌룬' },
  },
  baroqueGold: {
    group: 'A',
    face: 'serif',
    tones: ['gold', 'violet'],
    label: { en: 'Baroque gold', ko: '바로크 골드' },
  },
  graffitiSlash: {
    group: 'A',
    face: 'brush',
    tones: ['fire', 'acid', 'pink'],
    label: { en: 'Graffiti', ko: '그래피티' },
  },
  speedWing: {
    group: 'A',
    face: 'italic',
    tones: ['pink', 'violet', 'sunset'],
    label: { en: 'Speed wing', ko: '스피드 윙' },
  },
  neonTube: {
    group: 'B',
    face: 'sign',
    tones: ['pink', 'acid', 'ice', 'fire'],
    label: { en: 'Neon tube', ko: '네온관' },
  },
  glassArrow: {
    group: 'B',
    face: 'slash',
    tones: ['ice', 'crt', 'pink'],
    label: { en: 'Glass arrow', ko: '유리 화살표' },
  },
  arcadeButton: {
    group: 'C',
    face: 'pixel',
    tones: ['pink', 'acid', 'ice', 'jelly'],
    label: { en: 'Arcade button', ko: '오락실 버튼' },
  },
  plushStar: {
    group: 'C',
    face: 'bubble',
    tones: ['jelly', 'pink', 'ice'],
    label: { en: 'Plush star', ko: '별 쿠션' },
  },
  joystickProp: {
    group: 'C',
    face: 'sign',
    tones: ['cherry', 'acid', 'violet'],
    label: { en: 'Joystick', ko: '조이스틱' },
  },
  boltProp: {
    group: 'C',
    face: 'slash',
    tones: ['ice', 'cherry', 'jelly'],
    label: { en: 'Bolt', ko: '번개' },
  },
  enamelBadge: {
    group: 'C',
    face: 'sign',
    tones: ['cherry', 'violet', 'acid', 'ice', 'pink'],
    label: { en: 'Enamel pin', ko: '에나멜 배지' },
  },
  ransomCutout: {
    group: 'D',
    face: 'serif',
    tones: ['press', 'jelly', 'ice', 'pink'],
    label: { en: 'Cutout', ko: '오려낸 활자' },
  },
  pixelMosaic: {
    group: 'D',
    face: 'pixel',
    tones: ['crt', 'rainbow', 'violet', 'fire'],
    label: { en: 'Pixel mosaic', ko: '픽셀 모자이크' },
  },
};

export const FACE_META: Record<Face, FaceFontMeta> = {
  bubble: {
    ko: 'Bagel Fat One',
    en: 'Modak',
    ja: 'Mochiy Pop One',
    zh: 'ZCOOL KuaiLe',
    licenses: { ko: 'OFL-1.1', en: 'OFL-1.1', ja: 'OFL-1.1', zh: 'OFL-1.1' },
  },
  heavy: {
    ko: 'Gasoek One',
    en: 'Archivo Black',
    ja: 'Dela Gothic One',
    zh: 'Noto Sans SC 900',
    licenses: { ko: 'OFL-1.1', en: 'OFL-1.1', ja: 'OFL-1.1', zh: 'OFL-1.1' },
  },
  brush: {
    ko: 'East Sea Dokdo',
    en: 'Permanent Marker',
    ja: 'Yuji Boku',
    zh: 'Ma Shan Zheng',
    licenses: { ko: 'OFL-1.1', en: 'Apache-2.0', ja: 'OFL-1.1', zh: 'OFL-1.1' },
  },
  slash: {
    ko: 'Black Han Sans',
    en: 'Bangers',
    ja: 'Reggae One',
    zh: 'ZCOOL QingKe HuangYou',
    licenses: { ko: 'OFL-1.1', en: 'OFL-1.1', ja: 'OFL-1.1', zh: 'OFL-1.1' },
  },
  serif: {
    ko: 'Hahmlet 900',
    en: 'Cinzel Decorative 900',
    ja: 'Kaisei Opti 700',
    zh: 'Noto Serif SC 900',
    licenses: { ko: 'OFL-1.1', en: 'OFL-1.1', ja: 'OFL-1.1', zh: 'OFL-1.1' },
  },
  italic: {
    ko: 'Song Myung',
    en: 'Playfair Display Italic 900',
    ja: 'Potta One',
    zh: 'ZCOOL XiaoWei',
    licenses: { ko: 'OFL-1.1', en: 'OFL-1.1', ja: 'OFL-1.1', zh: 'OFL-1.1' },
  },
  sign: {
    ko: 'Jua',
    en: 'Righteous',
    ja: 'Mochiy Pop One',
    zh: 'ZCOOL KuaiLe',
    licenses: { ko: 'OFL-1.1', en: 'OFL-1.1', ja: 'OFL-1.1', zh: 'OFL-1.1' },
  },
  pixel: {
    ko: 'Galmuri11 Bold',
    en: 'Press Start 2P',
    ja: 'DotGothic16',
    zh: 'DotGothic16',
    licenses: { ko: 'OFL-1.1', en: 'OFL-1.1', ja: 'OFL-1.1', zh: 'OFL-1.1' },
  },
};

export const STYLES = Object.keys(STYLE_SPEC) as Style[];
export const TONES = Object.keys(PALETTE) as Tone[];
export const FACES = Object.keys(FACE_META) as Face[];
export const GROUPS = Object.keys(GROUP_LABELS) as Group[];

export const GROUP = Object.fromEntries(STYLES.map((s) => [s, STYLE_SPEC[s].group])) as Record<Style, Group>;
export const FACE = Object.fromEntries(STYLES.map((s) => [s, STYLE_SPEC[s].face])) as Record<Style, Face>;
