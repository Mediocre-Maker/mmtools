import type { UiLang } from "./types.ts";

export interface PromptPreset {
  id: string;
  lang: UiLang;
  label: string;
  durationHint: string;
  text: string;
}

export const REFERENCE_PRESETS: PromptPreset[] = [
  {
    id: "en-luminous",
    lang: "en",
    label: "EN · Studio Passage (6 s)",
    durationHint: "~6 s",
    text: "It is obviously unnecessary for us to point out how luminous these criticisms are, how delicate in expression.",
  },
  {
    id: "en-morning",
    lang: "en",
    label: "EN · Conversational (5 s)",
    durationHint: "~5 s",
    text: "Every morning I open the studio window, brew a warm cup of coffee, and test a fresh voice recording.",
  },
  {
    id: "en-narration",
    lang: "en",
    label: "EN · Narration (7 s)",
    durationHint: "~7 s",
    text: "Local speech models run directly inside your browser, keeping private audio recordings right on your own device.",
  },
  {
    id: "ko-coffee",
    lang: "ko",
    label: "KO · 커피 공정 문장 (6 s)",
    durationHint: "~6 s",
    text: "한 잔의 커피가 소비자에게 전해지기 위해선 여러 차례의 공정을 거쳐야 한다.",
  },
  {
    id: "ko-daily",
    lang: "ko",
    label: "KO · 일상 대화 문장 (5 s)",
    durationHint: "~5 s",
    text: "오늘 아침에는 조용한 작업실에서 마이크를 켜고 새로운 음성 샘플을 천천히 녹음해 보았습니다.",
  },
  {
    id: "ko-tech",
    lang: "ko",
    label: "KO · 안내 내레이션 (6 s)",
    durationHint: "~6 s",
    text: "이 데모는 브라우저 안에서 직접 음성을 분석하고 복제하기 때문에 녹음 파일이 외부 서버로 전송되지 않습니다.",
  },
];

export const TARGET_SAMPLES: Record<UiLang, string> = {
  en: "Hello, today we are testing real time voice cloning quality on local hardware.",
  ko: "안녕하세요. 오늘은 로컬 음성 복제 모델의 한국어 품질을 테스트하고 있습니다.",
};

export interface UiStrings {
  appTitle: string;
  appSubtitle: string;
  backendIdle: string;
  modelSectionTitle: string;
  modelSectionDesc: string;
  cacheNotLoaded: string;
  codecPending: string;
  m5Meta: string;
  statusActive: string;
  variantLabel: string;
  qwenMeta: string;
  statusUpcoming: string;
  qwenNote: string;
  sovitsMeta: string;
  sovitsNote: string;
  modelBaseLabel: string;
  backendSelectLabel: string;
  storageSelectLabel: string;
  loadModelBtn: string;
  loadingModelBtn: string;
  clearCacheBtn: string;
  loadStatusIdle: string;
  loadStatusInit: string;
  loadStatusDone: string;
  cacheCleared: string;
  refSectionTitle: string;
  presetLabel: string;
  refTextLabel: string;
  refTextPlaceholder: string;
  recordMicBtn: string;
  stopMicBtn: string;
  uploadAudioBtn: string;
  sampleUrlSummary: string;
  loadUrlBtn: string;
  refWaveLabel: string;
  noAudioLoaded: string;
  autoTrimLabel: string;
  trimStartLabel: string;
  trimEndLabel: string;
  synthSectionTitle: string;
  enSampleBtn: string;
  koSampleBtn: string;
  targetTextLabel: string;
  targetTextPlaceholder: string;
  advancedSummary: string;
  tempLabel: string;
  topKLabel: string;
  seedLabel: string;
  maxFramesLabel: string;
  greedyLabel: string;
  synthesizeBtn: string;
  synthesizingBtn: string;
  cancelBtn: string;
  stageEncoding: string;
  stageGenerating: string;
  stageDecoding: string;
  synthIdle: string;
  synthCancelled: string;
  synthDone: string;
  outputSectionTitle: string;
  downloadWavBtn: string;
  outWaveLabel: string;
  tBackend: string;
  tLoad: string;
  tCache: string;
  tEncode: string;
  tLm: string;
  tDecode: string;
  tRtf: string;
  tMem: string;
  tSyncs: string;
  footerNote: string;
  unavailableSuffix: string;
  defaultSuffix: string;
  cacheHitLabel: string;
  coldLoadLabel: string;
  sharedCodecLabel: string;
}

export const STRINGS: Record<UiLang, UiStrings> = {
  en: {
    appTitle: "Voice Clone Studio",
    appSubtitle: "Local browser zero-shot TTS via Rust + Burn WebGPU & WASM",
    backendIdle: "Backend: Idle",
    modelSectionTitle: "Model & Runtime",
    modelSectionDesc:
      "Stream SHA-256 content-addressed shards once and reuse the shared 12Hz codec across models.",
    cacheNotLoaded: "Cache: Not loaded",
    codecPending: "12Hz Codec: Pending",
    m5Meta: "50M params · EN / KO · WebGPU & CPU",
    statusActive: "Active",
    variantLabel: "Precision",
    qwenMeta: "600M params · Higher naturalness",
    statusUpcoming: "Upcoming",
    qwenNote: "Shares the exact 12Hz audio codec cache (0 MB codec re-download).",
    sovitsMeta: "1-min fine-tuned custom voices",
    sovitsNote: "Custom checkpoint loader hook (.ckpt / .safetensors slot reserved).",
    modelBaseLabel: "Manifest Base URL",
    backendSelectLabel: "Backend",
    storageSelectLabel: "Cache Store",
    loadModelBtn: "Load Model",
    loadingModelBtn: "Loading…",
    clearCacheBtn: "Clear Cache",
    loadStatusIdle: "Model not loaded yet.",
    loadStatusInit: "Initializing WebAssembly runtime & GPU adapter…",
    loadStatusDone: "Ready for local synthesis.",
    cacheCleared: "Local shard cache cleared.",
    refSectionTitle: "Reference Voice",
    presetLabel: "Reading Prompt Preset (3–10 s)",
    refTextLabel: "Reference Transcript",
    refTextPlaceholder: "Exact words spoken in the reference clip.",
    recordMicBtn: "Record Mic",
    stopMicBtn: "Stop Recording",
    uploadAudioBtn: "Upload Audio",
    sampleUrlSummary: "Load reference from URL",
    loadUrlBtn: "Load URL",
    refWaveLabel: "Reference Waveform",
    noAudioLoaded: "No audio loaded",
    autoTrimLabel: "Auto-trim silence",
    trimStartLabel: "Trim Start",
    trimEndLabel: "Trim End",
    synthSectionTitle: "Target Synthesis",
    enSampleBtn: "EN Sample",
    koSampleBtn: "KO Sample",
    targetTextLabel: "Target Text (English or Korean)",
    targetTextPlaceholder: "Type English or Korean speech to synthesize.",
    advancedSummary: "Advanced sampling controls",
    tempLabel: "Temperature",
    topKLabel: "Top-K",
    seedLabel: "Seed",
    maxFramesLabel: "Max Frames",
    greedyLabel: "Greedy argmax",
    synthesizeBtn: "Synthesize Cloned Speech",
    synthesizingBtn: "Synthesizing…",
    cancelBtn: "Cancel / Reset",
    stageEncoding: "Encoding reference",
    stageGenerating: "Generating tokens",
    stageDecoding: "Decoding 24 kHz audio",
    synthIdle: "Load the model and reference audio to begin.",
    synthCancelled: "Synthesis cancelled cleanly. Ready to run again.",
    synthDone: "Synthesis complete.",
    outputSectionTitle: "Cloned Output & Telemetry",
    downloadWavBtn: "Download WAV",
    outWaveLabel: "Output Waveform",
    tBackend: "Backend",
    tLoad: "Load",
    tCache: "Cache / 12Hz Codec",
    tEncode: "Encode",
    tLm: "LM",
    tDecode: "Decode",
    tRtf: "RTF",
    tMem: "Peak WASM",
    tSyncs: "LM Syncs",
    footerNote:
      "All audio processing and inference run locally in your browser. Only clone voices you own or have permission to use.",
    unavailableSuffix: "unavailable",
    defaultSuffix: "default",
    cacheHitLabel: "Cache Hit",
    coldLoadLabel: "Cold Load",
    sharedCodecLabel: "12Hz Codec Reused",
  },
  ko: {
    appTitle: "음성 복제 스튜디오",
    appSubtitle: "Rust + Burn WebGPU 및 WASM 기반 로컬 브라우저 제로샷 TTS",
    backendIdle: "백엔드: 대기",
    modelSectionTitle: "모델 및 런타임",
    modelSectionDesc:
      "SHA-256 청크 샤드를 한 번만 내려받아 로컬 캐시에 저장하고 공유 12Hz 코덱을 모델 간 재사용합니다.",
    cacheNotLoaded: "캐시: 미로드",
    codecPending: "12Hz 코덱: 대기",
    m5Meta: "50M 파라미터 · 영어 / 한국어 · WebGPU & CPU",
    statusActive: "사용 가능",
    variantLabel: "양자화",
    qwenMeta: "600M 파라미터 · 고자연도",
    statusUpcoming: "예정",
    qwenNote: "동일한 12Hz 오디오 코덱 캐시를 공유합니다 (코덱 재다운로드 0 MB).",
    sovitsMeta: "1분 파인튜닝 커스텀 보이스",
    sovitsNote: "커스텀 체크포인트 로더 훅 (.ckpt / .safetensors 슬롯 예약됨).",
    modelBaseLabel: "매니페스트 기본 URL",
    backendSelectLabel: "실행 백엔드",
    storageSelectLabel: "캐시 저장소",
    loadModelBtn: "모델 로드",
    loadingModelBtn: "로딩 중…",
    clearCacheBtn: "캐시 비우기",
    loadStatusIdle: "아직 모델이 로드되지 않았습니다.",
    loadStatusInit: "WebAssembly 런타임 및 GPU 어댑터 초기화 중…",
    loadStatusDone: "로컬 음성 합성 준비 완료.",
    cacheCleared: "로컬 샤드 캐시를 비웠습니다.",
    refSectionTitle: "참조 음성",
    presetLabel: "읽기 문장 프리셋 (3–10초)",
    refTextLabel: "참조 음성 대본",
    refTextPlaceholder: "참조 오디오에서 실제로 말한 문장을 입력하세요.",
    recordMicBtn: "마이크 녹음",
    stopMicBtn: "녹음 중지",
    uploadAudioBtn: "오디오 업로드",
    sampleUrlSummary: "URL에서 참조 오디오 불러오기",
    loadUrlBtn: "불러오기",
    refWaveLabel: "참조 파형",
    noAudioLoaded: "오디오 없음",
    autoTrimLabel: "무음 자동 자르기",
    trimStartLabel: "시작 지점",
    trimEndLabel: "끝 지점",
    synthSectionTitle: "음성 합성",
    enSampleBtn: "영어 예시",
    koSampleBtn: "한국어 예시",
    targetTextLabel: "합성할 텍스트 (한국어 또는 영어)",
    targetTextPlaceholder: "합성할 한국어 또는 영어 문장을 입력하세요.",
    advancedSummary: "고급 샘플링 설정",
    tempLabel: "Temperature",
    topKLabel: "Top-K",
    seedLabel: "시드",
    maxFramesLabel: "최대 프레임",
    greedyLabel: "그리디 argmax",
    synthesizeBtn: "복제 음성 합성",
    synthesizingBtn: "합성 중…",
    cancelBtn: "취소 / 초기화",
    stageEncoding: "참조 인코딩",
    stageGenerating: "토큰 생성",
    stageDecoding: "24 kHz 디코딩",
    synthIdle: "모델과 참조 음성을 먼저 준비하세요.",
    synthCancelled: "합성이 안전하게 취소되었습니다. 다시 실행할 수 있습니다.",
    synthDone: "음성 합성이 완료되었습니다.",
    outputSectionTitle: "합성 결과 및 측정치",
    downloadWavBtn: "WAV 다운로드",
    outWaveLabel: "출력 파형",
    tBackend: "백엔드",
    tLoad: "로드",
    tCache: "캐시 / 12Hz 코덱",
    tEncode: "인코딩",
    tLm: "LM",
    tDecode: "디코딩",
    tRtf: "RTF",
    tMem: "최대 WASM",
    tSyncs: "LM 동기화",
    footerNote:
      "모든 오디오 처리와 추론은 브라우저 로컬에서 실행됩니다. 본인 소유이거나 허가받은 음성만 복제하세요.",
    unavailableSuffix: "없음",
    defaultSuffix: "기본",
    cacheHitLabel: "캐시 적중",
    coldLoadLabel: "신규 로드",
    sharedCodecLabel: "12Hz 코덱 재사용",
  },
};
