import wasmUrl from "../../crates/voice-wasm/pkg/voice_wasm_bg.wasm?url";
import {
  MicRecorder,
  TARGET_SAMPLE_RATE,
  decodeAudioToMono24k,
  decodeOutputWavSamples,
  drawEmptyWaveform,
  drawOutputWaveform,
  drawReferenceWaveform,
  encodeMonoWavPcm16,
  sliceTrimmedSamples,
  sliceTrimmedSamplesAtRate,
  type DecodedReferenceAudio,
} from "./audio.ts";
import { BUILTIN_SAMPLES, REFERENCE_PRESETS, STRINGS, TARGET_SAMPLES } from "./i18n.ts";
import {
  DEFAULT_FETCH_TIMEOUT_MS,
  DEFAULT_MIRROR_MODEL_URL,
  DEFAULT_PRIMARY_MODEL_URL,
  SHARED_CODEC_12HZ_SHA256,
  probeAllModels,
  resolveVariantEndpointUrls,
  type ProbedModelVariants,
  type ProbedVariant,
} from "./models.ts";
import type {
  BackendOption,
  LoadProgressEvent,
  LoadStats,
  ManifestSummary,
  ModelId,
  ModelVariantId,
  Qwen3CloneMode,
  StorageOption,
  SynthOptions,
  SynthProgressEvent,
  SynthTelemetry,
  TargetLangOption,
  UiLang,
  WorkerRequest,
  WorkerResponse,
} from "./types.ts";

interface E2eSuiteStep {
  runId: string;
  lang: UiLang;
  modelId?: ModelId;
  mode?: Qwen3CloneMode;
  targetLang?: TargetLangOption;
  backend?: BackendOption;
  storage?: StorageOption;
  clearCache?: boolean;
  resetServerStats?: boolean;
  sampleRefUrl: string;
  refText: string;
  targetText: string;
  greedy?: boolean;
  temperature?: number;
  topK?: number;
  seed?: number;
  maxFrames?: number;
  batchFrames?: number;
  saveWav?: string;
}

interface AppInspectionState {
  uiLang: UiLang;
  quickSampleLang: UiLang;
  selectedModel: ModelId;
  selectedMode: Qwen3CloneMode;
  loadedModel: ModelId | null;
  workerRecycleCount: number;
  isEmbedded: boolean;
  loadingModel: boolean;
  synthesizing: boolean;
  runningSampleDemo: boolean;
  modelLoaded: boolean;
  primaryBaseUrl: string;
  mirrorBaseUrl: string;
  fetchTimeoutMs: number;
  loadStats: LoadStats | null;
  manifestSummary: ManifestSummary | null;
  lastTelemetry: SynthTelemetry | null;
  lastWavByteLength: number;
  lastDownload: { filename: string; bytes: number; timestamp: number } | null;
  lastError: string | null;
  synthStages: SynthProgressEvent[];
  cancelCount: number;
  lastCancelFrames: number | null;
  variants: ProbedVariant[];
  allVariants: ProbedModelVariants;
  refAudio: {
    sourceSampleRate: number;
    sourceChannels: number;
    rawDurationSec: number;
    trimStartSec: number;
    trimEndSec: number;
    autoTrim: boolean;
  } | null;
  outputAudio: { duration: number; readyState: number; srcPresent: boolean };
  selectModel: (modelId: ModelId) => void;
  selectMode: (mode: Qwen3CloneMode) => void;
  triggerDownload: () => boolean;
  exportLastWavBase64: () => string | null;
  loadModel: (clearCache?: boolean) => Promise<LoadStats>;
  unloadModel: () => Promise<void>;
  loadSampleRefUrl: (url: string, transcript?: string, preserveFullClip?: boolean) => Promise<void>;
  trySampleVoice: (sampleLang?: UiLang) => Promise<SynthTelemetry | null>;
  resetEndpointsToDefaults: () => Promise<void>;
  synthesize: () => Promise<SynthTelemetry | null>;
  cancelSynthesis: () => void;
}

declare global {
  interface Window {
    __VOICE_CLONE_APP__?: AppInspectionState;
  }
}

function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) {
    throw new Error(`Missing required element #${id}`);
  }
  return node as T;
}

function fmtBytesMiB(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
}

function fmtMs(ms: number | null | undefined): string {
  if (typeof ms !== "number" || !Number.isFinite(ms)) {
    return "—";
  }
  if (ms >= 10_000) {
    return `${(ms / 1000).toFixed(2)} s`;
  }
  return `${ms.toFixed(1)} ms`;
}

function fmtSec(sec: number): string {
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
}

function uint8ToBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function parseTimeoutParam(raw: string | null): number {
  if (!raw) {
    return DEFAULT_FETCH_TIMEOUT_MS;
  }
  const n = Number(raw);
  if (!Number.isFinite(n) || n <= 0) {
    return DEFAULT_FETCH_TIMEOUT_MS;
  }
  return Math.max(10, Math.round(n));
}

const params = new URLSearchParams(window.location.search);
const envDefaultModelBase = import.meta.env.VITE_MODEL_BASE_URL || DEFAULT_PRIMARY_MODEL_URL;
const envDefaultModelMirror =
  import.meta.env.VITE_MODEL_MIRROR_URL !== undefined
    ? import.meta.env.VITE_MODEL_MIRROR_URL
    : DEFAULT_MIRROR_MODEL_URL;
const fetchTimeoutMs = parseTimeoutParam(params.get("fetchTimeoutMs"));
const isEmbedded = (() => {
  try {
    return window.self !== window.top;
  } catch {
    return true;
  }
})();
document.documentElement.classList.toggle("is-embedded", isEmbedded);

const initialUiLang: UiLang = params.get("lang") === "ko" ? "ko" : "en";
const initialModelParam = (params.get("model") || "").trim().toLowerCase();
const initialSelectedModel: ModelId =
  initialModelParam === "qwen3-tts-0.6b" || initialModelParam === "qwen3"
    ? "qwen3-tts-0.6b"
    : initialModelParam === "gpt-sovits-v2proplus" ||
        initialModelParam === "gpt-sovits" ||
        initialModelParam === "gptsovits" ||
        initialModelParam === "gsv"
      ? "gpt-sovits-v2proplus"
      : "m5-tts-50m";
const initialModeParam = (params.get("mode") || "").trim().toLowerCase();
const initialSelectedMode: Qwen3CloneMode = initialModeParam === "icl" ? "icl" : "xvector";

const state = {
  uiLang: initialUiLang,
  quickSampleLang: initialUiLang,
  selectedModel: initialSelectedModel as ModelId,
  selectedMode: initialSelectedMode as Qwen3CloneMode,
  loadedModel: null as ModelId | null,
  workerHasLoadedEngine: false,
  workerRecycleCount: 0,
  allVariants: {
    "m5-tts-50m": [],
    "qwen3-tts-0.6b": [],
    "gpt-sovits-v2proplus": [],
  } as ProbedModelVariants,
  variants: [] as ProbedVariant[],
  selectedVariant: (params.get("variant") || "q4") as ModelVariantId,
  loadingModel: false,
  synthesizing: false,
  runningSampleDemo: false,
  modelLoaded: false,
  loadStats: null as LoadStats | null,
  manifestSummary: null as ManifestSummary | null,
  refDecoded: null as DecodedReferenceAudio | null,
  refTrimStartSec: 0,
  refTrimEndSec: 0,
  refBlobUrl: null as string | null,
  outBlobUrl: null as string | null,
  outSamples: new Float32Array(0),
  lastWavBytes: null as Uint8Array | null,
  lastTelemetry: null as SynthTelemetry | null,
  lastDownload: null as { filename: string; bytes: number; timestamp: number } | null,
  lastError: null as string | null,
  synthStages: [] as SynthProgressEvent[],
  cancelCount: 0,
  lastCancelFrames: null as number | null,
  batchFramesOverride: params.get("batchFrames") ? Number(params.get("batchFrames")) : undefined,
};

const refs = {
  appTitle: el<HTMLElement>("app-title"),
  appSubtitle: el<HTMLElement>("app-subtitle"),
  backendBadge: el<HTMLElement>("backend-badge"),
  langBtnEn: el<HTMLButtonElement>("lang-btn-en"),
  langBtnKo: el<HTMLButtonElement>("lang-btn-ko"),
  quickTryTitle: el<HTMLElement>("quick-try-title"),
  quickTryDesc: el<HTMLElement>("quick-try-desc"),
  quickSampleEnBtn: el<HTMLButtonElement>("quick-sample-en-btn"),
  quickSampleKoBtn: el<HTMLButtonElement>("quick-sample-ko-btn"),
  trySampleBtn: el<HTMLButtonElement>("try-sample-btn"),
  loadPrivacyNote: el<HTMLElement>("load-privacy-note"),
  loaderPrivacyCopy: el<HTMLElement>("loader-privacy-copy"),
  modelSectionTitle: el<HTMLElement>("model-section-title"),
  modelSectionDesc: el<HTMLElement>("model-section-desc"),
  shardSourceBadge: el<HTMLElement>("shard-source-badge"),
  cacheHitBadge: el<HTMLElement>("cache-hit-badge"),
  sharedCodecBadge: el<HTMLElement>("shared-codec-badge"),
  modelCardM5: el<HTMLElement>("model-card-m5"),
  modelCardQwen3: el<HTMLElement>("model-card-qwen3"),
  modelCardGsv: el<HTMLElement>("model-card-gptsovits"),
  m5Meta: el<HTMLElement>("m5-meta"),
  m5StatusPill: el<HTMLElement>("m5-status-pill"),
  variantLabel: el<HTMLElement>("variant-label"),
  variantSelect: el<HTMLSelectElement>("variant-select"),
  qwenMeta: el<HTMLElement>("qwen-meta"),
  qwenStatusPill: el<HTMLElement>("qwen-status-pill"),
  qwenModeXvectorBtn: el<HTMLButtonElement>("qwen-mode-xvector-btn"),
  qwenModeIclBtn: el<HTMLButtonElement>("qwen-mode-icl-btn"),
  qwenVariantSelect: el<HTMLSelectElement>("qwen-variant-select"),
  qwenModeHint: el<HTMLElement>("qwen-mode-hint"),
  qwenNote: el<HTMLElement>("qwen-note"),
  sharedCodecBanner: el<HTMLElement>("shared-codec-banner"),
  sharedCodecBannerText: el<HTMLElement>("shared-codec-banner-text"),
  sharedCodecBannerDetail: el<HTMLElement>("shared-codec-banner-detail"),
  sovitsMeta: el<HTMLElement>("sovits-meta"),
  sovitsStatusPill: el<HTMLElement>("sovits-status-pill"),
  sovitsVariantLabel: el<HTMLElement>("sovits-variant-label"),
  sovitsVariantSelect: el<HTMLSelectElement>("sovits-variant-select"),
  sovitsNote: el<HTMLElement>("sovits-note"),
  endpointSettingsSummary: el<HTMLElement>("endpoint-settings-summary"),
  modelBaseLabel: el<HTMLElement>("model-base-label"),
  modelBaseInput: el<HTMLInputElement>("model-base-input"),
  modelMirrorLabel: el<HTMLElement>("model-mirror-label"),
  modelMirrorInput: el<HTMLInputElement>("model-mirror-input"),
  resetEndpointsBtn: el<HTMLButtonElement>("reset-endpoints-btn"),
  backendSelectLabel: el<HTMLElement>("backend-select-label"),
  backendSelect: el<HTMLSelectElement>("backend-select"),
  storageSelectLabel: el<HTMLElement>("storage-select-label"),
  storageSelect: el<HTMLSelectElement>("storage-select"),
  loadModelBtn: el<HTMLButtonElement>("load-model-btn"),
  clearCacheBtn: el<HTMLButtonElement>("clear-cache-btn"),
  loadStatusText: el<HTMLElement>("load-status-text"),
  loadProgressDetail: el<HTMLElement>("load-progress-detail"),
  loadProgressTrack: el<HTMLElement>("load-progress-track"),
  loadProgressBar: el<HTMLElement>("load-progress-bar"),
  errorBanner: el<HTMLElement>("error-banner"),
  refSectionTitle: el<HTMLElement>("ref-section-title"),
  refFormatBadge: el<HTMLElement>("ref-format-badge"),
  presetLabel: el<HTMLElement>("preset-label"),
  refPresetSelect: el<HTMLSelectElement>("ref-preset-select"),
  refTextLabel: el<HTMLElement>("ref-text-label"),
  refTextInput: el<HTMLTextAreaElement>("ref-text-input"),
  micBtn: el<HTMLButtonElement>("mic-btn"),
  micTimer: el<HTMLElement>("mic-timer"),
  uploadBtnText: el<HTMLElement>("upload-btn-text"),
  refFileInput: el<HTMLInputElement>("ref-file-input"),
  sampleUrlSummary: el<HTMLElement>("sample-url-summary"),
  sampleUrlInput: el<HTMLInputElement>("sample-url-input"),
  loadSampleUrlBtn: el<HTMLButtonElement>("load-sample-url-btn"),
  refWaveLabel: el<HTMLElement>("ref-wave-label"),
  refDurationLabel: el<HTMLElement>("ref-duration-label"),
  refWaveformCanvas: el<HTMLCanvasElement>("ref-waveform-canvas"),
  autoTrimCheckbox: el<HTMLInputElement>("auto-trim-checkbox"),
  autoTrimLabel: el<HTMLElement>("auto-trim-label"),
  refSourceInfo: el<HTMLElement>("ref-source-info"),
  trimStartLabel: el<HTMLElement>("trim-start-label"),
  trimStartVal: el<HTMLElement>("trim-start-val"),
  trimStartRange: el<HTMLInputElement>("trim-start-range"),
  trimEndLabel: el<HTMLElement>("trim-end-label"),
  trimEndVal: el<HTMLElement>("trim-end-val"),
  trimEndRange: el<HTMLInputElement>("trim-end-range"),
  refAudio: el<HTMLAudioElement>("ref-audio"),
  synthSectionTitle: el<HTMLElement>("synth-section-title"),
  targetLangLabel: el<HTMLElement>("target-lang-label"),
  targetLangSelect: el<HTMLSelectElement>("target-lang-select"),
  sampleEnBtn: el<HTMLButtonElement>("sample-en-btn"),
  sampleKoBtn: el<HTMLButtonElement>("sample-ko-btn"),
  targetTextLabel: el<HTMLElement>("target-text-label"),
  targetTextInput: el<HTMLTextAreaElement>("target-text-input"),
  advancedSummary: el<HTMLElement>("advanced-summary"),
  tempLabel: el<HTMLElement>("temp-label"),
  tempInput: el<HTMLInputElement>("temp-input"),
  topkLabel: el<HTMLElement>("topk-label"),
  topkInput: el<HTMLInputElement>("topk-input"),
  seedLabel: el<HTMLElement>("seed-label"),
  seedInput: el<HTMLInputElement>("seed-input"),
  maxFramesLabel: el<HTMLElement>("max-frames-label"),
  maxFramesInput: el<HTMLInputElement>("max-frames-input"),
  greedyCheckbox: el<HTMLInputElement>("greedy-checkbox"),
  greedyLabel: el<HTMLElement>("greedy-label"),
  synthesizeBtn: el<HTMLButtonElement>("synthesize-btn"),
  cancelBtn: el<HTMLButtonElement>("cancel-btn"),
  stageStepper: el<HTMLElement>("stage-stepper"),
  stageEncoding: el<HTMLElement>("stage-encoding"),
  stageSv: el<HTMLElement>("stage-sv"),
  stageGenerating: el<HTMLElement>("stage-generating"),
  stageDecoding: el<HTMLElement>("stage-decoding"),
  stageEncodingLabel: el<HTMLElement>("stage-encoding-label"),
  stageSvLabel: el<HTMLElement>("stage-sv-label"),
  stageGeneratingLabel: el<HTMLElement>("stage-generating-label"),
  stageDecodingLabel: el<HTMLElement>("stage-decoding-label"),
  synthStatusText: el<HTMLElement>("synth-status-text"),
  outputSectionTitle: el<HTMLElement>("output-section-title"),
  downloadWavBtn: el<HTMLButtonElement>("download-wav-btn"),
  outWaveLabel: el<HTMLElement>("out-wave-label"),
  outDurationLabel: el<HTMLElement>("out-duration-label"),
  outWaveformCanvas: el<HTMLCanvasElement>("out-waveform-canvas"),
  outAudio: el<HTMLAudioElement>("out-audio"),
  tLabelBackend: el<HTMLElement>("t-label-backend"),
  tLabelSource: el<HTMLElement>("t-label-source"),
  tLabelBreakdown: el<HTMLElement>("t-label-breakdown"),
  tLabelFailovers: el<HTMLElement>("t-label-failovers"),
  tLabelLoad: el<HTMLElement>("t-label-load"),
  tLabelCache: el<HTMLElement>("t-label-cache"),
  tLabelEncode: el<HTMLElement>("t-label-encode"),
  tLabelLm: el<HTMLElement>("t-label-lm"),
  tLabelDecode: el<HTMLElement>("t-label-decode"),
  tLabelRtf: el<HTMLElement>("t-label-rtf"),
  tLabelMem: el<HTMLElement>("t-label-mem"),
  tLabelSyncs: el<HTMLElement>("t-label-syncs"),
  tBackend: el<HTMLElement>("t-backend"),
  tSource: el<HTMLElement>("t-source"),
  tBreakdown: el<HTMLElement>("t-breakdown"),
  tFailovers: el<HTMLElement>("t-failovers"),
  tLoad: el<HTMLElement>("t-load"),
  tCache: el<HTMLElement>("t-cache"),
  tEncode: el<HTMLElement>("t-encode"),
  tLm: el<HTMLElement>("t-lm"),
  tDecode: el<HTMLElement>("t-decode"),
  tRtf: el<HTMLElement>("t-rtf"),
  tMem: el<HTMLElement>("t-mem"),
  tSyncs: el<HTMLElement>("t-syncs"),
  footerNote: el<HTMLElement>("footer-note"),
  codecIdFooter: el<HTMLElement>("codec-id-footer"),
};

const micRecorder = new MicRecorder();
function spawnWorker(): Worker {
  return new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
}
let worker = spawnWorker();

let pendingLoad: { resolve: (s: LoadStats) => void; reject: (e: Error) => void } | null = null;
let pendingUnload: { resolve: () => void } | null = null;
let pendingClear: { resolve: () => void; reject: (e: Error) => void } | null = null;
let pendingSynth: {
  resolve: (t: SynthTelemetry | null) => void;
  reject: (e: Error) => void;
} | null = null;

function setError(message: string | null): void {
  state.lastError = message;
  if (!message) {
    refs.errorBanner.textContent = "";
    refs.errorBanner.classList.add("hidden");
  } else {
    refs.errorBanner.textContent = message;
    refs.errorBanner.classList.remove("hidden");
  }
}

function updateButtons(): void {
  const busy = state.loadingModel || state.synthesizing || state.runningSampleDemo;
  const t = STRINGS[state.uiLang];
  refs.loadModelBtn.disabled = busy;
  refs.loadModelBtn.textContent = state.loadingModel ? t.loadingModelBtn : t.loadModelBtn;
  refs.clearCacheBtn.disabled = busy;
  refs.trySampleBtn.disabled = busy;
  refs.trySampleBtn.textContent = state.runningSampleDemo ? t.trySampleRunningBtn : t.trySampleBtn;
  refs.quickSampleEnBtn.disabled = busy;
  refs.quickSampleKoBtn.disabled = busy;
  refs.synthesizeBtn.disabled = !state.modelLoaded || !state.refDecoded || busy;
  refs.synthesizeBtn.textContent = state.synthesizing ? t.synthesizingBtn : t.synthesizeBtn;
  refs.cancelBtn.disabled = !state.synthesizing;
  refs.downloadWavBtn.disabled = !state.lastWavBytes;
}

function renderQuickSampleToggle(): void {
  refs.quickSampleEnBtn.classList.toggle("active", state.quickSampleLang === "en");
  refs.quickSampleKoBtn.classList.toggle("active", state.quickSampleLang === "ko");
}

function populatePresets(): void {
  const previous = refs.refPresetSelect.value;
  refs.refPresetSelect.innerHTML = "";
  for (const preset of REFERENCE_PRESETS) {
    const opt = document.createElement("option");
    opt.value = preset.id;
    opt.textContent = preset.label;
    refs.refPresetSelect.appendChild(opt);
  }
  if (previous && REFERENCE_PRESETS.some((p) => p.id === previous)) {
    refs.refPresetSelect.value = previous;
  } else {
    refs.refPresetSelect.value = state.uiLang === "ko" ? "ko-coffee" : "en-quilter";
  }
}

function populateSelectVariants(selectEl: HTMLSelectElement, list: ProbedVariant[], t: (typeof STRINGS)["en"], currentSelected: ModelVariantId): ModelVariantId {
  selectEl.innerHTML = "";
  for (const v of list) {
    const opt = document.createElement("option");
    opt.value = v.id;
    opt.disabled = !v.available;
    const upper = v.id.toUpperCase();
    if (!v.available) {
      opt.textContent = `${upper} (${t.unavailableSuffix})`;
    } else if (v.id === "q4") {
      opt.textContent = `${upper} (${t.defaultSuffix})`;
    } else {
      opt.textContent = upper;
    }
    selectEl.appendChild(opt);
  }
  const chosen = list.find((v) => v.id === currentSelected && v.available);
  const fallback = list.find((v) => v.available);
  const finalId = chosen?.id ?? fallback?.id ?? "q4";
  selectEl.value = finalId;
  return finalId;
}

function renderVariantOptions(): void {
  const t = STRINGS[state.uiLang];
  const fallbackM5: ProbedVariant[] = [
    { id: "q4", available: true, subpath: "", codecSubPath: "codec/", lmSubPath: "lm/" },
    { id: "q8", available: false, subpath: "q8/", codecSubPath: "codec/", lmSubPath: "lm/" },
    { id: "f16", available: false, subpath: "f16/", codecSubPath: "codec/", lmSubPath: "lm/" },
  ];
  const fallbackQwen: ProbedVariant[] = [
    { id: "q4", available: true, subpath: "", codecSubPath: "codec/", lmSubPath: "qwen3-tts-0.6b/lm/" },
    { id: "q8", available: false, subpath: "q8/", codecSubPath: "codec/", lmSubPath: "qwen3-tts-0.6b/lm/" },
    { id: "f16", available: false, subpath: "f16/", codecSubPath: "codec/", lmSubPath: "qwen3-tts-0.6b/lm/" },
  ];
  const fallbackGsv: ProbedVariant[] = [
    { id: "q4", available: true, subpath: "", codecSubPath: "", lmSubPath: "gpt-sovits-v2proplus/" },
    { id: "q8", available: false, subpath: "q8/", codecSubPath: "", lmSubPath: "gpt-sovits-v2proplus/" },
    { id: "f16", available: false, subpath: "f16/", codecSubPath: "", lmSubPath: "gpt-sovits-v2proplus/" },
  ];
  const m5List = state.allVariants["m5-tts-50m"].length > 0 ? state.allVariants["m5-tts-50m"] : fallbackM5;
  const qwenList = state.allVariants["qwen3-tts-0.6b"].length > 0 ? state.allVariants["qwen3-tts-0.6b"] : fallbackQwen;
  const gsvList =
    state.allVariants["gpt-sovits-v2proplus"].length > 0
      ? state.allVariants["gpt-sovits-v2proplus"]
      : fallbackGsv;

  const m5Sel = populateSelectVariants(refs.variantSelect, m5List, t, state.selectedVariant);
  const qwenSel = populateSelectVariants(refs.qwenVariantSelect, qwenList, t, state.selectedVariant);
  const gsvSel = populateSelectVariants(refs.sovitsVariantSelect, gsvList, t, state.selectedVariant);
  state.variants =
    state.selectedModel === "qwen3-tts-0.6b"
      ? qwenList
      : state.selectedModel === "gpt-sovits-v2proplus"
        ? gsvList
        : m5List;
  state.selectedVariant =
    state.selectedModel === "qwen3-tts-0.6b"
      ? qwenSel
      : state.selectedModel === "gpt-sovits-v2proplus"
        ? gsvSel
        : m5Sel;
}

function renderStageLabelsIdle(): void {
  const t = STRINGS[state.uiLang];
  const isGsv = state.selectedModel === "gpt-sovits-v2proplus";
  refs.stageStepper.classList.toggle("four-stages", isGsv);
  refs.stageSv.classList.toggle("hidden", !isGsv);
  if (isGsv) {
    refs.stageEncodingLabel.textContent = t.stageGsvHubert;
    refs.stageSvLabel.textContent = t.stageGsvSv;
    refs.stageGeneratingLabel.textContent = t.stageGsvT2s;
    refs.stageDecodingLabel.textContent = t.stageGsvSovits;
  } else {
    refs.stageEncodingLabel.textContent = t.stageEncoding;
    refs.stageGeneratingLabel.textContent = t.stageGenerating;
    refs.stageDecodingLabel.textContent = t.stageDecoding;
  }
}

function renderModelSelection(): void {
  const t = STRINGS[state.uiLang];
  const isM5 = state.selectedModel === "m5-tts-50m";
  const isQwen = state.selectedModel === "qwen3-tts-0.6b";
  const isGsv = state.selectedModel === "gpt-sovits-v2proplus";
  refs.modelCardM5.classList.toggle("active", isM5);
  refs.modelCardM5.classList.toggle("selected", isM5);
  refs.modelCardM5.setAttribute("aria-pressed", String(isM5));
  refs.modelCardQwen3.classList.toggle("active", isQwen);
  refs.modelCardQwen3.classList.toggle("selected", isQwen);
  refs.modelCardQwen3.setAttribute("aria-pressed", String(isQwen));
  refs.modelCardGsv.classList.toggle("active", isGsv);
  refs.modelCardGsv.classList.toggle("selected", isGsv);
  refs.modelCardGsv.setAttribute("aria-pressed", String(isGsv));

  const setCardPill = (pill: HTMLElement, selected: boolean, id: ModelId) => {
    if (selected) {
      pill.className = "pill pill-ok";
      pill.textContent =
        state.modelLoaded && state.loadedModel === id
          ? t.statusSelectedLoaded
          : t.statusSelected;
    } else {
      pill.className = "pill pill-accent";
      pill.textContent = t.statusAvailableSwitch;
    }
  };
  setCardPill(refs.m5StatusPill, isM5, "m5-tts-50m");
  setCardPill(refs.qwenStatusPill, isQwen, "qwen3-tts-0.6b");
  setCardPill(refs.sovitsStatusPill, isGsv, "gpt-sovits-v2proplus");

  refs.qwenModeXvectorBtn.classList.toggle("active", state.selectedMode === "xvector");
  refs.qwenModeIclBtn.classList.toggle("active", state.selectedMode === "icl");
  refs.qwenModeHint.textContent =
    state.selectedMode === "icl" ? t.qwenModeHintIcl : t.qwenModeHintXvector;

  refs.refFormatBadge.textContent = isGsv ? "32 kHz · Mono" : "24 kHz · Mono";
  if (state.refDecoded) {
    refs.refSourceInfo.textContent = formatRefSourceInfo(state.refDecoded);
  }
  if (isQwen) {
    refs.refTextLabel.textContent =
      state.selectedMode === "icl" ? t.refTextRequiredIcl : t.refTextOptionalXvec;
    refs.loadPrivacyNote.textContent = t.loadPrivacyNoteQwen3;
    refs.loaderPrivacyCopy.textContent = t.loadPrivacyNoteQwen3;
  } else if (isGsv) {
    refs.refTextLabel.textContent = t.refTextRequiredGsv;
    refs.loadPrivacyNote.textContent = t.loadPrivacyNoteGsv;
    refs.loaderPrivacyCopy.textContent = t.loadPrivacyNoteGsv;
  } else {
    refs.refTextLabel.textContent = t.refTextLabel;
    refs.loadPrivacyNote.textContent = t.loadPrivacyNote;
    refs.loaderPrivacyCopy.textContent = t.loadPrivacyNote;
  }

  // Enable languages per model capability.
  const qwenOnlyLangs = ["Spanish", "Portuguese", "Russian", "Italian"];
  const m5ExtraLangs = ["Chinese", "Japanese", "German", "French"];
  for (const code of qwenOnlyLangs) {
    const opt = refs.targetLangSelect.querySelector<HTMLOptionElement>(`option[value="${code}"]`);
    if (opt) {
      opt.disabled = !isQwen;
    }
  }
  for (const code of m5ExtraLangs) {
    const opt = refs.targetLangSelect.querySelector<HTMLOptionElement>(`option[value="${code}"]`);
    if (opt) {
      opt.disabled = isGsv;
    }
  }
  if (
    (!isQwen && qwenOnlyLangs.includes(refs.targetLangSelect.value)) ||
    (isGsv && m5ExtraLangs.includes(refs.targetLangSelect.value))
  ) {
    refs.targetLangSelect.value = "auto";
  }

  if (!state.synthesizing) {
    renderStageLabelsIdle();
  }
}

function prefillRefTranscriptIfEmpty(): void {
  if (refs.refTextInput.value.trim().length > 0) {
    return;
  }
  const sample = BUILTIN_SAMPLES[state.quickSampleLang];
  refs.refTextInput.value = sample.refText;
  refs.refPresetSelect.value = sample.presetId;
}

function selectModel(modelId: ModelId): void {
  if (state.loadingModel || state.synthesizing || state.runningSampleDemo) {
    return;
  }
  if (state.selectedModel === modelId) {
    return;
  }
  state.selectedModel = modelId;
  state.modelLoaded = state.loadedModel === modelId;
  if (modelId === "qwen3-tts-0.6b") {
    if (["10", "15"].includes(refs.topkInput.value)) {
      refs.topkInput.value = "50";
    }
    if (refs.tempInput.value === "1.0" || refs.tempInput.value === "1") {
      refs.tempInput.value = "0.9";
    }
    if (refs.maxFramesInput.value === "300") {
      refs.maxFramesInput.value = "400";
    }
    prefillRefTranscriptIfEmpty();
  } else if (modelId === "gpt-sovits-v2proplus") {
    if (["10", "50"].includes(refs.topkInput.value)) {
      refs.topkInput.value = "15";
    }
    if (refs.tempInput.value === "0.9") {
      refs.tempInput.value = "1.0";
    }
    if (refs.maxFramesInput.value === "400") {
      refs.maxFramesInput.value = "300";
    }
    prefillRefTranscriptIfEmpty();
  } else {
    if (["50", "15"].includes(refs.topkInput.value)) {
      refs.topkInput.value = "10";
    }
    if (refs.tempInput.value === "1.0" || refs.tempInput.value === "1") {
      refs.tempInput.value = "0.9";
    }
    if (refs.maxFramesInput.value === "300") {
      refs.maxFramesInput.value = "400";
    }
  }
  renderVariantOptions();
  renderModelSelection();
  resetStageStepper();
  updateButtons();
}

function selectMode(mode: Qwen3CloneMode): void {
  if (state.loadingModel || state.synthesizing || state.runningSampleDemo) {
    return;
  }
  state.selectedMode = mode;
  if (state.selectedModel !== "qwen3-tts-0.6b") {
    selectModel("qwen3-tts-0.6b");
  }
  if (mode === "icl") {
    prefillRefTranscriptIfEmpty();
  }
  renderModelSelection();
}

function renderCacheBadges(): void {
  const t = STRINGS[state.uiLang];
  if (!state.loadStats) {
    refs.shardSourceBadge.className = "pill pill-neutral";
    refs.shardSourceBadge.textContent = t.sourcePending;
    refs.cacheHitBadge.className = "pill pill-neutral";
    refs.cacheHitBadge.textContent = t.cacheNotLoaded;
    refs.sharedCodecBadge.className = "pill pill-neutral";
    refs.sharedCodecBadge.textContent = t.codecPending;
    refs.sharedCodecBanner.className = "shared-codec-banner pending";
    refs.sharedCodecBannerText.textContent = t.sharedCodecBannerIdle;
    refs.sharedCodecBannerDetail.textContent = `codec_id: qwen3-tts-tokenizer-12hz-v2`;
    return;
  }
  const s = state.loadStats;
  const activeSrc = s.activeSource || s.shardSource;
  const sourceClass =
    activeSrc === "Browser Cache" || activeSrc === "Primary (R2)"
      ? "pill pill-ok"
      : "pill pill-accent";
  refs.shardSourceBadge.className = sourceClass;
  refs.shardSourceBadge.textContent = `${t.sourceLabelPrefix}: ${activeSrc}`;

  if (s.cacheHit) {
    refs.cacheHitBadge.className = "pill pill-ok";
    refs.cacheHitBadge.textContent = `${t.cacheHitLabel}: ${s.cacheHits}/${s.totalShards} (${s.storageBackend})`;
  } else {
    refs.cacheHitBadge.className = "pill pill-accent";
    refs.cacheHitBadge.textContent = `${t.coldLoadLabel}: ${s.cacheMisses} net / ${s.cacheHits} hit`;
  }

  if (s.modelId === "gpt-sovits-v2proplus") {
    const stageCounts =
      Array.isArray(s.stages) && s.stages.length > 0
        ? s.stages.map((st) => `${st.stage}(${st.shard_count})`).join(" · ")
        : "cnhubert · eres2netv2 · t2s · sovits";
    refs.sharedCodecBadge.className = "pill pill-ok";
    refs.sharedCodecBadge.textContent =
      state.uiLang === "ko"
        ? `단계별 32 kHz · 4단계 (${s.totalShards}개 샤드)`
        : `Staged 32 kHz · 4 Stages (${s.totalShards} shards)`;
    refs.sharedCodecBanner.className = "shared-codec-banner hit";
    refs.sharedCodecBannerText.textContent =
      state.uiLang === "ko"
        ? `GPT-SoVITS 32 kHz 단계별 런타임: cnhubert -> eres2netv2 -> t2s -> sovits · ${s.totalShards}개 샤드 (${fmtBytesMiB(s.modelBytesTotal)}) · WASM에 1단계씩 로드`
        : `GPT-SoVITS 32 kHz Staged Runtime: cnhubert -> eres2netv2 -> t2s -> sovits · ${s.totalShards} shards (${fmtBytesMiB(s.modelBytesTotal)}) · 1 stage in WASM at a time`;
    refs.sharedCodecBannerDetail.textContent = `${stageCounts} · ${s.cacheHits} cached / ${s.cacheMisses} net · ${activeSrc}`;
    return;
  }

  const cCached = s.codecShardsCached ?? s.sharedCodecHits;
  const cTotal = s.codecShardsTotal ?? s.sharedCodecTotal;
  const cNet = s.codecShardsNetwork ?? Math.max(0, cTotal - cCached);
  const cRedown = s.codecBytesRedownloaded ?? 0;
  const mCached = s.modelShardsCached ?? Math.max(0, s.cacheHits - cCached);
  const mNet = s.modelShardsNetwork ?? Math.max(0, s.cacheMisses - cNet);
  const allCodecCached = cTotal > 0 && cCached === cTotal && cRedown === 0;

  if (allCodecCached) {
    refs.sharedCodecBadge.className = "pill pill-ok";
    refs.sharedCodecBadge.textContent =
      state.uiLang === "ko"
        ? `12Hz 코덱: ${cCached}/${cTotal} 캐시됨 · 0 B`
        : `Shared 12Hz Codec: ${cCached}/${cTotal} Cached · 0 B`;
    refs.sharedCodecBanner.className = "shared-codec-banner hit";
    refs.sharedCodecBannerText.textContent =
      state.uiLang === "ko"
        ? `공유 12Hz 코덱: ${cCached}/${cTotal} 캐시됨 · 재다운로드 0 B (Shared 12Hz Codec: ${cCached}/${cTotal} Cached · 0 B re-downloaded)`
        : `Shared 12Hz Codec: ${cCached}/${cTotal} Cached · 0 B re-downloaded`;
    refs.sharedCodecBannerDetail.textContent = `model ${s.modelId} · LM: ${mCached} cached / ${mNet} net · ${s.storageBackend}`;
  } else {
    refs.sharedCodecBadge.className = "pill pill-accent";
    refs.sharedCodecBadge.textContent = `12Hz Codec: ${cCached}/${cTotal} (${fmtBytesMiB(cRedown)} net)`;
    refs.sharedCodecBanner.className = "shared-codec-banner cold";
    refs.sharedCodecBannerText.textContent =
      state.uiLang === "ko"
        ? `공유 12Hz 코덱: ${cCached}/${cTotal} 캐시 · ${cNet}개 다운로드 (${fmtBytesMiB(cRedown)})`
        : `Shared 12Hz Codec: ${cCached}/${cTotal} Cached · ${cNet} downloaded (${fmtBytesMiB(cRedown)})`;
    refs.sharedCodecBannerDetail.textContent = `model ${s.modelId} · LM: ${mCached} cached / ${mNet} net · ${activeSrc}`;
  }
}

function renderBackendBadge(): void {
  const t = STRINGS[state.uiLang];
  if (!state.loadStats) {
    refs.backendBadge.className = "pill pill-idle";
    refs.backendBadge.textContent = t.backendIdle;
    return;
  }
  const isGpu = state.loadStats.backend.toLowerCase() === "webgpu";
  refs.backendBadge.className = isGpu ? "pill pill-ok" : "pill pill-accent";
  refs.backendBadge.textContent = isGpu ? "Backend: WebGPU" : "Backend: CPU (WASM)";
}

function renderLoadTelemetry(s: LoadStats): void {
  const backendText =
    s.requestedBackend === "auto" && s.backend === "cpu" ? "cpu (auto)" : s.backend;
  refs.tBackend.textContent = `${backendText} · ${s.modelId}`;
  refs.tSource.textContent = s.activeSource || s.shardSource;
  refs.tBreakdown.textContent = `R2: ${s.primaryShardHits} · HF: ${s.mirrorShardHits} · Cache: ${s.cacheHits}`;
  refs.tFailovers.textContent =
    s.failoverCount > 0
      ? `${s.failoverCount} (${s.manifestFailovers}m / ${s.shardFailovers}s)`
      : "0";
  refs.tLoad.textContent = fmtMs(s.loadMs);
  if (s.modelId === "gpt-sovits-v2proplus") {
    refs.tCache.textContent = `32 kHz staged · ${s.cacheHits}/${s.totalShards} shards (${s.cacheMisses} net)`;
  } else {
    const cCached = s.codecShardsCached ?? s.sharedCodecHits;
    const cTotal = s.codecShardsTotal ?? s.sharedCodecTotal;
    const cRedown = s.codecBytesRedownloaded ?? 0;
    const mCached = s.modelShardsCached ?? Math.max(0, s.cacheHits - cCached);
    const mTotal = s.modelShardsTotal ?? Math.max(0, s.totalShards - cTotal);
    refs.tCache.textContent = `codec ${cCached}/${cTotal} (${cRedown} B net) · LM ${mCached}/${mTotal}`;
  }
  refs.tMem.textContent = `${(s.peakWasmBytes / (1024 * 1024)).toFixed(1)} MiB`;
}

function renderTelemetry(m: SynthTelemetry): void {
  renderLoadTelemetry(m);
  if (
    m.model === "gpt-sovits-v2proplus" &&
    typeof m.hubertMs === "number" &&
    typeof m.speakerEncoderMs === "number"
  ) {
    refs.tEncode.textContent = `${fmtMs(m.encodeMs)} (SSL ${Math.round(m.hubertMs)} / SV ${Math.round(m.speakerEncoderMs)} ms)`;
  } else {
    refs.tEncode.textContent = fmtMs(m.encodeMs);
  }
  refs.tLm.textContent = fmtMs(m.lmMs);
  refs.tDecode.textContent = fmtMs(m.decodeMs);
  refs.tRtf.textContent = `${m.rtf.toFixed(2)}×`;
  refs.tSyncs.textContent =
    typeof m.lmReadbacks === "number"
      ? `${m.lmReadbacks} (${m.framesGenerated}f)`
      : `${m.framesGenerated}f`;
}

function applyLanguage(lang: UiLang): void {
  state.uiLang = lang;
  document.documentElement.lang = lang;
  const t = STRINGS[lang];

  refs.langBtnEn.classList.toggle("active", lang === "en");
  refs.langBtnKo.classList.toggle("active", lang === "ko");

  refs.appTitle.textContent = t.appTitle;
  refs.appSubtitle.textContent = t.appSubtitle;
  refs.quickTryTitle.textContent = t.quickTryTitle;
  refs.quickTryDesc.textContent = t.quickTryDesc;
  refs.quickSampleEnBtn.textContent = t.quickSampleEn;
  refs.quickSampleKoBtn.textContent = t.quickSampleKo;
  refs.loadPrivacyNote.textContent = t.loadPrivacyNote;
  refs.loaderPrivacyCopy.textContent = t.loadPrivacyNote;
  refs.modelSectionTitle.textContent = t.modelSectionTitle;
  refs.modelSectionDesc.textContent = t.modelSectionDesc;
  refs.m5Meta.textContent = t.m5Meta;
  refs.variantLabel.textContent = t.variantLabel;
  refs.qwenMeta.textContent = t.qwenMeta;
  refs.qwenModeXvectorBtn.textContent = t.qwenModeXvector;
  refs.qwenModeIclBtn.textContent = t.qwenModeIcl;
  refs.qwenNote.textContent = t.qwenNote;
  refs.sovitsMeta.textContent = t.sovitsMeta;
  refs.sovitsVariantLabel.textContent = t.variantLabel;
  refs.sovitsNote.textContent = t.sovitsNote;
  refs.endpointSettingsSummary.textContent = t.endpointSettingsSummary;
  refs.modelBaseLabel.textContent = t.modelBaseLabel;
  refs.modelMirrorLabel.textContent = t.modelMirrorLabel;
  refs.modelMirrorInput.placeholder = t.modelMirrorPlaceholder;
  refs.resetEndpointsBtn.textContent = t.resetEndpointsBtn;
  refs.backendSelectLabel.textContent = t.backendSelectLabel;
  refs.storageSelectLabel.textContent = t.storageSelectLabel;
  refs.clearCacheBtn.textContent = t.clearCacheBtn;
  refs.refSectionTitle.textContent = t.refSectionTitle;
  refs.presetLabel.textContent = t.presetLabel;
  refs.refTextInput.placeholder = t.refTextPlaceholder;
  refs.micBtn.textContent = micRecorder.isRecording ? t.stopMicBtn : t.recordMicBtn;
  refs.uploadBtnText.textContent = t.uploadAudioBtn;
  refs.sampleUrlSummary.textContent = t.sampleUrlSummary;
  refs.loadSampleUrlBtn.textContent = t.loadUrlBtn;
  refs.refWaveLabel.textContent = t.refWaveLabel;
  refs.autoTrimLabel.textContent = t.autoTrimLabel;
  refs.trimStartLabel.textContent = t.trimStartLabel;
  refs.trimEndLabel.textContent = t.trimEndLabel;
  refs.synthSectionTitle.textContent = t.synthSectionTitle;
  refs.targetLangLabel.textContent = t.targetLangLabel;
  const autoOpt = refs.targetLangSelect.querySelector<HTMLOptionElement>('option[value="auto"]');
  if (autoOpt) {
    autoOpt.textContent = t.targetLangAuto;
  }
  refs.sampleEnBtn.textContent = t.enSampleBtn;
  refs.sampleKoBtn.textContent = t.koSampleBtn;
  refs.targetTextLabel.textContent = t.targetTextLabel;
  refs.targetTextInput.placeholder = t.targetTextPlaceholder;
  refs.advancedSummary.textContent = t.advancedSummary;
  refs.tempLabel.textContent = t.tempLabel;
  refs.topkLabel.textContent = t.topKLabel;
  refs.seedLabel.textContent = t.seedLabel;
  refs.maxFramesLabel.textContent = t.maxFramesLabel;
  refs.greedyLabel.textContent = t.greedyLabel;
  refs.cancelBtn.textContent = t.cancelBtn;
  renderStageLabelsIdle();
  refs.outputSectionTitle.textContent = t.outputSectionTitle;
  refs.downloadWavBtn.textContent = t.downloadWavBtn;
  refs.outWaveLabel.textContent = t.outWaveLabel;
  refs.tLabelBackend.textContent = t.tBackend;
  refs.tLabelSource.textContent = t.tSource;
  refs.tLabelBreakdown.textContent = t.tBreakdown;
  refs.tLabelFailovers.textContent = t.tFailovers;
  refs.tLabelLoad.textContent = t.tLoad;
  refs.tLabelCache.textContent = t.tCache;
  refs.tLabelEncode.textContent = t.tEncode;
  refs.tLabelLm.textContent = t.tLm;
  refs.tLabelDecode.textContent = t.tDecode;
  refs.tLabelRtf.textContent = t.tRtf;
  refs.tLabelMem.textContent = t.tMem;
  refs.tLabelSyncs.textContent = t.tSyncs;
  refs.footerNote.textContent = t.footerNote;
  refs.codecIdFooter.textContent = `12Hz codec: ${SHARED_CODEC_12HZ_SHA256.slice(0, 8)}…`;

  renderQuickSampleToggle();
  renderModelSelection();
  renderBackendBadge();
  renderCacheBadges();
  renderVariantOptions();
  updateButtons();
  if (!state.loadStats && !state.loadingModel) {
    refs.loadStatusText.textContent = t.loadStatusIdle;
  } else if (state.loadStats) {
    refs.loadStatusText.textContent = `${t.loadStatusDone} (${state.loadStats.backend}, ${state.loadStats.shardSource}, ${fmtMs(
      state.loadStats.loadMs
    )})`;
  }
  if (!state.synthesizing) {
    if (state.lastTelemetry) {
      refs.synthStatusText.textContent = `${t.synthDone} (${state.lastTelemetry.framesGenerated}f, ${fmtMs(
        state.lastTelemetry.totalInferMs
      )}, RTF ${state.lastTelemetry.rtf.toFixed(2)}×)`;
    } else if (!state.modelLoaded || !state.refDecoded) {
      refs.synthStatusText.textContent = t.synthIdle;
    } else {
      refs.synthStatusText.textContent = t.loadStatusDone;
    }
  }
  if (!state.refDecoded) {
    refs.refDurationLabel.textContent = t.noAudioLoaded;
    drawEmptyWaveform(refs.refWaveformCanvas, t.noAudioLoaded);
  }
  if (state.outSamples.length === 0) {
    drawEmptyWaveform(refs.outWaveformCanvas, "—");
  }
}

function resetStageStepper(): void {
  refs.stageEncoding.className = "stage-step";
  refs.stageSv.className =
    state.selectedModel === "gpt-sovits-v2proplus" ? "stage-step" : "stage-step hidden";
  refs.stageGenerating.className = "stage-step";
  refs.stageDecoding.className = "stage-step";
  renderStageLabelsIdle();
}

function applyStageProgress(p: SynthProgressEvent): void {
  const t = STRINGS[state.uiLang];
  if (state.selectedModel === "gpt-sovits-v2proplus" || p.subStage) {
    refs.stageStepper.classList.add("four-stages");
    refs.stageSv.classList.remove("hidden");
    const sub =
      p.subStage ||
      (p.stage === "encoding"
        ? "cnhubert"
        : p.stage === "generating"
          ? "t2s"
          : "sovits");
    if (sub === "cnhubert") {
      refs.stageEncoding.className = "stage-step active";
      refs.stageSv.className = "stage-step";
      refs.stageGenerating.className = "stage-step";
      refs.stageDecoding.className = "stage-step";
      refs.synthStatusText.textContent = `${t.stageGsvHubert}…`;
    } else if (sub === "eres2netv2") {
      refs.stageEncoding.className = "stage-step done";
      refs.stageSv.className = "stage-step active";
      refs.stageGenerating.className = "stage-step";
      refs.stageDecoding.className = "stage-step";
      refs.synthStatusText.textContent = `${t.stageGsvSv}…`;
    } else if (sub === "t2s") {
      refs.stageEncoding.className = "stage-step done";
      refs.stageSv.className = "stage-step done";
      refs.stageGenerating.className = "stage-step active";
      refs.stageDecoding.className = "stage-step";
      const label = `${t.stageGsvT2s} (${p.framesGenerated}/${p.maxFrames})`;
      refs.stageGeneratingLabel.textContent = label;
      refs.synthStatusText.textContent = `${label}${
        typeof p.lmReadbacks === "number" ? ` · syncs: ${p.lmReadbacks}` : ""
      }`;
    } else {
      refs.stageEncoding.className = "stage-step done";
      refs.stageSv.className = "stage-step done";
      refs.stageGenerating.className = "stage-step done";
      refs.stageDecoding.className = "stage-step active";
      refs.stageGeneratingLabel.textContent = `${t.stageGsvT2s} (${p.framesGenerated})`;
      refs.synthStatusText.textContent = `${t.stageGsvSovits}…`;
    }
    return;
  }
  if (p.stage === "encoding") {
    refs.stageEncoding.className = "stage-step active";
    refs.stageGenerating.className = "stage-step";
    refs.stageDecoding.className = "stage-step";
    refs.synthStatusText.textContent = `${t.stageEncoding}…`;
  } else if (p.stage === "generating") {
    refs.stageEncoding.className = "stage-step done";
    refs.stageGenerating.className = "stage-step active";
    refs.stageDecoding.className = "stage-step";
    const label = `${t.stageGenerating} (${p.framesGenerated}/${p.maxFrames})`;
    refs.stageGeneratingLabel.textContent = label;
    refs.synthStatusText.textContent = `${label}${
      typeof p.lmReadbacks === "number" ? ` · syncs: ${p.lmReadbacks}` : ""
    }`;
  } else if (p.stage === "decoding") {
    refs.stageEncoding.className = "stage-step done";
    refs.stageGenerating.className = "stage-step done";
    refs.stageDecoding.className = "stage-step active";
    refs.stageGeneratingLabel.textContent = `${t.stageGenerating} (${p.framesGenerated})`;
    refs.synthStatusText.textContent = `${t.stageDecoding}…`;
  }
}

function formatRefSourceInfo(dec: DecodedReferenceAudio): string {
  return state.selectedModel === "gpt-sovits-v2proplus"
    ? `src ${dec.sourceSampleRate} Hz · ${dec.sourceChannels}ch -> 32 kHz / 16 kHz SSL`
    : `src ${dec.sourceSampleRate} Hz · ${dec.sourceChannels}ch -> 24 kHz mono`;
}

function updateReferencePreview(): void {
  const dec = state.refDecoded;
  if (!dec) {
    return;
  }
  const maxDur = dec.rawDurationSec;
  state.refTrimStartSec = Math.max(0, Math.min(state.refTrimStartSec, Math.max(0, maxDur - 0.1)));
  state.refTrimEndSec = Math.max(state.refTrimStartSec + 0.1, Math.min(state.refTrimEndSec, maxDur));

  refs.trimStartRange.min = "0";
  refs.trimStartRange.max = maxDur.toFixed(2);
  refs.trimStartRange.value = state.refTrimStartSec.toFixed(2);
  refs.trimStartRange.disabled = false;

  refs.trimEndRange.min = "0";
  refs.trimEndRange.max = maxDur.toFixed(2);
  refs.trimEndRange.value = state.refTrimEndSec.toFixed(2);
  refs.trimEndRange.disabled = false;

  refs.trimStartVal.textContent = `${state.refTrimStartSec.toFixed(2)} s`;
  refs.trimEndVal.textContent = `${state.refTrimEndSec.toFixed(2)} s`;

  const activeDur = Math.max(0, state.refTrimEndSec - state.refTrimStartSec);
  refs.refDurationLabel.textContent = `${activeDur.toFixed(2)} s / ${maxDur.toFixed(2)} s`;
  refs.refSourceInfo.textContent = formatRefSourceInfo(dec);

  drawReferenceWaveform(
    refs.refWaveformCanvas,
    dec.samples24k,
    state.refTrimStartSec,
    state.refTrimEndSec
  );

  const sliced = sliceTrimmedSamples(dec.samples24k, state.refTrimStartSec, state.refTrimEndSec);
  const previewWav = encodeMonoWavPcm16(sliced, TARGET_SAMPLE_RATE);
  if (state.refBlobUrl) {
    URL.revokeObjectURL(state.refBlobUrl);
  }
  state.refBlobUrl = URL.createObjectURL(
    new Blob([previewWav.slice()], { type: "audio/wav" })
  );
  refs.refAudio.src = state.refBlobUrl;
}

async function applyDecodedReferenceBuffer(
  buffer: ArrayBuffer,
  preserveFullClip = false
): Promise<void> {
  const dec = await decodeAudioToMono24k(buffer);
  state.refDecoded = dec;
  if (preserveFullClip) {
    refs.autoTrimCheckbox.checked = false;
    state.refTrimStartSec = 0;
    state.refTrimEndSec = dec.rawDurationSec;
  } else if (refs.autoTrimCheckbox.checked) {
    state.refTrimStartSec = dec.autoTrimStartSec;
    state.refTrimEndSec = dec.autoTrimEndSec;
  } else {
    state.refTrimStartSec = 0;
    state.refTrimEndSec = dec.rawDurationSec;
  }
  updateReferencePreview();
  updateButtons();
}

async function loadSampleRefUrl(
  url: string,
  transcript?: string,
  preserveFullClip = false
): Promise<void> {
  setError(null);
  const resolved = new URL(url, window.location.href).href;
  const resp = await fetch(resolved, { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading reference audio from ${url}`);
  }
  const buf = await resp.arrayBuffer();
  await applyDecodedReferenceBuffer(buf, preserveFullClip);
  if (typeof transcript === "string" && transcript.length > 0) {
    refs.refTextInput.value = transcript;
  }
}

async function refreshVariants(): Promise<void> {
  const rawPrimary = refs.modelBaseInput.value.trim() || envDefaultModelBase;
  const rawMirror = refs.modelMirrorInput.value.trim();
  state.allVariants = await probeAllModels(rawPrimary, rawMirror, fetchTimeoutMs);
  renderVariantOptions();
}

function resolveSelectedVariantMeta(): ProbedVariant | null {
  const list = state.allVariants[state.selectedModel];
  if (!list || list.length === 0) {
    return null;
  }
  return list.find((v) => v.id === state.selectedVariant && v.available) ?? list.find((v) => v.available) ?? null;
}

function resolveSelectedEndpointUrls(): string[] {
  const chosen = resolveSelectedVariantMeta();
  const subpath = chosen ? chosen.subpath : "";
  const rawPrimary = refs.modelBaseInput.value.trim() || envDefaultModelBase;
  const rawMirror = refs.modelMirrorInput.value.trim();
  return resolveVariantEndpointUrls(rawPrimary, rawMirror, subpath);
}

async function resetEndpointsToDefaults(): Promise<void> {
  refs.modelBaseInput.value = envDefaultModelBase;
  refs.modelMirrorInput.value = envDefaultModelMirror;
  await refreshVariants();
}

async function recycleWorkerIfNeeded(): Promise<void> {
  if (!state.workerHasLoadedEngine) {
    return;
  }
  await new Promise<void>((resolve) => {
    const timer = window.setTimeout(() => {
      pendingUnload = null;
      resolve();
    }, 1500);
    pendingUnload = {
      resolve: () => {
        window.clearTimeout(timer);
        resolve();
      },
    };
    try {
      worker.postMessage({ type: "unload" } satisfies WorkerRequest);
    } catch {
      window.clearTimeout(timer);
      pendingUnload = null;
      resolve();
    }
  });
  worker.terminate();
  worker = spawnWorker();
  attachWorkerHandlers(worker);
  state.workerHasLoadedEngine = false;
  state.loadedModel = null;
  state.modelLoaded = false;
  state.workerRecycleCount += 1;
}

async function unloadModel(): Promise<void> {
  if (state.loadingModel || state.synthesizing) {
    return;
  }
  await recycleWorkerIfNeeded();
  renderModelSelection();
  updateButtons();
}

async function loadModel(clearCache = false): Promise<LoadStats> {
  if (pendingLoad) {
    throw new Error("Model load already in progress.");
  }
  setError(null);
  state.loadingModel = true;
  updateButtons();
  const t = STRINGS[state.uiLang];
  refs.loadStatusText.textContent = t.loadStatusInit;
  refs.loadProgressBar.style.width = "2%";
  refs.loadProgressTrack.setAttribute("aria-valuenow", "2");

  // Free device buffers and terminate the old WASM linear memory before switching/reloading.
  await recycleWorkerIfNeeded();

  const resolvedWasmUrl = new URL(wasmUrl, window.location.href).href;
  const modelBaseUrls = resolveSelectedEndpointUrls();
  const chosenMeta = resolveSelectedVariantMeta();
  const backend = (refs.backendSelect.value || "auto") as BackendOption;
  const storage = (refs.storageSelect.value || "auto") as StorageOption;
  const targetModelId = state.selectedModel;

  return new Promise<LoadStats>((resolve, reject) => {
    pendingLoad = { resolve, reject };
    const msg: WorkerRequest = {
      type: "load_bundle",
      modelId: targetModelId,
      codecSubPath:
        chosenMeta?.codecSubPath ??
        (targetModelId === "gpt-sovits-v2proplus" ? "" : "codec/"),
      lmSubPath:
        chosenMeta?.lmSubPath ??
        (targetModelId === "qwen3-tts-0.6b"
          ? "qwen3-tts-0.6b/lm/"
          : targetModelId === "gpt-sovits-v2proplus"
            ? "gpt-sovits-v2proplus/"
            : "lm/"),
      wasmUrl: resolvedWasmUrl,
      modelBaseUrls,
      fetchTimeoutMs,
      backend,
      storage,
      clearCache,
    };
    worker.postMessage(msg);
  });
}

function clearCache(): Promise<void> {
  if (pendingClear) {
    return Promise.resolve();
  }
  setError(null);
  const storage = (refs.storageSelect.value || "auto") as StorageOption;
  return new Promise<void>((resolve, reject) => {
    pendingClear = { resolve, reject };
    worker.postMessage({ type: "clear_cache", storage } satisfies WorkerRequest);
  });
}

function buildSynthOptions(): SynthOptions {
  const target = refs.targetTextInput.value.trim();
  const selectedLang = refs.targetLangSelect.value as TargetLangOption;
  const hasHangul = /[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]/.test(target);
  const lang =
    selectedLang && selectedLang !== "auto"
      ? selectedLang
      : hasHangul
        ? "Korean"
        : "English";
  const isQwen = state.selectedModel === "qwen3-tts-0.6b";
  const isGsv = state.selectedModel === "gpt-sovits-v2proplus";
  const defaultTopK = isQwen ? 50 : isGsv ? 15 : 10;
  const options: SynthOptions = {
    mode: isQwen ? state.selectedMode : undefined,
    lang,
    refLang: isGsv ? "auto" : undefined,
    greedy: refs.greedyCheckbox.checked,
    temperature: Number(refs.tempInput.value || (isGsv ? 1.0 : 0.9)),
    topK: Math.max(1, Math.round(Number(refs.topkInput.value || defaultTopK))),
    topP: 1.0,
    repetitionPenalty: isGsv ? 1.35 : 1.05,
    noiseScale: isGsv ? 0.5 : undefined,
    speed: isGsv ? 1.0 : undefined,
    seed: Math.max(0, Math.round(Number(refs.seedInput.value || 42))),
    minFrames: isQwen ? 2 : 6,
    maxFrames: Math.max(12, Math.round(Number(refs.maxFramesInput.value || (isGsv ? 300 : 400)))),
    trimRefSilence: false,
  };
  if (
    typeof state.batchFramesOverride === "number" &&
    Number.isFinite(state.batchFramesOverride) &&
    state.batchFramesOverride > 0
  ) {
    options.batchFrames = state.batchFramesOverride;
  }
  return options;
}

function synthesize(): Promise<SynthTelemetry | null> {
  if (!state.modelLoaded || !state.refDecoded) {
    return Promise.reject(new Error("Load model and reference audio first."));
  }
  if (pendingSynth) {
    return Promise.reject(new Error("Synthesis already running."));
  }
  const refText = refs.refTextInput.value.trim();
  const targetText = refs.targetTextInput.value.trim();
  const refRequired =
    state.selectedModel !== "qwen3-tts-0.6b" || state.selectedMode === "icl";
  if ((refRequired && !refText) || !targetText) {
    const err = new Error(
      refRequired
        ? "Both reference transcript and target text are required."
        : "Target text is required."
    );
    setError(err.message);
    return Promise.reject(err);
  }
  setError(null);
  state.synthesizing = true;
  state.synthStages = [];
  resetStageStepper();
  updateButtons();

  const refWavBytes =
    state.selectedModel === "gpt-sovits-v2proplus"
      ? encodeMonoWavPcm16(
          sliceTrimmedSamplesAtRate(
            state.refDecoded.monoNative,
            state.refDecoded.sourceSampleRate,
            state.refTrimStartSec,
            state.refTrimEndSec
          ),
          state.refDecoded.sourceSampleRate
        )
      : encodeMonoWavPcm16(
          sliceTrimmedSamples(
            state.refDecoded.samples24k,
            state.refTrimStartSec,
            state.refTrimEndSec
          ),
          TARGET_SAMPLE_RATE
        );
  const options = buildSynthOptions();

  return new Promise<SynthTelemetry | null>((resolve, reject) => {
    pendingSynth = { resolve, reject };
    const req: WorkerRequest = {
      type: "synthesize",
      refWavBytes,
      refText,
      targetText,
      options,
    };
    worker.postMessage(req, [refWavBytes.buffer]);
  });
}

async function trySampleVoice(sampleLang?: UiLang): Promise<SynthTelemetry | null> {
  if (state.loadingModel || state.synthesizing || state.runningSampleDemo) {
    return null;
  }
  const lang = sampleLang ?? state.quickSampleLang;
  state.quickSampleLang = lang;
  renderQuickSampleToggle();
  state.runningSampleDemo = true;
  setError(null);
  updateButtons();
  try {
    const sample = BUILTIN_SAMPLES[lang];
    refs.refPresetSelect.value = sample.presetId;
    refs.targetTextInput.value = sample.targetText;
    await loadSampleRefUrl(sample.url, sample.refText, true);
    if (!state.modelLoaded || state.loadedModel !== state.selectedModel) {
      await loadModel(false);
    }
    return await synthesize();
  } catch (err) {
    setError(err instanceof Error ? err.message : String(err));
    throw err;
  } finally {
    state.runningSampleDemo = false;
    updateButtons();
  }
}

function cancelSynthesis(): void {
  if (!state.synthesizing) {
    return;
  }
  state.cancelCount += 1;
  refs.cancelBtn.disabled = true;
  worker.postMessage({ type: "cancel" } satisfies WorkerRequest);
}

function triggerDownload(): boolean {
  if (!state.lastWavBytes) {
    return false;
  }
  const srKhz = Math.round((state.lastTelemetry?.sampleRate || TARGET_SAMPLE_RATE) / 1000);
  const modelTag = state.lastTelemetry?.model || state.loadedModel || state.selectedModel;
  const filename = `voice-clone-${modelTag}-${srKhz}khz-${state.loadStats?.backend ?? "out"}-${Date.now()}.wav`;
  const blob = new Blob([state.lastWavBytes.slice()], { type: "audio/wav" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  state.lastDownload = { filename, bytes: state.lastWavBytes.byteLength, timestamp: Date.now() };
  return true;
}

function attachWorkerHandlers(targetWorker: Worker): void {
  targetWorker.onmessage = (event: MessageEvent<WorkerResponse>) => {
    const msg = event.data;
    if (!msg) {
      return;
    }

    if (msg.type === "unloaded") {
      pendingUnload?.resolve();
      pendingUnload = null;
      return;
    }

    if (msg.type === "load_progress") {
      const p: LoadProgressEvent = msg.progress;
      const pct =
        p.totalBytes > 0
          ? Math.min(100, Math.round(((p.downloadedBytes + p.cachedBytes) / p.totalBytes) * 100))
          : p.overallTotalShards > 0
            ? Math.round((p.overallShardsLoaded / p.overallTotalShards) * 100)
            : 5;
      refs.loadProgressBar.style.width = `${Math.max(4, pct)}%`;
      refs.loadProgressTrack.setAttribute("aria-valuenow", String(pct));
      refs.loadProgressDetail.textContent = `${p.overallShardsLoaded} / ${p.overallTotalShards} shards · ${fmtBytesMiB(
        p.downloadedBytes + p.cachedBytes
      )} / ${fmtBytesMiB(p.totalBytes)}${
        p.downloadedBytes > 0 ? ` (${fmtBytesMiB(p.downloadedBytes)} net)` : ""
      }`;
      if (p.stage === "init") {
        refs.loadStatusText.textContent = STRINGS[state.uiLang].loadStatusInit;
      } else {
        const src = p.source || (p.fromCache ? "Browser Cache" : "Primary (R2)");
        const fo = p.failoverCount && p.failoverCount > 0 ? ` · ${p.failoverCount} failovers` : "";
        refs.loadStatusText.textContent = `Loading ${p.stage} shard ${p.shardsLoaded ?? p.overallShardsLoaded}/${p.totalShards ?? p.overallTotalShards} (${src}${fo})…`;
      }
      return;
    }

    if (msg.type === "bundle_loaded") {
      state.loadingModel = false;
      state.modelLoaded = true;
      state.workerHasLoadedEngine = true;
      state.loadedModel = msg.loadStats.modelId;
      state.loadStats = msg.loadStats;
      state.manifestSummary = msg.manifestSummary;
      refs.loadProgressBar.style.width = "100%";
      refs.loadProgressTrack.setAttribute("aria-valuenow", "100");
      const activeSrc = msg.loadStats.activeSource || msg.loadStats.shardSource;
      refs.loadProgressDetail.textContent = `${msg.loadStats.totalShards} / ${msg.loadStats.totalShards} shards · ${fmtBytesMiB(
        msg.manifestSummary.totalBytes
      )} (${msg.loadStats.cacheMisses === 0 ? "0 net" : `${msg.loadStats.cacheMisses} net`} · ${activeSrc})`;
      refs.loadStatusText.textContent = `${STRINGS[state.uiLang].loadStatusDone} (${msg.loadStats.modelId}, ${msg.loadStats.backend}, ${activeSrc}, ${fmtMs(
        msg.loadStats.loadMs
      )})`;
      renderModelSelection();
      renderBackendBadge();
      renderCacheBadges();
      renderLoadTelemetry(msg.loadStats);
      updateButtons();
      if (state.refDecoded) {
        refs.synthStatusText.textContent = STRINGS[state.uiLang].loadStatusDone;
      }
      pendingLoad?.resolve(msg.loadStats);
      pendingLoad = null;
      return;
    }

    if (msg.type === "cache_cleared") {
      state.loadStats = null;
      state.modelLoaded = false;
      state.loadedModel = null;
      state.manifestSummary = null;
      refs.loadProgressBar.style.width = "0%";
      refs.loadProgressTrack.setAttribute("aria-valuenow", "0");
      refs.loadProgressDetail.textContent = "0 / 0 shards · 0.0 / 0.0 MiB";
      refs.loadStatusText.textContent = STRINGS[state.uiLang].cacheCleared;
      refs.tSource.textContent = "—";
      refs.tBreakdown.textContent = "—";
      refs.tFailovers.textContent = "—";
      renderModelSelection();
      renderBackendBadge();
      renderCacheBadges();
      updateButtons();
      pendingClear?.resolve();
      pendingClear = null;
      return;
    }

    if (msg.type === "synth_progress") {
      state.synthStages.push(msg.progress);
      applyStageProgress(msg.progress);
      return;
    }

    if (msg.type === "synth_done") {
      state.synthesizing = false;
      state.lastWavBytes = msg.wavBytes;
      state.lastTelemetry = msg.telemetry;
      state.outSamples = decodeOutputWavSamples(msg.wavBytes);

      if (state.outBlobUrl) {
        URL.revokeObjectURL(state.outBlobUrl);
      }
      state.outBlobUrl = URL.createObjectURL(
        new Blob([msg.wavBytes.slice()], { type: "audio/wav" })
      );
      refs.outAudio.src = state.outBlobUrl;
      const srKhz = Math.round((msg.telemetry.sampleRate || TARGET_SAMPLE_RATE) / 1000);
      refs.outDurationLabel.textContent = `${msg.telemetry.audioDurationSec.toFixed(2)} s · ${srKhz} kHz`;
      drawOutputWaveform(refs.outWaveformCanvas, state.outSamples);
      renderTelemetry(msg.telemetry);

      refs.stageEncoding.className = "stage-step done";
      refs.stageSv.className =
        msg.telemetry.model === "gpt-sovits-v2proplus" ? "stage-step done" : "stage-step hidden";
      refs.stageGenerating.className = "stage-step done";
      refs.stageDecoding.className = "stage-step done";
      const modeTag = msg.telemetry.mode ? ` · ${msg.telemetry.mode}` : "";
      refs.synthStatusText.textContent = `${STRINGS[state.uiLang].synthDone} (${msg.telemetry.model}${modeTag}, ${msg.telemetry.framesGenerated}f, ${fmtMs(
        msg.telemetry.totalInferMs
      )}, RTF ${msg.telemetry.rtf.toFixed(2)}×)`;
      updateButtons();
      pendingSynth?.resolve(msg.telemetry);
      pendingSynth = null;
      return;
    }

    if (msg.type === "synth_cancelled") {
      state.synthesizing = false;
      state.lastCancelFrames = msg.framesGenerated;
      resetStageStepper();
      refs.synthStatusText.textContent = `${STRINGS[state.uiLang].synthCancelled} (${msg.framesGenerated}f)`;
      updateButtons();
      pendingSynth?.resolve(null);
      pendingSynth = null;
      return;
    }

    if (msg.type === "error") {
      setError(msg.message);
      if (msg.scope === "load") {
        state.loadingModel = false;
        updateButtons();
        pendingLoad?.reject(new Error(msg.message));
        pendingLoad = null;
      } else if (msg.scope === "cache") {
        pendingClear?.reject(new Error(msg.message));
        pendingClear = null;
      } else {
        state.synthesizing = false;
        resetStageStepper();
        updateButtons();
        pendingSynth?.reject(new Error(msg.message));
        pendingSynth = null;
      }
    }
  };
}
attachWorkerHandlers(worker);

function bindEvents(): void {
  refs.langBtnEn.addEventListener("click", () => applyLanguage("en"));
  refs.langBtnKo.addEventListener("click", () => applyLanguage("ko"));

  refs.quickSampleEnBtn.addEventListener("click", () => {
    state.quickSampleLang = "en";
    renderQuickSampleToggle();
  });
  refs.quickSampleKoBtn.addEventListener("click", () => {
    state.quickSampleLang = "ko";
    renderQuickSampleToggle();
  });
  refs.trySampleBtn.addEventListener("click", () => {
    void trySampleVoice(state.quickSampleLang).catch(() => {});
  });

  refs.modelCardM5.addEventListener("click", (ev) => {
    if ((ev.target as HTMLElement).closest("select,button")) {
      return;
    }
    selectModel("m5-tts-50m");
  });
  refs.modelCardM5.addEventListener("keydown", (ev) => {
    if (ev.target === refs.modelCardM5 && (ev.key === "Enter" || ev.key === " ")) {
      ev.preventDefault();
      selectModel("m5-tts-50m");
    }
  });
  refs.modelCardQwen3.addEventListener("click", (ev) => {
    if ((ev.target as HTMLElement).closest("select,button")) {
      return;
    }
    selectModel("qwen3-tts-0.6b");
  });
  refs.modelCardQwen3.addEventListener("keydown", (ev) => {
    if (ev.target === refs.modelCardQwen3 && (ev.key === "Enter" || ev.key === " ")) {
      ev.preventDefault();
      selectModel("qwen3-tts-0.6b");
    }
  });
  refs.modelCardGsv.addEventListener("click", (ev) => {
    if ((ev.target as HTMLElement).closest("select,button")) {
      return;
    }
    selectModel("gpt-sovits-v2proplus");
  });
  refs.modelCardGsv.addEventListener("keydown", (ev) => {
    if (ev.target === refs.modelCardGsv && (ev.key === "Enter" || ev.key === " ")) {
      ev.preventDefault();
      selectModel("gpt-sovits-v2proplus");
    }
  });
  refs.qwenModeXvectorBtn.addEventListener("click", () => selectMode("xvector"));
  refs.qwenModeIclBtn.addEventListener("click", () => selectMode("icl"));

  refs.variantSelect.addEventListener("change", () => {
    state.selectedModel = "m5-tts-50m";
    state.selectedVariant = refs.variantSelect.value as ModelVariantId;
    state.modelLoaded = false;
    renderModelSelection();
    updateButtons();
  });
  refs.qwenVariantSelect.addEventListener("change", () => {
    state.selectedModel = "qwen3-tts-0.6b";
    state.selectedVariant = refs.qwenVariantSelect.value as ModelVariantId;
    state.modelLoaded = false;
    renderModelSelection();
    updateButtons();
  });
  refs.sovitsVariantSelect.addEventListener("change", () => {
    state.selectedModel = "gpt-sovits-v2proplus";
    state.selectedVariant = refs.sovitsVariantSelect.value as ModelVariantId;
    state.modelLoaded = false;
    renderModelSelection();
    updateButtons();
  });

  refs.modelBaseInput.addEventListener("change", () => {
    void refreshVariants();
  });
  refs.modelMirrorInput.addEventListener("change", () => {
    void refreshVariants();
  });
  refs.resetEndpointsBtn.addEventListener("click", () => {
    void resetEndpointsToDefaults();
  });

  refs.loadModelBtn.addEventListener("click", () => {
    void loadModel(false).catch(() => {});
  });

  refs.clearCacheBtn.addEventListener("click", () => {
    void clearCache().catch(() => {});
  });

  refs.refPresetSelect.addEventListener("change", () => {
    const preset = REFERENCE_PRESETS.find((p) => p.id === refs.refPresetSelect.value);
    if (preset) {
      refs.refTextInput.value = preset.text;
    }
  });

  refs.refFileInput.addEventListener("change", async () => {
    const file = refs.refFileInput.files?.[0];
    if (!file) {
      return;
    }
    try {
      setError(null);
      await applyDecodedReferenceBuffer(await file.arrayBuffer());
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  });

  refs.loadSampleUrlBtn.addEventListener("click", () => {
    const url = refs.sampleUrlInput.value.trim();
    if (!url) {
      return;
    }
    void loadSampleRefUrl(url).catch((err) => {
      setError(err instanceof Error ? err.message : String(err));
    });
  });

  refs.micBtn.addEventListener("click", async () => {
    try {
      setError(null);
      if (micRecorder.isRecording) {
        const recorded = await micRecorder.stop();
        refs.micBtn.classList.remove("btn-recording");
        refs.micBtn.textContent = STRINGS[state.uiLang].recordMicBtn;
        refs.micTimer.classList.add("hidden");
        if (recorded.byteLength > 0) {
          await applyDecodedReferenceBuffer(recorded);
        }
      } else {
        refs.micTimer.textContent = "00:00.0";
        refs.micTimer.classList.remove("hidden");
        refs.micBtn.classList.add("btn-recording");
        refs.micBtn.textContent = STRINGS[state.uiLang].stopMicBtn;
        await micRecorder.start(refs.refWaveformCanvas, (sec) => {
          refs.micTimer.textContent = fmtSec(sec);
        });
      }
    } catch (err) {
      refs.micBtn.classList.remove("btn-recording");
      refs.micBtn.textContent = STRINGS[state.uiLang].recordMicBtn;
      refs.micTimer.classList.add("hidden");
      setError(err instanceof Error ? err.message : String(err));
    }
  });

  refs.autoTrimCheckbox.addEventListener("change", () => {
    if (!state.refDecoded) {
      return;
    }
    if (refs.autoTrimCheckbox.checked) {
      state.refTrimStartSec = state.refDecoded.autoTrimStartSec;
      state.refTrimEndSec = state.refDecoded.autoTrimEndSec;
    } else {
      state.refTrimStartSec = 0;
      state.refTrimEndSec = state.refDecoded.rawDurationSec;
    }
    updateReferencePreview();
  });

  refs.trimStartRange.addEventListener("input", () => {
    if (!state.refDecoded) {
      return;
    }
    refs.autoTrimCheckbox.checked = false;
    state.refTrimStartSec = Number(refs.trimStartRange.value);
    if (state.refTrimStartSec >= state.refTrimEndSec - 0.1) {
      state.refTrimEndSec = Math.min(state.refDecoded.rawDurationSec, state.refTrimStartSec + 0.1);
    }
    updateReferencePreview();
  });

  refs.trimEndRange.addEventListener("input", () => {
    if (!state.refDecoded) {
      return;
    }
    refs.autoTrimCheckbox.checked = false;
    state.refTrimEndSec = Number(refs.trimEndRange.value);
    if (state.refTrimEndSec <= state.refTrimStartSec + 0.1) {
      state.refTrimStartSec = Math.max(0, state.refTrimEndSec - 0.1);
    }
    updateReferencePreview();
  });

  // Pointer drag trimming on reference waveform canvas.
  let dragHandle: "start" | "end" | null = null;
  const setTrimFromPointer = (clientX: number) => {
    if (!state.refDecoded || !dragHandle) {
      return;
    }
    const rect = refs.refWaveformCanvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const sec = frac * state.refDecoded.rawDurationSec;
    refs.autoTrimCheckbox.checked = false;
    if (dragHandle === "start") {
      state.refTrimStartSec = Math.min(sec, state.refTrimEndSec - 0.1);
    } else {
      state.refTrimEndSec = Math.max(sec, state.refTrimStartSec + 0.1);
    }
    updateReferencePreview();
  };
  refs.refWaveformCanvas.addEventListener("pointerdown", (ev) => {
    if (!state.refDecoded) {
      return;
    }
    const rect = refs.refWaveformCanvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
    const sec = frac * state.refDecoded.rawDurationSec;
    dragHandle =
      Math.abs(sec - state.refTrimStartSec) <= Math.abs(sec - state.refTrimEndSec)
        ? "start"
        : "end";
    refs.refWaveformCanvas.setPointerCapture(ev.pointerId);
    setTrimFromPointer(ev.clientX);
  });
  refs.refWaveformCanvas.addEventListener("pointermove", (ev) => {
    if (dragHandle) {
      setTrimFromPointer(ev.clientX);
    }
  });
  refs.refWaveformCanvas.addEventListener("pointerup", () => {
    dragHandle = null;
  });

  refs.sampleEnBtn.addEventListener("click", () => {
    refs.targetTextInput.value = TARGET_SAMPLES.en;
  });
  refs.sampleKoBtn.addEventListener("click", () => {
    refs.targetTextInput.value = TARGET_SAMPLES.ko;
  });

  refs.synthesizeBtn.addEventListener("click", () => {
    void synthesize().catch(() => {});
  });
  refs.cancelBtn.addEventListener("click", cancelSynthesis);
  refs.downloadWavBtn.addEventListener("click", triggerDownload);

  window.addEventListener("resize", () => {
    if (state.refDecoded) {
      drawReferenceWaveform(
        refs.refWaveformCanvas,
        state.refDecoded.samples24k,
        state.refTrimStartSec,
        state.refTrimEndSec
      );
    } else {
      drawEmptyWaveform(refs.refWaveformCanvas, STRINGS[state.uiLang].noAudioLoaded);
    }
    if (state.outSamples.length > 0) {
      drawOutputWaveform(refs.outWaveformCanvas, state.outSamples);
    } else {
      drawEmptyWaveform(refs.outWaveformCanvas, "—");
    }
  });
}

async function maybeRunAutomation(): Promise<void> {
  const suiteRaw = params.get("e2eSuite");
  const autorun = params.get("autorun") === "1";
  if (!suiteRaw && !autorun) {
    return;
  }

  const closeOnDone = params.get("closeOnDone") === "1";
  const postReport = async (payload: Record<string, unknown>) => {
    try {
      await fetch("/api/report", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch {
      // Ignore if running without test report endpoint.
    }
  };
  const postWav = async (name: string, wavBytes: Uint8Array) => {
    await fetch(`/api/wav?name=${encodeURIComponent(name)}`, {
      method: "POST",
      headers: { "Content-Type": "audio/wav" },
      body: wavBytes.slice(),
    });
  };

  try {
    let steps: E2eSuiteStep[];
    if (suiteRaw) {
      steps = JSON.parse(suiteRaw) as E2eSuiteStep[];
    } else {
      const lang: UiLang = params.get("lang") === "ko" ? "ko" : "en";
      const builtin = BUILTIN_SAMPLES[lang];
      steps = [
        {
          runId: params.get("runId") || `autorun-${lang}`,
          lang,
          backend: (params.get("backend") || "auto") as BackendOption,
          storage: (params.get("storage") || "auto") as StorageOption,
          clearCache: params.get("clearCache") === "1",
          resetServerStats: true,
          sampleRefUrl: params.get("sampleRefUrl") || builtin.url,
          refText: params.get("sampleTranscript") || builtin.refText,
          targetText: params.get("targetText") || builtin.targetText,
          greedy: params.get("greedy") === "1",
          temperature: Number(params.get("temperature") || 0.9),
          topK: Number(params.get("topK") || 10),
          seed: Number(params.get("seed") || 42),
          maxFrames: Number(params.get("maxFrames") || 400),
          batchFrames: params.get("batchFrames") ? Number(params.get("batchFrames")) : undefined,
          saveWav: params.get("saveWav") || undefined,
        },
      ];
    }

    for (const step of steps) {
      if (step.resetServerStats) {
        await fetch("/api/reset-stats", { method: "POST" }).catch(() => {});
      }
      applyLanguage(step.lang);
      if (step.modelId) {
        selectModel(step.modelId);
      }
      if (step.mode) {
        selectMode(step.mode);
      }
      if (step.targetLang) {
        refs.targetLangSelect.value = step.targetLang;
      }
      if (step.backend) {
        refs.backendSelect.value = step.backend;
      }
      if (step.storage) {
        refs.storageSelect.value = step.storage;
      }
      refs.tempInput.value = String(step.temperature ?? 0.9);
      const defaultTopK = state.selectedModel === "qwen3-tts-0.6b" ? 50 : 10;
      refs.topkInput.value = String(step.topK ?? defaultTopK);
      refs.seedInput.value = String(step.seed ?? 42);
      refs.maxFramesInput.value = String(step.maxFrames ?? 400);
      refs.greedyCheckbox.checked = Boolean(step.greedy);
      state.batchFramesOverride = step.batchFrames;
      refs.autoTrimCheckbox.checked = true;

      await loadSampleRefUrl(step.sampleRefUrl, step.refText);
      refs.targetTextInput.value = step.targetText;
      await refreshVariants();
      await loadModel(Boolean(step.clearCache));
      const telemetry = await synthesize();
      if (telemetry && step.saveWav && state.lastWavBytes) {
        await postWav(step.saveWav, state.lastWavBytes);
      }
      await postReport({
        runId: step.runId,
        lang: step.lang,
        ...(telemetry ?? {}),
        error: null,
      });
    }
  } catch (err) {
    await postReport({
      runId: params.get("runId") || "e2e-error",
      error: err instanceof Error ? err.message : String(err),
    });
  } finally {
    if (closeOnDone) {
      window.setTimeout(() => window.close(), 250);
    }
  }
}

function exposeInspectionHook(): void {
  window.__VOICE_CLONE_APP__ = {
    get uiLang() {
      return state.uiLang;
    },
    get quickSampleLang() {
      return state.quickSampleLang;
    },
    get selectedModel() {
      return state.selectedModel;
    },
    get selectedMode() {
      return state.selectedMode;
    },
    get loadedModel() {
      return state.loadedModel;
    },
    get workerRecycleCount() {
      return state.workerRecycleCount;
    },
    get isEmbedded() {
      return isEmbedded;
    },
    get loadingModel() {
      return state.loadingModel;
    },
    get synthesizing() {
      return state.synthesizing;
    },
    get runningSampleDemo() {
      return state.runningSampleDemo;
    },
    get modelLoaded() {
      return state.modelLoaded;
    },
    get primaryBaseUrl() {
      return refs.modelBaseInput.value.trim();
    },
    get mirrorBaseUrl() {
      return refs.modelMirrorInput.value.trim();
    },
    get fetchTimeoutMs() {
      return fetchTimeoutMs;
    },
    get loadStats() {
      return state.loadStats;
    },
    get manifestSummary() {
      return state.manifestSummary;
    },
    get lastTelemetry() {
      return state.lastTelemetry;
    },
    get lastWavByteLength() {
      return state.lastWavBytes?.byteLength ?? 0;
    },
    get lastDownload() {
      return state.lastDownload;
    },
    get lastError() {
      return state.lastError;
    },
    get synthStages() {
      return state.synthStages;
    },
    get cancelCount() {
      return state.cancelCount;
    },
    get lastCancelFrames() {
      return state.lastCancelFrames;
    },
    get variants() {
      return state.variants;
    },
    get allVariants() {
      return state.allVariants;
    },
    get refAudio() {
      if (!state.refDecoded) {
        return null;
      }
      return {
        sourceSampleRate: state.refDecoded.sourceSampleRate,
        sourceChannels: state.refDecoded.sourceChannels,
        rawDurationSec: state.refDecoded.rawDurationSec,
        trimStartSec: state.refTrimStartSec,
        trimEndSec: state.refTrimEndSec,
        autoTrim: refs.autoTrimCheckbox.checked,
      };
    },
    get outputAudio() {
      return {
        duration: Number.isFinite(refs.outAudio.duration) ? refs.outAudio.duration : 0,
        readyState: refs.outAudio.readyState,
        srcPresent: Boolean(refs.outAudio.src),
      };
    },
    selectModel,
    selectMode,
    triggerDownload,
    exportLastWavBase64: () => (state.lastWavBytes ? uint8ToBase64(state.lastWavBytes) : null),
    loadModel,
    unloadModel,
    loadSampleRefUrl,
    trySampleVoice,
    resetEndpointsToDefaults,
    synthesize,
    cancelSynthesis,
  };
}

async function initApp(): Promise<void> {
  refs.modelBaseInput.value = params.has("modelBase")
    ? params.get("modelBase")!
    : envDefaultModelBase;
  // Honor explicit empty `?modelMirror=` to disable mirror failover during tests.
  refs.modelMirrorInput.value = params.has("modelMirror")
    ? params.get("modelMirror")!
    : envDefaultModelMirror;

  const reqBackend = params.get("backend");
  if (reqBackend === "auto" || reqBackend === "webgpu" || reqBackend === "cpu") {
    refs.backendSelect.value = reqBackend;
  }
  const reqStorage = params.get("storage");
  if (reqStorage === "auto" || reqStorage === "cache-api" || reqStorage === "indexeddb") {
    refs.storageSelect.value = reqStorage;
  }
  if (params.get("temperature")) {
    refs.tempInput.value = params.get("temperature")!;
  } else if (state.selectedModel === "gpt-sovits-v2proplus") {
    refs.tempInput.value = "1.0";
  }
  if (params.get("topK")) {
    refs.topkInput.value = params.get("topK")!;
  } else if (state.selectedModel === "qwen3-tts-0.6b") {
    refs.topkInput.value = "50";
  } else if (state.selectedModel === "gpt-sovits-v2proplus") {
    refs.topkInput.value = "15";
  }
  if (params.get("seed")) {
    refs.seedInput.value = params.get("seed")!;
  }
  if (params.get("maxFrames")) {
    refs.maxFramesInput.value = params.get("maxFrames")!;
  } else if (state.selectedModel === "gpt-sovits-v2proplus") {
    refs.maxFramesInput.value = "300";
  }
  if (params.get("greedy") === "1") {
    refs.greedyCheckbox.checked = true;
  }

  populatePresets();
  const initialPreset =
    REFERENCE_PRESETS.find((p) => p.id === refs.refPresetSelect.value) ?? REFERENCE_PRESETS[0];
  refs.refTextInput.value = params.get("sampleTranscript") || initialPreset.text;
  refs.targetTextInput.value = params.get("targetText") || TARGET_SAMPLES[state.uiLang];

  applyLanguage(state.uiLang);
  bindEvents();
  exposeInspectionHook();

  await refreshVariants();

  const sampleRefUrl = params.get("sampleRefUrl");
  if (sampleRefUrl && !params.get("e2eSuite") && params.get("autorun") !== "1") {
    refs.sampleUrlInput.value = sampleRefUrl;
    await loadSampleRefUrl(sampleRefUrl, params.get("sampleTranscript") || undefined).catch(
      (err) => setError(err instanceof Error ? err.message : String(err))
    );
  }

  await maybeRunAutomation();
}

void initApp();
