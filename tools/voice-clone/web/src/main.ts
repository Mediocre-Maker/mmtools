import wasmUrl from "../../crates/voice-wasm/pkg/voice_wasm_bg.wasm?url";
import {
  MicRecorder,
  TARGET_SAMPLE_RATE,
  computePeaks,
  decodeAudioToMono24k,
  decodeOutputWavSamples,
  drawBlockWave,
  encodeMonoWavPcm16,
  sliceTrimmedSamples,
  sliceTrimmedSamplesAtRate,
  type DecodedReferenceAudio,
} from "./audio.ts";
import {
  classifyError,
  estimateRunSec,
  estimateSpeechSec,
  formatDuration,
  framesPerSecond,
  isPartlySaved,
  isPhoneLike,
  missingBytes,
  missingMb,
  recordTiming,
  type FriendlyErrorKey,
} from "./flow.ts";
import {
  BUILTIN_SAMPLES,
  CHIP_TEXT,
  PHRASES,
  REFERENCE_PRESETS,
  STRINGS,
  TARGET_SAMPLES,
  type StringKey,
} from "./i18n.ts";
import {
  DEFAULT_FETCH_TIMEOUT_MS,
  DEFAULT_MIRROR_MODEL_URL,
  DEFAULT_PRIMARY_MODEL_URL,
  SHARED_CODEC_12HZ_SHA256,
  autoBackendPrefersCpu,
  probeAllModels,
  resolveVariantEndpointUrls,
  type ProbedModelVariants,
  type ProbedVariant,
} from "./models.ts";
import { Player } from "./player.ts";
import { PREVIEWS } from "./previews.ts";
import type {
  BackendOption,
  LoadProgressEvent,
  LoadStats,
  ManifestSummary,
  ModelId,
  ModelVariantId,
  PackageCacheState,
  Qwen3CloneMode,
  ShardCacheReport,
  StorageOption,
  SynthOptions,
  SynthProgressEvent,
  SynthTelemetry,
  TargetLangOption,
  UiLang,
  WorkerRequest,
  WorkerResponse,
} from "./types.ts";

type VoiceSource = "sample" | "record" | "file";
type StepNo = 1 | 2 | 3;
type DrawerTab = "model" | "gen" | "store" | "log";

const M5: ModelId = "m5-tts-50m";
const QWEN: ModelId = "qwen3-tts-0.6b";
const GSV: ModelId = "gpt-sovits-v2proplus";

/** Reference clips outside 3-10 s clone poorly, and longer ones only cost memory. */
const MAX_UPLOAD_REF_SEC = 10;
const MAX_RECORD_SEC = 15;
const MIN_RECORD_SEC = 1;
const QUIET_PEAK = 0.01;
/** Only used to pace the progress bar until this device has its own history. */
const FALLBACK_RTF: Record<ModelId, number> = { [M5]: 3, [QWEN]: 15, [GSV]: 7.5 } as Record<
  ModelId,
  number
>;

const COLOR = {
  cyan: "#6cf0ff",
  cyanDim: "#4499d0",
  yellow: "#f4ff2b",
  ink: "#020629",
  olive: "#9aa51c",
  cobalt: "#0b24d6",
  cobaltLight: "#2b4dff",
  cut: "#0e23b8",
  coral: "#ffa98f",
};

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

interface VoiceClip {
  decoded: DecodedReferenceAudio | null;
  trimStartSec: number;
  trimEndSec: number;
  autoTrim: boolean;
  transcript: string;
}

interface Job {
  phase: "load" | "synth";
  /** True when nothing had to be downloaded, so the wording says "opening" instead. */
  savedFiles: boolean;
  needMb: number;
  synthStartedAt: number;
  expectedSec: number;
  cancelled: boolean;
}

const state = {
  uiLang: initialUiLang,
  step: 1 as StepNo,
  source: "sample" as VoiceSource,
  clips: { sample: null, record: null, file: null } as Record<VoiceSource, VoiceClip | null>,
  fileName: null as string | null,
  fileCapped: false,
  wordsUnknown: false,
  /** Model choice to go back to when "I'm not sure what it says" is unticked. */
  modelBeforeUnknown: null as { model: ModelId; mode: Qwen3CloneMode } | null,
  promptId: "",
  recording: false,
  recordingText: null as string | null,
  liveLevels: [] as number[],
  voiceProblem: null as FriendlyErrorKey | "errTooShort" | "errTooQuiet" | null,
  heard: false,
  heavyAccepted: false,
  drawerTab: "model" as DrawerTab,
  drawerOpen: false,
  quickSampleLang: initialUiLang,
  selectedModel: initialSelectedModel as ModelId,
  selectedMode: initialSelectedMode as Qwen3CloneMode,
  loadedModel: null as ModelId | null,
  loadedKey: null as string | null,
  engineSuspect: false,
  workerHasLoadedEngine: false,
  workerRecycleCount: 0,
  allVariants: { [M5]: [], [QWEN]: [], [GSV]: [] } as unknown as ProbedModelVariants,
  variants: [] as ProbedVariant[],
  selectedVariant: (params.get("variant") || "q4") as ModelVariantId,
  cacheReport: null as ShardCacheReport | null,
  loadingModel: false,
  /** A quiet background load of already saved files while the user writes. */
  warming: false,
  warmFailedKey: null as string | null,
  synthesizing: false,
  runningSampleDemo: false,
  modelLoaded: false,
  loadStats: null as LoadStats | null,
  loadProgress: null as LoadProgressEvent | null,
  manifestSummary: null as ManifestSummary | null,
  refDecoded: null as DecodedReferenceAudio | null,
  refPeaks: new Float32Array(0) as Float32Array,
  refTrimStartSec: 0,
  refTrimEndSec: 0,
  refBlobUrl: null as string | null,
  outBlobUrl: null as string | null,
  outRefBlobUrl: null as string | null,
  outPeaks: new Float32Array(0) as Float32Array,
  outRefPeaks: new Float32Array(0) as Float32Array,
  outText: "",
  compare: "out" as "ref" | "out",
  lastWavBytes: null as Uint8Array | null,
  lastTelemetry: null as SynthTelemetry | null,
  lastDownload: null as { filename: string; bytes: number; timestamp: number } | null,
  lastError: null as string | null,
  failure: null as FriendlyErrorKey | null,
  job: null as Job | null,
  synthStages: [] as SynthProgressEvent[],
  cancelCount: 0,
  lastCancelFrames: null as number | null,
  batchFramesOverride: params.get("batchFrames") ? Number(params.get("batchFrames")) : undefined,
};

const isAutomated = params.has("e2eSuite") || params.get("autorun") === "1";

const refs = {
  app: el<HTMLElement>("app"),
  topBar: el<HTMLElement>("top-bar"),
  main: el<HTMLElement>("main"),
  bottomBar: el<HTMLElement>("bottom-bar"),
  liveStatus: el<HTMLElement>("live-status"),
  langBtnEn: el<HTMLButtonElement>("lang-btn-en"),
  langBtnKo: el<HTMLButtonElement>("lang-btn-ko"),
  openAdvancedBtn: el<HTMLButtonElement>("open-advanced-btn"),
  // Step 1
  previewPlayBtn: el<HTMLButtonElement>("preview-play-btn"),
  previewRefCanvas: el<HTMLCanvasElement>("preview-ref-canvas"),
  previewCloneCanvas: el<HTMLCanvasElement>("preview-clone-canvas"),
  quickTryTitle: el<HTMLElement>("quick-try-title"),
  quickTryDesc: el<HTMLElement>("quick-try-desc"),
  quickSampleEnBtn: el<HTMLButtonElement>("quick-sample-en-btn"),
  quickSampleKoBtn: el<HTMLButtonElement>("quick-sample-ko-btn"),
  playSampleEnBtn: el<HTMLButtonElement>("play-sample-en-btn"),
  playSampleKoBtn: el<HTMLButtonElement>("play-sample-ko-btn"),
  sampleEnCanvas: el<HTMLCanvasElement>("sample-en-canvas"),
  sampleKoCanvas: el<HTMLCanvasElement>("sample-ko-canvas"),
  recordAsk: el<HTMLElement>("record-ask"),
  recordLine: el<HTMLElement>("record-line"),
  recordControls: el<HTMLElement>("record-controls"),
  micBtn: el<HTMLButtonElement>("mic-btn"),
  micBtnText: el<HTMLElement>("mic-btn-text"),
  micTimer: el<HTMLElement>("mic-timer"),
  otherLineBtn: el<HTMLButtonElement>("other-line-btn"),
  liveWave: el<HTMLElement>("live-wave"),
  liveCanvas: el<HTMLCanvasElement>("live-canvas"),
  chooseFileBtn: el<HTMLButtonElement>("choose-file-btn"),
  refFileInput: el<HTMLInputElement>("ref-file-input"),
  fileNameLabel: el<HTMLElement>("file-name"),
  fileWords: el<HTMLElement>("file-words"),
  fileTranscript: el<HTMLTextAreaElement>("file-transcript"),
  fileLongNote: el<HTMLElement>("file-long-note"),
  unknownWords: el<HTMLInputElement>("unknown-words-checkbox"),
  take: el<HTMLElement>("take"),
  playRefBtn: el<HTMLButtonElement>("play-ref-btn"),
  refWaveformCanvas: el<HTMLCanvasElement>("ref-waveform-canvas"),
  refDurationLabel: el<HTMLElement>("ref-duration-label"),
  trimStartVal: el<HTMLElement>("trim-start-val"),
  trimStartRange: el<HTMLInputElement>("trim-start-range"),
  trimEndVal: el<HTMLElement>("trim-end-val"),
  trimEndRange: el<HTMLInputElement>("trim-end-range"),
  recordAgainBtn: el<HTMLButtonElement>("record-again-btn"),
  refAudio: el<HTMLAudioElement>("ref-audio"),
  voiceProblem: el<HTMLElement>("voice-problem"),
  // Step 2
  targetTextInput: el<HTMLTextAreaElement>("target-text-input"),
  chips: el<HTMLElement>("chips"),
  sampleEnBtn: el<HTMLButtonElement>("sample-en-btn"),
  sampleKoBtn: el<HTMLButtonElement>("sample-ko-btn"),
  chipBirthdayBtn: el<HTMLButtonElement>("chip-birthday-btn"),
  chipNarrationBtn: el<HTMLButtonElement>("chip-narration-btn"),
  speakLang: el<HTMLElement>("speak-lang"),
  speakLangSelect: el<HTMLSelectElement>("speak-lang-select"),
  speechLength: el<HTMLElement>("speech-length"),
  heavyWarning: el<HTMLElement>("heavy-warning"),
  heavyWarningTitle: el<HTMLElement>("heavy-warning-title"),
  heavyWarningDownload: el<HTMLElement>("heavy-warning-download"),
  heavyWarningGoBtn: el<HTMLButtonElement>("heavy-warning-go-btn"),
  heavyWarningFastBtn: el<HTMLButtonElement>("heavy-warning-fast-btn"),
  // Step 3
  outWork: el<HTMLElement>("out-work"),
  outDone: el<HTMLElement>("out-done"),
  outFail: el<HTMLElement>("out-fail"),
  outEmpty: el<HTMLElement>("out-empty"),
  workTitle: el<HTMLElement>("work-title"),
  workCells: el<HTMLElement>("work-cells"),
  workPhases: el<HTMLElement>("work-phases"),
  workDetail: el<HTMLElement>("work-detail"),
  outDurationLabel: el<HTMLElement>("out-duration-label"),
  playOutputBtn: el<HTMLButtonElement>("play-output-btn"),
  outWave: el<HTMLElement>("out-wave"),
  outWaveformCanvas: el<HTMLCanvasElement>("out-waveform-canvas"),
  outAudio: el<HTMLAudioElement>("out-audio"),
  compareRefBtn: el<HTMLButtonElement>("compare-ref-btn"),
  compareOutBtn: el<HTMLButtonElement>("compare-out-btn"),
  downloadWavBtn: el<HTMLButtonElement>("download-wav-btn"),
  failText: el<HTMLElement>("fail-text"),
  retryBtn: el<HTMLButtonElement>("retry-btn"),
  showLogBtn: el<HTMLButtonElement>("show-log-btn"),
  // Bottom bar
  loadPrivacyNote: el<HTMLElement>("load-privacy-note"),
  backBtn: el<HTMLButtonElement>("back-btn"),
  cancelBtn: el<HTMLButtonElement>("cancel-btn"),
  nextBtn: el<HTMLButtonElement>("next-btn"),
  synthesizeBtn: el<HTMLButtonElement>("synthesize-btn"),
  againBtn: el<HTMLButtonElement>("again-btn"),
  // Drawer
  drawer: el<HTMLElement>("advanced-drawer"),
  shade: el<HTMLElement>("advanced-shade"),
  advancedTitle: el<HTMLElement>("advanced-title"),
  closeAdvancedBtn: el<HTMLButtonElement>("close-advanced-btn"),
  modelCardM5: el<HTMLButtonElement>("model-card-m5"),
  modelCardQwen3: el<HTMLButtonElement>("model-card-qwen3"),
  modelCardGsv: el<HTMLButtonElement>("model-card-gptsovits"),
  m5StatusPill: el<HTMLElement>("m5-status-pill"),
  qwenStatusPill: el<HTMLElement>("qwen-status-pill"),
  sovitsStatusPill: el<HTMLElement>("sovits-status-pill"),
  variantSelect: el<HTMLSelectElement>("variant-select"),
  qwenVariantSelect: el<HTMLSelectElement>("qwen-variant-select"),
  sovitsVariantSelect: el<HTMLSelectElement>("sovits-variant-select"),
  qwenNote: el<HTMLElement>("qwen-note"),
  sovitsNote: el<HTMLElement>("sovits-note"),
  qwenModeXvectorBtn: el<HTMLButtonElement>("qwen-mode-xvector-btn"),
  qwenModeIclBtn: el<HTMLButtonElement>("qwen-mode-icl-btn"),
  qwenModeHint: el<HTMLElement>("qwen-mode-hint"),
  backendSelect: el<HTMLSelectElement>("backend-select"),
  backendHint: el<HTMLElement>("backend-hint"),
  sharedCodecBanner: el<HTMLElement>("shared-codec-banner"),
  sharedCodecBannerText: el<HTMLElement>("shared-codec-banner-text"),
  sharedCodecBannerDetail: el<HTMLElement>("shared-codec-banner-detail"),
  codecIdFooter: el<HTMLElement>("codec-id-footer"),
  loadModelBtn: el<HTMLButtonElement>("load-model-btn"),
  unloadModelBtn: el<HTMLButtonElement>("unload-model-btn"),
  trySampleBtn: el<HTMLButtonElement>("try-sample-btn"),
  loadStatusText: el<HTMLElement>("load-status-text"),
  loadProgressDetail: el<HTMLElement>("load-progress-detail"),
  loadProgressTrack: el<HTMLElement>("load-progress-track"),
  loadProgressBar: el<HTMLElement>("load-progress-bar"),
  loaderPrivacyCopy: el<HTMLElement>("loader-privacy-copy"),
  tempInput: el<HTMLInputElement>("temp-input"),
  topkInput: el<HTMLInputElement>("topk-input"),
  seedInput: el<HTMLInputElement>("seed-input"),
  maxFramesInput: el<HTMLInputElement>("max-frames-input"),
  greedyCheckbox: el<HTMLInputElement>("greedy-checkbox"),
  targetLangSelect: el<HTMLSelectElement>("target-lang-select"),
  refTextLabel: el<HTMLElement>("ref-text-label"),
  refTextInput: el<HTMLTextAreaElement>("ref-text-input"),
  refPresetSelect: el<HTMLSelectElement>("ref-preset-select"),
  refFormatBadge: el<HTMLElement>("ref-format-badge"),
  refSourceInfo: el<HTMLElement>("ref-source-info"),
  autoTrimCheckbox: el<HTMLInputElement>("auto-trim-checkbox"),
  sampleUrlInput: el<HTMLInputElement>("sample-url-input"),
  loadSampleUrlBtn: el<HTMLButtonElement>("load-sample-url-btn"),
  storageSelect: el<HTMLSelectElement>("storage-select"),
  savedFiles: el<HTMLElement>("saved-files"),
  clearCacheBtn: el<HTMLButtonElement>("clear-cache-btn"),
  clearCacheNote: el<HTMLElement>("clear-cache-note"),
  modelBaseInput: el<HTMLInputElement>("model-base-input"),
  modelMirrorInput: el<HTMLInputElement>("model-mirror-input"),
  resetEndpointsBtn: el<HTMLButtonElement>("reset-endpoints-btn"),
  backendBadge: el<HTMLElement>("backend-badge"),
  shardSourceBadge: el<HTMLElement>("shard-source-badge"),
  cacheHitBadge: el<HTMLElement>("cache-hit-badge"),
  sharedCodecBadge: el<HTMLElement>("shared-codec-badge"),
  stageEncoding: el<HTMLElement>("stage-encoding"),
  stageSv: el<HTMLElement>("stage-sv"),
  stageGenerating: el<HTMLElement>("stage-generating"),
  stageDecoding: el<HTMLElement>("stage-decoding"),
  stageEncodingLabel: el<HTMLElement>("stage-encoding-label"),
  stageSvLabel: el<HTMLElement>("stage-sv-label"),
  stageGeneratingLabel: el<HTMLElement>("stage-generating-label"),
  stageDecodingLabel: el<HTMLElement>("stage-decoding-label"),
  synthStatusText: el<HTMLElement>("synth-status-text"),
  errorBanner: el<HTMLElement>("error-banner"),
  noError: el<HTMLElement>("no-error"),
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
};

const all = <T extends HTMLElement>(selector: string): T[] =>
  Array.from(document.querySelectorAll<T>(selector));
const modeButtons = all<HTMLButtonElement>(".mode");
const stepButtons = all<HTMLButtonElement>("#steps button");
const sourceButtons = all<HTMLButtonElement>("[data-source]");
const tabButtons = all<HTMLButtonElement>("[data-tab]");
const workCells = Array.from({ length: 40 }, () => document.createElement("i"));
refs.workCells.append(...workCells);

const t = (key: StringKey): string => STRINGS[state.uiLang][key];
const phrase = () => PHRASES[state.uiLang];

const timingStore: Storage | null = (() => {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
})();

const micRecorder = new MicRecorder();
/** Preview and sample clips; nothing is fetched until the first press. */
const clipAudio = new Audio();
const compareAudio = new Audio();
clipAudio.preload = "none";
const player = new Player(renderPlayButtons, drawWaves);

function spawnWorker(): Worker {
  return new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
}
let worker = spawnWorker();

class LoadCancelledError extends Error {
  constructor() {
    super("Model load cancelled");
    this.name = "LoadCancelledError";
  }
}

interface PendingLoad {
  key: string;
  promise: Promise<LoadStats>;
  resolve: (s: LoadStats) => void;
  reject: (e: Error) => void;
}

let pendingLoad: PendingLoad | null = null;
let cancellingLoad: Promise<void> | null = null;
let onLoadCancelled: (() => void) | null = null;
let pendingUnload: { resolve: () => void } | null = null;
let pendingClear: { resolve: () => void; reject: (e: Error) => void } | null = null;
let pendingSynth: {
  resolve: (t: SynthTelemetry | null) => void;
  reject: (e: Error) => void;
} | null = null;
let hardCancelTimer = 0;
let cacheProbeId = 0;
let jobTicker = 0;

/* ---------- derived state ---------- */

function isBusy(): boolean {
  return (state.loadingModel && !state.warming) || state.synthesizing || state.job !== null;
}

function onPhone(): boolean {
  const nav = navigator as Navigator & { userAgentData?: { mobile?: boolean } };
  return isPhoneLike({
    userAgent: nav.userAgent,
    uaMobile: nav.userAgentData?.mobile,
    maxTouchPoints: nav.maxTouchPoints,
    viewportWidth: window.innerWidth,
  });
}

/** Qwen3 on a phone is allowed, but only after the user has seen what it costs. */
function needsHeavyWarning(): boolean {
  return state.selectedModel === QWEN && !state.heavyAccepted && onPhone();
}

function transcriptOptional(): boolean {
  return state.selectedModel === QWEN && state.selectedMode === "xvector";
}

function voiceReady(): boolean {
  if (state.recording) {
    return false;
  }
  if (state.source === "sample") {
    return true;
  }
  if (!state.refDecoded) {
    return false;
  }
  return state.source === "record" || state.wordsUnknown || refs.refTextInput.value.trim() !== "";
}

function configKey(): string {
  return JSON.stringify([
    state.selectedModel,
    state.selectedVariant,
    refs.backendSelect.value,
    refs.storageSelect.value,
    resolveSelectedEndpointUrls(),
  ]);
}

function needsLoad(): boolean {
  return (
    !state.modelLoaded ||
    state.engineSuspect ||
    state.loadedModel !== state.selectedModel ||
    state.loadedKey !== configKey()
  );
}

function builtinPromptIds(): string[] {
  return Object.values(BUILTIN_SAMPLES).map((s) => s.presetId);
}

function promptsFor(lang: UiLang) {
  const builtin = builtinPromptIds();
  // Easiest line first; the literary one stays reachable through "Another sentence".
  return REFERENCE_PRESETS.filter((p) => p.lang === lang && !builtin.includes(p.id)).sort(
    (a, b) => a.text.length - b.text.length
  );
}

function currentPrompt() {
  return REFERENCE_PRESETS.find((p) => p.id === state.promptId) ?? promptsFor(state.uiLang)[0];
}

function backendForEstimate(): string {
  return state.modelLoaded && state.loadedModel === state.selectedModel && state.loadStats
    ? state.loadStats.backend
    : refs.backendSelect.value;
}

function maxSpeechSec(): number {
  return Math.floor(Number(refs.maxFramesInput.value || 400) / framesPerSecond(state.selectedModel));
}

/* ---------- errors ---------- */

/** Keeps the raw technical message in the telemetry tab; the main screen shows a plain one. */
function setError(message: string | null): void {
  state.lastError = message;
  refs.errorBanner.textContent = message ?? "";
  refs.errorBanner.classList.toggle("hidden", !message);
  refs.noError.hidden = Boolean(message);
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message || err.name : String(err);
}

function showVoiceProblem(problem: typeof state.voiceProblem, raw?: unknown): void {
  state.voiceProblem = problem;
  if (raw !== undefined) {
    setError(errorText(raw));
  }
  render();
}

/* ---------- rendering ---------- */

function setText(node: HTMLElement, text: string): void {
  if (node.textContent !== text) {
    node.textContent = text;
  }
}

function markRadio(button: HTMLButtonElement, on: boolean): void {
  button.setAttribute("aria-checked", String(on));
  button.tabIndex = on ? 0 : -1;
}

function setPlayIcon(button: HTMLButtonElement, playing: boolean, idleLabel: string): void {
  button.querySelector("use")?.setAttribute("href", playing ? "#i-stop" : "#i-play");
  button.setAttribute("aria-label", playing ? t("stop") : idleLabel);
}

function renderPlayButtons(): void {
  const tag = player.tag;
  const previewing = tag === "preview-ref" || tag === "preview-clone";
  setPlayIcon(refs.previewPlayBtn, previewing, t("hearPlay"));
  setPlayIcon(refs.playSampleKoBtn, tag === "sample-ko", t("playSampleKo"));
  setPlayIcon(refs.playSampleEnBtn, tag === "sample-en", t("playSampleEn"));
  setPlayIcon(refs.playRefBtn, tag === "ref", t("playTake"));
  setPlayIcon(refs.playOutputBtn, tag === "out" || tag === "compare", t("play"));
  if (previewing) {
    const isRef = tag === "preview-ref";
    setText(refs.quickTryTitle, t(isRef ? "hearNowOriginal" : "hearNowMade"));
    setText(
      refs.quickTryDesc,
      isRef ? BUILTIN_SAMPLES[state.uiLang].refText : TARGET_SAMPLES[state.uiLang]
    );
  } else {
    setText(refs.quickTryTitle, t(state.heard ? "heardTitle" : "hearTitle"));
    setText(refs.quickTryDesc, t(state.heard ? "heardDesc" : "hearDesc"));
  }
  drawWaves();
}

function drawWaves(): void {
  const { tag, progress } = player;
  const preview = PREVIEWS[state.uiLang];
  if (state.step === 1) {
    drawBlockWave(refs.previewRefCanvas, preview.refPeaks.map((v) => v / 100), {
      progress: tag === "preview-ref" ? progress : 1,
      on: COLOR.ink,
      rest: COLOR.olive,
    });
    drawBlockWave(refs.previewCloneCanvas, preview.clonePeaks.map((v) => v / 100), {
      progress: tag === "preview-clone" ? progress : tag === "preview-ref" ? 0 : 1,
      on: COLOR.cobalt,
      rest: COLOR.olive,
    });
    for (const [lang, canvas] of [
      ["ko", refs.sampleKoCanvas],
      ["en", refs.sampleEnCanvas],
    ] as const) {
      drawBlockWave(canvas, PREVIEWS[lang].refPeaks.map((v) => v / 100), {
        progress: tag === `sample-${lang}` ? progress : 1,
        on: COLOR.cyan,
        rest: COLOR.cyanDim,
      });
    }
    if (state.recording) {
      drawBlockWave(refs.liveCanvas, state.liveLevels, { on: COLOR.coral, rest: COLOR.coral });
    } else if (state.refDecoded && !refs.take.hidden) {
      const duration = Math.max(0.001, state.refDecoded.rawDurationSec);
      const keep: [number, number] = [
        state.refTrimStartSec / duration,
        state.refTrimEndSec / duration,
      ];
      drawBlockWave(refs.refWaveformCanvas, state.refPeaks, {
        // The preview clip is already trimmed, so its progress runs inside the kept range.
        progress: tag === "ref" ? keep[0] + progress * (keep[1] - keep[0]) : 1,
        on: COLOR.cyan,
        rest: COLOR.cyanDim,
        keep,
        cut: COLOR.cut,
      });
    }
  }
  if (state.step === 3 && state.lastWavBytes) {
    const showRef = state.compare === "ref";
    drawBlockWave(refs.outWaveformCanvas, showRef ? state.outRefPeaks : state.outPeaks, {
      progress: tag === "out" || tag === "compare" ? progress : 1,
      on: showRef ? COLOR.cyan : COLOR.yellow,
      rest: COLOR.cobaltLight,
    });
  }
}

function currentView(): "work" | "done" | "fail" | "empty" {
  if (state.job && !state.job.cancelled) {
    return "work";
  }
  if (state.failure) {
    return "fail";
  }
  return state.lastWavBytes ? "done" : "empty";
}

function renderSteps(): void {
  const working = isBusy();
  stepButtons.forEach((button, index) => {
    const no = index + 1;
    const badge = button.querySelector("b")!;
    const done = no < state.step;
    if (no === state.step) {
      button.setAttribute("aria-current", "step");
    } else {
      button.removeAttribute("aria-current");
    }
    if (button.classList.contains("done") !== done || badge.childElementCount === 0) {
      button.classList.toggle("done", done);
      badge.innerHTML = done ? '<svg aria-hidden="true"><use href="#i-check" /></svg>' : String(no);
    }
    button.setAttribute("aria-label", `${no}. ${t(`step${no}` as StringKey)}`);
    button.disabled = (working && no < 3) || (no > 1 && !voiceReady());
  });
  ([1, 2, 3] as const).forEach((no) => {
    el(`step-${no}`).hidden = no !== state.step;
  });
}

function renderVoiceStep(): void {
  const { source } = state;
  el("step-1").dataset.source = source;
  sourceButtons.forEach((b) => markRadio(b, b.dataset.source === source));
  all("[data-panel]").forEach((node) => {
    node.hidden = node.dataset.panel !== source;
  });
  markRadio(refs.quickSampleEnBtn, state.quickSampleLang === "en");
  markRadio(refs.quickSampleKoBtn, state.quickSampleLang === "ko");

  const hasTake = source !== "sample" && state.refDecoded !== null && !state.recording;
  refs.take.hidden = !hasTake;
  if (source === "record") {
    refs.recordAsk.hidden = hasTake;
    refs.recordControls.hidden = hasTake;
    setText(refs.recordLine, state.recordingText ?? currentPrompt().text);
    setText(refs.micBtnText, t(state.recording ? "recordStop" : "recordStart"));
    refs.micBtn.classList.toggle("live", state.recording);
    refs.micTimer.classList.toggle("hidden", !state.recording);
    refs.liveWave.classList.toggle("hidden", !state.recording);
    refs.otherLineBtn.hidden = state.recording;
  }
  refs.recordAgainBtn.hidden = source !== "record";
  if (source === "file") {
    setText(refs.fileNameLabel, state.fileName ?? t("fileHint"));
    refs.fileWords.hidden = !hasTake;
    refs.fileTranscript.disabled = state.wordsUnknown;
    refs.unknownWords.checked = state.wordsUnknown;
    refs.fileLongNote.hidden = !state.fileCapped;
  }
  if (state.refDecoded) {
    const kept = Math.max(0, state.refTrimEndSec - state.refTrimStartSec);
    setText(refs.refDurationLabel, phrase().seconds(kept.toFixed(1)));
  }
  refs.voiceProblem.hidden = state.voiceProblem === null;
  setText(refs.voiceProblem, state.voiceProblem ? t(state.voiceProblem) : "");
}

function renderTextStep(): void {
  const text = refs.targetTextInput.value.trim();
  const sec = estimateSpeechSec(text);
  const max = maxSpeechSec();
  const long = text !== "" && sec > max;
  setText(refs.speechLength, text ? (long ? phrase().tooLong(max) : phrase().speechLength(sec)) : "");
  refs.speechLength.classList.toggle("long", long);
  refs.speakLang.hidden = state.selectedModel !== QWEN;

  const onlyQwen = state.source === "file" && state.wordsUnknown;
  for (const button of modeButtons) {
    const model = button.dataset.mode as ModelId;
    markRadio(button, model === state.selectedModel);
    button.disabled = isBusy() || (onlyQwen && model !== QWEN);
    const mb = missingMb(model, state.cacheReport);
    setText(
      button.querySelector<HTMLElement>(".size")!,
      onlyQwen && model !== QWEN
        ? t("sizeNeedsText")
        : mb === 0
          ? t("sizeSaved")
          : isPartlySaved(model, state.cacheReport)
            ? phrase().moreDownload(mb)
            : phrase().firstDownload(mb)
    );
  }

  const warn = needsHeavyWarning();
  refs.heavyWarning.hidden = !warn;
  refs.heavyWarning.parentElement?.classList.toggle("warned", warn);
  if (warn) {
    const mb = missingMb(QWEN, state.cacheReport);
    const codecSaved = isPartlySaved(QWEN, state.cacheReport);
    setText(
      refs.heavyWarningDownload,
      mb === 0
        ? ""
        : codecSaved
          ? phrase().warnDownload(mb)
          : phrase().warnDownloadFirst(mb, 650)
    );
    refs.heavyWarningGoBtn.disabled = !text || isBusy();
    refs.heavyWarningFastBtn.hidden = onlyQwen;
  }
}

function jobFraction(): number {
  const job = state.job;
  if (!job) {
    return 0;
  }
  if (job.phase === "load") {
    const p = state.loadProgress;
    return p && p.totalBytes > 0
      ? Math.min(1, (p.downloadedBytes + p.cachedBytes + (p.inflightBytes ?? 0)) / p.totalBytes)
      : 0;
  }
  const last = state.synthStages[state.synthStages.length - 1];
  const byTime = (performance.now() - job.synthStartedAt) / 1000 / Math.max(1, job.expectedSec);
  const expectedFrames = estimateSpeechSec(state.outText) * framesPerSecond(state.selectedModel);
  const [from, to] =
    !last || last.stage === "encoding" ? [0, 0.12] : last.stage === "generating" ? [0.12, 0.72] : [0.72, 0.97];
  const byFrames =
    last?.stage === "generating"
      ? from + (to - from) * Math.min(1, last.framesGenerated / Math.max(1, expectedFrames))
      : from;
  return Math.min(to, Math.max(from, byFrames, byTime));
}

function renderWork(): void {
  const job = state.job;
  if (!job) {
    return;
  }
  const loading = job.phase === "load";
  const title = t(loading ? (job.savedFiles ? "workOpen" : "workLoad") : "workMake");
  if (refs.workTitle.textContent !== title) {
    refs.workTitle.textContent = title;
    refs.liveStatus.textContent = title;
  }
  const stage = state.synthStages[state.synthStages.length - 1]?.stage;
  const now = loading ? 0 : stage === "decoding" ? 3 : stage === "generating" ? 2 : 1;
  const names = [
    t(job.savedFiles ? "phaseOpen" : "phaseGet"),
    t("phaseLearn"),
    t("phaseSay"),
    t("phaseSound"),
  ];
  while (refs.workPhases.children.length < names.length) {
    refs.workPhases.append(document.createElement("li"));
  }
  names.forEach((name, i) => {
    const item = refs.workPhases.children[i] as HTMLElement;
    setText(item, name);
    item.className = i < now ? "done" : i === now ? "now" : "";
  });

  const fraction = jobFraction();
  const shown = getComputedStyle(workCells[20]).display === "none" ? 20 : 40;
  workCells.forEach((cell, i) => cell.classList.toggle("on", i < Math.round(fraction * shown)));
  refs.workCells.setAttribute("aria-valuenow", String(Math.round(fraction * 100)));

  if (loading) {
    const p = state.loadProgress;
    const got = p ? Math.round((p.downloadedBytes + (p.inflightBytes ?? 0)) / 1e6) : 0;
    setText(
      refs.workDetail,
      job.savedFiles ? "" : phrase().received(Math.min(got, job.needMb), job.needMb)
    );
  } else {
    setText(
      refs.workDetail,
      phrase().elapsed(Math.floor((performance.now() - job.synthStartedAt) / 1000))
    );
  }
}

function renderListenStep(): void {
  const view = currentView();
  refs.outWork.hidden = view !== "work";
  refs.outDone.hidden = view !== "done";
  refs.outFail.hidden = view !== "fail";
  refs.outEmpty.hidden = view !== "empty";
  el("step-3").setAttribute(
    "aria-labelledby",
    { work: "work-title", done: "output-section-title", fail: "fail-title", empty: "empty-title" }[view]
  );
  const quote = state.outText || refs.targetTextInput.value.trim();
  all("[data-quote]").forEach((node) => setText(node, quote));
  if (view === "work") {
    renderWork();
  }
  setText(refs.failText, state.failure ? t(state.failure) : "");
  const m = state.lastTelemetry;
  if (m) {
    const took = m.totalInferMs / 1000;
    setText(
      refs.outDurationLabel,
      phrase().doneMeta(
        m.audioDurationSec.toFixed(1),
        Math.round((m.sampleRate || TARGET_SAMPLE_RATE) / 1000),
        took < 60 ? phrase().seconds(String(Math.round(took))) : formatDuration(took, state.uiLang)
      )
    );
  }
  refs.compareRefBtn.setAttribute("aria-pressed", String(state.compare === "ref"));
  refs.compareOutBtn.setAttribute("aria-pressed", String(state.compare === "out"));
  refs.downloadWavBtn.disabled = !state.lastWavBytes;
}

function noteText(): string {
  if (state.step === 1) {
    if (state.source === "record" && !voiceReady()) {
      return t("noteNeedRecord");
    }
    if (state.source === "file" && !state.refDecoded) {
      return t("noteNeedFile");
    }
    return voiceReady() ? t("noteLocal") : t("noteNeedText");
  }
  if (state.step === 2) {
    if (isBusy()) {
      return t("noteCancelling");
    }
    if (needsHeavyWarning()) {
      return t("noteWarn");
    }
    const mb = missingMb(state.selectedModel, state.cacheReport);
    if (mb > 0) {
      return isPartlySaved(state.selectedModel, state.cacheReport)
        ? phrase().noteResume(mb)
        : phrase().noteDownload(mb);
    }
    const estimate = estimateRunSec(
      timingStore,
      state.selectedModel,
      backendForEstimate(),
      estimateSpeechSec(refs.targetTextInput.value)
    );
    const ready = t(state.warming ? "noteWarming" : needsLoad() ? "noteHave" : "noteReady");
    return estimate === null
      ? ready
      : `${ready} ${phrase().estimate(formatDuration(estimate, state.uiLang))}`;
  }
  const view = currentView();
  if (view === "work") {
    return t(state.job?.phase === "load" && !state.job.savedFiles ? "noteStop" : "noteWork");
  }
  return view === "done" ? t("noteDone") : "";
}

function renderBottomBar(): void {
  const { step } = state;
  const view = step === 3 ? currentView() : null;
  setText(refs.loadPrivacyNote, noteText());
  refs.backBtn.hidden = step === 1 || view === "work";
  setText(refs.backBtn, t(view === "done" ? "changeVoice" : "back"));
  refs.cancelBtn.hidden = view !== "work";
  refs.cancelBtn.disabled = !(state.synthesizing || state.job !== null);
  refs.nextBtn.hidden = step !== 1;
  refs.nextBtn.disabled = !voiceReady();
  refs.synthesizeBtn.hidden = step !== 2 || needsHeavyWarning();
  refs.synthesizeBtn.disabled =
    isBusy() || !voiceReady() || refs.targetTextInput.value.trim() === "";
  refs.againBtn.hidden = view !== "done";
}

function setPill(node: HTMLElement, text: string, ok: boolean): void {
  node.className = ok ? "pill pill-ok" : "pill";
  setText(node, text);
}

function renderModelPane(): void {
  const { selectedModel: model } = state;
  for (const [id, card, pill] of [
    [M5, refs.modelCardM5, refs.m5StatusPill],
    [QWEN, refs.modelCardQwen3, refs.qwenStatusPill],
    [GSV, refs.modelCardGsv, refs.sovitsStatusPill],
  ] as const) {
    const on = id === model;
    card.setAttribute("aria-pressed", String(on));
    card.classList.toggle("active", on);
    card.classList.toggle("selected", on);
    setText(
      pill,
      t(on ? (state.modelLoaded && state.loadedModel === id ? "statusLoaded" : "statusSelected") : "statusAvailable")
    );
  }
  refs.qwenNote.hidden = model !== QWEN;
  refs.sovitsNote.hidden = model !== GSV;
  all("[data-variant-for]").forEach((node) => {
    node.hidden = node.dataset.variantFor !== model;
  });
  for (const [button, mode] of [
    [refs.qwenModeXvectorBtn, "xvector"],
    [refs.qwenModeIclBtn, "icl"],
  ] as const) {
    const on = state.selectedMode === mode;
    button.setAttribute("aria-pressed", String(on && model === QWEN));
    button.classList.toggle("active", on);
  }
  setText(
    refs.qwenModeHint,
    t(state.selectedMode === "icl" ? "qwenModeHintIcl" : "qwenModeHintXvector")
  );
  setText(
    refs.backendHint,
    t(autoBackendPrefersCpu(navigator.userAgent) ? "backendHintFirefox" : "backendHint")
  );
  const busy = isBusy();
  refs.loadModelBtn.disabled = busy;
  setText(refs.loadModelBtn, t(state.loadingModel ? "loadingModelBtn" : "loadModelBtn"));
  refs.unloadModelBtn.disabled = busy || !state.workerHasLoadedEngine;
  refs.trySampleBtn.disabled = busy;
  setText(refs.trySampleBtn, t(state.runningSampleDemo ? "trySampleRunningBtn" : "trySampleBtn"));
  const mb = missingMb(model, state.cacheReport);
  setText(
    refs.loaderPrivacyCopy,
    [
      mb > 0 ? phrase().noteDownload(mb) : t("noteHave"),
      model === QWEN && onPhone() ? t("warnBody") : "",
    ].join(" ")
  );

  // Languages each model can actually speak.
  for (const select of [refs.targetLangSelect, refs.speakLangSelect]) {
    for (const option of Array.from(select.options)) {
      const v = option.value;
      option.disabled =
        (["Spanish", "Portuguese", "Russian", "Italian"].includes(v) && model !== QWEN) ||
        (["Chinese", "Japanese", "German", "French"].includes(v) && model === GSV);
    }
  }
  if (refs.targetLangSelect.selectedOptions[0]?.disabled) {
    refs.targetLangSelect.value = "auto";
  }
  refs.speakLangSelect.value = refs.targetLangSelect.value;

  setText(refs.refTextLabel, t(transcriptOptional() ? "refTextOptional" : "refTextLabel"));
  setText(refs.refFormatBadge, model === GSV ? "32 kHz · Mono" : "24 kHz · Mono");
  setText(
    refs.refSourceInfo,
    state.refDecoded ? formatRefSourceInfo(state.refDecoded) : t("noAudioLoaded")
  );
}

function renderSavedFiles(): void {
  const report = state.cacheReport;
  const rows: Array<[string, PackageCacheState | null | undefined]> = [
    ["12Hz codec", report?.codec],
    ["M5-TTS LM", report?.models[M5]],
    ["Qwen3-TTS LM", report?.models[QWEN]],
    ["GPT-SoVITS", report?.models[GSV]],
  ];
  refs.savedFiles.replaceChildren(
    ...rows.map(([name, s]) => {
      const row = document.createElement("li");
      const label = document.createElement("span");
      const bits = document.createElement("i");
      const count = document.createElement("span");
      label.textContent = name;
      bits.className = "bits";
      bits.style.setProperty("--fill", `${s && s.totalBytes > 0 ? (s.cachedBytes / s.totalBytes) * 100 : 0}%`);
      count.textContent = s
        ? `${s.cachedShards}/${s.totalShards} · ${fmtBytesMiB(s.totalBytes)}`
        : t("savedUnknown");
      row.append(label, bits, count);
      return row;
    })
  );
  const saved = rows.reduce((sum, [, s]) => sum + (s?.cachedBytes ?? 0), 0);
  setText(
    refs.clearCacheBtn,
    saved > 0 ? phrase().clearSaved((saved / 1048576).toFixed(0)) : t("clearCacheBtn")
  );
  refs.clearCacheBtn.disabled = isBusy() || pendingClear !== null;
}

function render(): void {
  renderSteps();
  renderVoiceStep();
  renderTextStep();
  renderListenStep();
  renderBottomBar();
  renderModelPane();
  renderSavedFiles();
  renderPlayButtons();
}

/* ---------- telemetry tab ---------- */

function renderCacheBadges(): void {
  const s = state.loadStats;
  refs.sharedCodecBanner.classList.toggle("pending", !s);
  if (!s) {
    setPill(refs.shardSourceBadge, t("sourcePending"), false);
    setPill(refs.cacheHitBadge, t("cacheNotLoaded"), false);
    setPill(refs.sharedCodecBadge, t("codecPending"), false);
    setText(refs.sharedCodecBannerText, t("codecIdle"));
    setText(refs.sharedCodecBannerDetail, "codec_id: qwen3-tts-tokenizer-12hz-v2");
    return;
  }
  const source = s.activeSource || s.shardSource;
  setPill(refs.shardSourceBadge, `${t("sourceLabelPrefix")}: ${source}`, true);
  setPill(
    refs.cacheHitBadge,
    s.cacheHit
      ? `${t("cacheHitLabel")}: ${s.cacheHits}/${s.totalShards} (${s.storageBackend})`
      : `${t("coldLoadLabel")}: ${s.cacheMisses} net / ${s.cacheHits} hit`,
    s.cacheHit
  );
  if (s.modelId === GSV) {
    const stages = s.stages?.length
      ? s.stages.map((st) => `${st.stage}(${st.shard_count})`).join(" · ")
      : "cnhubert · eres2netv2 · t2s · sovits";
    setPill(refs.sharedCodecBadge, `Staged 32 kHz · 4 stages (${s.totalShards} shards)`, true);
    setText(refs.sharedCodecBannerText, t("codecUnused"));
    setText(refs.sharedCodecBannerDetail, `${stages} · ${s.cacheHits} cached / ${s.cacheMisses} net`);
    return;
  }
  const allCached =
    s.codecShardsTotal > 0 &&
    s.codecShardsCached === s.codecShardsTotal &&
    s.codecBytesRedownloaded === 0;
  const codec = `${s.codecShardsCached}/${s.codecShardsTotal}`;
  setPill(
    refs.sharedCodecBadge,
    allCached
      ? `12Hz codec: ${codec} cached · 0 B`
      : `12Hz codec: ${codec} (${fmtBytesMiB(s.codecBytesRedownloaded)} net)`,
    allCached
  );
  setText(
    refs.sharedCodecBannerText,
    allCached
      ? `${codec} cached · 0 B re-downloaded`
      : `${codec} cached · ${s.codecShardsNetwork} downloaded (${fmtBytesMiB(s.codecBytesRedownloaded)})`
  );
  setText(
    refs.sharedCodecBannerDetail,
    `${s.modelId} · LM: ${s.modelShardsCached} cached / ${s.modelShardsNetwork} net · ${s.storageBackend}`
  );
}

function renderBackendBadge(): void {
  const s = state.loadStats;
  setPill(
    refs.backendBadge,
    `${t("tBackend")}: ${!s ? t("backendIdle") : s.backend.toLowerCase() === "webgpu" ? "WebGPU" : "CPU (WASM)"}`,
    s !== null
  );
}

function renderLoadTelemetry(s: LoadStats): void {
  const backendText =
    s.requestedBackend === "auto" && s.backend === "cpu" ? "cpu (auto)" : s.backend;
  refs.tBackend.textContent = `${backendText} · ${s.modelId}`;
  refs.tBackend.title = s.fallbackReason ?? "";
  refs.tSource.textContent = s.activeSource || s.shardSource;
  refs.tBreakdown.textContent = `${s.primaryShardHits} / ${s.mirrorShardHits} / ${s.cacheHits}`;
  refs.tFailovers.textContent =
    s.failoverCount > 0
      ? `${s.failoverCount} (${s.manifestFailovers}m / ${s.shardFailovers}s)`
      : "0";
  refs.tLoad.textContent = fmtMs(s.loadMs);
  refs.tCache.textContent =
    s.modelId === GSV
      ? `32 kHz staged · ${s.cacheHits}/${s.totalShards} shards (${s.cacheMisses} net)`
      : `codec ${s.codecShardsCached}/${s.codecShardsTotal} (${s.codecBytesRedownloaded} B net) · LM ${s.modelShardsCached}/${s.modelShardsTotal}`;
  refs.tMem.textContent = fmtBytesMiB(s.peakWasmBytes);
}

function renderTelemetry(m: SynthTelemetry): void {
  renderLoadTelemetry(m);
  refs.tEncode.textContent =
    m.model === GSV && typeof m.hubertMs === "number" && typeof m.speakerEncoderMs === "number"
      ? `${fmtMs(m.encodeMs)} (SSL ${Math.round(m.hubertMs)} / SV ${Math.round(m.speakerEncoderMs)} ms)`
      : fmtMs(m.encodeMs);
  refs.tLm.textContent = fmtMs(m.lmMs);
  refs.tDecode.textContent = fmtMs(m.decodeMs);
  refs.tRtf.textContent = `${m.rtf.toFixed(2)}×`;
  refs.tSyncs.textContent =
    typeof m.lmReadbacks === "number"
      ? `${m.lmReadbacks} (${m.framesGenerated}f)`
      : `${m.framesGenerated}f`;
}

/** Technical stage list; `active` is an index into the four stages, or null when idle. */
function renderStageStepper(active: number | null, event?: SynthProgressEvent): void {
  const isGsv = state.selectedModel === GSV || Boolean(event?.subStage);
  const steps = [refs.stageEncoding, refs.stageSv, refs.stageGenerating, refs.stageDecoding];
  steps.forEach((node, i) => {
    const phase = active === null ? "" : i < active ? " done" : i === active ? " active" : "";
    node.className = `stage-step${phase}${i === 1 && !isGsv ? " hidden" : ""}`;
  });
  const frames = event?.framesGenerated
    ? ` (${event.framesGenerated}${event.stage === "generating" ? `/${event.maxFrames}` : ""})`
    : "";
  refs.stageEncodingLabel.textContent = isGsv ? "cnhubert" : t("stageEncoding");
  refs.stageSvLabel.textContent = "eres2netv2";
  refs.stageGeneratingLabel.textContent = (isGsv ? "t2s" : t("stageGenerating")) + frames;
  refs.stageDecodingLabel.textContent = isGsv ? "sovits" : t("stageDecoding");
}

function applyStageProgress(p: SynthProgressEvent): void {
  const bySubStage: Record<string, number> = { cnhubert: 0, eres2netv2: 1, t2s: 2, sovits: 3 };
  const byStage = { encoding: 0, generating: 2, decoding: 3 };
  const active = (p.subStage ? bySubStage[p.subStage] : undefined) ?? byStage[p.stage];
  renderStageStepper(active, p);
  refs.synthStatusText.textContent = `${p.subStage ?? p.stage}…${
    typeof p.lmReadbacks === "number" ? ` · syncs: ${p.lmReadbacks}` : ""
  }`;
}

function renderSynthStatus(): void {
  const m = state.lastTelemetry;
  refs.synthStatusText.textContent = m
    ? `${t("synthDone")} (${m.model}${m.mode ? ` · ${m.mode}` : ""}, ${m.framesGenerated}f, ${fmtMs(m.totalInferMs)}, RTF ${m.rtf.toFixed(2)}×)`
    : t("synthIdle");
}

function renderLoadStatus(): void {
  const s = state.loadStats;
  refs.loadStatusText.textContent =
    s && state.modelLoaded
      ? `${t("loadStatusDone")} (${s.modelId}, ${s.backend}, ${s.activeSource || s.shardSource}, ${fmtMs(s.loadMs)})`
      : t("loadStatusIdle");
}

function setLoadBar(percent: number): void {
  refs.loadProgressBar.style.width = `${percent}%`;
  refs.loadProgressTrack.setAttribute("aria-valuenow", String(percent));
}

/* ---------- navigation ---------- */

function focusStepHeading(): void {
  const heading = Array.from(
    el(`step-${state.step}`).querySelectorAll<HTMLElement>(".h[tabindex]")
  ).find((node) => node.offsetParent !== null);
  heading?.focus({ preventScroll: true });
}

function goStep(step: StepNo, moveFocus = true): void {
  if (step !== 1 && state.recording) {
    void stopRecording(false);
  }
  const from = state.step;
  player.stop();
  state.step = step;
  render();
  if (from !== step) {
    const section = el(`step-${step}`);
    section.style.setProperty("--from", step > from ? "20px" : "-20px");
    section.classList.remove("enter");
    void section.offsetWidth;
    section.classList.add("enter");
    refs.main.scrollTop = 0;
  }
  if (moveFocus && !state.drawerOpen) {
    focusStepHeading();
  }
  maybeWarmUp();
}

let drawerOpener: HTMLElement | null = null;

function setDrawerTab(tab: DrawerTab): void {
  state.drawerTab = tab;
  for (const button of tabButtons) {
    const on = button.dataset.tab === tab;
    button.setAttribute("aria-selected", String(on));
    button.tabIndex = on ? 0 : -1;
  }
  all("[data-pane]").forEach((pane) => {
    pane.hidden = pane.dataset.pane !== tab;
  });
}

function setDrawer(open: boolean, tab?: DrawerTab): void {
  if (tab) {
    setDrawerTab(tab);
  }
  if (open === state.drawerOpen) {
    return;
  }
  state.drawerOpen = open;
  if (open) {
    drawerOpener = document.activeElement as HTMLElement | null;
  }
  refs.drawer.hidden = !open;
  refs.shade.hidden = !open;
  for (const region of [refs.topBar, refs.main, refs.bottomBar]) {
    region.inert = open;
  }
  if (open) {
    refs.clearCacheNote.textContent = "";
    refs.advancedTitle.focus();
  } else {
    (drawerOpener?.offsetParent ? drawerOpener : refs.openAdvancedBtn).focus();
  }
}

/* ---------- voice source ---------- */

function setTranscript(text: string): void {
  refs.refTextInput.value = text;
  refs.fileTranscript.value = text;
}

function stashClip(): void {
  state.clips[state.source] = {
    decoded: state.refDecoded,
    trimStartSec: state.refTrimStartSec,
    trimEndSec: state.refTrimEndSec,
    autoTrim: refs.autoTrimCheckbox.checked,
    transcript: refs.refTextInput.value,
  };
}

/**
 * Every source keeps its own clip and its own transcript, so switching voices can never leave the
 * previous voice's words attached to the new audio.
 */
function setSource(source: VoiceSource): void {
  if (source === state.source) {
    return;
  }
  if (state.recording) {
    void stopRecording(false);
  }
  if (state.source === "file" && state.wordsUnknown) {
    setWordsUnknown(false);
  }
  player.stop();
  stashClip();
  state.source = source;
  state.voiceProblem = null;
  const clip = state.clips[source];
  state.refDecoded = clip?.decoded ?? null;
  state.refTrimStartSec = clip?.trimStartSec ?? 0;
  state.refTrimEndSec = clip?.trimEndSec ?? 0;
  refs.autoTrimCheckbox.checked = clip?.autoTrim ?? true;
  setTranscript(
    clip?.decoded
      ? clip.transcript
      : source === "sample"
        ? BUILTIN_SAMPLES[state.quickSampleLang].refText
        : source === "record"
          ? currentPrompt().text
          : ""
  );
  render();
  if (state.refDecoded) {
    updateReferencePreview();
  }
}

function selectSample(lang: UiLang): void {
  const changed = state.quickSampleLang !== lang;
  state.quickSampleLang = lang;
  if (state.source === "sample") {
    if (changed) {
      state.refDecoded = null;
    }
    setTranscript(BUILTIN_SAMPLES[lang].refText);
  } else {
    state.clips.sample = null;
  }
  render();
}

function setWordsUnknown(on: boolean): void {
  if (state.wordsUnknown === on) {
    return;
  }
  state.wordsUnknown = on;
  if (on) {
    // Only Qwen3 x-vector clones without knowing the words.
    state.modelBeforeUnknown = { model: state.selectedModel, mode: state.selectedMode };
    selectModel(QWEN);
    state.selectedMode = "xvector";
    refs.refTextInput.value = "";
  } else {
    refs.refTextInput.value = refs.fileTranscript.value;
    const before = state.modelBeforeUnknown;
    state.modelBeforeUnknown = null;
    if (before) {
      selectModel(before.model);
      state.selectedMode = before.mode;
    }
  }
  render();
}

function formatRefSourceInfo(dec: DecodedReferenceAudio): string {
  return state.selectedModel === GSV
    ? `src ${dec.sourceSampleRate} Hz · ${dec.sourceChannels}ch -> 32 kHz / 16 kHz SSL`
    : `src ${dec.sourceSampleRate} Hz · ${dec.sourceChannels}ch -> 24 kHz mono`;
}

function wavBlobUrl(bytes: Uint8Array): string {
  return URL.createObjectURL(new Blob([bytes.slice()], { type: "audio/wav" }));
}

function updateReferencePreview(): void {
  const dec = state.refDecoded;
  if (!dec) {
    return;
  }
  const maxDur = dec.rawDurationSec;
  state.refTrimStartSec = Math.max(0, Math.min(state.refTrimStartSec, Math.max(0, maxDur - 0.1)));
  state.refTrimEndSec = Math.max(state.refTrimStartSec + 0.1, Math.min(state.refTrimEndSec, maxDur));
  for (const [range, value, label] of [
    [refs.trimStartRange, state.refTrimStartSec, refs.trimStartVal],
    [refs.trimEndRange, state.refTrimEndSec, refs.trimEndVal],
  ] as const) {
    range.max = maxDur.toFixed(2);
    range.value = value.toFixed(2);
    range.disabled = false;
    label.textContent = `${value.toFixed(2)} s`;
  }
  state.refPeaks = computePeaks(dec.samples24k);
  if (player.tag === "ref") {
    player.stop();
  }
  const sliced = sliceTrimmedSamples(dec.samples24k, state.refTrimStartSec, state.refTrimEndSec);
  if (state.refBlobUrl) {
    URL.revokeObjectURL(state.refBlobUrl);
  }
  state.refBlobUrl = wavBlobUrl(encodeMonoWavPcm16(sliced, TARGET_SAMPLE_RATE));
  refs.refAudio.src = state.refBlobUrl;
  render();
}

async function applyDecodedReferenceBuffer(
  buffer: ArrayBuffer,
  preserveFullClip = false
): Promise<void> {
  const dec = await decodeAudioToMono24k(buffer);
  state.refDecoded = dec;
  if (preserveFullClip) {
    refs.autoTrimCheckbox.checked = false;
  }
  const trim = refs.autoTrimCheckbox.checked;
  state.refTrimStartSec = trim ? dec.autoTrimStartSec : 0;
  state.refTrimEndSec = trim ? dec.autoTrimEndSec : dec.rawDurationSec;
  updateReferencePreview();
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
  const builtin = Object.values(BUILTIN_SAMPLES).find(
    (s) => new URL(s.url, window.location.href).href === resolved
  );
  const autoTrim = refs.autoTrimCheckbox.checked;
  if (builtin) {
    setSource("sample");
    selectSample(builtin.lang);
  } else {
    setSource("file");
    setWordsUnknown(false);
    state.fileName = decodeURIComponent(new URL(resolved).pathname.split("/").pop() || url);
    state.fileCapped = false;
  }
  refs.autoTrimCheckbox.checked = autoTrim;
  setTranscript(transcript || builtin?.refText || "");
  await applyDecodedReferenceBuffer(buf, preserveFullClip);
}

/** The built-in clip is only fetched once it is really needed. */
async function ensureReference(): Promise<void> {
  if (state.source === "sample" && !state.refDecoded) {
    const sample = BUILTIN_SAMPLES[state.quickSampleLang];
    await loadSampleRefUrl(sample.url, sample.refText, true);
  }
}

async function useFile(file: File): Promise<void> {
  setError(null);
  setSource("file");
  setWordsUnknown(false);
  state.voiceProblem = null;
  // The old words belong to the old audio.
  setTranscript("");
  try {
    refs.autoTrimCheckbox.checked = true;
    await applyDecodedReferenceBuffer(await file.arrayBuffer());
    state.fileName = file.name;
    state.fileCapped = state.refTrimEndSec - state.refTrimStartSec > MAX_UPLOAD_REF_SEC + 0.5;
    if (state.fileCapped) {
      refs.autoTrimCheckbox.checked = false;
      state.refTrimEndSec = state.refTrimStartSec + MAX_UPLOAD_REF_SEC;
    }
    updateReferencePreview();
    refs.fileTranscript.focus({ preventScroll: true });
    refs.fileWords.scrollIntoView({ block: "nearest" });
  } catch (err) {
    state.refDecoded = null;
    state.fileName = null;
    showVoiceProblem(classifyError(err, "audio"), err);
  }
}

async function startRecording(): Promise<void> {
  player.stop();
  setError(null);
  state.voiceProblem = null;
  state.recordingText = currentPrompt().text;
  state.liveLevels = new Array<number>(80).fill(0);
  refs.micTimer.textContent = phrase().seconds("0.0");
  refs.micBtn.disabled = true;
  try {
    await micRecorder.start(
      (peak) => {
        state.liveLevels.push(Math.min(1, peak * 1.6));
        state.liveLevels.shift();
        drawWaves();
      },
      (sec) => {
        refs.micTimer.textContent = phrase().seconds(sec.toFixed(1));
        if (sec >= MAX_RECORD_SEC && state.recording) {
          void stopRecording(true);
        }
      }
    );
    state.recording = true;
    if (state.source !== "record" || state.step !== 1) {
      await stopRecording(false);
    }
  } catch (err) {
    state.recordingText = null;
    showVoiceProblem(classifyError(err, "mic"), err);
  } finally {
    refs.micBtn.disabled = false;
    render();
  }
}

async function stopRecording(keep: boolean): Promise<void> {
  const words = state.recordingText ?? currentPrompt().text;
  state.recording = false;
  state.recordingText = null;
  const buffer = await micRecorder.stop();
  if (!keep || state.source !== "record") {
    render();
    return;
  }
  try {
    refs.autoTrimCheckbox.checked = true;
    await applyDecodedReferenceBuffer(buffer);
    const peak = state.refDecoded!.samples24k.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    if (peak < QUIET_PEAK || state.refDecoded!.rawDurationSec < MIN_RECORD_SEC) {
      state.refDecoded = null;
      showVoiceProblem(peak < QUIET_PEAK ? "errTooQuiet" : "errTooShort");
      return;
    }
    setTranscript(words);
    render();
    refs.playRefBtn.focus({ preventScroll: true });
  } catch (err) {
    state.refDecoded = null;
    // An empty recording means the button was pressed twice in a row.
    showVoiceProblem(buffer.byteLength < 1024 ? "errTooShort" : "errMicBusy", err);
  }
}

/* ---------- model choice ---------- */

const DEFAULTS: Record<string, { temp: string; topK: string; maxFrames: string }> = {
  [M5]: { temp: "0.9", topK: "10", maxFrames: "400" },
  [QWEN]: { temp: "0.9", topK: "50", maxFrames: "400" },
  [GSV]: { temp: "1.0", topK: "15", maxFrames: "300" },
};

function selectModel(modelId: ModelId): void {
  if (isBusy() || state.selectedModel === modelId) {
    return;
  }
  if (state.warming) {
    void cancelLoad();
  }
  // Values the user typed stay; untouched defaults follow the model.
  const from = DEFAULTS[state.selectedModel];
  const to = DEFAULTS[modelId];
  if (Number(refs.tempInput.value) === Number(from.temp)) {
    refs.tempInput.value = to.temp;
  }
  if (refs.topkInput.value === from.topK) {
    refs.topkInput.value = to.topK;
  }
  if (refs.maxFramesInput.value === from.maxFrames) {
    refs.maxFramesInput.value = to.maxFrames;
  }
  state.selectedModel = modelId;
  state.modelLoaded = state.loadedModel === modelId;
  renderVariantOptions();
  renderStageStepper(null);
  render();
  maybeWarmUp();
}

function selectMode(mode: Qwen3CloneMode): void {
  if (isBusy() || (mode === "icl" && state.wordsUnknown)) {
    return;
  }
  state.selectedMode = mode;
  selectModel(QWEN);
  render();
}

function chooseModeFromMain(model: ModelId): void {
  selectModel(model);
  if (needsHeavyWarning()) {
    refs.heavyWarning.scrollIntoView({ block: "nearest" });
    refs.liveStatus.textContent = t("warnTitle");
  }
}

const SUBPATHS: Record<string, { codec: string; lm: string }> = {
  [M5]: { codec: "codec/", lm: "lm/" },
  [QWEN]: { codec: "codec/", lm: "qwen3-tts-0.6b/lm/" },
  [GSV]: { codec: "", lm: "gpt-sovits-v2proplus/" },
};

function variantsOf(model: ModelId): ProbedVariant[] {
  const probed = state.allVariants[model];
  if (probed.length > 0) {
    return probed;
  }
  return (["q4", "q8", "f16"] as const).map((id) => ({
    id,
    available: id === "q4",
    subpath: id === "q4" ? "" : `${id}/`,
    codecSubPath: SUBPATHS[model].codec,
    lmSubPath: SUBPATHS[model].lm,
  }));
}

function chosenVariant(model: ModelId): ProbedVariant | null {
  const list = variantsOf(model);
  return (
    list.find((v) => v.id === state.selectedVariant && v.available) ??
    list.find((v) => v.available) ??
    null
  );
}

function renderVariantOptions(): void {
  for (const [model, select] of [
    [M5, refs.variantSelect],
    [QWEN, refs.qwenVariantSelect],
    [GSV, refs.sovitsVariantSelect],
  ] as const) {
    select.replaceChildren(
      ...variantsOf(model).map((v) => {
        const suffix = !v.available ? ` (${t("unavailableSuffix")})` : v.id === "q4" ? ` (${t("defaultSuffix")})` : "";
        const option = new Option(`${v.id.toUpperCase()}${suffix}`, v.id);
        option.disabled = !v.available;
        return option;
      })
    );
    select.value = chosenVariant(model)?.id ?? "q4";
  }
  state.variants = variantsOf(state.selectedModel);
  state.selectedVariant = chosenVariant(state.selectedModel)?.id ?? "q4";
}

async function refreshVariants(): Promise<void> {
  state.allVariants = await probeAllModels(
    refs.modelBaseInput.value.trim() || envDefaultModelBase,
    refs.modelMirrorInput.value.trim(),
    fetchTimeoutMs
  );
  renderVariantOptions();
  render();
  probeCache();
}

function resolveSelectedEndpointUrls(): string[] {
  return resolveVariantEndpointUrls(
    refs.modelBaseInput.value.trim() || envDefaultModelBase,
    refs.modelMirrorInput.value.trim(),
    chosenVariant(state.selectedModel)?.subpath ?? ""
  );
}

async function resetEndpointsToDefaults(): Promise<void> {
  refs.modelBaseInput.value = envDefaultModelBase;
  refs.modelMirrorInput.value = envDefaultModelMirror;
  await refreshVariants();
}

/* ---------- worker: cache, load, cancel ---------- */

function probeCache(): void {
  cacheProbeId += 1;
  worker.postMessage({
    type: "probe_cache",
    requestId: cacheProbeId,
    models: [M5, QWEN, GSV].map((modelId) => {
      const v = chosenVariant(modelId);
      return {
        modelId,
        codecSubPath: v?.codecSubPath ?? SUBPATHS[modelId].codec,
        lmSubPath: v?.lmSubPath ?? SUBPATHS[modelId].lm,
      };
    }),
    modelBaseUrls: resolveSelectedEndpointUrls(),
    fetchTimeoutMs,
    storage: (refs.storageSelect.value || "auto") as StorageOption,
  } satisfies WorkerRequest);
}

function respawnWorker(): void {
  worker.terminate();
  worker = spawnWorker();
  attachWorkerHandlers(worker);
  state.workerHasLoadedEngine = false;
  state.loadedModel = null;
  state.loadedKey = null;
  state.modelLoaded = false;
  state.engineSuspect = false;
  state.workerRecycleCount += 1;
}

async function recycleWorkerIfNeeded(): Promise<void> {
  if (!state.workerHasLoadedEngine) {
    return;
  }
  await new Promise<void>((resolve) => {
    const done = () => {
      window.clearTimeout(timer);
      pendingUnload = null;
      resolve();
    };
    const timer = window.setTimeout(done, 1500);
    pendingUnload = { resolve: done };
    worker.postMessage({ type: "unload" } satisfies WorkerRequest);
  });
  respawnWorker();
}

async function unloadModel(): Promise<void> {
  if (isBusy()) {
    return;
  }
  if (state.warming) {
    await cancelLoad();
  }
  await recycleWorkerIfNeeded();
  renderLoadStatus();
  render();
}

async function loadModel(clearCacheFirst = false): Promise<LoadStats> {
  if (cancellingLoad) {
    await cancellingLoad;
  }
  if (pendingLoad) {
    if (!state.warming) {
      throw new Error("Model load already in progress.");
    }
    if (!clearCacheFirst && pendingLoad.key === configKey()) {
      state.warming = false;
      render();
      return pendingLoad.promise;
    }
    await cancelLoad();
  }
  return startLoad(clearCacheFirst);
}

function startLoad(clearCacheFirst: boolean): Promise<LoadStats> {
  setError(null);
  state.loadingModel = true;
  state.loadProgress = null;
  refs.loadStatusText.textContent = t("loadStatusInit");
  setLoadBar(2);

  const model = state.selectedModel;
  const variant = chosenVariant(model);
  const request: WorkerRequest = {
    type: "load_bundle",
    modelId: model,
    codecSubPath: variant?.codecSubPath ?? SUBPATHS[model].codec,
    lmSubPath: variant?.lmSubPath ?? SUBPATHS[model].lm,
    wasmUrl: new URL(wasmUrl, window.location.href).href,
    modelBaseUrls: resolveSelectedEndpointUrls(),
    fetchTimeoutMs,
    backend: (refs.backendSelect.value || "auto") as BackendOption,
    storage: (refs.storageSelect.value || "auto") as StorageOption,
    clearCache: clearCacheFirst,
  };
  let resolve!: (s: LoadStats) => void;
  let reject!: (e: Error) => void;
  const promise = new Promise<LoadStats>((ok, fail) => {
    resolve = ok;
    reject = fail;
  });
  const mine: PendingLoad = { key: configKey(), promise, resolve, reject };
  pendingLoad = mine;
  render();
  // Free device buffers and the old WASM memory before loading into a fresh worker.
  void recycleWorkerIfNeeded().then(() => {
    if (pendingLoad === mine && !cancellingLoad) {
      worker.postMessage(request);
    }
  });
  return promise;
}

/**
 * Stops the in-flight fetch, then replaces the worker so nothing half-loaded stays in memory.
 * Shards that were already verified are kept, so the next load continues from there.
 */
function cancelLoad(): Promise<void> {
  if (!pendingLoad || cancellingLoad) {
    return cancellingLoad ?? Promise.resolve();
  }
  const cancelled = pendingLoad;
  cancellingLoad = (async () => {
    await new Promise<void>((resolve) => {
      const timer = window.setTimeout(resolve, 800);
      onLoadCancelled = () => {
        window.clearTimeout(timer);
        resolve();
      };
      worker.postMessage({ type: "cancel_load" } satisfies WorkerRequest);
    });
    onLoadCancelled = null;
    respawnWorker();
    pendingLoad = null;
    state.loadingModel = false;
    state.warming = false;
    state.loadProgress = null;
    setLoadBar(0);
    refs.loadStatusText.textContent = t("loadCancelled");
    cancelled.reject(new LoadCancelledError());
    cancellingLoad = null;
    render();
    probeCache();
  })();
  return cancellingLoad;
}

/** Return visits: open saved files while the user is still writing. */
function maybeWarmUp(): void {
  if (
    isAutomated ||
    state.step !== 2 ||
    isBusy() ||
    state.loadingModel ||
    cancellingLoad ||
    pendingClear ||
    !state.cacheReport ||
    missingBytes(state.selectedModel, state.cacheReport) > 0 ||
    // Qwen3 needs gigabytes; never start it on a phone without being asked.
    (state.selectedModel === QWEN && onPhone()) ||
    !needsLoad() ||
    state.warmFailedKey === configKey()
  ) {
    return;
  }
  const key = configKey();
  state.warming = true;
  void startLoad(false).catch((err) => {
    if (!(err instanceof LoadCancelledError)) {
      // The real run will retry and explain the problem if it is still there.
      state.warmFailedKey = key;
    }
  });
}

function clearCache(): Promise<void> {
  if (pendingClear) {
    return Promise.resolve();
  }
  setError(null);
  return new Promise<void>((resolve, reject) => {
    pendingClear = { resolve, reject };
    worker.postMessage({
      type: "clear_cache",
      storage: (refs.storageSelect.value || "auto") as StorageOption,
    } satisfies WorkerRequest);
    render();
  });
}

/* ---------- synthesis ---------- */

function buildSynthOptions(): SynthOptions {
  const target = refs.targetTextInput.value.trim();
  const selectedLang = refs.targetLangSelect.value as TargetLangOption;
  const hasHangul = /[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]/.test(target);
  const lang =
    selectedLang && selectedLang !== "auto" ? selectedLang : hasHangul ? "Korean" : "English";
  const isQwen = state.selectedModel === QWEN;
  const isGsv = state.selectedModel === GSV;
  const defaults = DEFAULTS[state.selectedModel];
  const options: SynthOptions = {
    mode: isQwen ? state.selectedMode : undefined,
    lang,
    refLang: isGsv ? "auto" : undefined,
    greedy: refs.greedyCheckbox.checked,
    temperature: Number(refs.tempInput.value || defaults.temp),
    topK: Math.max(1, Math.round(Number(refs.topkInput.value || defaults.topK))),
    topP: 1.0,
    repetitionPenalty: isGsv ? 1.35 : 1.05,
    noiseScale: isGsv ? 0.5 : undefined,
    speed: isGsv ? 1.0 : undefined,
    seed: Math.max(0, Math.round(Number(refs.seedInput.value || 42))),
    minFrames: isQwen ? 2 : 6,
    maxFrames: Math.max(12, Math.round(Number(refs.maxFramesInput.value || defaults.maxFrames))),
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

/** Runs the engine once. Throws if the model, the voice, or the text is missing. */
function runEngine(): Promise<SynthTelemetry | null> {
  if (!state.modelLoaded || !state.refDecoded) {
    return Promise.reject(new Error("Load model and reference audio first."));
  }
  if (pendingSynth) {
    return Promise.reject(new Error("Synthesis already running."));
  }
  const refText = refs.refTextInput.value.trim();
  const targetText = refs.targetTextInput.value.trim();
  if ((!transcriptOptional() && !refText) || !targetText) {
    const err = new Error(
      transcriptOptional()
        ? "Target text is required."
        : "Both reference transcript and target text are required."
    );
    setError(err.message);
    return Promise.reject(err);
  }
  setError(null);
  state.synthesizing = true;
  state.synthStages = [];
  state.outText = targetText;
  if (state.job) {
    const speechSec = estimateSpeechSec(targetText);
    state.job.phase = "synth";
    state.job.synthStartedAt = performance.now();
    state.job.expectedSec =
      estimateRunSec(timingStore, state.selectedModel, backendForEstimate(), speechSec) ??
      FALLBACK_RTF[state.selectedModel] * speechSec;
  }
  renderStageStepper(null);
  render();

  const { refDecoded: dec, refTrimStartSec: from, refTrimEndSec: to } = state;
  const heard24k = sliceTrimmedSamples(dec.samples24k, from, to);
  const refWavBytes =
    state.selectedModel === GSV
      ? encodeMonoWavPcm16(
          sliceTrimmedSamplesAtRate(dec.monoNative, dec.sourceSampleRate, from, to),
          dec.sourceSampleRate
        )
      : encodeMonoWavPcm16(heard24k, TARGET_SAMPLE_RATE);

  // Keep this run's own reference for the before/after comparison.
  const refCopyUrl = wavBlobUrl(encodeMonoWavPcm16(heard24k, TARGET_SAMPLE_RATE));
  const refCopyPeaks = computePeaks(heard24k);

  return new Promise<SynthTelemetry | null>((resolve, reject) => {
    pendingSynth = {
      resolve: (telemetry) => {
        if (telemetry) {
          if (state.outRefBlobUrl) {
            URL.revokeObjectURL(state.outRefBlobUrl);
          }
          state.outRefBlobUrl = refCopyUrl;
          state.outRefPeaks = refCopyPeaks;
          compareAudio.src = refCopyUrl;
        } else {
          URL.revokeObjectURL(refCopyUrl);
        }
        resolve(telemetry);
      },
      reject: (err) => {
        URL.revokeObjectURL(refCopyUrl);
        reject(err);
      },
    };
    worker.postMessage(
      {
        type: "synthesize",
        refWavBytes,
        refText,
        targetText,
        options: buildSynthOptions(),
      } satisfies WorkerRequest,
      [refWavBytes.buffer]
    );
  });
}

/** Shows step 3 while `work` runs and turns its outcome into the done, failed, or text view. */
async function runJob(
  work: () => Promise<SynthTelemetry | null>
): Promise<SynthTelemetry | null> {
  const needMb = missingMb(state.selectedModel, state.cacheReport);
  const job: Job = {
    phase: "load",
    savedFiles: needMb === 0,
    needMb,
    synthStartedAt: 0,
    expectedSec: 1,
    cancelled: false,
  };
  state.job = job;
  state.failure = null;
  state.outText = refs.targetTextInput.value.trim();
  goStep(3);
  jobTicker = window.setInterval(() => {
    if (state.step === 3 && state.job && !state.job.cancelled) {
      renderWork();
      renderBottomBar();
    }
  }, 200);
  try {
    const telemetry = await work();
    state.job = null;
    if (telemetry) {
      state.compare = "out";
      refs.outWave.classList.remove("land");
      void refs.outWave.offsetWidth;
      refs.outWave.classList.add("land");
      refs.liveStatus.textContent = t("outputSectionTitle");
      render();
      if (state.step === 3) {
        focusStepHeading();
      }
    } else if (!job.cancelled) {
      goStep(2);
    }
    return telemetry;
  } catch (err) {
    state.job = null;
    if (err instanceof LoadCancelledError) {
      return null;
    }
    setError(errorText(err));
    state.failure = classifyError(err, "run");
    render();
    focusStepHeading();
    throw err;
  } finally {
    window.clearInterval(jobTicker);
    state.job = null;
    render();
  }
}

/** `synthesize()` on the inspection hook: the model and the voice must already be loaded. */
function synthesize(): Promise<SynthTelemetry | null> {
  if (state.job || !state.modelLoaded || !state.refDecoded || pendingSynth) {
    return runEngine();
  }
  return runJob(runEngine);
}

/** The main button: brings whatever is missing, then makes the voice and plays it. */
async function makeVoice(): Promise<void> {
  if (isBusy() || !voiceReady() || refs.targetTextInput.value.trim() === "") {
    return;
  }
  if (needsHeavyWarning()) {
    refs.heavyWarning.scrollIntoView({ block: "nearest" });
    refs.heavyWarningTitle.focus({ preventScroll: true });
    return;
  }
  try {
    const telemetry = await runJob(async () => {
      await ensureReference();
      if (needsLoad()) {
        await loadModel(false);
      }
      return runEngine();
    });
    if (telemetry && state.step === 3 && !state.drawerOpen) {
      player.play(refs.outAudio, "out");
    }
  } catch {
    // Already shown on step 3, with the raw message in the telemetry tab.
  }
}

async function trySampleVoice(sampleLang?: UiLang): Promise<SynthTelemetry | null> {
  if (isBusy() || state.runningSampleDemo) {
    return null;
  }
  const lang = sampleLang ?? state.quickSampleLang;
  setSource("sample");
  selectSample(lang);
  refs.targetTextInput.value = BUILTIN_SAMPLES[lang].targetText;
  state.runningSampleDemo = true;
  setError(null);
  try {
    return await runJob(async () => {
      const sample = BUILTIN_SAMPLES[lang];
      await loadSampleRefUrl(sample.url, sample.refText, true);
      if (!state.modelLoaded || state.loadedModel !== state.selectedModel) {
        await loadModel(false);
      }
      return runEngine();
    });
  } finally {
    state.runningSampleDemo = false;
    render();
  }
}

function cancelSynthesis(): void {
  if (!state.synthesizing) {
    return;
  }
  state.cancelCount += 1;
  refs.cancelBtn.disabled = true;
  worker.postMessage({ type: "cancel" } satisfies WorkerRequest);
  // The engine only looks for a cancel between frames. If it is deep in one long pass, replace it.
  window.clearTimeout(hardCancelTimer);
  hardCancelTimer = window.setTimeout(() => {
    if (state.synthesizing) {
      const frames = state.synthStages[state.synthStages.length - 1]?.framesGenerated ?? 0;
      respawnWorker();
      finishCancelledSynth(frames);
      probeCache();
    }
  }, 4000);
}

function finishCancelledSynth(frames: number): void {
  window.clearTimeout(hardCancelTimer);
  state.synthesizing = false;
  state.lastCancelFrames = frames;
  renderStageStepper(null);
  refs.synthStatusText.textContent = `${t("synthCancelled")} (${frames}f)`;
  const pending = pendingSynth;
  pendingSynth = null;
  pending?.resolve(null);
  render();
}

/** The Cancel button works in every phase and goes straight back to the sentence. */
function cancelJob(): void {
  if (!state.job) {
    cancelSynthesis();
    return;
  }
  state.job.cancelled = true;
  if (state.synthesizing) {
    cancelSynthesis();
  } else {
    void cancelLoad();
  }
  goStep(2);
}

function triggerDownload(): boolean {
  if (!state.lastWavBytes) {
    return false;
  }
  const srKhz = Math.round((state.lastTelemetry?.sampleRate || TARGET_SAMPLE_RATE) / 1000);
  const modelTag = state.lastTelemetry?.model || state.loadedModel || state.selectedModel;
  const filename = `voice-clone-${modelTag}-${srKhz}khz-${state.loadStats?.backend ?? "out"}-${Date.now()}.wav`;
  const url = wavBlobUrl(state.lastWavBytes);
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

/* ---------- worker messages ---------- */

function failPendingWork(message: string): void {
  const load = pendingLoad;
  const synth = pendingSynth;
  pendingLoad = null;
  pendingSynth = null;
  window.clearTimeout(hardCancelTimer);
  state.loadingModel = false;
  state.warming = false;
  state.synthesizing = false;
  load?.reject(new Error(message));
  synth?.reject(new Error(message));
  pendingClear?.reject(new Error(message));
  pendingClear = null;
}

function attachWorkerHandlers(targetWorker: Worker): void {
  targetWorker.onerror = (event) => {
    event.preventDefault();
    if (targetWorker !== worker) {
      return;
    }
    const message = event.message || "Worker crashed";
    setError(message);
    respawnWorker();
    failPendingWork(message);
    render();
  };
  targetWorker.onmessage = (event: MessageEvent<WorkerResponse>) => {
    const msg = event.data;
    if (!msg || targetWorker !== worker) {
      return;
    }
    switch (msg.type) {
      case "unloaded":
        pendingUnload?.resolve();
        return;

      case "cache_report":
        if (msg.requestId === cacheProbeId) {
          state.cacheReport = msg.report;
          render();
          maybeWarmUp();
        }
        return;

      case "load_cancelled":
        onLoadCancelled?.();
        return;

      case "load_progress": {
        const p = msg.progress;
        state.loadProgress = p;
        const got = p.downloadedBytes + p.cachedBytes + (p.inflightBytes ?? 0);
        const pct = p.totalBytes > 0 ? Math.min(100, Math.round((got / p.totalBytes) * 100)) : 2;
        setLoadBar(Math.max(2, pct));
        refs.loadProgressDetail.textContent = `${p.overallShardsLoaded} / ${p.overallTotalShards} shards · ${fmtBytesMiB(got)} / ${fmtBytesMiB(p.totalBytes)}${
          p.downloadedBytes > 0 ? ` (${fmtBytesMiB(p.downloadedBytes)} net)` : ""
        }`;
        refs.loadStatusText.textContent =
          p.stage === "init"
            ? t("loadStatusInit")
            : `${p.stage} ${p.shardsLoaded ?? p.overallShardsLoaded}/${p.totalShards ?? p.overallTotalShards} (${p.source || (p.fromCache ? "Browser Cache" : "Primary (R2)")}${p.failoverCount ? ` · ${p.failoverCount} failovers` : ""})…`;
        return;
      }

      case "bundle_loaded": {
        if (cancellingLoad) {
          // Finished just as the user cancelled; the worker is about to be replaced.
          onLoadCancelled?.();
          return;
        }
        const load = pendingLoad;
        pendingLoad = null;
        state.loadingModel = false;
        state.warming = false;
        state.modelLoaded = msg.loadStats.modelId === state.selectedModel;
        state.engineSuspect = false;
        state.workerHasLoadedEngine = true;
        state.loadedModel = msg.loadStats.modelId;
        state.loadedKey = load?.key ?? null;
        state.loadStats = msg.loadStats;
        state.manifestSummary = msg.manifestSummary;
        setLoadBar(100);
        refs.loadProgressDetail.textContent = `${msg.loadStats.totalShards} / ${msg.loadStats.totalShards} shards · ${fmtBytesMiB(msg.manifestSummary.totalBytes)} (${msg.loadStats.cacheMisses} net)`;
        renderLoadStatus();
        renderBackendBadge();
        renderCacheBadges();
        renderLoadTelemetry(msg.loadStats);
        render();
        load?.resolve(msg.loadStats);
        probeCache();
        return;
      }

      case "cache_cleared":
        state.loadStats = null;
        state.modelLoaded = false;
        state.loadedModel = null;
        state.loadedKey = null;
        state.manifestSummary = null;
        state.cacheReport = null;
        setLoadBar(0);
        refs.loadProgressDetail.textContent = "0 / 0 shards · 0.0 / 0.0 MiB";
        refs.loadStatusText.textContent = t("cacheCleared");
        refs.clearCacheNote.textContent = t("cacheCleared");
        for (const cell of [refs.tSource, refs.tBreakdown, refs.tFailovers]) {
          cell.textContent = "—";
        }
        pendingClear?.resolve();
        pendingClear = null;
        renderBackendBadge();
        renderCacheBadges();
        render();
        probeCache();
        return;

      case "synth_progress":
        state.synthStages.push(msg.progress);
        applyStageProgress(msg.progress);
        return;

      case "synth_done": {
        window.clearTimeout(hardCancelTimer);
        const m = msg.telemetry;
        const synth = pendingSynth;
        pendingSynth = null;
        state.synthesizing = false;
        state.failure = null;
        state.lastWavBytes = msg.wavBytes;
        state.lastTelemetry = m;
        state.outPeaks = computePeaks(decodeOutputWavSamples(msg.wavBytes));
        if (state.outBlobUrl) {
          URL.revokeObjectURL(state.outBlobUrl);
        }
        state.outBlobUrl = wavBlobUrl(msg.wavBytes);
        refs.outAudio.src = state.outBlobUrl;
        recordTiming(timingStore, m.model as ModelId, m.backend, m.rtf);
        renderTelemetry(m);
        renderStageStepper(4);
        renderSynthStatus();
        synth?.resolve(m);
        render();
        return;
      }

      case "synth_cancelled":
        finishCancelledSynth(msg.framesGenerated);
        return;

      case "error":
        setError(msg.message);
        if (msg.scope === "load") {
          if (cancellingLoad) {
            onLoadCancelled?.();
            return;
          }
          const load = pendingLoad;
          pendingLoad = null;
          state.loadingModel = false;
          state.warming = false;
          load?.reject(new Error(msg.message));
        } else if (msg.scope === "cache") {
          pendingClear?.reject(new Error(msg.message));
          pendingClear = null;
        } else {
          window.clearTimeout(hardCancelTimer);
          const synth = pendingSynth;
          pendingSynth = null;
          state.synthesizing = false;
          // A trapped WASM instance or a lost GPU device cannot be reused.
          state.engineSuspect = true;
          renderStageStepper(null);
          synth?.reject(new Error(msg.message));
        }
        render();
    }
  };
}
attachWorkerHandlers(worker);

/* ---------- language and events ---------- */

function applyLanguage(lang: UiLang): void {
  const previous = state.uiLang;
  state.uiLang = lang;
  document.documentElement.lang = lang;
  document.title = t("pageTitle");
  all("[data-t]").forEach((node) => setText(node, t(node.dataset.t as StringKey)));
  all("[data-ta]").forEach((node) => node.setAttribute("aria-label", t(node.dataset.ta as StringKey)));
  all<HTMLTextAreaElement>("[data-tp]").forEach((node) => {
    node.placeholder = t(node.dataset.tp as StringKey);
  });
  for (const [button, code] of [
    [refs.langBtnEn, "en"],
    [refs.langBtnKo, "ko"],
  ] as const) {
    button.classList.toggle("active", code === lang);
    button.setAttribute("aria-pressed", String(code === lang));
  }
  // The greeting in the page's own language comes first.
  refs.chips.prepend(lang === "ko" ? refs.sampleKoBtn : refs.sampleEnBtn);
  refs.chips.append(lang === "ko" ? refs.sampleEnBtn : refs.sampleKoBtn);

  if (previous !== lang) {
    player.stop();
    state.heard = false;
    const chips = CHIP_TEXT[previous];
    if ([TARGET_SAMPLES[previous], chips.birthday, chips.narration].includes(refs.targetTextInput.value)) {
      refs.targetTextInput.value = TARGET_SAMPLES[lang];
    }
    if (state.quickSampleLang === previous && !isBusy()) {
      selectSample(lang);
    }
    state.promptId = "";
    if (state.source === "record" && !state.refDecoded && !state.recording) {
      setTranscript(currentPrompt().text);
    }
  }
  refs.speakLangSelect.replaceChildren(
    ...Array.from(refs.targetLangSelect.options, (o) => new Option(o.textContent ?? "", o.value))
  );
  refs.refPresetSelect.value = currentPrompt().id;
  refs.codecIdFooter.textContent = `sha256 ${SHARED_CODEC_12HZ_SHA256.slice(0, 8)}…`;
  renderVariantOptions();
  renderBackendBadge();
  renderCacheBadges();
  if (!state.loadingModel) {
    renderLoadStatus();
  }
  if (!state.synthesizing) {
    renderStageStepper(state.lastTelemetry ? 4 : null);
    renderSynthStatus();
  }
  render();
}

function choosePrompt(id: string): void {
  state.promptId = id;
  refs.refPresetSelect.value = id;
  // Only words that are about to be read may change; other clips keep their own transcript.
  if (state.source === "record" && !state.refDecoded) {
    setTranscript(currentPrompt().text);
  }
  render();
}

function togglePlay(audio: HTMLAudioElement, tag: string): void {
  if (player.tag === tag) {
    player.stop();
  } else {
    player.play(audio, tag);
  }
}

function playClip(url: string, tag: string, onEnd?: () => void): void {
  const resolved = new URL(url, window.location.href).href;
  if (clipAudio.src !== resolved) {
    clipAudio.src = resolved;
  }
  player.play(clipAudio, tag, onEnd);
}

function playPreview(): void {
  if (player.tag?.startsWith("preview-")) {
    player.stop();
    return;
  }
  const lang = state.uiLang;
  playClip(PREVIEWS[lang].refUrl, "preview-ref", () => {
    if (state.uiLang === lang && state.step === 1) {
      playClip(PREVIEWS[lang].cloneUrl, "preview-clone", () => {
        state.heard = true;
        renderPlayButtons();
      });
    }
  });
}

function bindEvents(): void {
  refs.langBtnEn.addEventListener("click", () => applyLanguage("en"));
  refs.langBtnKo.addEventListener("click", () => applyLanguage("ko"));
  all("[data-go]").forEach((node) =>
    node.addEventListener("click", () => goStep(Number(node.dataset.go) as StepNo))
  );

  // Step 1
  refs.previewPlayBtn.addEventListener("click", playPreview);
  sourceButtons.forEach((b) =>
    b.addEventListener("click", () => setSource(b.dataset.source as VoiceSource))
  );
  refs.quickSampleEnBtn.addEventListener("click", () => selectSample("en"));
  refs.quickSampleKoBtn.addEventListener("click", () => selectSample("ko"));
  for (const [button, lang] of [
    [refs.playSampleKoBtn, "ko"],
    [refs.playSampleEnBtn, "en"],
  ] as const) {
    button.addEventListener("click", () => {
      if (player.tag === `sample-${lang}`) {
        player.stop();
      } else {
        playClip(PREVIEWS[lang].refUrl, `sample-${lang}`);
      }
    });
  }
  refs.micBtn.addEventListener("click", () => {
    if (state.source !== "record") {
      setSource("record");
    }
    void (state.recording ? stopRecording(true) : startRecording());
  });
  refs.otherLineBtn.addEventListener("click", () => {
    const prompts = promptsFor(state.uiLang);
    const at = prompts.findIndex((p) => p.id === currentPrompt().id);
    choosePrompt(prompts[(at + 1) % prompts.length].id);
  });
  refs.recordAgainBtn.addEventListener("click", () => {
    player.stop();
    state.refDecoded = null;
    setTranscript(currentPrompt().text);
    render();
    refs.micBtn.focus({ preventScroll: true });
  });
  refs.chooseFileBtn.addEventListener("click", () => refs.refFileInput.click());
  refs.refFileInput.addEventListener("change", () => {
    const file = refs.refFileInput.files?.[0];
    refs.refFileInput.value = "";
    if (file) {
      void useFile(file);
    }
  });
  refs.fileTranscript.addEventListener("input", () => {
    refs.refTextInput.value = refs.fileTranscript.value;
    render();
  });
  refs.unknownWords.addEventListener("change", () => setWordsUnknown(refs.unknownWords.checked));
  refs.playRefBtn.addEventListener("click", () => togglePlay(refs.refAudio, "ref"));
  bindTrimming();

  // Step 2
  refs.targetTextInput.addEventListener("input", render);
  const chip = (button: HTMLButtonElement, text: () => string) =>
    button.addEventListener("click", () => {
      refs.targetTextInput.value = text();
      render();
    });
  chip(refs.sampleEnBtn, () => TARGET_SAMPLES.en);
  chip(refs.sampleKoBtn, () => TARGET_SAMPLES.ko);
  chip(refs.chipBirthdayBtn, () => CHIP_TEXT[state.uiLang].birthday);
  chip(refs.chipNarrationBtn, () => CHIP_TEXT[state.uiLang].narration);
  modeButtons.forEach((b) =>
    b.addEventListener("click", () => chooseModeFromMain(b.dataset.mode as ModelId))
  );
  refs.speakLangSelect.addEventListener("change", () => {
    refs.targetLangSelect.value = refs.speakLangSelect.value;
  });
  refs.targetLangSelect.addEventListener("change", () => {
    refs.speakLangSelect.value = refs.targetLangSelect.value;
  });
  refs.heavyWarningGoBtn.addEventListener("click", () => {
    state.heavyAccepted = true;
    render();
    void makeVoice();
  });
  refs.heavyWarningFastBtn.addEventListener("click", () => {
    selectModel(M5);
    modeButtons.find((b) => b.dataset.mode === M5)?.focus({ preventScroll: true });
  });

  // Step 3 and the bottom bar
  refs.playOutputBtn.addEventListener("click", () => {
    if (player.tag === "out" || player.tag === "compare") {
      player.stop();
    } else if (state.compare === "ref") {
      player.play(compareAudio, "compare");
    } else {
      player.play(refs.outAudio, "out");
    }
  });
  refs.compareRefBtn.addEventListener("click", () => {
    state.compare = "ref";
    render();
    player.play(compareAudio, "compare");
  });
  refs.compareOutBtn.addEventListener("click", () => {
    state.compare = "out";
    render();
    player.play(refs.outAudio, "out");
  });
  refs.downloadWavBtn.addEventListener("click", triggerDownload);
  refs.retryBtn.addEventListener("click", () => {
    if (needsHeavyWarning()) {
      goStep(2);
    } else {
      void makeVoice();
    }
  });
  refs.showLogBtn.addEventListener("click", () => setDrawer(true, "log"));
  refs.nextBtn.addEventListener("click", () => goStep(2));
  refs.backBtn.addEventListener("click", () => {
    goStep(state.step === 3 && currentView() !== "done" ? 2 : 1);
  });
  refs.againBtn.addEventListener("click", () => goStep(2));
  refs.synthesizeBtn.addEventListener("click", () => void makeVoice());
  refs.cancelBtn.addEventListener("click", cancelJob);

  bindDrawer();
  bindKeyboard();
  new ResizeObserver(() => {
    renderTextStep();
    renderBottomBar();
    drawWaves();
  }).observe(refs.app);
}

function bindTrimming(): void {
  refs.autoTrimCheckbox.addEventListener("change", () => {
    const dec = state.refDecoded;
    if (!dec) {
      return;
    }
    const auto = refs.autoTrimCheckbox.checked;
    state.refTrimStartSec = auto ? dec.autoTrimStartSec : 0;
    state.refTrimEndSec = auto ? dec.autoTrimEndSec : dec.rawDurationSec;
    updateReferencePreview();
  });

  const setTrim = (handle: "start" | "end", sec: number) => {
    if (!state.refDecoded) {
      return;
    }
    refs.autoTrimCheckbox.checked = false;
    if (handle === "start") {
      state.refTrimStartSec = Math.min(sec, state.refTrimEndSec - 0.1);
    } else {
      state.refTrimEndSec = Math.max(sec, state.refTrimStartSec + 0.1);
    }
    updateReferencePreview();
  };
  refs.trimStartRange.addEventListener("input", () =>
    setTrim("start", Number(refs.trimStartRange.value))
  );
  refs.trimEndRange.addEventListener("input", () => setTrim("end", Number(refs.trimEndRange.value)));

  let dragging: "start" | "end" | null = null;
  const canvas = refs.refWaveformCanvas;
  const secondsAt = (clientX: number): number => {
    const rect = canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    return frac * (state.refDecoded?.rawDurationSec ?? 0);
  };
  canvas.addEventListener("pointerdown", (ev) => {
    if (!state.refDecoded) {
      return;
    }
    const sec = secondsAt(ev.clientX);
    dragging =
      Math.abs(sec - state.refTrimStartSec) <= Math.abs(sec - state.refTrimEndSec)
        ? "start"
        : "end";
    canvas.setPointerCapture(ev.pointerId);
    setTrim(dragging, sec);
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (dragging) {
      setTrim(dragging, secondsAt(ev.clientX));
    }
  });
  for (const type of ["pointerup", "pointercancel"] as const) {
    canvas.addEventListener(type, () => {
      dragging = null;
    });
  }
}

function bindDrawer(): void {
  refs.openAdvancedBtn.addEventListener("click", () => setDrawer(true));
  refs.closeAdvancedBtn.addEventListener("click", () => setDrawer(false));
  refs.shade.addEventListener("click", () => setDrawer(false));
  tabButtons.forEach((b) =>
    b.addEventListener("click", () => setDrawerTab(b.dataset.tab as DrawerTab))
  );
  refs.modelCardM5.addEventListener("click", () => chooseFromDrawer(M5));
  refs.modelCardQwen3.addEventListener("click", () => chooseFromDrawer(QWEN));
  refs.modelCardGsv.addEventListener("click", () => chooseFromDrawer(GSV));
  refs.qwenModeXvectorBtn.addEventListener("click", () => selectMode("xvector"));
  refs.qwenModeIclBtn.addEventListener("click", () => selectMode("icl"));
  for (const [model, select] of [
    [M5, refs.variantSelect],
    [QWEN, refs.qwenVariantSelect],
    [GSV, refs.sovitsVariantSelect],
  ] as const) {
    select.addEventListener("change", () => {
      state.selectedModel = model;
      state.selectedVariant = select.value as ModelVariantId;
      state.modelLoaded = false;
      render();
      probeCache();
    });
  }
  refs.backendSelect.addEventListener("change", render);
  refs.storageSelect.addEventListener("change", probeCache);
  refs.loadModelBtn.addEventListener("click", () => void loadModel(false).catch(() => {}));
  refs.unloadModelBtn.addEventListener("click", () => void unloadModel());
  refs.trySampleBtn.addEventListener("click", () => {
    setDrawer(false);
    void trySampleVoice(state.quickSampleLang).catch(() => {});
  });
  refs.refTextInput.addEventListener("input", () => {
    refs.fileTranscript.value = refs.refTextInput.value;
    if (state.wordsUnknown && refs.refTextInput.value.trim()) {
      setWordsUnknown(false);
    }
    render();
  });
  refs.maxFramesInput.addEventListener("input", render);
  refs.refPresetSelect.addEventListener("change", () => choosePrompt(refs.refPresetSelect.value));
  refs.loadSampleUrlBtn.addEventListener("click", () => {
    const url = refs.sampleUrlInput.value.trim();
    if (!url) {
      return;
    }
    void loadSampleRefUrl(url).then(
      () => {
        state.voiceProblem = null;
        setDrawer(false);
        goStep(1);
      },
      (err) => {
        setError(errorText(err));
        setDrawerTab("log");
      }
    );
  });
  refs.modelBaseInput.addEventListener("change", () => void refreshVariants());
  refs.modelMirrorInput.addEventListener("change", () => void refreshVariants());
  refs.resetEndpointsBtn.addEventListener("click", () => void resetEndpointsToDefaults());
  refs.clearCacheBtn.addEventListener("click", () => {
    void (async () => {
      if (state.warming) {
        await cancelLoad();
      }
      await clearCache();
    })().catch(() => {});
  });
}

function chooseFromDrawer(model: ModelId): void {
  if (!(state.source === "file" && state.wordsUnknown)) {
    selectModel(model);
  }
}

function bindKeyboard(): void {
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && state.drawerOpen) {
      setDrawer(false);
      return;
    }
    const target = ev.target as HTMLElement;
    const role = target.getAttribute?.("role");
    if (!/^Arrow/.test(ev.key) || (role !== "radio" && role !== "tab")) {
      return;
    }
    const group = target.closest('[role="radiogroup"], [role="tablist"]');
    const items = Array.from(
      group?.querySelectorAll<HTMLButtonElement>('[role="radio"], [role="tab"]') ?? []
    ).filter((b) => !b.disabled);
    const step = /Right|Down/.test(ev.key) ? 1 : -1;
    const next = items[(items.indexOf(target as HTMLButtonElement) + step + items.length) % items.length];
    ev.preventDefault();
    next?.click();
    next?.focus();
  });
}

/** Ordered-dither fade between the yellow strip and the blue page. */
function paintHearEdge(): void {
  const tile = document.createElement("canvas");
  tile.width = 8;
  tile.height = 3;
  const g = tile.getContext("2d");
  if (!g) {
    return;
  }
  g.fillStyle = "#07168a";
  g.fillRect(0, 0, 8, 3);
  g.fillStyle = COLOR.yellow;
  [[0, 1, 2, 4, 5, 6], [0, 2, 4, 6], [1, 5]].forEach((row, y) =>
    row.forEach((x) => g.fillRect(x, y, 1, 1))
  );
  el("hear-edge").style.backgroundImage = `url(${tile.toDataURL()})`;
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
      const defaultTopK = state.selectedModel === QWEN ? 50 : 10;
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

  refs.refPresetSelect.replaceChildren(...REFERENCE_PRESETS.map((p) => new Option(p.label, p.id)));
  setTranscript(params.get("sampleTranscript") || BUILTIN_SAMPLES[state.quickSampleLang].refText);
  refs.targetTextInput.value = params.get("targetText") || TARGET_SAMPLES[state.uiLang];

  paintHearEdge();
  setDrawerTab("model");
  applyLanguage(state.uiLang);
  bindEvents();
  exposeInspectionHook();

  await refreshVariants();

  const sampleRefUrl = params.get("sampleRefUrl");
  if (sampleRefUrl && !params.get("e2eSuite") && params.get("autorun") !== "1") {
    refs.sampleUrlInput.value = sampleRefUrl;
    await loadSampleRefUrl(sampleRefUrl, params.get("sampleTranscript") || undefined).catch(
      (err) => setError(errorText(err))
    );
  }

  await maybeRunAutomation();
}

void initApp();
