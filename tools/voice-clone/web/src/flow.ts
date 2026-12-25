import type { ModelId, PackageCacheState, ShardCacheReport, UiLang } from "./types.ts";

/** Published Q4 package sizes, used until the real manifests have been read. */
const CODEC_BYTES = 147.34 * 1024 * 1024;
const MODEL_BYTES: Record<ModelId, number> = {
  "m5-tts-50m": 113.61 * 1024 * 1024,
  "qwen3-tts-0.6b": 619.0 * 1024 * 1024,
  "gpt-sovits-v2proplus": 229.39 * 1024 * 1024,
};

/** Longest side of an embed that is laid out (and treated) as a phone. */
export const NARROW_WIDTH_PX = 720;

function remaining(state: PackageCacheState | null | undefined, fallback: number): number {
  return state ? Math.max(0, state.totalBytes - state.cachedBytes) : fallback;
}

export function missingBytes(model: ModelId, report: ShardCacheReport | null): number {
  const own = remaining(report?.models[model], MODEL_BYTES[model]);
  return model === "gpt-sovits-v2proplus" ? own : own + remaining(report?.codec, CODEC_BYTES);
}

/** Whole tens of decimal megabytes, which is how phones and carriers count data. */
export function missingMb(model: ModelId, report: ShardCacheReport | null): number {
  const bytes = missingBytes(model, report);
  return bytes === 0 ? 0 : Math.max(10, Math.round(bytes / 1e7) * 10);
}

export function isPartlySaved(model: ModelId, report: ShardCacheReport | null): boolean {
  const own = report?.models[model]?.cachedBytes ?? 0;
  const codec = model === "gpt-sovits-v2proplus" ? 0 : (report?.codec?.cachedBytes ?? 0);
  return own + codec > 0;
}

export function framesPerSecond(model: ModelId): number {
  return model === "gpt-sovits-v2proplus" ? 25 : 12.5;
}

/** Rough speaking time: about 5 Hangul syllables or 12 other characters per second. */
export function estimateSpeechSec(text: string): number {
  const syllables = (text.match(/[\uac00-\ud7a3\u3040-\u30ff\u4e00-\u9fff]/g) || []).length;
  const others = text.replace(/[\uac00-\ud7a3\u3040-\u30ff\u4e00-\u9fff\s]/g, "").length;
  return Math.max(1, Math.round(syllables / 5 + others / 12));
}

export function isPhoneLike(env: {
  userAgent: string;
  uaMobile?: boolean;
  maxTouchPoints: number;
  viewportWidth: number;
}): boolean {
  return (
    env.uaMobile === true ||
    env.viewportWidth <= NARROW_WIDTH_PX ||
    /Android|iPhone|iPad|iPod|Mobi/i.test(env.userAgent) ||
    // iPadOS reports a desktop Safari user agent.
    (/Macintosh/.test(env.userAgent) && env.maxTouchPoints > 1)
  );
}

const TIMING_KEY = "voice-clone:timing:v1";
const TIMING_KEEP = 5;

type TimingStore = Pick<Storage, "getItem" | "setItem">;

function readTimings(store: TimingStore | null): Record<string, number[]> {
  try {
    const parsed: unknown = JSON.parse(store?.getItem(TIMING_KEY) || "{}");
    return parsed && typeof parsed === "object" ? (parsed as Record<string, number[]>) : {};
  } catch {
    return {};
  }
}

/** Remembers how many seconds this device needs per second of speech, per model and backend. */
export function recordTiming(
  store: TimingStore | null,
  model: ModelId,
  backend: string,
  rtf: number
): void {
  if (!store || !Number.isFinite(rtf) || rtf <= 0) {
    return;
  }
  const all = readTimings(store);
  const key = `${model}|${backend.toLowerCase()}`;
  const prev = Array.isArray(all[key]) ? all[key] : [];
  all[key] = [...prev, Math.round(rtf * 100) / 100].slice(-TIMING_KEEP);
  try {
    store.setItem(TIMING_KEY, JSON.stringify(all));
  } catch {
    // Private mode or a full quota only costs the estimate.
  }
}

/** Expected seconds for `speechSec` of audio, or null when this device has no history yet. */
export function estimateRunSec(
  store: TimingStore | null,
  model: ModelId,
  backend: string,
  speechSec: number
): number | null {
  const all = readTimings(store);
  const wanted = backend.toLowerCase();
  const usable = (v: unknown): number[] =>
    Array.isArray(v) ? v.filter((n) => typeof n === "number" && Number.isFinite(n) && n > 0) : [];
  let samples = usable(all[`${model}|${wanted}`]);
  if (samples.length === 0 && wanted === "auto") {
    samples = Object.keys(all)
      .filter((k) => k.startsWith(`${model}|`))
      .flatMap((k) => usable(all[k]));
  }
  if (samples.length === 0) {
    return null;
  }
  const sorted = [...samples].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)] * speechSec;
}

export function formatDuration(sec: number, lang: UiLang): string {
  if (sec < 58) {
    const s = Math.max(5, Math.round(sec / 5) * 5);
    return lang === "ko" ? `${s}초` : `${s} s`;
  }
  const halfMinutes = Math.max(2, Math.round(sec / 30));
  const min = Math.floor(halfMinutes / 2);
  const half = halfMinutes % 2 === 1;
  return lang === "ko" ? `${min}분${half ? " 30초" : ""}` : `${min} min${half ? " 30 s" : ""}`;
}

export type FriendlyErrorKey =
  | "errMicDenied"
  | "errMicMissing"
  | "errMicBusy"
  | "errAudioFile"
  | "errNetwork"
  | "errStorage"
  | "errMemory"
  | "errGpu"
  | "errGeneric";

/** Maps a technical failure to the plain message shown on the main screen. */
export function classifyError(err: unknown, scope: "mic" | "audio" | "run"): FriendlyErrorKey {
  const name = err instanceof Error || (err && typeof err === "object" && "name" in err)
    ? String((err as { name?: unknown }).name ?? "")
    : "";
  const message = err instanceof Error ? err.message : String(err);
  if (scope === "mic") {
    if (/NotAllowed|Security/i.test(name) || /denied|not allowed/i.test(message)) {
      return "errMicDenied";
    }
    if (/NotFound|Overconstrained/i.test(name) || /unavailable/i.test(message)) {
      return "errMicMissing";
    }
    return "errMicBusy";
  }
  if (/quota/i.test(name) || /quota/i.test(message)) {
    return "errStorage";
  }
  if (/out of memory|memory access|unreachable|allocation|could not allocate|grow/i.test(message)) {
    return "errMemory";
  }
  if (/failed fetching|failed to fetch|networkerror|load failed|HTTP \d{3}|timed out|manifest/i.test(message)) {
    return "errNetwork";
  }
  if (scope === "audio") {
    return "errAudioFile";
  }
  if (/webgpu|adapter|device (was |is )?lost|wgpu/i.test(message)) {
    return "errGpu";
  }
  return "errGeneric";
}
