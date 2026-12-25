import assert from "node:assert/strict";
import test from "node:test";
import {
  classifyError,
  estimateRunSec,
  estimateSpeechSec,
  formatDuration,
  isPartlySaved,
  isPhoneLike,
  missingMb,
  recordTiming,
} from "../src/flow.ts";
import type { ShardCacheReport } from "../src/types.ts";

const saved = (total: number, cached: number) => ({
  cachedShards: cached > 0 ? 1 : 0,
  totalShards: 1,
  cachedBytes: cached,
  totalBytes: total,
});

function memoryStore() {
  const map = new Map<string, string>();
  return {
    getItem: (k: string) => map.get(k) ?? null,
    setItem: (k: string, v: string) => void map.set(k, v),
  };
}

test("download sizes match the published packages and shrink with the shared codec", () => {
  assert.equal(missingMb("m5-tts-50m", null), 270);
  assert.equal(missingMb("qwen3-tts-0.6b", null), 800);
  assert.equal(missingMb("gpt-sovits-v2proplus", null), 240);

  const m5Saved: ShardCacheReport = {
    storageBackend: "cache-api",
    codec: saved(154_500_000, 154_500_000),
    models: {
      "m5-tts-50m": saved(119_100_000, 119_100_000),
      "qwen3-tts-0.6b": saved(649_100_000, 0),
      "gpt-sovits-v2proplus": null,
    },
  };
  assert.equal(missingMb("m5-tts-50m", m5Saved), 0);
  assert.equal(missingMb("qwen3-tts-0.6b", m5Saved), 650);
  assert.equal(missingMb("gpt-sovits-v2proplus", m5Saved), 240);
  assert.equal(isPartlySaved("qwen3-tts-0.6b", m5Saved), true);
  assert.equal(isPartlySaved("gpt-sovits-v2proplus", m5Saved), false);
});

test("phones and narrow embeds get the heavy-model warning, desktops do not", () => {
  const desktop = { userAgent: "Mozilla/5.0 (X11; Linux x86_64)", maxTouchPoints: 0, viewportWidth: 1120 };
  assert.equal(isPhoneLike(desktop), false);
  assert.equal(isPhoneLike({ ...desktop, viewportWidth: 390 }), true);
  assert.equal(isPhoneLike({ ...desktop, uaMobile: true }), true);
  assert.equal(
    isPhoneLike({ userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X)", maxTouchPoints: 5, viewportWidth: 1180 }),
    true
  );
});

test("run estimates come only from this device's own history", () => {
  const store = memoryStore();
  assert.equal(estimateRunSec(store, "m5-tts-50m", "auto", 4), null);
  for (const rtf of [9, 3, 3.2, 2.8, 3, 3.1]) {
    recordTiming(store, "m5-tts-50m", "cpu", rtf);
  }
  assert.equal(estimateRunSec(store, "m5-tts-50m", "cpu", 10), 30);
  assert.equal(estimateRunSec(store, "m5-tts-50m", "auto", 10), 30);
  assert.equal(estimateRunSec(store, "m5-tts-50m", "webgpu", 10), null);
  assert.equal(estimateRunSec(store, "qwen3-tts-0.6b", "auto", 10), null);
  recordTiming(store, "qwen3-tts-0.6b", "cpu", Number.NaN);
  assert.equal(estimateRunSec(store, "qwen3-tts-0.6b", "cpu", 10), null);
  assert.equal(estimateRunSec({ getItem: () => "not json", setItem: () => {} }, "m5-tts-50m", "cpu", 1), null);
  assert.equal(
    estimateRunSec({ getItem: () => { throw new Error("blocked"); }, setItem: () => {} }, "m5-tts-50m", "cpu", 1),
    null
  );
});

test("speech length and durations read naturally in both languages", () => {
  assert.equal(estimateSpeechSec("안녕하세요. 이 문장은 제가 직접 말한 적이 없어요."), 4);
  assert.equal(estimateSpeechSec("Hello. I have never actually said this sentence out loud."), 4);
  assert.equal(formatDuration(18, "ko"), "20초");
  assert.equal(formatDuration(18, "en"), "20 s");
  assert.equal(formatDuration(92, "ko"), "1분 30초");
  assert.equal(formatDuration(120, "en"), "2 min");
});

test("technical failures map to plain messages", () => {
  const named = (name: string, message = "x") => Object.assign(new Error(message), { name });
  assert.equal(classifyError(named("NotAllowedError"), "mic"), "errMicDenied");
  assert.equal(classifyError(named("NotFoundError"), "mic"), "errMicMissing");
  assert.equal(classifyError(named("NotReadableError"), "mic"), "errMicBusy");
  assert.equal(classifyError(named("EncodingError", "Unable to decode audio data"), "audio"), "errAudioFile");
  assert.equal(classifyError(new Error("Failed fetching codec/manifest.json (HTTP 503)"), "run"), "errNetwork");
  assert.equal(classifyError(new Error("Request timed out after 12000ms fetching x"), "run"), "errNetwork");
  assert.equal(classifyError(new Error("QuotaExceededError"), "run"), "errStorage");
  assert.equal(classifyError(new Error("unreachable"), "run"), "errMemory");
  assert.equal(classifyError(new Error("GPU device was lost"), "run"), "errGpu");
  assert.equal(classifyError(new Error("something else"), "run"), "errGeneric");
});
