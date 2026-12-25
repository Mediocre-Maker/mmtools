// Zero-dependency Web Worker-friendly streaming shard loader with ordered
// Primary (R2) + Mirror (HF) automatic failover, AbortController timeouts,
// SHA-256 verification, and content-addressed Cache API / IndexedDB deduplication.

export const SHARED_CODEC_12HZ_SHA256 =
  "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258";
export const SHARED_CODEC_12HZ_ID = "qwen3-tts-tokenizer-12hz-v2";
export const SUPPORTED_MODELS = ["m5-tts-50m", "qwen3-tts-0.6b", "gpt-sovits-v2proplus"];
export const GSV_REQUIRED_STAGES = ["cnhubert", "eres2netv2", "t2s", "sovits"];

export const DEFAULT_PRIMARY_MODEL_URL = "https://models.mediocremaker.org/voice-clone";
export const DEFAULT_MIRROR_MODEL_URL =
  "https://huggingface.co/Mediocre-Maker/voice-clone-weights/resolve/main";
export const DEFAULT_FETCH_TIMEOUT_MS = 15_000;

export function normalizeModelId(raw = "m5-tts-50m") {
  const norm = String(raw || "m5-tts-50m").trim().toLowerCase();
  if (!norm || norm === "m5-tts-50m" || norm === "m5" || norm === "m5-tts") {
    return "m5-tts-50m";
  }
  if (norm === "qwen3-tts-0.6b" || norm === "qwen3" || norm === "qwen3-tts") {
    return "qwen3-tts-0.6b";
  }
  if (
    norm === "gpt-sovits-v2proplus" ||
    norm === "gpt-sovits" ||
    norm === "gptsovits" ||
    norm === "gsv" ||
    norm === "v2proplus"
  ) {
    return "gpt-sovits-v2proplus";
  }
  throw new Error(`Unsupported modelId: ${raw}`);
}

function expectedPackageKindForModel(modelId) {
  if (modelId === "qwen3-tts-0.6b") {
    return "qwen3-tts-lm";
  }
  if (modelId === "gpt-sovits-v2proplus") {
    return "gpt-sovits-v2proplus";
  }
  return "m5-tts-lm";
}

export function unloadLoadedBundle(loaded) {
  if (!loaded || !loaded.engine) {
    return;
  }
  const engine = loaded.engine;
  loaded.engine = null;
  try {
    if (typeof engine.unload_all === "function") {
      engine.unload_all();
    }
  } finally {
    if (typeof engine.free === "function") {
      engine.free();
    }
  }
}

const CACHE_NAME = "voice-clone-shards-v2";
const IDB_NAME = "voice-clone-shards-v2";
const IDB_STORE = "shards";
const IDB_VERSION = 1;
const CACHE_ORIGIN_PREFIX = "https://voice-clone.local/";

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

function assertHexSha256(value, label) {
  if (typeof value !== "string" || !/^[0-9a-f]{64}$/.test(value)) {
    throw new Error(`Invalid SHA-256 for ${label}: ${String(value)}`);
  }
}

function nowMs() {
  return typeof performance !== "undefined" && typeof performance.now === "function"
    ? performance.now()
    : Date.now();
}

function ensureTrailingSlash(url) {
  return url.endsWith("/") ? url : `${url}/`;
}

function normalizeTimeoutMs(value) {
  const num = Number(value);
  if (!Number.isFinite(num) || num <= 0) {
    return DEFAULT_FETCH_TIMEOUT_MS;
  }
  return Math.max(10, Math.round(num));
}

function bytesToHex(bytes) {
  let out = "";
  for (let i = 0; i < bytes.length; i += 1) {
    out += bytes[i].toString(16).padStart(2, "0");
  }
  return out;
}

function sha256FallbackHex(input) {
  const len = input.byteLength;
  const bitLen = len * 8;
  const paddedLen = Math.ceil((len + 9) / 64) * 64;
  const buf = new Uint8Array(paddedLen);
  buf.set(input, 0);
  buf[len] = 0x80;
  const view = new DataView(buf.buffer);
  const hi = Math.floor(bitLen / 0x100000000);
  const lo = bitLen >>> 0;
  view.setUint32(paddedLen - 8, hi, false);
  view.setUint32(paddedLen - 4, lo, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const w = new Uint32Array(64);
  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i += 1) {
      w[i] = view.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i += 1) {
      const s0 =
        ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^
        ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^
        (w[i - 15] >>> 3);
      const s1 =
        ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^
        ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^
        (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;

    for (let i = 0; i < 64; i += 1) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  const out = new Uint8Array(32);
  const ov = new DataView(out.buffer);
  ov.setUint32(0, h0, false);
  ov.setUint32(4, h1, false);
  ov.setUint32(8, h2, false);
  ov.setUint32(12, h3, false);
  ov.setUint32(16, h4, false);
  ov.setUint32(20, h5, false);
  ov.setUint32(24, h6, false);
  ov.setUint32(28, h7, false);
  return bytesToHex(out);
}

export async function sha256HexBytes(bytes) {
  const view =
    bytes instanceof Uint8Array
      ? bytes
      : bytes instanceof ArrayBuffer
        ? new Uint8Array(bytes)
        : new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const subtle = globalThis.crypto && globalThis.crypto.subtle;
  if (subtle && typeof subtle.digest === "function") {
    const digest = await subtle.digest("SHA-256", view);
    return bytesToHex(new Uint8Array(digest));
  }
  return sha256FallbackHex(view);
}

export function shouldFailoverStatus(status) {
  return status === 403 || status === 408 || status === 429 || (status >= 500 && status <= 599);
}

export function normalizeModelEndpoints(opts = {}) {
  const rawList = [];
  if (Array.isArray(opts.modelBaseUrls) && opts.modelBaseUrls.length > 0) {
    for (const item of opts.modelBaseUrls) {
      rawList.push(item);
    }
  } else if (Array.isArray(opts.modelBaseUrl) && opts.modelBaseUrl.length > 0) {
    for (const item of opts.modelBaseUrl) {
      rawList.push(item);
    }
    if (typeof opts.modelMirrorUrl === "string" && opts.modelMirrorUrl.trim().length > 0) {
      rawList.push(opts.modelMirrorUrl);
    }
  } else {
    if (typeof opts.modelBaseUrl === "string" && opts.modelBaseUrl.trim().length > 0) {
      rawList.push(opts.modelBaseUrl);
    }
    if (typeof opts.modelMirrorUrl === "string" && opts.modelMirrorUrl.trim().length > 0) {
      rawList.push(opts.modelMirrorUrl);
    }
  }

  const seen = new Set();
  const normalized = [];
  for (const item of rawList) {
    const rawUrl = typeof item === "string" ? item : item && item.url;
    if (typeof rawUrl !== "string") {
      continue;
    }
    const trimmed = rawUrl.trim();
    if (!trimmed) {
      continue;
    }
    const url = ensureTrailingSlash(trimmed);
    if (seen.has(url)) {
      continue;
    }
    seen.add(url);
    const index = normalized.length;
    const defaultId = index === 0 ? "primary" : "mirror";
    const defaultLabel = index === 0 ? "Primary (R2)" : "Mirror (HF)";
    const id = typeof item === "object" && item && item.id ? String(item.id) : defaultId;
    const label =
      typeof item === "object" && item && item.label ? String(item.label) : defaultLabel;
    normalized.push({ id, label, url });
  }

  if (normalized.length === 0) {
    throw new Error("At least one model base URL is required");
  }
  return normalized;
}

function makeTimeoutError(timeoutMs, url) {
  const err = new Error(`Request timed out after ${timeoutMs}ms fetching ${url}`);
  err.name = "TimeoutError";
  return err;
}

function makeAbortError() {
  const err = new Error("Model load cancelled");
  err.name = "AbortError";
  return err;
}

function throwIfAborted(signal) {
  if (signal && signal.aborted) {
    throw makeAbortError();
  }
}

async function readResponseBytesWithTimeout(resp, timeoutMs, url, controller, onBytes = null) {
  const reader = resp.body && typeof resp.body.getReader === "function" ? resp.body.getReader() : null;
  if (!reader) {
    let timer = null;
    try {
      const buf = await Promise.race([
        resp.arrayBuffer(),
        new Promise((_, reject) => {
          timer = setTimeout(() => {
            controller.abort();
            reject(makeTimeoutError(timeoutMs, url));
          }, timeoutMs);
        }),
      ]);
      return new Uint8Array(buf);
    } finally {
      if (timer !== null) {
        clearTimeout(timer);
      }
    }
  }

  const chunks = [];
  let total = 0;
  while (true) {
    let timer = null;
    let res;
    try {
      res = await Promise.race([
        reader.read(),
        new Promise((_, reject) => {
          timer = setTimeout(() => {
            controller.abort();
            reject(makeTimeoutError(timeoutMs, url));
          }, timeoutMs);
        }),
      ]);
    } catch (err) {
      if (err && err.name === "AbortError") {
        throw makeTimeoutError(timeoutMs, url);
      }
      throw err;
    } finally {
      if (timer !== null) {
        clearTimeout(timer);
      }
    }
    if (res.done) {
      break;
    }
    if (res.value && res.value.byteLength > 0) {
      chunks.push(res.value);
      total += res.value.byteLength;
      if (onBytes) {
        onBytes(total);
      }
    }
  }

  const merged = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
}

async function fetchUrlBytesWithTimeout(url, timeoutMs, { signal = null, onBytes = null } = {}) {
  throwIfAborted(signal);
  const controller = new AbortController();
  const forwardAbort = () => controller.abort();
  if (signal) {
    signal.addEventListener("abort", forwardAbort, { once: true });
  }
  try {
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    let resp;
    try {
      resp = await fetch(url, { cache: "no-store", signal: controller.signal });
    } catch (err) {
      if (err && err.name === "AbortError") {
        throw makeTimeoutError(timeoutMs, url);
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }

    if (!resp.ok) {
      return { ok: false, status: resp.status, bytes: null };
    }

    const bytes = await readResponseBytesWithTimeout(resp, timeoutMs, url, controller, onBytes);
    return { ok: true, status: resp.status, bytes };
  } catch (err) {
    // A caller abort must not look like a timeout, or the next endpoint would be tried.
    throwIfAborted(signal);
    throw err;
  } finally {
    if (signal) {
      signal.removeEventListener("abort", forwardAbort);
    }
  }
}

function recordFailover(stats, kind, relPath, fromLabel, reason) {
  if (!stats) {
    return;
  }
  stats.failoverCount += 1;
  if (kind === "shard") {
    stats.shardFailovers += 1;
  } else {
    stats.manifestFailovers += 1;
  }
  stats.failoverEvents.push({
    kind,
    relPath,
    from: fromLabel,
    reason,
  });
}

async function fetchWithFailover({
  endpoints,
  relPath,
  timeoutMs,
  kind,
  stats = null,
  validate = null,
  signal = null,
  onBytes = null,
}) {
  const errors = [];
  for (let i = 0; i < endpoints.length; i += 1) {
    const ep = endpoints[i];
    const hasNext = i < endpoints.length - 1;
    const url = `${ep.url}${relPath}`;
    let fetched;
    try {
      fetched = await fetchUrlBytesWithTimeout(url, timeoutMs, { signal, onBytes });
    } catch (err) {
      throwIfAborted(signal);
      const reason = err && err.name === "TimeoutError" ? "timeout" : "network_error";
      const detail = err instanceof Error ? err.message : String(err);
      errors.push(`${ep.label}: ${detail}`);
      if (hasNext) {
        recordFailover(stats, kind, relPath, ep.label, reason);
        continue;
      }
      throw new Error(`Failed fetching ${relPath} (${errors.join("; ")})`);
    }

    if (!fetched.ok) {
      const msg = `HTTP ${fetched.status} fetching ${url}`;
      errors.push(`${ep.label}: ${msg}`);
      if (hasNext && shouldFailoverStatus(fetched.status)) {
        recordFailover(stats, kind, relPath, ep.label, `http_${fetched.status}`);
        continue;
      }
      throw new Error(errors.length > 1 ? `Failed fetching ${relPath} (${errors.join("; ")})` : msg);
    }

    let bytes = fetched.bytes;
    if (validate) {
      const check = await validate(bytes, ep);
      if (check && !check.ok) {
        bytes = null;
        if (stats && check.reason === "sha256_mismatch") {
          stats.sha256Failures += 1;
        }
        errors.push(`${ep.label}: ${check.message}`);
        if (hasNext) {
          recordFailover(stats, kind, relPath, ep.label, check.reason || "validation_error");
          continue;
        }
        throw new Error(
          errors.length > 1 ? `Failed fetching ${relPath} (${errors.join("; ")})` : check.message
        );
      }
      return { bytes, value: check ? check.value : bytes, endpoint: ep };
    }
    return { bytes, value: bytes, endpoint: ep };
  }

  throw new Error(`No endpoints configured for ${relPath}`);
}

export async function fetchJsonWithFailover(endpointsInput, relPath, opts = {}) {
  const endpoints = Array.isArray(endpointsInput)
    ? normalizeModelEndpoints({ modelBaseUrls: endpointsInput })
    : normalizeModelEndpoints({ modelBaseUrl: endpointsInput });
  const timeoutMs = normalizeTimeoutMs(opts.fetchTimeoutMs);
  const decoder = new TextDecoder();
  const res = await fetchWithFailover({
    endpoints,
    relPath: relPath.replace(/^\/+/, ""),
    timeoutMs,
    kind: opts.kind || "manifest",
    stats: opts.stats || null,
    signal: opts.signal || null,
    validate: async (bytes) => {
      const text = decoder.decode(bytes);
      let parsed;
      try {
        parsed = JSON.parse(text);
      } catch (err) {
        return {
          ok: false,
          reason: "invalid_json",
          message: `Invalid JSON for ${relPath}: ${err instanceof Error ? err.message : String(err)}`,
        };
      }
      if (typeof opts.validateJson === "function") {
        const extraError = opts.validateJson(parsed);
        if (extraError) {
          return {
            ok: false,
            reason: "invalid_manifest",
            message: extraError,
          };
        }
      }
      return { ok: true, value: { text, json: parsed } };
    },
  });
  return { text: res.value.text, json: res.value.json, endpoint: res.endpoint };
}

function openIdb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(IDB_NAME, IDB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error("IndexedDB open failed"));
  });
}

class MemoryStore {
  constructor() {
    this.kind = "memory";
    this.map = new Map();
  }
  async get(key) {
    const hit = this.map.get(key);
    return hit ? new Uint8Array(hit) : null;
  }
  async has(key) {
    return this.map.has(key);
  }
  async put(key, bytes) {
    this.map.set(key, bytes.slice());
  }
  async clear() {
    this.map.clear();
  }
}

class CacheApiStore {
  constructor() {
    this.kind = "cache-api";
    this.cachePromise = caches.open(CACHE_NAME);
  }
  toRequestUrl(key) {
    return `${CACHE_ORIGIN_PREFIX}${key.replace(/^\/+/, "")}`;
  }
  async get(key) {
    const cache = await this.cachePromise;
    const resp = await cache.match(this.toRequestUrl(key));
    if (!resp) {
      return null;
    }
    const buf = await resp.arrayBuffer();
    return new Uint8Array(buf);
  }
  async has(key) {
    const cache = await this.cachePromise;
    return Boolean(await cache.match(this.toRequestUrl(key)));
  }
  async put(key, bytes) {
    const cache = await this.cachePromise;
    const resp = new Response(bytes, {
      status: 200,
      headers: { "Content-Type": "application/octet-stream" },
    });
    await cache.put(this.toRequestUrl(key), resp);
  }
  async clear() {
    await caches.delete(CACHE_NAME);
    this.cachePromise = caches.open(CACHE_NAME);
  }
}

class IndexedDbStore {
  constructor() {
    this.kind = "indexeddb";
    this.dbPromise = openIdb();
  }
  async get(key) {
    const db = await this.dbPromise;
    return new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => {
        const val = req.result;
        if (!val) {
          resolve(null);
        } else if (val instanceof Uint8Array) {
          resolve(val);
        } else if (val instanceof ArrayBuffer) {
          resolve(new Uint8Array(val));
        } else {
          resolve(null);
        }
      };
      req.onerror = () => reject(req.error || new Error("IndexedDB get failed"));
    });
  }
  async has(key) {
    const db = await this.dbPromise;
    return new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).count(key);
      req.onsuccess = () => resolve(req.result > 0);
      req.onerror = () => reject(req.error || new Error("IndexedDB lookup failed"));
    });
  }
  async put(key, bytes) {
    const db = await this.dbPromise;
    return new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      const copy = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
      tx.objectStore(IDB_STORE).put(copy, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error("IndexedDB put failed"));
      tx.onabort = () => reject(tx.error || new Error("IndexedDB put aborted"));
    });
  }
  async clear() {
    const db = await this.dbPromise;
    return new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error("IndexedDB clear failed"));
    });
  }
}

export async function createShardCacheStore(mode = "auto") {
  const norm = String(mode || "auto").trim().toLowerCase();
  if (norm === "cache-api") {
    if (typeof caches === "undefined") {
      throw new Error("Cache API is unavailable in this browser context");
    }
    return new CacheApiStore();
  }
  if (norm === "indexeddb") {
    if (typeof indexedDB === "undefined") {
      throw new Error("IndexedDB is unavailable in this browser context");
    }
    return new IndexedDbStore();
  }
  if (norm !== "auto") {
    throw new Error(`Unsupported storage mode: ${mode}`);
  }
  if (typeof caches !== "undefined") {
    try {
      const store = new CacheApiStore();
      await store.cachePromise;
      return store;
    } catch (_err) {
      // Fall back to IndexedDB if Cache API is blocked in this origin.
    }
  }
  if (typeof indexedDB !== "undefined") {
    return new IndexedDbStore();
  }
  return new MemoryStore();
}

export async function clearVoiceCloneCache(mode = "auto") {
  const norm = String(mode || "auto").trim().toLowerCase();
  if ((norm === "auto" || norm === "cache-api") && typeof caches !== "undefined") {
    await caches.delete(CACHE_NAME);
  }
  if ((norm === "auto" || norm === "indexeddb") && typeof indexedDB !== "undefined") {
    const db = await openIdb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error || new Error("IndexedDB clear failed"));
    });
    db.close();
  }
}

export function deriveCodecShardCacheKey(codecManifest, shard) {
  const shared = codecManifest && codecManifest.shared_codec_12hz;
  if (!shared || shared.upstream_safetensors_sha256 !== SHARED_CODEC_12HZ_SHA256) {
    throw new Error("Codec manifest is missing verified shared 12Hz codec identity");
  }
  assertHexSha256(shard.sha256, `codec shard ${shard.index}`);
  const ns = shared.cache_namespace || `shared-codec-12hz/${SHARED_CODEC_12HZ_SHA256}`;
  return `${ns}/shards/${shard.sha256}.bin`;
}

export function deriveLmShardCacheKey(_lmManifest, shard) {
  assertHexSha256(shard.sha256, `LM shard ${shard.index}`);
  return `lm-sha256/${shard.sha256}.bin`;
}

function validatePackageManifest(manifest, label, requireSharedCodec, expectedKind = null) {
  if (!manifest || !Array.isArray(manifest.shards) || manifest.shards.length === 0) {
    return `${label} manifest is missing a non-empty shards list`;
  }
  if (requireSharedCodec) {
    const shared = manifest.shared_codec_12hz;
    if (!shared || shared.upstream_safetensors_sha256 !== SHARED_CODEC_12HZ_SHA256) {
      return "Codec manifest is missing verified shared 12Hz codec identity";
    }
  }
  if (expectedKind && manifest.package_kind && manifest.package_kind !== expectedKind) {
    return `${label} manifest package_kind mismatch: expected ${expectedKind}, got ${manifest.package_kind}`;
  }
  for (const shard of manifest.shards) {
    if (typeof shard.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(shard.sha256)) {
      return `${label} manifest shard ${shard.index} has invalid SHA-256`;
    }
    if (typeof shard.bytes !== "number" || shard.bytes <= 0) {
      return `${label} manifest shard ${shard.index} has invalid byte length`;
    }
  }
  return null;
}

function trackSourceHit(bucket, endpointId) {
  if (endpointId === "primary") {
    bucket.primary += 1;
  } else {
    bucket.mirror += 1;
  }
}

/**
 * Re-emits the latest shard-level progress with bytes received so far, at most every 200 ms,
 * so a 16-32 MiB shard on a slow connection still shows movement.
 */
function makeInflightReporter(onProgress, baseEvent) {
  if (!onProgress) {
    return null;
  }
  let lastAt = nowMs();
  return (inflightBytes) => {
    const at = nowMs();
    if (at - lastAt < 200) {
      return;
    }
    lastAt = at;
    onProgress({ ...baseEvent(), inflightBytes });
  };
}

async function countCachedShards(store, manifest, keyForShard) {
  const out = { cachedShards: 0, totalShards: 0, cachedBytes: 0, totalBytes: 0 };
  for (const shard of manifest.shards) {
    out.totalShards += 1;
    out.totalBytes += shard.bytes;
    if (await store.has(keyForShard(manifest, shard))) {
      out.cachedShards += 1;
      out.cachedBytes += shard.bytes;
    }
  }
  return out;
}

/**
 * Reports which model shards are already stored on this device without reading or loading them.
 * A package whose manifest cannot be fetched is reported as `null` (unknown), never as cached.
 */
export async function inspectShardCache(opts) {
  const endpoints = normalizeModelEndpoints(opts);
  const timeoutMs = normalizeTimeoutMs(opts.fetchTimeoutMs);
  const store = opts.cacheStore || (await createShardCacheStore(opts.storage || "auto"));
  const inspect = async (subPath, keyForShard, validateJson) => {
    try {
      const { json } = await fetchJsonWithFailover(
        endpoints,
        `${ensureTrailingSlash(subPath.replace(/^\/+/, ""))}manifest.json`,
        { fetchTimeoutMs: timeoutMs, kind: "manifest", validateJson }
      );
      return await countCachedShards(store, json, keyForShard);
    } catch (_err) {
      return null;
    }
  };

  const result = { storageBackend: store.kind, codec: null, models: {} };
  for (const entry of opts.models || []) {
    const modelId = normalizeModelId(entry.modelId);
    if (modelId !== "gpt-sovits-v2proplus" && !result.codec) {
      result.codec = await inspect(entry.codecSubPath || "codec/", deriveCodecShardCacheKey, (m) =>
        validatePackageManifest(m, "codec", true)
      );
    }
    result.models[modelId] = await inspect(entry.lmSubPath, deriveLmShardCacheKey, (m) =>
      validatePackageManifest(m, modelId, false, expectedPackageKindForModel(modelId))
    );
  }
  return result;
}

async function streamPackageShards({
  endpoints,
  pkgSubPath,
  manifest,
  store,
  keyForShard,
  isSharedCodec,
  pushShardFn,
  wasmMemoryBytesFn,
  stats,
  timeoutMs,
  onProgress,
  stageLabel,
  progressState,
  signal = null,
}) {
  const pkgPrefix = pkgSubPath ? ensureTrailingSlash(pkgSubPath.replace(/^\/+/, "")) : "";
  for (const shard of manifest.shards) {
    throwIfAborted(signal);
    const expectedSha = shard.sha256.toLowerCase();
    const cacheKey = keyForShard(manifest, shard);
    let shardBytes = await store.get(cacheKey);
    let fromCache = false;
    let sourceLabel = "Browser Cache";

    if (shardBytes && shardBytes.byteLength === shard.bytes) {
      const cachedSha = await sha256HexBytes(shardBytes);
      if (cachedSha === expectedSha) {
        fromCache = true;
        stats.cacheHits += 1;
        stats.sha256VerifiedShards += 1;
        if (isSharedCodec) {
          stats.sharedCodecCacheHits += 1;
          stats.codecBytesCached += shard.bytes;
        } else {
          stats.modelShardsCached += 1;
          stats.modelBytesCached += shard.bytes;
        }
      } else {
        // Corrupt cache entry; discard reference and re-fetch cleanly from primary/mirror.
        shardBytes = null;
      }
    } else {
      shardBytes = null;
    }

    if (!fromCache) {
      stats.cacheMisses += 1;
      const relPath = `${pkgPrefix}${shard.path}`;
      const fetched = await fetchWithFailover({
        endpoints,
        relPath,
        timeoutMs,
        kind: "shard",
        stats,
        signal,
        onBytes: makeInflightReporter(onProgress, () => ({
          stage: stageLabel,
          shardIndex: shard.index,
          overallShardsLoaded: progressState.overallShardsLoaded,
          overallTotalShards: progressState.overallTotalShards,
          downloadedBytes: progressState.downloadedBytes,
          cachedBytes: progressState.cachedBytes,
          totalBytes: progressState.totalBytes,
          failoverCount: stats.failoverCount,
        })),
        validate: async (bytes) => {
          if (bytes.byteLength !== shard.bytes) {
            return {
              ok: false,
              reason: "size_mismatch",
              message: `${stageLabel} shard ${shard.index} size mismatch: expected ${shard.bytes}, got ${bytes.byteLength}`,
            };
          }
          const actualSha = await sha256HexBytes(bytes);
          if (actualSha !== expectedSha) {
            return {
              ok: false,
              reason: "sha256_mismatch",
              message: `${stageLabel} shard ${shard.index} SHA-256 mismatch: expected ${expectedSha}, got ${actualSha}`,
            };
          }
          return { ok: true, value: bytes };
        },
      });
      shardBytes = fetched.bytes;
      sourceLabel = fetched.endpoint.label;
      stats.sha256VerifiedShards += 1;
      if (fetched.endpoint.id === "primary") {
        stats.primaryShardHits += 1;
      } else {
        stats.mirrorShardHits += 1;
      }
      if (isSharedCodec) {
        stats.codecShardsNetwork += 1;
        stats.codecBytesRedownloaded += shard.bytes;
        trackSourceHit(stats.codecSources, fetched.endpoint.id);
      } else {
        stats.modelShardsNetwork += 1;
        stats.modelBytesNetwork += shard.bytes;
        trackSourceHit(stats.modelSources, fetched.endpoint.id);
      }
      await store.put(cacheKey, shardBytes);
    }

    // Pass exactly one shard buffer into WASM, then release the JS reference immediately.
    const prog = pushShardFn(shard.index, shardBytes);
    shardBytes = null;

    progressState.overallShardsLoaded += 1;
    if (fromCache) {
      progressState.cachedBytes += shard.bytes;
    } else {
      progressState.downloadedBytes += shard.bytes;
    }

    const mem = Math.max(
      typeof prog.wasmMemoryBytes === "number" ? prog.wasmMemoryBytes : 0,
      wasmMemoryBytesFn()
    );
    stats.peakWasmBytes = Math.max(stats.peakWasmBytes, mem);
    if (onProgress) {
      onProgress({
        stage: stageLabel,
        shardIndex: shard.index,
        shardsLoaded: prog.shards_loaded,
        totalShards: prog.total_shards,
        overallShardsLoaded: progressState.overallShardsLoaded,
        overallTotalShards: progressState.overallTotalShards,
        downloadedBytes: progressState.downloadedBytes,
        cachedBytes: progressState.cachedBytes,
        totalBytes: progressState.totalBytes,
        codecShardsCached: stats.sharedCodecCacheHits,
        codecShardsNetwork: stats.codecShardsNetwork,
        codecBytesRedownloaded: stats.codecBytesRedownloaded,
        modelShardsCached: stats.modelShardsCached,
        modelShardsNetwork: stats.modelShardsNetwork,
        fromCache,
        source: sourceLabel,
        failoverCount: stats.failoverCount,
        wasmMemoryBytes: mem,
      });
    }
  }
}

function resolveSourceFromCounts(totalShards, cacheMisses, primaryHits, mirrorHits) {
  if (totalShards > 0 && cacheMisses === 0) {
    return "Browser Cache";
  }
  if (mirrorHits > 0 && primaryHits === 0) {
    return "Mirror (HF)";
  }
  if (primaryHits > 0 && mirrorHits === 0) {
    return "Primary (R2)";
  }
  if (primaryHits > 0 && mirrorHits > 0) {
    return "Primary (R2) + Mirror (HF)";
  }
  return "Primary (R2)";
}

function resolveShardSourceLabel(stats, totalShards) {
  return resolveSourceFromCounts(
    totalShards,
    stats.cacheMisses,
    stats.primaryShardHits,
    stats.mirrorShardHits
  );
}

async function resolveLmManifest(endpoints, modelId, explicitLmSubPath, timeoutMs, stats, signal = null) {
  const expectedKind = expectedPackageKindForModel(modelId);
  const candidates = explicitLmSubPath
    ? [ensureTrailingSlash(explicitLmSubPath.replace(/^\/+/, ""))]
    : modelId === "qwen3-tts-0.6b"
      ? ["qwen3-tts-0.6b/lm/", "lm/"]
      : ["lm/"];

  let lastErr = null;
  for (let i = 0; i < candidates.length; i += 1) {
    const lmPrefix = candidates[i];
    const snap = {
      failoverCount: stats.failoverCount,
      manifestFailovers: stats.manifestFailovers,
      shardFailovers: stats.shardFailovers,
      sha256Failures: stats.sha256Failures,
      evLen: stats.failoverEvents.length,
    };
    try {
      const res = await fetchJsonWithFailover(endpoints, `${lmPrefix}manifest.json`, {
        fetchTimeoutMs: timeoutMs,
        kind: "manifest",
        stats,
        signal,
        validateJson: (m) => validatePackageManifest(m, "lm", false, expectedKind),
      });
      return { lmPrefix, res };
    } catch (err) {
      lastErr = err;
      const isNotFound = err instanceof Error && /HTTP 404\b/.test(err.message);
      const isKindMismatch = err instanceof Error && /package_kind mismatch/.test(err.message);
      if (i < candidates.length - 1 && (isNotFound || isKindMismatch)) {
        stats.failoverCount = snap.failoverCount;
        stats.manifestFailovers = snap.manifestFailovers;
        stats.shardFailovers = snap.shardFailovers;
        stats.sha256Failures = snap.sha256Failures;
        stats.failoverEvents.length = snap.evLen;
        continue;
      }
      throw err;
    }
  }
  throw lastErr || new Error(`Failed loading LM manifest for ${modelId}`);
}

function validateGsvManifest(manifest) {
  const baseErr = validatePackageManifest(manifest, "gpt-sovits-v2proplus", false, "gpt-sovits-v2proplus");
  if (baseErr) {
    return baseErr;
  }
  if (manifest.schema_version !== 2) {
    return `GPT-SoVITS manifest schema_version mismatch: expected 2, got ${manifest.schema_version}`;
  }
  if (!Array.isArray(manifest.stages) || manifest.stages.length === 0) {
    return "GPT-SoVITS manifest is missing staged shard groups";
  }
  const stageSet = new Set(manifest.stages.map((s) => s.stage));
  for (const req of GSV_REQUIRED_STAGES) {
    if (!stageSet.has(req)) {
      return `GPT-SoVITS manifest missing required stage: ${req}`;
    }
  }
  return null;
}

async function resolveGsvManifest(endpoints, explicitSubPath, timeoutMs, stats, signal = null) {
  const candidates = explicitSubPath
    ? [ensureTrailingSlash(explicitSubPath.replace(/^\/+/, ""))]
    : ["gpt-sovits-v2proplus/", ""];

  let lastErr = null;
  for (let i = 0; i < candidates.length; i += 1) {
    const prefix = candidates[i];
    const snap = {
      failoverCount: stats.failoverCount,
      manifestFailovers: stats.manifestFailovers,
      shardFailovers: stats.shardFailovers,
      sha256Failures: stats.sha256Failures,
      evLen: stats.failoverEvents.length,
    };
    try {
      const res = await fetchJsonWithFailover(endpoints, `${prefix}manifest.json`, {
        fetchTimeoutMs: timeoutMs,
        kind: "manifest",
        stats,
        signal,
        validateJson: validateGsvManifest,
      });
      return { gsvPrefix: prefix, res };
    } catch (err) {
      lastErr = err;
      const isNotFound = err instanceof Error && /HTTP 404\b/.test(err.message);
      const isKindMismatch = err instanceof Error && /package_kind mismatch/.test(err.message);
      if (i < candidates.length - 1 && (isNotFound || isKindMismatch)) {
        stats.failoverCount = snap.failoverCount;
        stats.manifestFailovers = snap.manifestFailovers;
        stats.shardFailovers = snap.shardFailovers;
        stats.sha256Failures = snap.sha256Failures;
        stats.failoverEvents.length = snap.evLen;
        continue;
      }
      throw err;
    }
  }
  throw lastErr || new Error("Failed loading GPT-SoVITS v2ProPlus manifest");
}

async function loadGsvBundle({
  engine,
  runtimeInfo,
  endpoints,
  lmSubPath,
  store,
  wasmModule,
  stats,
  timeoutMs,
  onProgress,
  tStart,
  signal = null,
}) {
  if (typeof engine.configure_gptsovits !== "function") {
    throw new Error("WASM build does not expose configure_gptsovits");
  }
  const { gsvPrefix, res: gsvManifestRes } = await resolveGsvManifest(
    endpoints,
    lmSubPath,
    timeoutMs,
    stats,
    signal
  );
  const gsvManifestText = gsvManifestRes.text;
  const gsvManifest = gsvManifestRes.json;
  const gsvConfigRes = await fetchJsonWithFailover(endpoints, `${gsvPrefix}config.json`, {
    fetchTimeoutMs: timeoutMs,
    kind: "config",
    stats,
    signal,
  });
  const manifestSource =
    gsvManifestRes.endpoint.id === "mirror" || gsvConfigRes.endpoint.id === "mirror"
      ? "Mirror (HF)"
      : "Primary (R2)";

  const cfgReady = engine.configure_gptsovits(gsvManifestText, gsvConfigRes.text);
  stats.peakWasmBytes = Math.max(stats.peakWasmBytes, cfgReady.wasmMemoryBytes || 0);

  const shards = gsvManifest.shards;
  const modelBytesTotal = shards.reduce((sum, s) => sum + s.bytes, 0);
  const progressState = {
    overallShardsLoaded: 0,
    overallTotalShards: shards.length,
    downloadedBytes: 0,
    cachedBytes: 0,
    totalBytes: modelBytesTotal,
  };

  // Pre-fetch, SHA-256 verify, and cache every shard one at a time WITHOUT keeping
  // all stages resident in WASM linear memory (each stage loads on demand during synthesis).
  for (let i = 0; i < shards.length; i += 1) {
    throwIfAborted(signal);
    const shard = shards[i];
    const expectedSha = shard.sha256.toLowerCase();
    const cacheKey = deriveLmShardCacheKey(gsvManifest, shard);
    let shardBytes = await store.get(cacheKey);
    let fromCache = false;
    let sourceLabel = "Browser Cache";

    if (shardBytes && shardBytes.byteLength === shard.bytes) {
      const cachedSha = await sha256HexBytes(shardBytes);
      if (cachedSha === expectedSha) {
        fromCache = true;
        stats.cacheHits += 1;
        stats.sha256VerifiedShards += 1;
        stats.modelShardsCached += 1;
        stats.modelBytesCached += shard.bytes;
      } else {
        shardBytes = null;
      }
    } else {
      shardBytes = null;
    }

    if (!fromCache) {
      stats.cacheMisses += 1;
      const relPath = `${gsvPrefix}${shard.path}`;
      const fetched = await fetchWithFailover({
        endpoints,
        relPath,
        timeoutMs,
        kind: "shard",
        stats,
        signal,
        onBytes: makeInflightReporter(onProgress, () => ({
          stage: "lm",
          shardStage: shard.stage || "lm",
          shardIndex: shard.index,
          overallShardsLoaded: progressState.overallShardsLoaded,
          overallTotalShards: progressState.overallTotalShards,
          downloadedBytes: progressState.downloadedBytes,
          cachedBytes: progressState.cachedBytes,
          totalBytes: progressState.totalBytes,
          failoverCount: stats.failoverCount,
        })),
        validate: async (bytes) => {
          if (bytes.byteLength !== shard.bytes) {
            return {
              ok: false,
              reason: "size_mismatch",
              message: `gptsovits shard ${shard.index} size mismatch: expected ${shard.bytes}, got ${bytes.byteLength}`,
            };
          }
          const actualSha = await sha256HexBytes(bytes);
          if (actualSha !== expectedSha) {
            return {
              ok: false,
              reason: "sha256_mismatch",
              message: `gptsovits shard ${shard.index} SHA-256 mismatch: expected ${expectedSha}, got ${actualSha}`,
            };
          }
          return { ok: true, value: bytes };
        },
      });
      shardBytes = fetched.bytes;
      sourceLabel = fetched.endpoint.label;
      stats.sha256VerifiedShards += 1;
      if (fetched.endpoint.id === "primary") {
        stats.primaryShardHits += 1;
      } else {
        stats.mirrorShardHits += 1;
      }
      stats.modelShardsNetwork += 1;
      stats.modelBytesNetwork += shard.bytes;
      trackSourceHit(stats.modelSources, fetched.endpoint.id);
      await store.put(cacheKey, shardBytes);
    }
    // Release JS reference immediately; synthesis reads each stage from cache sequentially.
    shardBytes = null;

    progressState.overallShardsLoaded += 1;
    if (fromCache) {
      progressState.cachedBytes += shard.bytes;
    } else {
      progressState.downloadedBytes += shard.bytes;
    }
    const mem = wasmModule.wasm_memory_bytes();
    stats.peakWasmBytes = Math.max(stats.peakWasmBytes, mem);
    if (onProgress) {
      onProgress({
        stage: "lm",
        shardStage: shard.stage || "lm",
        shardIndex: shard.index,
        shardsLoaded: progressState.overallShardsLoaded,
        totalShards: shards.length,
        overallShardsLoaded: progressState.overallShardsLoaded,
        overallTotalShards: progressState.overallTotalShards,
        downloadedBytes: progressState.downloadedBytes,
        cachedBytes: progressState.cachedBytes,
        totalBytes: modelBytesTotal,
        codecShardsCached: 0,
        codecShardsNetwork: 0,
        codecBytesRedownloaded: 0,
        modelShardsCached: stats.modelShardsCached,
        modelShardsNetwork: stats.modelShardsNetwork,
        fromCache,
        source: sourceLabel,
        failoverCount: stats.failoverCount,
        wasmMemoryBytes: mem,
      });
    }
  }

  const loadMs = Math.round((nowMs() - tStart) * 100) / 100;
  const totalShards = stats.cacheHits + stats.cacheMisses;
  const cacheHit = totalShards > 0 && stats.cacheMisses === 0;
  const activeSource = resolveShardSourceLabel(stats, totalShards);
  const sampleRate = (gsvConfigRes.json && gsvConfigRes.json.native_sample_rate_hz) || 32_000;

  return {
    engine,
    runtimeInfo,
    manifestSummary: {
      modelId: "gpt-sovits-v2proplus",
      packageKind: "gpt-sovits-v2proplus",
      dtype: gsvManifest.dtype || "q4",
      totalBytes: modelBytesTotal,
      totalShards: shards.length,
      codecShards: 0,
      lmShards: shards.length,
      codecBytesTotal: 0,
      modelBytesTotal,
      codecId: "sovits-v2proplus-32khz",
      sharedCodecSha256: SHARED_CODEC_12HZ_SHA256,
      sampleRate,
      stagedExecution: true,
      stages: gsvManifest.stages,
    },
    loadStats: {
      modelId: "gpt-sovits-v2proplus",
      backend: runtimeInfo.backend,
      requestedBackend: runtimeInfo.requestedBackend,
      fallbackReason: runtimeInfo.fallbackReason || null,
      adapterInfo: runtimeInfo.adapterInfo || null,
      loadMs,
      cacheHit,
      cacheHits: stats.cacheHits,
      cacheMisses: stats.cacheMisses,
      sharedCodecHits: 0,
      sharedCodecCacheHits: 0,
      sharedCodecTotal: 0,
      codecId: "sovits-v2proplus-32khz",
      codecShardsTotal: 0,
      codecShardsCached: 0,
      codecShardsNetwork: 0,
      codecBytesTotal: 0,
      codecBytesCached: 0,
      codecBytesRedownloaded: 0,
      codecSource: "Integrated (32 kHz)",
      modelShardsTotal: shards.length,
      modelShardsCached: stats.modelShardsCached,
      modelShardsNetwork: stats.modelShardsNetwork,
      modelBytesTotal,
      modelBytesCached: stats.modelBytesCached,
      modelBytesNetwork: stats.modelBytesNetwork,
      totalShards,
      storageBackend: stats.storageBackend,
      peakWasmBytes: stats.peakWasmBytes,
      codecMaxTensorBufferBytes: 0,
      lmMaxTensorBufferBytes: gsvManifest.max_tensor_buffer_bytes || 0,
      lmHostEmbeddingBytes: 0,
      sampleRate,
      stagedExecution: true,
      stages: gsvManifest.stages,
      shardSource: activeSource,
      activeSource,
      manifestSource,
      primaryShardHits: stats.primaryShardHits,
      mirrorShardHits: stats.mirrorShardHits,
      failoverCount: stats.failoverCount,
      manifestFailovers: stats.manifestFailovers,
      shardFailovers: stats.shardFailovers,
      sha256VerifiedShards: stats.sha256VerifiedShards,
      sha256Failures: stats.sha256Failures,
      failoverEvents: stats.failoverEvents,
      configuredEndpoints: endpoints.map((e) => ({ id: e.id, label: e.label, url: e.url })),
      fetchTimeoutMs: timeoutMs,
    },
    _gsvCtx: {
      endpoints,
      gsvPrefix,
      manifest: gsvManifest,
      store,
      timeoutMs,
      wasmModule,
    },
  };
}

/**
 * On Firefox, `auto` picks the WASM CPU backend instead of WebGPU. M5-TTS-50M Q4 on one host:
 * Firefox WebGPU took 128 s for 6.6 s of English and 138 s for 6.8 s of Korean (RTF 19.5x and 20.3x),
 * nearly all of it in the LM loop. Firefox CPU took 18 s for 3.6 s of Korean (RTF 5.0x) while the host
 * was busy with other work, in line with Chromium CPU (RTF 2.9-4.7x). The two backends were measured
 * in separate sessions. An explicit `webgpu` request is still honoured. Firefox for iOS ("FxiOS")
 * runs on WebKit and is not matched.
 */
export function autoBackendPrefersCpu(userAgent) {
  return /\bFirefox\/\d/.test(String(userAgent || ""));
}

async function resolveEffectiveBackend(requestedBackend, probeTimeoutMs = 2500) {
  const norm = String(requestedBackend || "auto").trim().toLowerCase();
  if (norm !== "auto") {
    return { effectiveBackend: requestedBackend, requestedBackend: norm, fallbackReason: null };
  }
  if (autoBackendPrefersCpu(globalThis.navigator && globalThis.navigator.userAgent)) {
    return {
      effectiveBackend: "cpu",
      requestedBackend: "auto",
      fallbackReason: "firefox_webgpu_slower_than_cpu",
    };
  }
  const gpu = globalThis.navigator && globalThis.navigator.gpu;
  if (!gpu || typeof gpu.requestAdapter !== "function") {
    return {
      effectiveBackend: "cpu",
      requestedBackend: "auto",
      fallbackReason: "webgpu_unavailable",
    };
  }
  let timer = null;
  try {
    const adapter = await Promise.race([
      Promise.resolve().then(() => gpu.requestAdapter()),
      new Promise((resolve) => {
        timer = setTimeout(() => resolve("__GPU_TIMEOUT__"), probeTimeoutMs);
      }),
    ]);
    if (adapter === "__GPU_TIMEOUT__") {
      return {
        effectiveBackend: "cpu",
        requestedBackend: "auto",
        fallbackReason: `webgpu_adapter_timeout_${probeTimeoutMs}ms`,
      };
    }
    if (!adapter) {
      return {
        effectiveBackend: "cpu",
        requestedBackend: "auto",
        fallbackReason: "webgpu_adapter_null",
      };
    }
    return { effectiveBackend: "auto", requestedBackend: "auto", fallbackReason: null };
  } catch (err) {
    return {
      effectiveBackend: "cpu",
      requestedBackend: "auto",
      fallbackReason: `webgpu_adapter_error: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    if (timer !== null) {
      clearTimeout(timer);
    }
  }
}

export async function loadVoiceCloneBundle(opts) {
  const {
    wasmModule,
    backend = "auto",
    storage = "auto",
    clearCache = false,
    onProgress = null,
    cacheStore = null,
    previousLoaded = null,
    gpuProbeTimeoutMs = 2500,
    signal = null,
  } = opts;

  const modelId = normalizeModelId(opts.modelId);
  const codecPrefix = ensureTrailingSlash(String(opts.codecSubPath || "codec/").replace(/^\/+/, ""));
  const endpoints = normalizeModelEndpoints(opts);
  const timeoutMs = normalizeTimeoutMs(opts.fetchTimeoutMs);
  if (previousLoaded) {
    unloadLoadedBundle(previousLoaded);
  }
  if (clearCache) {
    if (cacheStore && typeof cacheStore.clear === "function") {
      await cacheStore.clear();
    } else {
      await clearVoiceCloneCache(storage);
    }
  }
  const store = cacheStore || (await createShardCacheStore(storage));
  const tStart = nowMs();

  if (onProgress) {
    onProgress({ stage: "init", backend, modelId });
  }
  const probe = await resolveEffectiveBackend(backend, gpuProbeTimeoutMs);
  throwIfAborted(signal);
  const engine = await wasmModule.WasmVoiceEngine.create(probe.effectiveBackend);
  try {
    return await loadIntoEngine({
      ...opts,
      engine,
      probe,
      store,
      modelId,
      codecPrefix,
      endpoints,
      timeoutMs,
      onProgress,
      signal,
      tStart,
    });
  } catch (err) {
    // A failed or cancelled load must not leave a half-filled engine in WASM memory.
    try {
      unloadLoadedBundle({ engine });
    } catch (_unloadErr) {
      // The original failure matters more; a trapped WASM instance cannot be freed anyway.
    }
    throw err;
  }
}

async function loadIntoEngine(opts) {
  const {
    wasmModule,
    engine,
    probe,
    store,
    modelId,
    codecPrefix,
    endpoints,
    timeoutMs,
    onProgress,
    signal,
    tStart,
  } = opts;
  const rawRuntimeInfo = engine.runtime_info();
  const runtimeInfo = probe.fallbackReason
    ? {
        ...rawRuntimeInfo,
        requestedBackend: probe.requestedBackend,
        fallbackReason: rawRuntimeInfo.fallbackReason || probe.fallbackReason,
      }
    : rawRuntimeInfo;

  const stats = {
    cacheHits: 0,
    cacheMisses: 0,
    sharedCodecCacheHits: 0,
    codecShardsNetwork: 0,
    codecBytesCached: 0,
    codecBytesRedownloaded: 0,
    codecSources: { primary: 0, mirror: 0 },
    modelShardsCached: 0,
    modelShardsNetwork: 0,
    modelBytesCached: 0,
    modelBytesNetwork: 0,
    modelSources: { primary: 0, mirror: 0 },
    primaryShardHits: 0,
    mirrorShardHits: 0,
    failoverCount: 0,
    manifestFailovers: 0,
    shardFailovers: 0,
    sha256VerifiedShards: 0,
    sha256Failures: 0,
    failoverEvents: [],
    peakWasmBytes: wasmModule.wasm_memory_bytes(),
    storageBackend: store.kind,
  };

  if (modelId === "gpt-sovits-v2proplus") {
    return loadGsvBundle({
      engine,
      runtimeInfo,
      endpoints,
      lmSubPath: opts.lmSubPath,
      store,
      wasmModule,
      stats,
      timeoutMs,
      onProgress,
      tStart,
      signal,
    });
  }

  // Fetch manifests via failover first so progress totals stay exact without duplicate pre-fetches.
  const codecManifestRes = await fetchJsonWithFailover(endpoints, `${codecPrefix}manifest.json`, {
    fetchTimeoutMs: timeoutMs,
    kind: "manifest",
    stats,
    signal,
    validateJson: (m) => validatePackageManifest(m, "codec", true),
  });
  const codecManifestText = codecManifestRes.text;
  const codecManifest = codecManifestRes.json;

  const { lmPrefix, res: lmManifestRes } = await resolveLmManifest(
    endpoints,
    modelId,
    opts.lmSubPath,
    timeoutMs,
    stats,
    signal
  );
  const lmManifestText = lmManifestRes.text;
  const lmManifest = lmManifestRes.json;

  const manifestSource =
    codecManifestRes.endpoint.id === "mirror" || lmManifestRes.endpoint.id === "mirror"
      ? "Mirror (HF)"
      : "Primary (R2)";

  const codecShards = codecManifest.shards;
  const lmShards = lmManifest.shards;
  const codecBytesTotal = codecShards.reduce((sum, s) => sum + s.bytes, 0);
  const modelBytesTotal = lmShards.reduce((sum, s) => sum + s.bytes, 0);
  const totalBytes = codecBytesTotal + modelBytesTotal;
  const overallTotalShards = codecShards.length + lmShards.length;
  const progressState = {
    overallShardsLoaded: 0,
    overallTotalShards,
    downloadedBytes: 0,
    cachedBytes: 0,
    totalBytes,
  };

  // Load shared 12Hz codec first (one shard at a time), then release its accumulator.
  engine.begin_codec_load(codecManifestText);
  await streamPackageShards({
    endpoints,
    pkgSubPath: codecPrefix,
    manifest: codecManifest,
    store,
    keyForShard: deriveCodecShardCacheKey,
    isSharedCodec: true,
    pushShardFn: (idx, bytes) => engine.push_codec_shard(idx, bytes),
    wasmMemoryBytesFn: () => wasmModule.wasm_memory_bytes(),
    stats,
    timeoutMs,
    onProgress,
    stageLabel: "codec",
    progressState,
    signal,
  });
  const codecReady = engine.finish_codec_load();
  stats.peakWasmBytes = Math.max(stats.peakWasmBytes, codecReady.wasmMemoryBytes || 0);

  // Load model-specific LM companion metadata via failover, then stream LM shards one at a time.
  const tokenizerFetch = fetchWithFailover({
    endpoints,
    relPath: `${lmPrefix}tokenizer/tokenizer.json`,
    timeoutMs,
    kind: "config",
    stats,
    signal,
    validate: async (bytes) => {
      try {
        JSON.parse(new TextDecoder().decode(bytes));
      } catch (err) {
        return {
          ok: false,
          reason: "invalid_json",
          message: `Invalid tokenizer JSON: ${err instanceof Error ? err.message : String(err)}`,
        };
      }
      return { ok: true, value: bytes };
    },
  });

  if (modelId === "qwen3-tts-0.6b") {
    if (typeof engine.begin_qwen3_lm_load !== "function") {
      throw new Error("WASM build does not expose begin_qwen3_lm_load");
    }
    const [lmConfigRes, tokenizerRes] = await Promise.all([
      fetchJsonWithFailover(endpoints, `${lmPrefix}config.json`, {
        fetchTimeoutMs: timeoutMs,
        kind: "config",
        stats,
        signal,
      }),
      tokenizerFetch,
    ]);
    let tokenizerBytes = tokenizerRes.bytes;
    engine.begin_qwen3_lm_load(lmManifestText, lmConfigRes.text, tokenizerBytes);
    tokenizerBytes = null;
  } else {
    const [lmConfigRes, lmCondRes, tokenizerRes] = await Promise.all([
      fetchJsonWithFailover(endpoints, `${lmPrefix}config.json`, {
        fetchTimeoutMs: timeoutMs,
        kind: "config",
        stats,
        signal,
      }),
      fetchJsonWithFailover(endpoints, `${lmPrefix}conditioning.json`, {
        fetchTimeoutMs: timeoutMs,
        kind: "config",
        stats,
        signal,
      }),
      tokenizerFetch,
    ]);
    let tokenizerBytes = tokenizerRes.bytes;
    engine.begin_lm_load(lmManifestText, lmConfigRes.text, lmCondRes.text, tokenizerBytes);
    tokenizerBytes = null;
  }

  await streamPackageShards({
    endpoints,
    pkgSubPath: lmPrefix,
    manifest: lmManifest,
    store,
    keyForShard: deriveLmShardCacheKey,
    isSharedCodec: false,
    pushShardFn: (idx, bytes) => engine.push_lm_shard(idx, bytes),
    wasmMemoryBytesFn: () => wasmModule.wasm_memory_bytes(),
    stats,
    timeoutMs,
    onProgress,
    stageLabel: "lm",
    progressState,
    signal,
  });
  const lmReady = engine.finish_lm_load();
  stats.peakWasmBytes = Math.max(stats.peakWasmBytes, lmReady.wasmMemoryBytes || 0);

  const loadMs = Math.round((nowMs() - tStart) * 100) / 100;
  const totalShards = stats.cacheHits + stats.cacheMisses;
  const codecShardsTotal = codecShards.length;
  const modelShardsTotal = lmShards.length;
  const cacheHit = totalShards > 0 && stats.cacheMisses === 0;
  const activeSource = resolveShardSourceLabel(stats, totalShards);
  const codecSource = resolveSourceFromCounts(
    codecShardsTotal,
    stats.codecShardsNetwork,
    stats.codecSources.primary,
    stats.codecSources.mirror
  );
  const codecId =
    (codecManifest.shared_codec_12hz && codecManifest.shared_codec_12hz.codec_id) ||
    SHARED_CODEC_12HZ_ID;

  const manifestSummary = {
    modelId,
    packageKind: lmManifest.package_kind || expectedPackageKindForModel(modelId),
    dtype: lmManifest.dtype || "q4",
    totalBytes,
    totalShards: overallTotalShards,
    codecShards: codecShardsTotal,
    lmShards: modelShardsTotal,
    codecBytesTotal,
    modelBytesTotal,
    codecId,
    sharedCodecSha256: SHARED_CODEC_12HZ_SHA256,
  };

  return {
    engine,
    runtimeInfo,
    manifestSummary,
    loadStats: {
      modelId,
      backend: runtimeInfo.backend,
      requestedBackend: runtimeInfo.requestedBackend,
      fallbackReason: runtimeInfo.fallbackReason || null,
      adapterInfo: runtimeInfo.adapterInfo || null,
      loadMs,
      cacheHit,
      cacheHits: stats.cacheHits,
      cacheMisses: stats.cacheMisses,
      sharedCodecHits: stats.sharedCodecCacheHits,
      sharedCodecCacheHits: stats.sharedCodecCacheHits,
      sharedCodecTotal: codecShardsTotal,
      codecId,
      codecShardsTotal,
      codecShardsCached: stats.sharedCodecCacheHits,
      codecShardsNetwork: stats.codecShardsNetwork,
      codecBytesTotal,
      codecBytesCached: stats.codecBytesCached,
      codecBytesRedownloaded: stats.codecBytesRedownloaded,
      codecSource,
      modelShardsTotal,
      modelShardsCached: stats.modelShardsCached,
      modelShardsNetwork: stats.modelShardsNetwork,
      modelBytesTotal,
      modelBytesCached: stats.modelBytesCached,
      modelBytesNetwork: stats.modelBytesNetwork,
      totalShards,
      storageBackend: stats.storageBackend,
      peakWasmBytes: stats.peakWasmBytes,
      codecMaxTensorBufferBytes: codecReady.maxTensorBufferBytes || 0,
      lmMaxTensorBufferBytes: lmReady.maxTensorBufferBytes || 0,
      lmHostEmbeddingBytes: lmReady.hostEmbeddingBytes || 0,
      shardSource: activeSource,
      activeSource,
      manifestSource,
      primaryShardHits: stats.primaryShardHits,
      mirrorShardHits: stats.mirrorShardHits,
      failoverCount: stats.failoverCount,
      manifestFailovers: stats.manifestFailovers,
      shardFailovers: stats.shardFailovers,
      sha256VerifiedShards: stats.sha256VerifiedShards,
      sha256Failures: stats.sha256Failures,
      failoverEvents: stats.failoverEvents,
      configuredEndpoints: endpoints.map((e) => ({ id: e.id, label: e.label, url: e.url })),
      fetchTimeoutMs: timeoutMs,
    },
  };
}

export function requestEngineCancel(loaded) {
  if (loaded && loaded.engine && typeof loaded.engine.request_cancel === "function") {
    loaded.engine.request_cancel();
  }
}

export function isSynthesisCancelled(err) {
  if (!err) {
    return false;
  }
  if (err.name === "AbortError") {
    return true;
  }
  const msg = typeof err === "string" ? err : String(err.message || err);
  return msg.includes("SYNTHESIS_CANCELLED");
}

async function synthesizeGsvStagedWithTelemetry(loaded, params) {
  const {
    refWavBytes,
    refText,
    targetText,
    options = {},
    onProgress = null,
    signal = null,
    shouldCancel = null,
  } = params;
  const { engine, _gsvCtx: ctx } = loaded;
  const { endpoints, gsvPrefix, manifest, store, timeoutMs, wasmModule } = ctx;
  const optionsJson = JSON.stringify(options);
  const maxFrames = typeof options.maxFrames === "number" ? options.maxFrames : 300;
  const cancelFn =
    signal || typeof shouldCancel === "function"
      ? () => Boolean((signal && signal.aborted) || (shouldCancel && shouldCancel()))
      : null;
  const checkCancel = () => {
    if (cancelFn && cancelFn()) {
      requestEngineCancel(loaded);
      const err = new Error("SYNTHESIS_CANCELLED: synthesis cancelled");
      err.name = "AbortError";
      throw err;
    }
  };
  const onAbort = () => requestEngineCancel(loaded);
  if (signal && typeof signal.addEventListener === "function") {
    if (signal.aborted) {
      requestEngineCancel(loaded);
    } else {
      signal.addEventListener("abort", onAbort, { once: true });
    }
  }

  let peakWasmBytes = loaded.loadStats.peakWasmBytes || 0;
  const stageLoadMs = {};

  async function streamGsvStage(stageId) {
    const info = manifest.stages.find((s) => s.stage === stageId);
    if (!info) {
      throw new Error(`GPT-SoVITS manifest missing stage ${stageId}`);
    }
    const tStage0 = nowMs();
    engine.gsv_begin_stage(stageId);
    for (const shardIndex of info.shard_indices) {
      checkCancel();
      const shard = manifest.shards[shardIndex];
      const expectedSha = shard.sha256.toLowerCase();
      const cacheKey = deriveLmShardCacheKey(manifest, shard);
      let shardBytes = await store.get(cacheKey);
      let valid = false;
      if (shardBytes && shardBytes.byteLength === shard.bytes) {
        const cachedSha = await sha256HexBytes(shardBytes);
        valid = cachedSha === expectedSha;
      }
      if (!valid) {
        shardBytes = null;
        const fetched = await fetchWithFailover({
          endpoints,
          relPath: `${gsvPrefix}${shard.path}`,
          timeoutMs,
          kind: "shard",
          stats: null,
          validate: async (bytes) => {
            if (bytes.byteLength !== shard.bytes) {
              return {
                ok: false,
                reason: "size_mismatch",
                message: `gptsovits stage ${stageId} shard ${shardIndex} size mismatch`,
              };
            }
            const actualSha = await sha256HexBytes(bytes);
            if (actualSha !== expectedSha) {
              return {
                ok: false,
                reason: "sha256_mismatch",
                message: `gptsovits stage ${stageId} shard ${shardIndex} SHA-256 mismatch`,
              };
            }
            return { ok: true, value: bytes };
          },
        });
        shardBytes = fetched.bytes;
        await store.put(cacheKey, shardBytes);
      }
      const prog = engine.gsv_push_stage_shard(shardIndex, shardBytes);
      shardBytes = null;
      const mem = Math.max(
        typeof prog.wasmMemoryBytes === "number" ? prog.wasmMemoryBytes : 0,
        wasmModule.wasm_memory_bytes()
      );
      peakWasmBytes = Math.max(peakWasmBytes, mem);
    }
    stageLoadMs[stageId] = Math.round((nowMs() - tStage0) * 100) / 100;
  }

  let out;
  let hubertMs = null;
  try {
    checkCancel();
    engine.gsv_prepare_synthesis(refWavBytes, refText, targetText, optionsJson);

    if (onProgress) {
      onProgress({
        stage: "encoding",
        subStage: "cnhubert",
        framesGenerated: 0,
        maxFrames,
        wasmMemoryBytes: wasmModule.wasm_memory_bytes(),
      });
    }
    await streamGsvStage("cnhubert");
    checkCancel();
    const s2a = await engine.gsv_run_stage2_hubert();
    hubertMs = typeof s2a.hubertMs === "number" ? s2a.hubertMs : null;
    peakWasmBytes = Math.max(peakWasmBytes, s2a.wasmMemoryBytes || 0);

    if (onProgress) {
      onProgress({
        stage: "encoding",
        subStage: "eres2netv2",
        framesGenerated: 0,
        maxFrames,
        wasmMemoryBytes: wasmModule.wasm_memory_bytes(),
      });
    }
    await streamGsvStage("eres2netv2");
    checkCancel();
    const s2b = await engine.gsv_run_stage2_sv();
    peakWasmBytes = Math.max(peakWasmBytes, s2b.wasmMemoryBytes || 0);

    await streamGsvStage("t2s");
    checkCancel();
    const s3ProgressCb = onProgress
      ? (ev) => onProgress({ ...ev, subStage: "t2s" })
      : null;
    const s3 = await engine.gsv_run_stage3_t2s(s3ProgressCb, cancelFn);
    peakWasmBytes = Math.max(peakWasmBytes, s3.wasmMemoryBytes || 0);

    if (onProgress) {
      onProgress({
        stage: "decoding",
        subStage: "sovits",
        framesGenerated: s3.framesGenerated,
        maxFrames,
        eosHit: s3.eosHit,
        wasmMemoryBytes: wasmModule.wasm_memory_bytes(),
      });
    }
    await streamGsvStage("sovits");
    checkCancel();
    out = await engine.gsv_run_stage4_sovits();
  } catch (err) {
    if (typeof engine.gsv_abort_session === "function") {
      engine.gsv_abort_session();
    }
    throw err;
  } finally {
    if (signal && typeof signal.removeEventListener === "function") {
      signal.removeEventListener("abort", onAbort);
    }
  }

  const m = out.metrics;
  peakWasmBytes = Math.max(peakWasmBytes, m.peakWasmBytes || 0);
  const telemetry = {
    ...loaded.loadStats,
    model: m.model || "gpt-sovits-v2proplus",
    mode: m.mode ?? null,
    encodeMs: m.encodeMs,
    hubertMs,
    speakerEncoderMs: typeof m.speakerEncoderMs === "number" ? m.speakerEncoderMs : null,
    codecEncodeMs: typeof m.codecEncodeMs === "number" ? m.codecEncodeMs : null,
    lmMs: m.lmMs,
    decodeMs: m.decodeMs,
    totalInferMs: m.totalInferMs,
    rtf: m.rtf,
    audioDurationSec: m.audioDurationSec,
    frames: m.frames,
    framesGenerated: typeof m.framesGenerated === "number" ? m.framesGenerated : m.frames,
    refFrames: m.refFrames,
    eosHit: m.eosHit,
    silenceGuardTriggered: false,
    lmReadbacks: typeof m.lmReadbacks === "number" ? m.lmReadbacks : null,
    lmBatchFrames: typeof m.lmBatchFrames === "number" ? m.lmBatchFrames : null,
    greedy: Boolean(m.greedy),
    temperature: m.temperature,
    topK: m.topK,
    repetitionPenalty: typeof m.repetitionPenalty === "number" ? m.repetitionPenalty : null,
    seed: m.seed,
    maxFrames: m.maxFrames,
    sampleRate: m.sampleRate || 32_000,
    numSamples: m.numSamples,
    rmsDbfs: m.rmsDbfs,
    peakDbfs: m.peakDbfs,
    clippingSamples: m.clippingSamples,
    wavSha256: m.wavSha256,
    wasmMemoryBytes: m.wasmMemoryBytes,
    peakWasmBytes,
    maxTensorBufferBytes: Math.max(
      loaded.loadStats.lmMaxTensorBufferBytes || 0,
      m.maxTensorBufferBytes || 0
    ),
    hostEmbeddingBytes: 0,
    stagedExecution: true,
    stageLoadMs,
  };
  return { wavBytes: out.wavBytes, telemetry };
}

export async function synthesizeWithTelemetry(loaded, params) {
  if (loaded && loaded._gsvCtx) {
    return synthesizeGsvStagedWithTelemetry(loaded, params);
  }
  const {
    refWavBytes,
    refText,
    targetText,
    options = {},
    onProgress = null,
    signal = null,
    shouldCancel = null,
  } = params;
  const optionsJson = JSON.stringify(options);
  const cancelFn =
    signal || typeof shouldCancel === "function"
      ? () => Boolean((signal && signal.aborted) || (shouldCancel && shouldCancel()))
      : null;
  const onAbort = () => requestEngineCancel(loaded);
  if (signal && typeof signal.addEventListener === "function") {
    if (signal.aborted) {
      requestEngineCancel(loaded);
    } else {
      signal.addEventListener("abort", onAbort, { once: true });
    }
  }
  let out;
  try {
    if (
      typeof loaded.engine.synthesize_wav_with_callbacks === "function" &&
      (onProgress || cancelFn)
    ) {
      out = await loaded.engine.synthesize_wav_with_callbacks(
        refWavBytes,
        refText,
        targetText,
        optionsJson,
        onProgress || null,
        cancelFn
      );
    } else {
      out = await loaded.engine.synthesize_wav(
        refWavBytes,
        refText,
        targetText,
        optionsJson
      );
    }
  } finally {
    if (signal && typeof signal.removeEventListener === "function") {
      signal.removeEventListener("abort", onAbort);
    }
  }
  const m = out.metrics;
  const peakWasmBytes = Math.max(loaded.loadStats.peakWasmBytes, m.peakWasmBytes || 0);
  const framesGenerated =
    typeof m.framesGenerated === "number" ? m.framesGenerated : m.frames;
  const telemetry = {
    ...loaded.loadStats,
    model: m.model || loaded.loadStats.modelId || "m5-tts-50m",
    mode: m.mode ?? null,
    encodeMs: m.encodeMs,
    speakerEncoderMs: typeof m.speakerEncoderMs === "number" ? m.speakerEncoderMs : null,
    codecEncodeMs: typeof m.codecEncodeMs === "number" ? m.codecEncodeMs : null,
    lmMs: m.lmMs,
    decodeMs: m.decodeMs,
    totalInferMs: m.totalInferMs,
    rtf: m.rtf,
    audioDurationSec: m.audioDurationSec,
    frames: m.frames,
    framesGenerated,
    refFrames: m.refFrames,
    eosHit: m.eosHit,
    silenceGuardTriggered: m.silenceGuardTriggered,
    lmReadbacks: typeof m.lmReadbacks === "number" ? m.lmReadbacks : null,
    lmBatchFrames: typeof m.lmBatchFrames === "number" ? m.lmBatchFrames : null,
    greedy: Boolean(m.greedy),
    temperature: m.temperature,
    topK: m.topK,
    repetitionPenalty: typeof m.repetitionPenalty === "number" ? m.repetitionPenalty : null,
    seed: m.seed,
    maxFrames: m.maxFrames,
    sampleRate: m.sampleRate,
    numSamples: m.numSamples,
    rmsDbfs: m.rmsDbfs,
    peakDbfs: m.peakDbfs,
    clippingSamples: m.clippingSamples,
    wavSha256: m.wavSha256,
    wasmMemoryBytes: m.wasmMemoryBytes,
    peakWasmBytes,
    maxTensorBufferBytes: Math.max(
      loaded.loadStats.codecMaxTensorBufferBytes,
      loaded.loadStats.lmMaxTensorBufferBytes,
      m.maxTensorBufferBytes || 0
    ),
    hostEmbeddingBytes: m.hostEmbeddingBytes,
  };
  return { wavBytes: out.wavBytes, telemetry };
}
