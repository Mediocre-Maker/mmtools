// Zero-dependency Web Worker-friendly streaming shard loader and content-addressed
// deduplication cache (Cache API primary, IndexedDB fallback) for voice-wasm.

export const SHARED_CODEC_12HZ_SHA256 =
  "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258";

const CACHE_NAME = "voice-clone-shards-v2";
const IDB_NAME = "voice-clone-shards-v2";
const IDB_STORE = "shards";
const IDB_VERSION = 1;
const CACHE_ORIGIN_PREFIX = "https://voice-clone.local/";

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
  async put(key, bytes) {
    const db = await this.dbPromise;
    return new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      // Copy slice so caller's buffer can be released cleanly.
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

async function fetchTextNoStore(url) {
  const resp = await fetch(url, { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${url}`);
  }
  return resp.text();
}

async function fetchBytesNoStore(url) {
  const resp = await fetch(url, { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${url}`);
  }
  return new Uint8Array(await resp.arrayBuffer());
}

async function streamPackageShards({
  pkgBaseUrl,
  manifest,
  store,
  keyForShard,
  isSharedCodec,
  pushShardFn,
  wasmMemoryBytesFn,
  stats,
  onProgress,
  stageLabel,
}) {
  const base = pkgBaseUrl.endsWith("/") ? pkgBaseUrl : `${pkgBaseUrl}/`;
  for (const shard of manifest.shards) {
    const cacheKey = keyForShard(manifest, shard);
    let shardBytes = await store.get(cacheKey);
    let fromCache = false;
    if (shardBytes && shardBytes.byteLength === shard.bytes) {
      fromCache = true;
      stats.cacheHits += 1;
      if (isSharedCodec) {
        stats.sharedCodecCacheHits += 1;
      }
    } else {
      stats.cacheMisses += 1;
      const url = `${base}${shard.path}`;
      shardBytes = await fetchBytesNoStore(url);
      if (shardBytes.byteLength !== shard.bytes) {
        throw new Error(
          `${stageLabel} shard ${shard.index} size mismatch: expected ${shard.bytes}, got ${shardBytes.byteLength}`
        );
      }
      await store.put(cacheKey, shardBytes);
    }

    // Pass exactly one shard buffer into WASM, then release the JS reference immediately.
    const prog = pushShardFn(shard.index, shardBytes);
    shardBytes = null;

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
        fromCache,
        wasmMemoryBytes: mem,
      });
    }
  }
}

export async function loadVoiceCloneBundle(opts) {
  const {
    wasmModule,
    modelBaseUrl,
    backend = "auto",
    storage = "auto",
    clearCache = false,
    onProgress = null,
  } = opts;

  const base = modelBaseUrl.endsWith("/") ? modelBaseUrl : `${modelBaseUrl}/`;
  if (clearCache) {
    await clearVoiceCloneCache(storage);
  }
  const store = await createShardCacheStore(storage);
  const tStart = nowMs();

  if (onProgress) {
    onProgress({ stage: "init", backend });
  }
  const engine = await wasmModule.WasmVoiceEngine.create(backend);
  const runtimeInfo = engine.runtime_info();

  const stats = {
    cacheHits: 0,
    cacheMisses: 0,
    sharedCodecCacheHits: 0,
    peakWasmBytes: wasmModule.wasm_memory_bytes(),
    storageBackend: store.kind,
  };

  // Load shared 12Hz codec first (one shard at a time), then release its accumulator.
  const codecManifestText = await fetchTextNoStore(`${base}codec/manifest.json`);
  const codecManifest = JSON.parse(codecManifestText);
  engine.begin_codec_load(codecManifestText);
  await streamPackageShards({
    pkgBaseUrl: `${base}codec/`,
    manifest: codecManifest,
    store,
    keyForShard: deriveCodecShardCacheKey,
    isSharedCodec: true,
    pushShardFn: (idx, bytes) => engine.push_codec_shard(idx, bytes),
    wasmMemoryBytesFn: () => wasmModule.wasm_memory_bytes(),
    stats,
    onProgress,
    stageLabel: "codec",
  });
  const codecReady = engine.finish_codec_load();
  stats.peakWasmBytes = Math.max(stats.peakWasmBytes, codecReady.wasmMemoryBytes || 0);

  // Load M5-TTS LM next (one shard at a time), then release its accumulator.
  const lmManifestText = await fetchTextNoStore(`${base}lm/manifest.json`);
  const lmManifest = JSON.parse(lmManifestText);
  const lmConfigText = await fetchTextNoStore(`${base}lm/config.json`);
  const lmCondText = await fetchTextNoStore(`${base}lm/conditioning.json`);
  let tokenizerBytes = await fetchBytesNoStore(`${base}lm/tokenizer/tokenizer.json`);
  engine.begin_lm_load(lmManifestText, lmConfigText, lmCondText, tokenizerBytes);
  tokenizerBytes = null;

  await streamPackageShards({
    pkgBaseUrl: `${base}lm/`,
    manifest: lmManifest,
    store,
    keyForShard: deriveLmShardCacheKey,
    isSharedCodec: false,
    pushShardFn: (idx, bytes) => engine.push_lm_shard(idx, bytes),
    wasmMemoryBytesFn: () => wasmModule.wasm_memory_bytes(),
    stats,
    onProgress,
    stageLabel: "lm",
  });
  const lmReady = engine.finish_lm_load();
  stats.peakWasmBytes = Math.max(stats.peakWasmBytes, lmReady.wasmMemoryBytes || 0);

  const loadMs = Math.round((nowMs() - tStart) * 100) / 100;
  const totalShards = stats.cacheHits + stats.cacheMisses;
  const sharedCodecTotal = Array.isArray(codecManifest.shards)
    ? codecManifest.shards.length
    : 0;
  const cacheHit = totalShards > 0 && stats.cacheMisses === 0;

  return {
    engine,
    runtimeInfo,
    loadStats: {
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
      sharedCodecTotal,
      totalShards,
      storageBackend: stats.storageBackend,
      peakWasmBytes: stats.peakWasmBytes,
      codecMaxTensorBufferBytes: codecReady.maxTensorBufferBytes || 0,
      lmMaxTensorBufferBytes: lmReady.maxTensorBufferBytes || 0,
      lmHostEmbeddingBytes: lmReady.hostEmbeddingBytes || 0,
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

export async function synthesizeWithTelemetry(loaded, params) {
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
    backend: loaded.loadStats.backend,
    requestedBackend: loaded.loadStats.requestedBackend,
    fallbackReason: loaded.loadStats.fallbackReason,
    adapterInfo: loaded.loadStats.adapterInfo,
    loadMs: loaded.loadStats.loadMs,
    cacheHit: loaded.loadStats.cacheHit,
    cacheHits: loaded.loadStats.cacheHits,
    cacheMisses: loaded.loadStats.cacheMisses,
    sharedCodecHits: loaded.loadStats.sharedCodecHits,
    sharedCodecCacheHits: loaded.loadStats.sharedCodecCacheHits,
    sharedCodecTotal: loaded.loadStats.sharedCodecTotal,
    totalShards: loaded.loadStats.totalShards,
    storageBackend: loaded.loadStats.storageBackend,
    encodeMs: m.encodeMs,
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
