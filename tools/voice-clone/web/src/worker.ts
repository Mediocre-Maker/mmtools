import init, * as voiceWasm from "../../crates/voice-wasm/pkg/voice_wasm.js";
import {
  SHARED_CODEC_12HZ_SHA256,
  clearVoiceCloneCache,
  isSynthesisCancelled,
  loadVoiceCloneBundle,
  requestEngineCancel,
  synthesizeWithTelemetry,
  type LoadedBundleHandle,
} from "voice-clone-loader";
import type {
  ManifestSummary,
  SynthProgressEvent,
  WorkerRequest,
  WorkerResponse,
} from "./types.ts";

interface ManifestShard {
  index: number;
  bytes: number;
}

interface PackageManifestJson {
  dtype?: string;
  shards?: ManifestShard[];
}

let wasmInitialized = false;
let activeLoaded: LoadedBundleHandle | null = null;

function post(msg: WorkerResponse, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) {
    (self as DedicatedWorkerGlobalScope).postMessage(msg, transfer);
  } else {
    (self as DedicatedWorkerGlobalScope).postMessage(msg);
  }
}

async function ensureWasm(wasmUrl: string): Promise<void> {
  if (wasmInitialized) {
    return;
  }
  await init({ module_or_path: wasmUrl });
  wasmInitialized = true;
}

async function fetchManifestMeta(url: string): Promise<PackageManifestJson> {
  const resp = await fetch(url, { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${url}`);
  }
  return (await resp.json()) as PackageManifestJson;
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  if (!msg) {
    return;
  }

  if (msg.type === "cancel") {
    requestEngineCancel(activeLoaded);
    return;
  }

  if (msg.type === "clear_cache") {
    try {
      await clearVoiceCloneCache(msg.storage);
      post({ type: "cache_cleared" });
    } catch (err) {
      post({
        type: "error",
        scope: "cache",
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "load_bundle") {
    try {
      await ensureWasm(msg.wasmUrl);
      if (activeLoaded) {
        const prevEngine = activeLoaded.engine as { free?: () => void } | null;
        if (prevEngine && typeof prevEngine.free === "function") {
          prevEngine.free();
        }
        activeLoaded = null;
      }
      const base = msg.bundleUrl.endsWith("/") ? msg.bundleUrl : `${msg.bundleUrl}/`;

      const [codecManifest, lmManifest] = await Promise.all([
        fetchManifestMeta(`${base}codec/manifest.json`),
        fetchManifestMeta(`${base}lm/manifest.json`),
      ]);
      const codecShards = codecManifest.shards ?? [];
      const lmShards = lmManifest.shards ?? [];
      const codecSizes = new Map(codecShards.map((s) => [s.index, s.bytes]));
      const lmSizes = new Map(lmShards.map((s) => [s.index, s.bytes]));
      const totalBytes =
        codecShards.reduce((sum, s) => sum + s.bytes, 0) +
        lmShards.reduce((sum, s) => sum + s.bytes, 0);
      const overallTotalShards = codecShards.length + lmShards.length;

      let overallShardsLoaded = 0;
      let downloadedBytes = 0;
      let cachedBytes = 0;

      const loaded = await loadVoiceCloneBundle({
        wasmModule: voiceWasm,
        modelBaseUrl: base,
        backend: msg.backend,
        storage: msg.storage,
        clearCache: msg.clearCache,
        onProgress: (p) => {
          if (p.stage === "init") {
            post({
              type: "load_progress",
              progress: {
                stage: "init",
                backend: p.backend,
                overallShardsLoaded,
                overallTotalShards,
                downloadedBytes,
                cachedBytes,
                totalBytes,
              },
            });
            return;
          }
          overallShardsLoaded += 1;
          const sizeMap = p.stage === "codec" ? codecSizes : lmSizes;
          const shardBytes = typeof p.shardIndex === "number" ? (sizeMap.get(p.shardIndex) ?? 0) : 0;
          if (p.fromCache) {
            cachedBytes += shardBytes;
          } else {
            downloadedBytes += shardBytes;
          }
          post({
            type: "load_progress",
            progress: {
              stage: p.stage,
              shardIndex: p.shardIndex,
              shardsLoaded: p.shardsLoaded,
              totalShards: p.totalShards,
              overallShardsLoaded,
              overallTotalShards,
              downloadedBytes,
              cachedBytes,
              totalBytes,
              fromCache: p.fromCache,
              wasmMemoryBytes: p.wasmMemoryBytes,
            },
          });
        },
      });

      activeLoaded = loaded;
      const manifestSummary: ManifestSummary = {
        dtype: lmManifest.dtype || "q4",
        totalBytes,
        totalShards: overallTotalShards,
        codecShards: codecShards.length,
        lmShards: lmShards.length,
        sharedCodecSha256: SHARED_CODEC_12HZ_SHA256,
      };
      post({
        type: "bundle_loaded",
        loadStats: loaded.loadStats,
        manifestSummary,
      });
    } catch (err) {
      post({
        type: "error",
        scope: "load",
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "synthesize") {
    if (!activeLoaded) {
      post({ type: "error", scope: "synth", message: "Model is not loaded yet." });
      return;
    }
    const stages: SynthProgressEvent[] = [];
    let lastFrames = 0;
    try {
      const { wavBytes, telemetry } = await synthesizeWithTelemetry(activeLoaded, {
        refWavBytes: msg.refWavBytes,
        refText: msg.refText,
        targetText: msg.targetText,
        options: msg.options,
        onProgress: (ev) => {
          stages.push(ev);
          if (typeof ev.framesGenerated === "number") {
            lastFrames = ev.framesGenerated;
          }
          post({ type: "synth_progress", progress: ev });
        },
      });
      telemetry.synthesisStages = stages;
      const owned =
        wavBytes.byteOffset === 0 && wavBytes.byteLength === wavBytes.buffer.byteLength
          ? wavBytes
          : wavBytes.slice();
      post({ type: "synth_done", wavBytes: owned, telemetry }, [owned.buffer]);
    } catch (err) {
      if (isSynthesisCancelled(err)) {
        post({ type: "synth_cancelled", framesGenerated: lastFrames, stages });
        return;
      }
      post({
        type: "error",
        scope: "synth",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
