import init, * as voiceWasm from "../../crates/voice-wasm/pkg/voice_wasm.js";
import {
  clearVoiceCloneCache,
  inspectShardCache,
  isSynthesisCancelled,
  loadVoiceCloneBundle,
  requestEngineCancel,
  synthesizeWithTelemetry,
  unloadLoadedBundle,
  type LoadedBundleHandle,
} from "voice-clone-loader";
import type { SynthProgressEvent, WorkerRequest, WorkerResponse } from "./types.ts";

let wasmInitialized = false;
let activeLoaded: LoadedBundleHandle | null = null;
let activeLoadAbort: AbortController | null = null;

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

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  if (!msg) {
    return;
  }

  if (msg.type === "cancel") {
    requestEngineCancel(activeLoaded);
    return;
  }

  if (msg.type === "cancel_load") {
    activeLoadAbort?.abort();
    return;
  }

  if (msg.type === "probe_cache") {
    try {
      const report = await inspectShardCache({
        models: msg.models,
        modelBaseUrls: msg.modelBaseUrls,
        fetchTimeoutMs: msg.fetchTimeoutMs,
        storage: msg.storage,
      });
      post({ type: "cache_report", requestId: msg.requestId, report });
    } catch {
      post({ type: "cache_report", requestId: msg.requestId, report: null });
    }
    return;
  }

  if (msg.type === "unload") {
    unloadLoadedBundle(activeLoaded);
    activeLoaded = null;
    const mem = wasmInitialized && typeof voiceWasm.wasm_memory_bytes === "function"
      ? voiceWasm.wasm_memory_bytes()
      : 0;
    post({ type: "unloaded", wasmMemoryBytes: mem });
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
    const abort = new AbortController();
    activeLoadAbort = abort;
    try {
      await ensureWasm(msg.wasmUrl);
      const prev = activeLoaded;
      activeLoaded = null;

      const loaded = await loadVoiceCloneBundle({
        wasmModule: voiceWasm,
        modelId: msg.modelId,
        codecSubPath: msg.codecSubPath,
        lmSubPath: msg.lmSubPath,
        previousLoaded: prev,
        modelBaseUrls: msg.modelBaseUrls,
        fetchTimeoutMs: msg.fetchTimeoutMs,
        backend: msg.backend,
        storage: msg.storage,
        clearCache: msg.clearCache,
        signal: abort.signal,
        onProgress: (p) => {
          post({
            type: "load_progress",
            progress: {
              stage: p.stage,
              shardStage: p.shardStage,
              backend: p.backend,
              shardIndex: p.shardIndex,
              shardsLoaded: p.shardsLoaded,
              totalShards: p.totalShards,
              overallShardsLoaded: p.overallShardsLoaded ?? 0,
              overallTotalShards: p.overallTotalShards ?? 0,
              downloadedBytes: p.downloadedBytes ?? 0,
              inflightBytes: p.inflightBytes ?? 0,
              cachedBytes: p.cachedBytes ?? 0,
              totalBytes: p.totalBytes ?? 0,
              codecShardsCached: p.codecShardsCached,
              codecShardsNetwork: p.codecShardsNetwork,
              codecBytesRedownloaded: p.codecBytesRedownloaded,
              modelShardsCached: p.modelShardsCached,
              modelShardsNetwork: p.modelShardsNetwork,
              fromCache: p.fromCache,
              source: p.source,
              failoverCount: p.failoverCount,
              wasmMemoryBytes: p.wasmMemoryBytes,
            },
          });
        },
      });

      activeLoaded = loaded;
      post({
        type: "bundle_loaded",
        loadStats: loaded.loadStats,
        manifestSummary: loaded.manifestSummary,
      });
    } catch (err) {
      if (abort.signal.aborted) {
        post({ type: "load_cancelled" });
        return;
      }
      post({
        type: "error",
        scope: "load",
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      if (activeLoadAbort === abort) {
        activeLoadAbort = null;
      }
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
