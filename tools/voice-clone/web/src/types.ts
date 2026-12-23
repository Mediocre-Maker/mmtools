export type UiLang = "en" | "ko";
export type BackendOption = "auto" | "webgpu" | "cpu";
export type StorageOption = "auto" | "cache-api" | "indexeddb";
export type ModelVariantId = "q4" | "q8" | "f16";
export type ShardSourceLabel =
  | "Primary (R2)"
  | "Mirror (HF)"
  | "Browser Cache"
  | "Primary (R2) + Mirror (HF)";

export interface ModelEndpoint {
  id: string;
  label: string;
  url: string;
}

export interface FailoverEvent {
  kind: "manifest" | "config" | "shard";
  relPath: string;
  from: string;
  reason: string;
}

export interface LoadStats {
  backend: string;
  requestedBackend: string;
  fallbackReason: string | null;
  adapterInfo: {
    name?: string;
    backend?: string;
    deviceType?: string;
    maxBufferSize?: number;
    maxStorageBufferBindingSize?: number;
  } | null;
  loadMs: number;
  cacheHit: boolean;
  cacheHits: number;
  cacheMisses: number;
  sharedCodecHits: number;
  sharedCodecCacheHits: number;
  sharedCodecTotal: number;
  totalShards: number;
  storageBackend: string;
  peakWasmBytes: number;
  codecMaxTensorBufferBytes: number;
  lmMaxTensorBufferBytes: number;
  lmHostEmbeddingBytes: number;
  shardSource: ShardSourceLabel;
  manifestSource: "Primary (R2)" | "Mirror (HF)";
  primaryShardHits: number;
  mirrorShardHits: number;
  failoverCount: number;
  manifestFailovers: number;
  shardFailovers: number;
  sha256VerifiedShards: number;
  sha256Failures: number;
  failoverEvents: FailoverEvent[];
  configuredEndpoints: ModelEndpoint[];
  fetchTimeoutMs: number;
}

export interface SynthOptions {
  lang: string;
  greedy: boolean;
  temperature: number;
  topK: number;
  seed: number;
  minFrames: number;
  maxFrames: number;
  trimRefSilence: boolean;
  batchFrames?: number;
}

export interface SynthProgressEvent {
  stage: "encoding" | "generating" | "decoding";
  framesGenerated: number;
  maxFrames: number;
  refFrames?: number;
  batchFrames?: number;
  lmReadbacks?: number;
  eosHit?: boolean;
  silenceGuardTriggered?: boolean;
  elapsedLmMs?: number;
  wasmMemoryBytes?: number;
}

export interface SynthTelemetry extends LoadStats {
  encodeMs: number;
  lmMs: number;
  decodeMs: number;
  totalInferMs: number;
  rtf: number;
  audioDurationSec: number;
  frames: number;
  framesGenerated: number;
  refFrames: number;
  eosHit: boolean;
  silenceGuardTriggered: boolean;
  lmReadbacks: number | null;
  lmBatchFrames: number | null;
  greedy: boolean;
  temperature: number;
  topK: number;
  seed: number;
  maxFrames: number;
  sampleRate: number;
  numSamples: number;
  rmsDbfs: number;
  peakDbfs: number;
  clippingSamples: number;
  wavSha256: string;
  wasmMemoryBytes: number;
  maxTensorBufferBytes: number;
  hostEmbeddingBytes: number;
  synthesisStages?: SynthProgressEvent[];
}

export interface LoadProgressEvent {
  stage: "init" | "codec" | "lm";
  backend?: string;
  shardIndex?: number;
  shardsLoaded?: number;
  totalShards?: number;
  overallShardsLoaded: number;
  overallTotalShards: number;
  downloadedBytes: number;
  cachedBytes: number;
  totalBytes: number;
  fromCache?: boolean;
  source?: string;
  failoverCount?: number;
  wasmMemoryBytes?: number;
}

export interface ManifestSummary {
  dtype: string;
  totalBytes: number;
  totalShards: number;
  codecShards: number;
  lmShards: number;
  sharedCodecSha256: string;
}

export type WorkerRequest =
  | {
      type: "load_bundle";
      wasmUrl: string;
      modelBaseUrls: string[];
      fetchTimeoutMs?: number;
      backend: BackendOption;
      storage: StorageOption;
      clearCache: boolean;
    }
  | {
      type: "clear_cache";
      storage: StorageOption;
    }
  | {
      type: "synthesize";
      refWavBytes: Uint8Array;
      refText: string;
      targetText: string;
      options: SynthOptions;
    }
  | {
      type: "cancel";
    };

export type WorkerResponse =
  | { type: "load_progress"; progress: LoadProgressEvent }
  | {
      type: "bundle_loaded";
      loadStats: LoadStats;
      manifestSummary: ManifestSummary;
    }
  | { type: "cache_cleared" }
  | { type: "synth_progress"; progress: SynthProgressEvent }
  | { type: "synth_done"; wavBytes: Uint8Array; telemetry: SynthTelemetry }
  | {
      type: "synth_cancelled";
      framesGenerated: number;
      stages: SynthProgressEvent[];
    }
  | { type: "error"; scope: "load" | "cache" | "synth"; message: string };
