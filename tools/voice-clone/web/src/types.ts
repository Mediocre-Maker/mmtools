export type UiLang = "en" | "ko";
export type ModelId = "m5-tts-50m" | "qwen3-tts-0.6b" | "gpt-sovits-v2proplus";
export type Qwen3CloneMode = "xvector" | "icl";
export type TargetLangOption =
  | "auto"
  | "English"
  | "Korean"
  | "Chinese"
  | "Japanese"
  | "German"
  | "French"
  | "Spanish"
  | "Portuguese"
  | "Russian"
  | "Italian";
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

export interface GsvStageInfo {
  stage: string;
  shard_indices: number[];
  shard_count: number;
  total_shard_bytes: number;
}

export interface LoadStats {
  modelId: ModelId;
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
  codecId: string;
  codecShardsTotal: number;
  codecShardsCached: number;
  codecShardsNetwork: number;
  codecBytesTotal: number;
  codecBytesCached: number;
  codecBytesRedownloaded: number;
  codecSource: ShardSourceLabel | "Integrated (32 kHz)";
  modelShardsTotal: number;
  modelShardsCached: number;
  modelShardsNetwork: number;
  modelBytesTotal: number;
  modelBytesCached: number;
  modelBytesNetwork: number;
  totalShards: number;
  storageBackend: string;
  peakWasmBytes: number;
  codecMaxTensorBufferBytes: number;
  lmMaxTensorBufferBytes: number;
  lmHostEmbeddingBytes: number;
  sampleRate?: number;
  stagedExecution?: boolean;
  stages?: GsvStageInfo[];
  shardSource: ShardSourceLabel;
  activeSource: ShardSourceLabel;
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
  mode?: Qwen3CloneMode;
  lang: string;
  refLang?: string;
  greedy: boolean;
  temperature: number;
  topK: number;
  topP?: number;
  repetitionPenalty?: number;
  noiseScale?: number;
  speed?: number;
  seed: number;
  minFrames: number;
  maxFrames: number;
  trimRefSilence: boolean;
  batchFrames?: number;
}

export interface SynthProgressEvent {
  stage: "encoding" | "generating" | "decoding";
  subStage?: string;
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
  model: string;
  mode: Qwen3CloneMode | null;
  encodeMs: number;
  hubertMs?: number | null;
  speakerEncoderMs: number | null;
  codecEncodeMs: number | null;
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
  repetitionPenalty: number | null;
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
  stagedExecution?: boolean;
  stageLoadMs?: Record<string, number>;
  synthesisStages?: SynthProgressEvent[];
}

export interface LoadProgressEvent {
  stage: "init" | "codec" | "lm";
  shardStage?: string;
  backend?: string;
  shardIndex?: number;
  shardsLoaded?: number;
  totalShards?: number;
  overallShardsLoaded: number;
  overallTotalShards: number;
  downloadedBytes: number;
  /** Bytes of the shard currently being received (unverified, not yet in downloadedBytes). */
  inflightBytes?: number;
  cachedBytes: number;
  totalBytes: number;
  codecShardsCached?: number;
  codecShardsNetwork?: number;
  codecBytesRedownloaded?: number;
  modelShardsCached?: number;
  modelShardsNetwork?: number;
  fromCache?: boolean;
  source?: string;
  failoverCount?: number;
  wasmMemoryBytes?: number;
}

export interface ManifestSummary {
  modelId: ModelId;
  packageKind: string;
  dtype: string;
  totalBytes: number;
  totalShards: number;
  codecShards: number;
  lmShards: number;
  codecBytesTotal: number;
  modelBytesTotal: number;
  codecId: string;
  sharedCodecSha256: string;
  sampleRate?: number;
  stagedExecution?: boolean;
  stages?: GsvStageInfo[];
}

export interface PackageCacheState {
  cachedShards: number;
  totalShards: number;
  cachedBytes: number;
  totalBytes: number;
}

/** `null` means the manifest could not be read, so the state is unknown. */
export interface ShardCacheReport {
  storageBackend: string;
  codec: PackageCacheState | null;
  models: Partial<Record<ModelId, PackageCacheState | null>>;
}

export interface CacheProbeModel {
  modelId: ModelId;
  codecSubPath?: string;
  lmSubPath: string;
}

export type WorkerRequest =
  | {
      type: "probe_cache";
      requestId: number;
      models: CacheProbeModel[];
      modelBaseUrls: string[];
      fetchTimeoutMs?: number;
      storage: StorageOption;
    }
  | {
      type: "cancel_load";
    }
  | {
      type: "load_bundle";
      modelId: ModelId;
      codecSubPath?: string;
      lmSubPath?: string;
      wasmUrl: string;
      modelBaseUrls: string[];
      fetchTimeoutMs?: number;
      backend: BackendOption;
      storage: StorageOption;
      clearCache: boolean;
    }
  | {
      type: "unload";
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
  | { type: "cache_report"; requestId: number; report: ShardCacheReport | null }
  | { type: "load_cancelled" }
  | { type: "load_progress"; progress: LoadProgressEvent }
  | {
      type: "bundle_loaded";
      loadStats: LoadStats;
      manifestSummary: ManifestSummary;
    }
  | { type: "unloaded"; wasmMemoryBytes: number }
  | { type: "cache_cleared" }
  | { type: "synth_progress"; progress: SynthProgressEvent }
  | { type: "synth_done"; wavBytes: Uint8Array; telemetry: SynthTelemetry }
  | {
      type: "synth_cancelled";
      framesGenerated: number;
      stages: SynthProgressEvent[];
    }
  | { type: "error"; scope: "load" | "cache" | "synth"; message: string };
