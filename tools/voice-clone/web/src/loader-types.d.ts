import type {
  CacheProbeModel,
  LoadStats,
  ManifestSummary,
  ModelEndpoint,
  ModelId,
  ShardCacheReport,
  SynthOptions,
  SynthProgressEvent,
  SynthTelemetry,
} from "./types.ts";

export const SHARED_CODEC_12HZ_SHA256: string;
export const SHARED_CODEC_12HZ_ID: string;
export const SUPPORTED_MODELS: ModelId[];
export const DEFAULT_PRIMARY_MODEL_URL: string;
export const DEFAULT_MIRROR_MODEL_URL: string;
export const DEFAULT_FETCH_TIMEOUT_MS: number;

export function normalizeModelId(raw?: string): ModelId;
export function unloadLoadedBundle(loaded: LoadedBundleHandle | null): void;

export interface LoadedBundleHandle {
  engine: unknown;
  runtimeInfo: Record<string, unknown>;
  manifestSummary: ManifestSummary;
  loadStats: LoadStats;
}

export interface RawLoadProgress {
  stage: "init" | "codec" | "lm";
  shardStage?: string;
  backend?: string;
  shardIndex?: number;
  shardsLoaded?: number;
  totalShards?: number;
  overallShardsLoaded?: number;
  overallTotalShards?: number;
  downloadedBytes?: number;
  inflightBytes?: number;
  cachedBytes?: number;
  totalBytes?: number;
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

export function sha256HexBytes(bytes: Uint8Array | ArrayBuffer): Promise<string>;
export function shouldFailoverStatus(status: number): boolean;
export function normalizeModelEndpoints(opts: {
  modelBaseUrls?: Array<string | Partial<ModelEndpoint>>;
  modelBaseUrl?: string | Array<string | Partial<ModelEndpoint>>;
  modelMirrorUrl?: string;
}): ModelEndpoint[];
export function fetchJsonWithFailover<T = unknown>(
  endpoints: string | ModelEndpoint[],
  relPath: string,
  opts?: {
    fetchTimeoutMs?: number;
    kind?: "manifest" | "config" | "shard";
    validateJson?: (json: unknown) => string | null;
  }
): Promise<{ text: string; json: T; endpoint: ModelEndpoint }>;
export function autoBackendPrefersCpu(userAgent: string | null | undefined): boolean;
export function inspectShardCache(opts: {
  models: CacheProbeModel[];
  modelBaseUrls?: Array<string | Partial<ModelEndpoint>>;
  modelBaseUrl?: string | string[];
  modelMirrorUrl?: string;
  fetchTimeoutMs?: number;
  storage?: string;
}): Promise<ShardCacheReport>;
export function clearVoiceCloneCache(mode?: string): Promise<void>;
export function loadVoiceCloneBundle(opts: {
  wasmModule: unknown;
  modelId?: ModelId | string;
  codecSubPath?: string;
  lmSubPath?: string;
  previousLoaded?: LoadedBundleHandle | null;
  modelBaseUrl?: string | string[];
  modelMirrorUrl?: string;
  modelBaseUrls?: Array<string | Partial<ModelEndpoint>>;
  fetchTimeoutMs?: number;
  backend?: string;
  storage?: string;
  clearCache?: boolean;
  signal?: AbortSignal | null;
  onProgress?: ((p: RawLoadProgress) => void) | null;
}): Promise<LoadedBundleHandle>;
export function requestEngineCancel(loaded: LoadedBundleHandle | null): void;
export function isSynthesisCancelled(err: unknown): boolean;
export function synthesizeWithTelemetry(
  loaded: LoadedBundleHandle,
  params: {
    refWavBytes: Uint8Array;
    refText: string;
    targetText: string;
    options?: SynthOptions;
    onProgress?: ((ev: SynthProgressEvent) => void) | null;
    signal?: AbortSignal | null;
    shouldCancel?: (() => boolean) | null;
  }
): Promise<{ wavBytes: Uint8Array; telemetry: SynthTelemetry }>;
