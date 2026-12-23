import type {
  LoadStats,
  SynthOptions,
  SynthProgressEvent,
  SynthTelemetry,
} from "./types.ts";

export const SHARED_CODEC_12HZ_SHA256: string;

export interface LoadedBundleHandle {
  engine: unknown;
  runtimeInfo: Record<string, unknown>;
  loadStats: LoadStats;
}

export interface RawLoadProgress {
  stage: "init" | "codec" | "lm";
  backend?: string;
  shardIndex?: number;
  shardsLoaded?: number;
  totalShards?: number;
  fromCache?: boolean;
  wasmMemoryBytes?: number;
}

export function clearVoiceCloneCache(mode?: string): Promise<void>;
export function loadVoiceCloneBundle(opts: {
  wasmModule: unknown;
  modelBaseUrl: string;
  backend?: string;
  storage?: string;
  clearCache?: boolean;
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
