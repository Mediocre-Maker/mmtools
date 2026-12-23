import {
  DEFAULT_FETCH_TIMEOUT_MS,
  DEFAULT_MIRROR_MODEL_URL,
  DEFAULT_PRIMARY_MODEL_URL,
  SHARED_CODEC_12HZ_SHA256,
  fetchJsonWithFailover,
  normalizeModelEndpoints,
} from "voice-clone-loader";
import type { ModelEndpoint, ModelVariantId } from "./types.ts";

export {
  DEFAULT_FETCH_TIMEOUT_MS,
  DEFAULT_MIRROR_MODEL_URL,
  DEFAULT_PRIMARY_MODEL_URL,
  SHARED_CODEC_12HZ_SHA256,
};

export interface ModelRegistryEntry {
  id: "m5-tts-50m" | "qwen3-tts-0.6b" | "gpt-sovits-v2proplus";
  displayName: string;
  status: "available" | "upcoming";
  variants: ModelVariantId[];
  shares12HzCodec: boolean;
  supportsCustomCheckpoint: boolean;
}

export const MODEL_REGISTRY: ModelRegistryEntry[] = [
  {
    id: "m5-tts-50m",
    displayName: "M5-TTS-50M-VoiceClone",
    status: "available",
    variants: ["q4", "q8", "f16"],
    shares12HzCodec: true,
    supportsCustomCheckpoint: false,
  },
  {
    id: "qwen3-tts-0.6b",
    displayName: "Qwen3-TTS-12Hz-0.6B-Base",
    status: "upcoming",
    variants: ["q4", "q8"],
    shares12HzCodec: true,
    supportsCustomCheckpoint: false,
  },
  {
    id: "gpt-sovits-v2proplus",
    displayName: "GPT-SoVITS v2ProPlus",
    status: "upcoming",
    variants: ["f16"],
    shares12HzCodec: false,
    supportsCustomCheckpoint: true,
  },
];

export interface ProbedVariant {
  id: ModelVariantId;
  available: boolean;
  subpath: string;
}

export function resolveAbsoluteBaseUrl(rawBase: string): string {
  const trimmed = (rawBase || DEFAULT_PRIMARY_MODEL_URL).trim();
  const withSlash = trimmed.endsWith("/") ? trimmed : `${trimmed}/`;
  return new URL(withSlash, window.location.href).href;
}

export function resolveOrderedEndpointUrls(
  rawPrimaryBase: string,
  rawMirrorBase?: string
): string[] {
  const urls: string[] = [];
  const primaryTrim = (rawPrimaryBase || "").trim();
  if (primaryTrim) {
    urls.push(resolveAbsoluteBaseUrl(primaryTrim));
  }
  const mirrorTrim = typeof rawMirrorBase === "string" ? rawMirrorBase.trim() : "";
  if (mirrorTrim) {
    urls.push(resolveAbsoluteBaseUrl(mirrorTrim));
  }
  if (urls.length === 0) {
    urls.push(resolveAbsoluteBaseUrl(DEFAULT_PRIMARY_MODEL_URL));
  }
  return Array.from(new Set(urls));
}

export function resolveVariantEndpointUrls(
  rawPrimaryBase: string,
  rawMirrorBase: string | undefined,
  subpath: string
): string[] {
  const cleanSub = subpath ? (subpath.endsWith("/") ? subpath : `${subpath}/`) : "";
  return resolveOrderedEndpointUrls(rawPrimaryBase, rawMirrorBase).map(
    (base) => `${base}${cleanSub}`
  );
}

async function probeBundleSubpath(
  endpoints: ModelEndpoint[],
  subpath: string,
  fetchTimeoutMs: number
): Promise<{ ok: boolean; dtype: string | null }> {
  try {
    const [codecRes, lmRes] = await Promise.all([
      fetchJsonWithFailover<{ shards?: unknown[] }>(endpoints, `${subpath}codec/manifest.json`, {
        fetchTimeoutMs,
        kind: "manifest",
        validateJson: (json) => {
          const m = json as { shards?: unknown[] } | null;
          return m && Array.isArray(m.shards) && m.shards.length > 0
            ? null
            : "Invalid codec manifest";
        },
      }),
      fetchJsonWithFailover<{ dtype?: string; shards?: unknown[] }>(
        endpoints,
        `${subpath}lm/manifest.json`,
        {
          fetchTimeoutMs,
          kind: "manifest",
          validateJson: (json) => {
            const m = json as { shards?: unknown[] } | null;
            return m && Array.isArray(m.shards) && m.shards.length > 0
              ? null
              : "Invalid LM manifest";
          },
        }
      ),
    ]);
    if (codecRes.json && lmRes.json) {
      return { ok: true, dtype: String(lmRes.json.dtype || "q4").toLowerCase() };
    }
    return { ok: false, dtype: null };
  } catch {
    return { ok: false, dtype: null };
  }
}

export async function probeModelVariants(
  rawPrimaryBase: string,
  rawMirrorBase?: string,
  fetchTimeoutMs = DEFAULT_FETCH_TIMEOUT_MS
): Promise<ProbedVariant[]> {
  const candidates: ModelVariantId[] = ["q4", "q8", "f16"];
  const urls = resolveOrderedEndpointUrls(rawPrimaryBase, rawMirrorBase);
  const endpoints = normalizeModelEndpoints({ modelBaseUrls: urls });

  // Probe root bundle layout first (matches R2/HF direct bundle layout and single-URL mock servers).
  const rootProbe = await probeBundleSubpath(endpoints, "", fetchTimeoutMs);
  if (rootProbe.ok) {
    const dtype = rootProbe.dtype || "q4";
    return candidates.map((id) => ({
      id,
      available: id === dtype,
      subpath: "",
    }));
  }

  // Fallback to multi-variant subdirectories (q4/, q8/, f16/).
  const subResults = await Promise.all(
    candidates.map(async (id): Promise<ProbedVariant> => {
      const sub = `${id}/`;
      const probe = await probeBundleSubpath(endpoints, sub, fetchTimeoutMs);
      return { id, available: probe.ok, subpath: sub };
    })
  );
  if (subResults.some((r) => r.available)) {
    return subResults;
  }

  // Graceful default so Load / Try Sample still invokes the failover loader and surfaces real errors.
  return candidates.map((id) => ({
    id,
    available: id === "q4",
    subpath: "",
  }));
}
