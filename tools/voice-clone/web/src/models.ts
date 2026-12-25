import {
  DEFAULT_FETCH_TIMEOUT_MS,
  DEFAULT_MIRROR_MODEL_URL,
  DEFAULT_PRIMARY_MODEL_URL,
  SHARED_CODEC_12HZ_SHA256,
  autoBackendPrefersCpu,
  fetchJsonWithFailover,
  normalizeModelEndpoints,
} from "voice-clone-loader";
import type { ModelEndpoint, ModelId, ModelVariantId } from "./types.ts";

export {
  DEFAULT_FETCH_TIMEOUT_MS,
  DEFAULT_MIRROR_MODEL_URL,
  DEFAULT_PRIMARY_MODEL_URL,
  SHARED_CODEC_12HZ_SHA256,
  autoBackendPrefersCpu,
};

export interface ModelRegistryEntry {
  id: ModelId;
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
    status: "available",
    variants: ["q4", "q8", "f16"],
    shares12HzCodec: true,
    supportsCustomCheckpoint: false,
  },
  {
    id: "gpt-sovits-v2proplus",
    displayName: "GPT-SoVITS v2ProPlus",
    status: "available",
    variants: ["q4", "q8", "f16"],
    shares12HzCodec: false,
    supportsCustomCheckpoint: true,
  },
];

export interface ProbedVariant {
  id: ModelVariantId;
  available: boolean;
  subpath: string;
  codecSubPath: string;
  lmSubPath: string;
}

export type ProbedModelVariants = Record<ModelId, ProbedVariant[]>;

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

async function probeManifest(
  endpoints: ModelEndpoint[],
  relPath: string,
  fetchTimeoutMs: number
): Promise<{ ok: boolean; dtype: string | null; packageKind: string | null }> {
  try {
    const res = await fetchJsonWithFailover<{
      dtype?: string;
      package_kind?: string;
      shards?: unknown[];
    }>(endpoints, relPath, {
      fetchTimeoutMs,
      kind: "manifest",
      validateJson: (json) => {
        const m = json as { shards?: unknown[] } | null;
        return m && Array.isArray(m.shards) && m.shards.length > 0
          ? null
          : `Invalid manifest at ${relPath}`;
      },
    });
    if (res.json) {
      return {
        ok: true,
        dtype: String(res.json.dtype || "q4").toLowerCase(),
        packageKind: res.json.package_kind ? String(res.json.package_kind) : null,
      };
    }
    return { ok: false, dtype: null, packageKind: null };
  } catch {
    return { ok: false, dtype: null, packageKind: null };
  }
}

export async function probeAllModels(
  rawPrimaryBase: string,
  rawMirrorBase?: string,
  fetchTimeoutMs = DEFAULT_FETCH_TIMEOUT_MS
): Promise<ProbedModelVariants> {
  const candidates: ModelVariantId[] = ["q4", "q8", "f16"];
  const urls = resolveOrderedEndpointUrls(rawPrimaryBase, rawMirrorBase);
  const endpoints = normalizeModelEndpoints({ modelBaseUrls: urls });

  const makeDefault = (modelId: ModelId): ProbedVariant[] =>
    candidates.map((id) => ({
      id,
      available: id === "q4",
      subpath: "",
      codecSubPath: modelId === "gpt-sovits-v2proplus" ? "" : "codec/",
      lmSubPath:
        modelId === "qwen3-tts-0.6b"
          ? "qwen3-tts-0.6b/lm/"
          : modelId === "gpt-sovits-v2proplus"
            ? "gpt-sovits-v2proplus/"
            : "lm/",
    }));

  const rootCodec = await probeManifest(endpoints, "codec/manifest.json", fetchTimeoutMs);
  if (rootCodec.ok) {
    const [rootLm, qwenLm, gsvRoot] = await Promise.all([
      probeManifest(endpoints, "lm/manifest.json", fetchTimeoutMs),
      probeManifest(endpoints, "qwen3-tts-0.6b/lm/manifest.json", fetchTimeoutMs),
      probeManifest(endpoints, "gpt-sovits-v2proplus/manifest.json", fetchTimeoutMs),
    ]);

    const m5Variants: ProbedVariant[] = candidates.map((id) => {
      const hit = rootLm.ok && (rootLm.packageKind === "m5-tts-lm" || !rootLm.packageKind) && rootLm.dtype === id;
      return { id, available: hit, subpath: "", codecSubPath: "codec/", lmSubPath: "lm/" };
    });

    const qwenVariants: ProbedVariant[] = candidates.map((id) => {
      if (qwenLm.ok && qwenLm.dtype === id) {
        return {
          id,
          available: true,
          subpath: "",
          codecSubPath: "codec/",
          lmSubPath: "qwen3-tts-0.6b/lm/",
        };
      }
      if (rootLm.ok && rootLm.packageKind === "qwen3-tts-lm" && rootLm.dtype === id) {
        return {
          id,
          available: true,
          subpath: "",
          codecSubPath: "codec/",
          lmSubPath: "lm/",
        };
      }
      return {
        id,
        available: false,
        subpath: "",
        codecSubPath: "codec/",
        lmSubPath: "qwen3-tts-0.6b/lm/",
      };
    });

    const gsvVariants: ProbedVariant[] = candidates.map((id) => {
      const hit = gsvRoot.ok && gsvRoot.packageKind === "gpt-sovits-v2proplus" && gsvRoot.dtype === id;
      return {
        id,
        available: hit,
        subpath: "",
        codecSubPath: "",
        lmSubPath: "gpt-sovits-v2proplus/",
      };
    });

    return {
      "m5-tts-50m": m5Variants.some((v) => v.available) ? m5Variants : makeDefault("m5-tts-50m"),
      "qwen3-tts-0.6b": qwenVariants.some((v) => v.available)
        ? qwenVariants
        : makeDefault("qwen3-tts-0.6b"),
      "gpt-sovits-v2proplus": gsvVariants.some((v) => v.available)
        ? gsvVariants
        : makeDefault("gpt-sovits-v2proplus"),
    };
  }

  // Standalone GPT-SoVITS check when no root shared 12Hz codec exists.
  const [gsvSubRoot, gsvDirectRoot] = await Promise.all([
    probeManifest(endpoints, "gpt-sovits-v2proplus/manifest.json", fetchTimeoutMs),
    probeManifest(endpoints, "manifest.json", fetchTimeoutMs),
  ]);

  // Multi-variant subdirectory fallback (q4/, q8/, f16/).
  const m5List: ProbedVariant[] = [];
  const qwenList: ProbedVariant[] = [];
  const gsvList: ProbedVariant[] = [];
  for (const id of candidates) {
    const sub = `${id}/`;
    const [cSub, lmSub, qSub, gSub] = await Promise.all([
      probeManifest(endpoints, `${sub}codec/manifest.json`, fetchTimeoutMs),
      probeManifest(endpoints, `${sub}lm/manifest.json`, fetchTimeoutMs),
      probeManifest(endpoints, `${sub}qwen3-tts-0.6b/lm/manifest.json`, fetchTimeoutMs),
      probeManifest(endpoints, `${sub}gpt-sovits-v2proplus/manifest.json`, fetchTimeoutMs),
    ]);
    m5List.push({
      id,
      available: cSub.ok && lmSub.ok && lmSub.packageKind !== "qwen3-tts-lm",
      subpath: sub,
      codecSubPath: "codec/",
      lmSubPath: "lm/",
    });
    qwenList.push({
      id,
      available: cSub.ok && (qSub.ok || (lmSub.ok && lmSub.packageKind === "qwen3-tts-lm")),
      subpath: sub,
      codecSubPath: "codec/",
      lmSubPath: qSub.ok ? "qwen3-tts-0.6b/lm/" : "lm/",
    });
    if (gsvSubRoot.ok && gsvSubRoot.packageKind === "gpt-sovits-v2proplus" && gsvSubRoot.dtype === id) {
      gsvList.push({
        id,
        available: true,
        subpath: "",
        codecSubPath: "",
        lmSubPath: "gpt-sovits-v2proplus/",
      });
    } else if (gsvDirectRoot.ok && gsvDirectRoot.packageKind === "gpt-sovits-v2proplus" && gsvDirectRoot.dtype === id) {
      gsvList.push({
        id,
        available: true,
        subpath: "",
        codecSubPath: "",
        lmSubPath: "",
      });
    } else {
      gsvList.push({
        id,
        available: gSub.ok && gSub.packageKind === "gpt-sovits-v2proplus",
        subpath: sub,
        codecSubPath: "",
        lmSubPath: "gpt-sovits-v2proplus/",
      });
    }
  }

  return {
    "m5-tts-50m": m5List.some((v) => v.available) ? m5List : makeDefault("m5-tts-50m"),
    "qwen3-tts-0.6b": qwenList.some((v) => v.available) ? qwenList : makeDefault("qwen3-tts-0.6b"),
    "gpt-sovits-v2proplus": gsvList.some((v) => v.available)
      ? gsvList
      : makeDefault("gpt-sovits-v2proplus"),
  };
}

export async function probeModelVariants(
  rawPrimaryBase: string,
  rawMirrorBase?: string,
  fetchTimeoutMs = DEFAULT_FETCH_TIMEOUT_MS
): Promise<ProbedVariant[]> {
  const all = await probeAllModels(rawPrimaryBase, rawMirrorBase, fetchTimeoutMs);
  return all["m5-tts-50m"];
}
