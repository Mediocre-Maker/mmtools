import type { ModelVariantId } from "./types.ts";

export const SHARED_CODEC_12HZ_SHA256 =
  "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258";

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
  bundleUrl: string | null;
}

export function resolveAbsoluteBaseUrl(rawBase: string): string {
  const trimmed = (rawBase || "./model").trim();
  const withSlash = trimmed.endsWith("/") ? trimmed : `${trimmed}/`;
  return new URL(withSlash, window.location.href).href;
}

async function manifestExists(url: string): Promise<boolean> {
  try {
    const resp = await fetch(url, { method: "GET", cache: "no-store" });
    return resp.ok;
  } catch {
    return false;
  }
}

export async function probeModelVariants(rawBase: string): Promise<ProbedVariant[]> {
  const baseUrl = resolveAbsoluteBaseUrl(rawBase);
  const candidates: ModelVariantId[] = ["q4", "q8", "f16"];
  const results = await Promise.all(
    candidates.map(async (id): Promise<ProbedVariant> => {
      const bundleUrl = `${baseUrl}${id}/`;
      const [codecOk, lmOk] = await Promise.all([
        manifestExists(`${bundleUrl}codec/manifest.json`),
        manifestExists(`${bundleUrl}lm/manifest.json`),
      ]);
      return { id, available: codecOk && lmOk, bundleUrl: codecOk && lmOk ? bundleUrl : null };
    })
  );

  if (results.some((r) => r.available)) {
    return results;
  }

  // Fallback for direct single-bundle directories (e.g. pointing straight at a voice-cli prep output).
  try {
    const [codecResp, lmResp] = await Promise.all([
      fetch(`${baseUrl}codec/manifest.json`, { cache: "no-store" }),
      fetch(`${baseUrl}lm/manifest.json`, { cache: "no-store" }),
    ]);
    if (codecResp.ok && lmResp.ok) {
      const lmJson = (await lmResp.json()) as { dtype?: string };
      const dtype = String(lmJson.dtype || "q4").toLowerCase();
      return candidates.map((id) => ({
        id,
        available: id === dtype,
        bundleUrl: id === dtype ? baseUrl : null,
      }));
    }
  } catch {
    // Ignore probe errors; caller surfaces load error when user initiates load.
  }

  return results;
}
