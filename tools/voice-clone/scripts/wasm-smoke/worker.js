import init, * as voiceWasm from "/pkg/voice_wasm.js";
import { loadVoiceCloneBundle, synthesizeWithTelemetry } from "/js/loader.js";

const PROMPTS = {
  en: {
    refFile: "en_ref.wav",
    langTag: "English",
    refText:
      "It is obviously unnecessary for us to point out how luminous these criticisms are, how delicate in expression.",
    targetText:
      "Hello, today we are testing real time voice cloning quality on local hardware.",
  },
  ko: {
    refFile: "ko_ref.wav",
    langTag: "Korean",
    refText:
      "한 잔의 커피가 소비자에게 전해지기 위해선 여러 차례의 공정을 거쳐야 한다.",
    targetText:
      "안녕하세요. 오늘은 로컬 음성 복제 모델의 한국어 품질을 테스트하고 있습니다.",
  },
};

self.onmessage = async (event) => {
  const msg = event.data || {};
  if (msg.type !== "run") {
    return;
  }
  try {
    self.postMessage({ type: "status", message: "initializing wasm module" });
    await init();

    const prompt = PROMPTS[msg.lang] || PROMPTS.en;
    const loaded = await loadVoiceCloneBundle({
      wasmModule: voiceWasm,
      modelBaseUrl: "/model/",
      backend: msg.backend || "auto",
      storage: msg.storage || "auto",
      clearCache: Boolean(msg.clearCache),
      onProgress: (p) => {
        self.postMessage({ type: "progress", progress: p });
      },
    });

    self.postMessage({
      type: "status",
      message: `loaded (${loaded.runtimeInfo.backend}), fetching ref audio`,
    });
    const refResp = await fetch(`/refs/${prompt.refFile}`, { cache: "no-store" });
    if (!refResp.ok) {
      throw new Error(`HTTP ${refResp.status} fetching /refs/${prompt.refFile}`);
    }
    const refWavBytes = new Uint8Array(await refResp.arrayBuffer());

    self.postMessage({ type: "status", message: "synthesizing speech" });
    const { wavBytes, telemetry } = await synthesizeWithTelemetry(loaded, {
      refWavBytes,
      refText: prompt.refText,
      targetText: prompt.targetText,
      options: {
        lang: prompt.langTag,
        greedy: Boolean(msg.greedy),
        temperature: 0.9,
        topk: 10,
        seed: Number(msg.seed || 42),
        minFrames: 6,
        maxFrames: 400,
        trimRefSilence: true,
      },
    });

    self.postMessage(
      {
        type: "done",
        telemetry,
        wavBytes,
      },
      [wavBytes.buffer]
    );
  } catch (err) {
    self.postMessage({
      type: "error",
      error: err && err.stack ? String(err.stack) : String(err),
    });
  }
};
