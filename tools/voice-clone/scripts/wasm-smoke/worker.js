import init, * as voiceWasm from "/pkg/voice_wasm.js";
import {
  isSynthesisCancelled,
  loadVoiceCloneBundle,
  requestEngineCancel,
  synthesizeWithTelemetry,
} from "/js/loader.js";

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

let activeLoaded = null;

self.onmessage = async (event) => {
  const msg = event.data || {};
  if (msg.type === "cancel") {
    requestEngineCancel(activeLoaded);
    return;
  }
  if (msg.type !== "run") {
    return;
  }
  const synthesisStages = [];
  const cancelAfterFrames =
    typeof msg.cancelAfterFrames === "number" && msg.cancelAfterFrames > 0
      ? msg.cancelAfterFrames
      : 0;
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
    activeLoaded = loaded;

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
    const options = {
      lang: prompt.langTag,
      greedy: Boolean(msg.greedy),
      temperature:
        typeof msg.temperature === "number" ? msg.temperature : 0.9,
      topK: typeof msg.topK === "number" ? msg.topK : 10,
      seed: Number(msg.seed || 42),
      minFrames: 6,
      maxFrames: typeof msg.maxFrames === "number" ? msg.maxFrames : 400,
      trimRefSilence: true,
    };
    if (typeof msg.batchFrames === "number" && msg.batchFrames > 0) {
      options.batchFrames = msg.batchFrames;
    }

    const { wavBytes, telemetry } = await synthesizeWithTelemetry(loaded, {
      refWavBytes,
      refText: prompt.refText,
      targetText: prompt.targetText,
      options,
      onProgress: (stageEv) => {
        synthesisStages.push(stageEv);
        self.postMessage({ type: "synth_progress", progress: stageEv });
        if (
          cancelAfterFrames > 0 &&
          stageEv.stage === "generating" &&
          stageEv.framesGenerated >= cancelAfterFrames
        ) {
          requestEngineCancel(loaded);
        }
      },
    });

    telemetry.synthesisStages = synthesisStages;
    self.postMessage(
      {
        type: "done",
        telemetry,
        wavBytes,
      },
      [wavBytes.buffer]
    );
  } catch (err) {
    if (isSynthesisCancelled(err)) {
      self.postMessage({
        type: "cancelled",
        loadStats: activeLoaded ? activeLoaded.loadStats : null,
        synthesisStages,
        error: err && err.message ? String(err.message) : String(err),
      });
      return;
    }
    self.postMessage({
      type: "error",
      error: err && err.stack ? String(err.stack) : String(err),
    });
  } finally {
    activeLoaded = null;
  }
};
