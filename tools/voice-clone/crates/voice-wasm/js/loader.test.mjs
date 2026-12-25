import assert from "node:assert/strict";
import test from "node:test";
import {
  SHARED_CODEC_12HZ_SHA256,
  autoBackendPrefersCpu,
  createShardCacheStore,
  inspectShardCache,
  loadVoiceCloneBundle,
  normalizeModelId,
  sha256HexBytes,
  synthesizeWithTelemetry,
  isSynthesisCancelled,
} from "./loader.js";

async function makeShard(tag, length = 32) {
  const bytes = new Uint8Array(length);
  const enc = new TextEncoder().encode(tag);
  bytes.set(enc.subarray(0, length));
  return {
    bytes,
    sha256: await sha256HexBytes(bytes),
  };
}

async function buildFixtures() {
  const codecShards = [];
  for (let i = 0; i < 6; i += 1) {
    codecShards.push(await makeShard(`codec-12hz-${i}`, 64));
  }
  const m5Shards = [];
  for (let i = 0; i < 5; i += 1) {
    m5Shards.push(await makeShard(`m5-lm-${i}`, 64));
  }
  const qwenShards = [];
  for (let i = 0; i < 27; i += 1) {
    qwenShards.push(await makeShard(`qwen3-lm-${i}`, 64));
  }

  const codecManifest = {
    schema_version: 2,
    package_kind: "shared-codec-12hz",
    dtype: "q4",
    shared_codec_12hz: {
      codec_id: "qwen3-tts-tokenizer-12hz-v2",
      upstream_safetensors_sha256: SHARED_CODEC_12HZ_SHA256,
      cache_namespace: `shared-codec-12hz/${SHARED_CODEC_12HZ_SHA256}/q4-g32-v2`,
    },
    shards: codecShards.map((s, index) => ({
      index,
      path: `shards/${s.sha256}.bin`,
      bytes: s.bytes.byteLength,
      sha256: s.sha256,
    })),
  };
  const m5Manifest = {
    schema_version: 2,
    package_kind: "m5-tts-lm",
    dtype: "q4",
    shards: m5Shards.map((s, index) => ({
      index,
      path: `shards/${s.sha256}.bin`,
      bytes: s.bytes.byteLength,
      sha256: s.sha256,
    })),
  };
  const qwenManifest = {
    schema_version: 2,
    package_kind: "qwen3-tts-lm",
    dtype: "q4",
    shards: qwenShards.map((s, index) => ({
      index,
      path: `shards/${s.sha256}.bin`,
      bytes: s.bytes.byteLength,
      sha256: s.sha256,
    })),
  };

  const files = new Map();
  const enc = (obj) => new TextEncoder().encode(JSON.stringify(obj));
  files.set("codec/manifest.json", enc(codecManifest));
  files.set("lm/manifest.json", enc(m5Manifest));
  files.set("lm/config.json", enc({ model: "m5" }));
  files.set("lm/conditioning.json", enc({ langs: ["en", "ko"] }));
  files.set("lm/tokenizer/tokenizer.json", enc({ version: "1.0" }));
  files.set("qwen3-tts-0.6b/lm/manifest.json", enc(qwenManifest));
  files.set("qwen3-tts-0.6b/lm/config.json", enc({ model_type: "qwen3_tts" }));
  files.set("qwen3-tts-0.6b/lm/tokenizer/tokenizer.json", enc({ version: "1.0" }));

  for (const s of codecShards) {
    files.set(`codec/shards/${s.sha256}.bin`, s.bytes);
  }
  for (const s of m5Shards) {
    files.set(`lm/shards/${s.sha256}.bin`, s.bytes);
  }
  for (const s of qwenShards) {
    files.set(`qwen3-tts-0.6b/lm/shards/${s.sha256}.bin`, s.bytes);
  }

  return { files, codecShards, m5Shards, qwenShards };
}

function makeFakeWasm(events) {
  return {
    wasm_memory_bytes: () => 16 * 1024 * 1024,
    WasmVoiceEngine: {
      async create(backend) {
        events.push(`create:${backend}`);
        let codecCount = 0;
        let lmCount = 0;
        return {
          runtime_info: () => ({ backend: "cpu", requestedBackend: backend }),
          begin_codec_load: () => {
            codecCount = 0;
          },
          push_codec_shard: () => {
            codecCount += 1;
            return { shards_loaded: codecCount, total_shards: 6, wasmMemoryBytes: 16 * 1024 * 1024 };
          },
          finish_codec_load: () => ({ maxTensorBufferBytes: 18_874_368, wasmMemoryBytes: 16 * 1024 * 1024 }),
          begin_lm_load: () => {
            lmCount = 0;
            events.push("begin_lm:m5");
          },
          begin_qwen3_lm_load: () => {
            lmCount = 0;
            events.push("begin_lm:qwen3");
          },
          push_lm_shard: () => {
            lmCount += 1;
            return { shards_loaded: lmCount, total_shards: lmCount, wasmMemoryBytes: 16 * 1024 * 1024 };
          },
          finish_lm_load: () => ({
            maxTensorBufferBytes: 16_777_216,
            hostEmbeddingBytes: 1024,
            wasmMemoryBytes: 16 * 1024 * 1024,
          }),
          unload_all: () => {
            events.push("unload_all");
          },
          free: () => {
            events.push("free");
          },
        };
      },
    },
  };
}

test("normalizeModelId handles aliases and rejects unknown ids", () => {
  assert.equal(normalizeModelId(""), "m5-tts-50m");
  assert.equal(normalizeModelId("m5-tts-50m"), "m5-tts-50m");
  assert.equal(normalizeModelId("qwen3"), "qwen3-tts-0.6b");
  assert.equal(normalizeModelId("qwen3-tts-0.6b"), "qwen3-tts-0.6b");
  assert.equal(normalizeModelId("gpt-sovits-v2proplus"), "gpt-sovits-v2proplus");
  assert.equal(normalizeModelId("gsv"), "gpt-sovits-v2proplus");
  assert.equal(normalizeModelId("gpt-sovits"), "gpt-sovits-v2proplus");
  assert.throws(() => normalizeModelId("nonexistent"));
});

async function buildGsvFixtures() {
  const stageNames = ["cnhubert", "eres2netv2", "t2s", "sovits"];
  const counts = { cnhubert: 3, eres2netv2: 1, t2s: 2, sovits: 3 };
  const shards = [];
  const stages = [];
  const files = new Map();
  let idx = 0;
  for (const st of stageNames) {
    const indices = [];
    let totalBytes = 0;
    for (let i = 0; i < counts[st]; i += 1) {
      const s = await makeShard(`gsv-${st}-${i}`, 64);
      shards.push({
        index: idx,
        path: `shards/${s.sha256}.bin`,
        bytes: s.bytes.byteLength,
        sha256: s.sha256,
        tensor_count: 1,
        stage: st,
      });
      files.set(`gpt-sovits-v2proplus/shards/${s.sha256}.bin`, s.bytes);
      indices.push(idx);
      totalBytes += s.bytes.byteLength;
      idx += 1;
    }
    stages.push({
      stage: st,
      shard_indices: indices,
      shard_count: indices.length,
      total_tensors: indices.length,
      total_elements: 16,
      total_shard_bytes: totalBytes,
      min_shard_bytes: 64,
      max_shard_bytes: 64,
      max_tensor_buffer_bytes: 64,
    });
  }
  const manifest = {
    schema_version: 2,
    package_kind: "gpt-sovits-v2proplus",
    dtype: "q4",
    max_tensor_buffer_bytes: 64,
    shards,
    stages,
  };
  const config = {
    model_type: "gpt_sovits_v2proplus",
    native_sample_rate_hz: 32000,
    ssl_sample_rate_hz: 16000,
    symbols_v2_sha256: "0".repeat(64),
    roberta_omitted: true,
  };
  const enc = (o) => new TextEncoder().encode(JSON.stringify(o));
  files.set("gpt-sovits-v2proplus/manifest.json", enc(manifest));
  files.set("gpt-sovits-v2proplus/config.json", enc(config));
  return { files, manifest };
}

function makeFakeGsvWasm(events, state, opts = {}) {
  return {
    wasm_memory_bytes: () => 20 * 1024 * 1024,
    WasmVoiceEngine: {
      async create(backend) {
        events.push(`create:${backend}`);
        let activeStage = null;
        let pushedInStage = 0;
        let cancelRequested = false;
        const enterStage = (st) => {
          assert.equal(activeStage, null, `stage ${activeStage} was not unloaded before ${st}`);
          activeStage = st;
          pushedInStage = 0;
          state.maxConcurrentStages = Math.max(state.maxConcurrentStages, 1);
          events.push(`stage_begin:${st}`);
        };
        const exitStage = (st) => {
          assert.equal(activeStage, st);
          activeStage = null;
          events.push(`stage_unload:${st}`);
        };
        return {
          runtime_info: () => ({ backend: "cpu", requestedBackend: backend }),
          begin_codec_load: () => {},
          push_codec_shard: (idx) => ({
            shards_loaded: idx + 1,
            total_shards: 6,
            wasmMemoryBytes: 16 * 1024 * 1024,
          }),
          finish_codec_load: () => ({ maxTensorBufferBytes: 18_874_368, wasmMemoryBytes: 16 * 1024 * 1024 }),
          begin_lm_load: () => {
            events.push("begin_lm:m5");
          },
          begin_qwen3_lm_load: () => {
            events.push("begin_lm:qwen3");
          },
          push_lm_shard: (idx) => ({
            shards_loaded: idx + 1,
            total_shards: idx + 1,
            wasmMemoryBytes: 16 * 1024 * 1024,
          }),
          finish_lm_load: () => ({
            maxTensorBufferBytes: 16_777_216,
            hostEmbeddingBytes: 1024,
            wasmMemoryBytes: 16 * 1024 * 1024,
          }),
          configure_gptsovits: () => {
            events.push("configure_gptsovits");
            return { ready: true, wasmMemoryBytes: 20 * 1024 * 1024 };
          },
          gsv_prepare_synthesis: () => {
            cancelRequested = false;
            events.push("gsv_prepare");
            return { ready: true, wasmMemoryBytes: 21 * 1024 * 1024 };
          },
          gsv_begin_stage: (st) => {
            enterStage(st);
          },
          gsv_push_stage_shard: () => {
            pushedInStage += 1;
            return { shards_loaded: pushedInStage, total_shards: pushedInStage, wasmMemoryBytes: 24 * 1024 * 1024 };
          },
          gsv_run_stage2_hubert: async () => {
            exitStage("cnhubert");
            return { refFrames: 10, hubertMs: 12, wasmMemoryBytes: 22 * 1024 * 1024 };
          },
          gsv_run_stage2_sv: async () => {
            exitStage("eres2netv2");
            return { speakerEncoderMs: 8, wasmMemoryBytes: 22 * 1024 * 1024 };
          },
          gsv_run_stage3_t2s: async (onProg, shouldCancel) => {
            if (opts.cancelInT2s && ((shouldCancel && shouldCancel()) || cancelRequested)) {
              exitStage("t2s");
              const err = new Error("SYNTHESIS_CANCELLED: synthesis cancelled");
              err.name = "AbortError";
              throw err;
            }
            if (onProg) {
              onProg({ stage: "generating", framesGenerated: 12, maxFrames: 300 });
            }
            exitStage("t2s");
            return { framesGenerated: 12, eosHit: true, lmReadbacks: 3, lmBatchFrames: 4, lmMs: 25, wasmMemoryBytes: 22 * 1024 * 1024 };
          },
          gsv_run_stage4_sovits: async () => {
            exitStage("sovits");
            return {
              wavBytes: new Uint8Array(64),
              metrics: {
                model: "gpt-sovits-v2proplus",
                backend: "cpu",
                lang: "ko",
                refFrames: 10,
                frames: 12,
                framesGenerated: 12,
                eosHit: true,
                silenceGuardTriggered: false,
                lmReadbacks: 3,
                lmBatchFrames: 4,
                greedy: false,
                temperature: 1.0,
                topK: 15,
                repetitionPenalty: 1.35,
                seed: 42,
                maxFrames: 300,
                encodeMs: 20,
                speakerEncoderMs: 8,
                codecEncodeMs: 12,
                lmMs: 25,
                decodeMs: 18,
                totalInferMs: 63,
                audioDurationSec: 0.48,
                rtf: 0.1313,
                sampleRate: 32000,
                numSamples: 15360,
                rmsDbfs: -20,
                peakDbfs: -3,
                clippingSamples: 0,
                wavSha256: "a".repeat(64),
                wasmMemoryBytes: 20 * 1024 * 1024,
                peakWasmBytes: 24 * 1024 * 1024,
                maxTensorBufferBytes: 64,
                hostEmbeddingBytes: 0,
              },
            };
          },
          gsv_abort_session: () => {
            activeStage = null;
            events.push("gsv_abort_session");
          },
          request_cancel: () => {
            cancelRequested = true;
            events.push("request_cancel");
          },
          unload_all: () => {
            activeStage = null;
            events.push("unload_all");
          },
          free: () => {
            events.push("free");
          },
        };
      },
    },
  };
}

test("GPT-SoVITS staged synthesis loads/unloads 1 stage at a time, 32 kHz, warm=0 net, 3-model codec 6/6 preserved", async () => {
  const base = await buildFixtures();
  const gsv = await buildGsvFixtures();
  const allFiles = new Map([...base.files, ...gsv.files]);
  const store = await createShardCacheStore("auto");
  const events = [];
  const state = { maxConcurrentStages: 0 };
  const wasmModule = makeFakeGsvWasm(events, state);

  const origFetch = globalThis.fetch;
  const fetchedPaths = [];
  globalThis.fetch = async (url) => {
    const u = new URL(url);
    const rel = u.pathname.replace(/^\/primary\//, "");
    fetchedPaths.push(rel);
    const data = allFiles.get(rel);
    return data ? new Response(data.slice(), { status: 200 }) : new Response("nf", { status: 404 });
  };

  try {
    // 1. M5 cold caches shared 12Hz codec (6/6)
    const m5 = await loadVoiceCloneBundle({
      wasmModule,
      modelId: "m5-tts-50m",
      modelBaseUrl: "https://mock.local/primary/",
      modelMirrorUrl: "https://mock.local/mirror/",
      backend: "cpu",
      cacheStore: store,
    });
    assert.equal(m5.loadStats.codecShardsNetwork, 6);

    // 2. Switch to GPT-SoVITS v2ProPlus
    fetchedPaths.length = 0;
    const gsvLoaded = await loadVoiceCloneBundle({
      wasmModule,
      modelId: "gpt-sovits-v2proplus",
      modelBaseUrl: "https://mock.local/primary/",
      modelMirrorUrl: "https://mock.local/mirror/",
      backend: "cpu",
      cacheStore: store,
      previousLoaded: m5,
    });
    assert.equal(gsvLoaded.loadStats.modelShardsTotal, 9);
    assert.equal(gsvLoaded.loadStats.modelShardsNetwork, 9);
    assert.equal(gsvLoaded.loadStats.sampleRate, 32000);
    assert.equal(gsvLoaded.loadStats.stagedExecution, true);

    // 3. Synthesize stage-by-stage (warm cache -> 0 network calls during synth)
    fetchedPaths.length = 0;
    const stagesSeen = [];
    const { wavBytes, telemetry } = await synthesizeWithTelemetry(gsvLoaded, {
      refWavBytes: new Uint8Array(16),
      refText: "참고 문장.",
      targetText: "합성 문장.",
      options: { lang: "ko" },
      onProgress: (ev) => stagesSeen.push(ev.subStage || ev.stage),
    });
    assert.equal(wavBytes.byteLength, 64);
    assert.equal(telemetry.sampleRate, 32000);
    assert.equal(telemetry.eosHit, true);
    assert.equal(telemetry.hubertMs, 12);
    assert.equal(state.maxConcurrentStages, 1);
    assert.equal(fetchedPaths.length, 0);
    assert.deepEqual(stagesSeen, ["cnhubert", "eres2netv2", "t2s", "sovits"]);
    assert.deepEqual(
      events.filter((e) => e.startsWith("stage_")),
      [
        "stage_begin:cnhubert",
        "stage_unload:cnhubert",
        "stage_begin:eres2netv2",
        "stage_unload:eres2netv2",
        "stage_begin:t2s",
        "stage_unload:t2s",
        "stage_begin:sovits",
        "stage_unload:sovits",
      ]
    );

    // 4. Switch to Qwen3 -> shared 12Hz codec MUST still be 6/6 cached (0 B re-download)!
    fetchedPaths.length = 0;
    const qwen = await loadVoiceCloneBundle({
      wasmModule,
      modelId: "qwen3-tts-0.6b",
      modelBaseUrl: "https://mock.local/primary/",
      modelMirrorUrl: "https://mock.local/mirror/",
      backend: "cpu",
      cacheStore: store,
      previousLoaded: gsvLoaded,
    });
    assert.equal(qwen.loadStats.codecShardsCached, 6);
    assert.equal(qwen.loadStats.codecShardsNetwork, 0);
    assert.equal(qwen.loadStats.codecBytesRedownloaded, 0);
    assert.equal(fetchedPaths.filter((p) => p.startsWith("codec/shards/")).length, 0);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("GPT-SoVITS failover (HTTP 503 + SHA-256 mismatch) and AbortController cancel invoke gsv_abort_session", async () => {
  const gsv = await buildGsvFixtures();
  const corruptRel = `gpt-sovits-v2proplus/${gsv.manifest.shards[0].path}`;
  const store = await createShardCacheStore("auto");
  const events = [];
  const state = { maxConcurrentStages: 0 };
  const wasmModule = makeFakeGsvWasm(events, state, { cancelInT2s: true });

  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    const u = new URL(url);
    if (u.pathname.startsWith("/primary/")) {
      const rel = u.pathname.slice("/primary/".length);
      if (rel === corruptRel) {
        const bad = gsv.files.get(rel).slice();
        bad[0] ^= 0xff;
        return new Response(bad, { status: 200 });
      }
      if (rel === `gpt-sovits-v2proplus/${gsv.manifest.shards[1].path}`) {
        return new Response("unavailable", { status: 503 });
      }
      const data = gsv.files.get(rel);
      return data ? new Response(data.slice(), { status: 200 }) : new Response("nf", { status: 404 });
    }
    if (u.pathname.startsWith("/mirror/")) {
      const rel = u.pathname.slice("/mirror/".length);
      const data = gsv.files.get(rel);
      return data ? new Response(data.slice(), { status: 200 }) : new Response("nf", { status: 404 });
    }
    return new Response("bad", { status: 404 });
  };

  try {
    const loaded = await loadVoiceCloneBundle({
      wasmModule,
      modelId: "gpt-sovits-v2proplus",
      modelBaseUrl: "https://mock.local/primary/",
      modelMirrorUrl: "https://mock.local/mirror/",
      backend: "cpu",
      cacheStore: store,
    });
    assert.equal(loaded.loadStats.sha256Failures, 1);
    assert.equal(loaded.loadStats.shardFailovers, 2);
    assert.equal(loaded.loadStats.mirrorShardHits, 2);
    assert.equal(loaded.loadStats.activeSource, "Primary (R2) + Mirror (HF)");

    const ac = new AbortController();
    ac.abort();
    await assert.rejects(
      () =>
        synthesizeWithTelemetry(loaded, {
          refWavBytes: new Uint8Array(16),
          refText: "참고.",
          targetText: "대상.",
          signal: ac.signal,
        }),
      (err) => isSynthesisCancelled(err)
    );
    assert.ok(events.includes("gsv_abort_session"));
    assert.ok(events.includes("request_cancel"));
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("M5 cold -> Qwen3 switch (6/6 codec hit, 0 B redownloaded) -> M5 warm (net=0) with teardown", async () => {
  const { files } = await buildFixtures();
  const store = await createShardCacheStore("auto");
  const events = [];
  const wasmModule = makeFakeWasm(events);

  const origFetch = globalThis.fetch;
  const fetchedPaths = [];
  globalThis.fetch = async (url) => {
    const u = new URL(url);
    const rel = u.pathname.replace(/^\/primary\//, "");
    fetchedPaths.push(rel);
    const data = files.get(rel);
    if (!data) {
      return new Response("not found", { status: 404 });
    }
    return new Response(data.slice(), { status: 200 });
  };

  try {
    // 1. M5 cold load
    const m5Cold = await loadVoiceCloneBundle({
      wasmModule,
      modelId: "m5-tts-50m",
      modelBaseUrl: "https://mock.local/primary/",
      modelMirrorUrl: "https://mock.local/mirror/",
      backend: "cpu",
      cacheStore: store,
    });
    assert.equal(m5Cold.loadStats.codecShardsTotal, 6);
    assert.equal(m5Cold.loadStats.codecShardsCached, 0);
    assert.equal(m5Cold.loadStats.codecShardsNetwork, 6);
    assert.equal(m5Cold.loadStats.modelShardsTotal, 5);
    assert.equal(m5Cold.loadStats.modelShardsNetwork, 5);
    assert.equal(m5Cold.loadStats.activeSource, "Primary (R2)");
    assert.equal(m5Cold.loadStats.codecBytesRedownloaded, 6 * 64);

    // 2. Switch to Qwen3 reusing shared 12Hz codec cache
    fetchedPaths.length = 0;
    const qwen = await loadVoiceCloneBundle({
      wasmModule,
      modelId: "qwen3-tts-0.6b",
      modelBaseUrl: "https://mock.local/primary/",
      modelMirrorUrl: "https://mock.local/mirror/",
      backend: "cpu",
      cacheStore: store,
      previousLoaded: m5Cold,
    });
    assert.ok(events.includes("unload_all"));
    assert.ok(events.includes("free"));
    assert.ok(events.includes("begin_lm:qwen3"));
    assert.equal(qwen.loadStats.codecShardsTotal, 6);
    assert.equal(qwen.loadStats.codecShardsCached, 6);
    assert.equal(qwen.loadStats.codecShardsNetwork, 0);
    assert.equal(qwen.loadStats.codecBytesRedownloaded, 0);
    assert.equal(qwen.loadStats.codecSource, "Browser Cache");
    assert.equal(qwen.loadStats.modelShardsTotal, 27);
    assert.equal(qwen.loadStats.modelShardsNetwork, 27);
    assert.equal(fetchedPaths.filter((p) => p.startsWith("codec/shards/")).length, 0);
    assert.equal(fetchedPaths.filter((p) => p.startsWith("qwen3-tts-0.6b/lm/shards/")).length, 27);

    // 3. Switch back to M5 warm load (0 shard fetches)
    fetchedPaths.length = 0;
    const m5Warm = await loadVoiceCloneBundle({
      wasmModule,
      modelId: "m5-tts-50m",
      modelBaseUrl: "https://mock.local/primary/",
      modelMirrorUrl: "https://mock.local/mirror/",
      backend: "cpu",
      cacheStore: store,
      previousLoaded: qwen,
    });
    assert.equal(m5Warm.loadStats.codecShardsCached, 6);
    assert.equal(m5Warm.loadStats.codecShardsNetwork, 0);
    assert.equal(m5Warm.loadStats.modelShardsCached, 5);
    assert.equal(m5Warm.loadStats.modelShardsNetwork, 0);
    assert.equal(m5Warm.loadStats.cacheHit, true);
    assert.equal(m5Warm.loadStats.activeSource, "Browser Cache");
    assert.equal(fetchedPaths.filter((p) => p.endsWith(".bin")).length, 0);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("R2 Primary HTTP 503 and SHA-256 mismatch fail over to HF Mirror for both M5 and Qwen3", async () => {
  const { files, codecShards } = await buildFixtures();
  const store = await createShardCacheStore("auto");
  const wasmModule = makeFakeWasm([]);
  const corruptShardRel = `codec/shards/${codecShards[0].sha256}.bin`;

  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    const u = new URL(url);
    if (u.pathname.startsWith("/primary/")) {
      const rel = u.pathname.slice("/primary/".length);
      if (rel === corruptShardRel) {
        const bad = files.get(rel).slice();
        bad[0] ^= 0xff;
        return new Response(bad, { status: 200 });
      }
      if (rel.startsWith("qwen3-tts-0.6b/")) {
        return new Response("primary unavailable", { status: 503 });
      }
      const data = files.get(rel);
      return data ? new Response(data.slice(), { status: 200 }) : new Response("nf", { status: 404 });
    }
    if (u.pathname.startsWith("/mirror/")) {
      const rel = u.pathname.slice("/mirror/".length);
      const data = files.get(rel);
      return data ? new Response(data.slice(), { status: 200 }) : new Response("nf", { status: 404 });
    }
    return new Response("bad origin", { status: 404 });
  };

  try {
    const m5 = await loadVoiceCloneBundle({
      wasmModule,
      modelId: "m5-tts-50m",
      modelBaseUrl: "https://mock.local/primary/",
      modelMirrorUrl: "https://mock.local/mirror/",
      backend: "cpu",
      cacheStore: store,
    });
    assert.equal(m5.loadStats.sha256Failures, 1);
    assert.equal(m5.loadStats.shardFailovers, 1);
    assert.equal(m5.loadStats.mirrorShardHits, 1);
    assert.equal(m5.loadStats.activeSource, "Primary (R2) + Mirror (HF)");

    const qwen = await loadVoiceCloneBundle({
      wasmModule,
      modelId: "qwen3-tts-0.6b",
      modelBaseUrl: "https://mock.local/primary/",
      modelMirrorUrl: "https://mock.local/mirror/",
      backend: "cpu",
      cacheStore: store,
      previousLoaded: m5,
    });
    assert.equal(qwen.loadStats.codecShardsCached, 6);
    assert.equal(qwen.loadStats.codecShardsNetwork, 0);
    assert.equal(qwen.loadStats.modelShardsNetwork, 27);
    assert.equal(qwen.loadStats.mirrorShardHits, 27);
    assert.equal(qwen.loadStats.activeSource, "Mirror (HF)");
    assert.ok(qwen.loadStats.manifestFailovers >= 1);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("auto backend falls back to cpu when navigator.gpu.requestAdapter hangs", async () => {
  const { files } = await buildFixtures();
  const store = await createShardCacheStore("auto");
  const events = [];
  const wasmModule = makeFakeWasm(events);
  const origFetch = globalThis.fetch;
  const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      gpu: {
        requestAdapter: () => new Promise(() => {}),
      },
    },
  });
  globalThis.fetch = async (url) => {
    const rel = new URL(url).pathname.replace(/^\/primary\//, "");
    const data = files.get(rel);
    return data ? new Response(data.slice(), { status: 200 }) : new Response("nf", { status: 404 });
  };
  try {
    const loaded = await loadVoiceCloneBundle({
      wasmModule,
      modelId: "m5-tts-50m",
      modelBaseUrl: "https://mock.local/primary/",
      backend: "auto",
      gpuProbeTimeoutMs: 40,
      cacheStore: store,
    });
    assert.equal(events[0], "create:cpu");
    assert.equal(loaded.loadStats.requestedBackend, "auto");
    assert.equal(loaded.loadStats.backend, "cpu");
    assert.equal(loaded.loadStats.fallbackReason, "webgpu_adapter_timeout_40ms");
  } finally {
    globalThis.fetch = origFetch;
    if (origNavDesc) {
      Object.defineProperty(globalThis, "navigator", origNavDesc);
    }
  }
});

const PROBE_MODELS = [
  { modelId: "m5-tts-50m", codecSubPath: "codec/", lmSubPath: "lm/" },
  { modelId: "qwen3-tts-0.6b", codecSubPath: "codec/", lmSubPath: "qwen3-tts-0.6b/lm/" },
];

test("inspectShardCache reports cached shards without downloading weights", async () => {
  const { files } = await buildFixtures();
  const store = await createShardCacheStore("auto");
  const origFetch = globalThis.fetch;
  const fetchedPaths = [];
  globalThis.fetch = async (url) => {
    const rel = new URL(url).pathname.replace(/^\/primary\//, "");
    fetchedPaths.push(rel);
    const data = files.get(rel);
    return data ? new Response(data.slice(), { status: 200 }) : new Response("nf", { status: 404 });
  };
  const probe = () =>
    inspectShardCache({
      models: PROBE_MODELS,
      modelBaseUrl: "https://mock.local/primary/",
      cacheStore: store,
    });
  try {
    const cold = await probe();
    assert.equal(cold.codec.cachedShards, 0);
    assert.equal(cold.codec.totalShards, 6);
    assert.equal(cold.models["m5-tts-50m"].cachedShards, 0);

    await loadVoiceCloneBundle({
      wasmModule: makeFakeWasm([]),
      modelId: "m5-tts-50m",
      modelBaseUrl: "https://mock.local/primary/",
      backend: "cpu",
      cacheStore: store,
    });
    fetchedPaths.length = 0;
    const warm = await probe();
    assert.equal(warm.codec.cachedShards, 6);
    assert.equal(warm.models["m5-tts-50m"].cachedShards, 5);
    assert.equal(warm.models["m5-tts-50m"].cachedBytes, warm.models["m5-tts-50m"].totalBytes);
    assert.equal(warm.models["qwen3-tts-0.6b"].cachedShards, 0);
    assert.ok(fetchedPaths.every((p) => p.endsWith("manifest.json")), fetchedPaths.join());

    files.delete("qwen3-tts-0.6b/lm/manifest.json");
    const unknown = await probe();
    assert.equal(unknown.models["qwen3-tts-0.6b"], null);
    assert.equal(unknown.models["m5-tts-50m"].cachedShards, 5);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("aborting a load stops the in-flight fetch, frees the engine, and keeps verified shards", async () => {
  const { files } = await buildFixtures();
  const store = await createShardCacheStore("auto");
  const events = [];
  const abort = new AbortController();
  const origFetch = globalThis.fetch;
  const urls = [];
  let shardFetches = 0;
  let inflightAborted = false;
  globalThis.fetch = async (url, init) => {
    urls.push(String(url));
    const rel = new URL(url).pathname.replace(/^\/(primary|mirror)\//, "");
    if (rel.includes("/shards/")) {
      shardFetches += 1;
      if (shardFetches === 3) {
        return new Promise((_resolve, reject) => {
          init.signal.addEventListener("abort", () => {
            inflightAborted = true;
            reject(new DOMException("aborted", "AbortError"));
          });
          setTimeout(() => abort.abort(), 5);
        });
      }
    }
    const data = files.get(rel);
    return data ? new Response(data.slice(), { status: 200 }) : new Response("nf", { status: 404 });
  };
  const opts = {
    wasmModule: makeFakeWasm(events),
    modelId: "m5-tts-50m",
    modelBaseUrl: "https://mock.local/primary/",
    modelMirrorUrl: "https://mock.local/mirror/",
    backend: "cpu",
    cacheStore: store,
  };
  try {
    await assert.rejects(loadVoiceCloneBundle({ ...opts, signal: abort.signal }), {
      name: "AbortError",
    });
    assert.equal(inflightAborted, true);
    assert.ok(urls.every((u) => !u.includes("/mirror/")), "an abort must not fail over");
    assert.ok(events.includes("free"), "the partially loaded engine must be freed");

    const resumed = await loadVoiceCloneBundle(opts);
    assert.equal(resumed.loadStats.codecShardsCached, 2);
    assert.equal(resumed.loadStats.codecShardsNetwork, 4);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("auto backend prefers cpu on Firefox while an explicit webgpu request is honoured", async () => {
  const firefox = "Mozilla/5.0 (X11; Linux x86_64; rv:146.0) Gecko/20100101 Firefox/146.0";
  const chrome =
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36";
  const firefoxIos =
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) FxiOS/140.0 Mobile/15E148 Safari/605.1.15";
  assert.equal(autoBackendPrefersCpu(firefox), true);
  assert.equal(autoBackendPrefersCpu(chrome), false);
  assert.equal(autoBackendPrefersCpu(firefoxIos), false);
  assert.equal(autoBackendPrefersCpu(undefined), false);

  const { files } = await buildFixtures();
  const origFetch = globalThis.fetch;
  const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  let adapterRequests = 0;
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      userAgent: firefox,
      gpu: {
        requestAdapter: async () => {
          adapterRequests += 1;
          return {};
        },
      },
    },
  });
  globalThis.fetch = async (url) => {
    const data = files.get(new URL(url).pathname.replace(/^\/primary\//, ""));
    return data ? new Response(data.slice(), { status: 200 }) : new Response("nf", { status: 404 });
  };
  const load = async (backend) => {
    const events = [];
    const loaded = await loadVoiceCloneBundle({
      wasmModule: makeFakeWasm(events),
      modelId: "m5-tts-50m",
      modelBaseUrl: "https://mock.local/primary/",
      backend,
      cacheStore: await createShardCacheStore("auto"),
    });
    return { created: events[0], stats: loaded.loadStats };
  };
  try {
    const auto = await load("auto");
    assert.equal(auto.created, "create:cpu");
    assert.equal(auto.stats.fallbackReason, "firefox_webgpu_slower_than_cpu");
    assert.equal(adapterRequests, 0);
    assert.equal((await load("webgpu")).created, "create:webgpu");
  } finally {
    globalThis.fetch = origFetch;
    if (origNavDesc) {
      Object.defineProperty(globalThis, "navigator", origNavDesc);
    }
  }
});
