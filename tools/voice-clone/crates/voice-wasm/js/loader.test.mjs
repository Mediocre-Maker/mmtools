import assert from "node:assert/strict";
import test from "node:test";
import {
  SHARED_CODEC_12HZ_SHA256,
  createShardCacheStore,
  loadVoiceCloneBundle,
  normalizeModelId,
  sha256HexBytes,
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
  assert.throws(() => normalizeModelId("nonexistent"));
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
