import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, statSync } from "node:fs";
import test from "node:test";
import { STRINGS, type StringKey } from "../src/i18n.ts";
import { PREVIEWS } from "../src/previews.ts";

const root = new URL("../", import.meta.url);
const read = (path: string) => readFileSync(new URL(path, root), "utf8");
const html = read("index.html");
const css = read("src/styles.css");
const code = read("src/main.ts") + read("src/flow.ts");

/** Element ids that external end-to-end scripts have relied on since the first web release. */
const STABLE_IDS = `
  advanced-details advanced-summary app-subtitle app-title
  auto-trim-checkbox auto-trim-label backend-badge backend-select
  backend-select-label cache-badges cache-hit-badge cancel-btn
  clear-cache-btn codec-id-footer download-wav-btn endpoint-settings-details
  endpoint-settings-summary error-banner footer-note greedy-checkbox
  greedy-label lang-btn-en lang-btn-ko loader-privacy-copy
  load-model-btn load-privacy-note load-progress-bar load-progress-detail
  load-progress-track load-sample-url-btn load-status-text m5-meta
  m5-status-pill max-frames-input max-frames-label mic-btn
  mic-timer model-base-input model-base-label model-card-gptsovits
  model-card-m5 model-card-qwen3 model-grid model-mirror-input
  model-mirror-label model-section-desc model-section-title out-audio
  out-duration-label output-section-title out-waveform-canvas out-wave-label
  preset-label quick-sample-en-btn quick-sample-ko-btn quick-try-desc
  quick-try-title qwen-meta qwen-mode-hint qwen-mode-icl-btn
  qwen-mode-xvector-btn qwen-note qwen-status-pill qwen-variant-select
  ref-audio ref-duration-label ref-file-input ref-format-badge
  ref-preset-select ref-section-title ref-source-info ref-text-input
  ref-text-label ref-waveform-canvas ref-wave-label reset-endpoints-btn
  sample-en-btn sample-ko-btn sample-url-input sample-url-summary
  seed-input seed-label shard-source-badge shared-codec-badge
  shared-codec-banner shared-codec-banner-detail shared-codec-banner-text sovits-meta
  sovits-note sovits-status-pill sovits-variant-label sovits-variant-select
  stage-decoding stage-decoding-label stage-encoding stage-encoding-label
  stage-generating stage-generating-label stage-stepper stage-sv
  stage-sv-label storage-select storage-select-label synthesize-btn
  synth-section-title synth-status-text target-lang-label target-lang-select
  target-text-input target-text-label t-backend t-breakdown
  t-cache t-decode telemetry-grid temp-input
  temp-label t-encode t-failovers t-label-backend
  t-label-breakdown t-label-cache t-label-decode t-label-encode
  t-label-failovers t-label-lm t-label-load t-label-mem
  t-label-rtf t-label-source t-label-syncs t-lm
  t-load t-mem topk-input topk-label
  trim-end-label trim-end-range trim-end-val trim-start-label
  trim-start-range trim-start-val t-rtf try-sample-btn
  t-source t-syncs upload-btn-text variant-label
  variant-select
`.trim().split(/\s+/);

test("every stable element id exists exactly once", () => {
  const found = [...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]);
  assert.equal(new Set(found).size, found.length, "duplicate ids");
  assert.deepEqual(STABLE_IDS.filter((id) => !found.includes(id)), []);
});

test("every string key in the page exists in Korean and English, and none is unused", () => {
  assert.deepEqual(Object.keys(STRINGS.ko).sort(), Object.keys(STRINGS.en).sort());
  const used = [...html.matchAll(/data-t[ap]?="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(used.filter((k) => !(k in STRINGS.en)), []);
  const unused = Object.keys(STRINGS.en).filter(
    (k) => !used.includes(k) && !new RegExp(`"${k}"`).test(code) && !/^step[123]$/.test(k)
  );
  assert.deepEqual(unused, []);
  for (const key of Object.keys(STRINGS.ko) as StringKey[]) {
    assert.ok(STRINGS.ko[key].trim() && STRINGS.en[key].trim(), key);
  }
});

test("the page never calls APIs that the embed sandbox blocks", () => {
  for (const file of readdirSync(new URL("src/", root)).filter((f) => f.endsWith(".ts"))) {
    assert.doesNotMatch(read(`src/${file}`), /\b(alert|confirm|prompt)\(|window\.open\(/, file);
  }
  assert.doesNotMatch(html, /target="_blank"/);
});

test("NeoDunggeunmo Pro ships unmodified, with its licence, at regular weight only", () => {
  const font = readFileSync(new URL("public/fonts/NeoDunggeunmoPro-Regular.woff2", root));
  assert.equal(font.byteLength, 38_144);
  assert.equal(
    createHash("sha256").update(font).digest("hex"),
    "b6b28ef07a91a889587b3f2485ad77d3cd116456f8bfbc50a271cbe90b39535d"
  );
  assert.match(read("public/licenses.html"), /SIL OPEN FONT LICENSE Version 1\.1/);
  const headings = [...css.matchAll(/font: (\d+) (\d+)px\/[\d.]+(?:px)? var\(--head\);([^}]*)/g)];
  assert.ok(headings.length >= 3);
  for (const [rule, weight, size, rest] of headings) {
    assert.equal(weight, "400", rule);
    assert.equal(Number(size) % 16, 0, rule);
    assert.match(rest, /font-synthesis: none/, rule);
  }
});

test("each language's preview pair stays small enough to play before any model download", () => {
  for (const [lang, pair] of Object.entries(PREVIEWS)) {
    const bytes = [pair.refUrl, pair.cloneUrl].map((url) => statSync(new URL(`public/${url}`, root)).size);
    assert.ok(bytes[0] + bytes[1] < 100_000, `${lang}: ${bytes.join(" + ")} bytes`);
    assert.equal(pair.refPeaks.length, 160);
    assert.equal(pair.clonePeaks.length, 160);
  }
});
