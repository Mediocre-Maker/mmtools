export const TARGET_SAMPLE_RATE = 24_000;
const AUTO_TRIM_RMS_THRESH = 0.01;
const AUTO_TRIM_PAD_MS = 80;

export interface DecodedReferenceAudio {
  samples24k: Float32Array;
  monoNative: Float32Array;
  sourceSampleRate: number;
  sourceChannels: number;
  rawDurationSec: number;
  autoTrimStartSec: number;
  autoTrimEndSec: number;
  autoTrimmed: boolean;
}

export interface AutoTrimResult {
  startSec: number;
  endSec: number;
  trimmed: boolean;
}

interface ParsedWavInfo {
  sampleRate: number;
  channels: number;
  samplesMono: Float32Array<ArrayBuffer>;
}

function tryDecodeRiffWav(buffer: ArrayBuffer): ParsedWavInfo | null {
  if (buffer.byteLength < 44) {
    return null;
  }
  const view = new DataView(buffer);
  const riff =
    String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  const wave =
    String.fromCharCode(view.getUint8(8), view.getUint8(9), view.getUint8(10), view.getUint8(11));
  if (riff !== "RIFF" || wave !== "WAVE") {
    return null;
  }

  let offset = 12;
  let audioFormat = 0;
  let channels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= buffer.byteLength) {
    const chunkId = String.fromCharCode(
      view.getUint8(offset),
      view.getUint8(offset + 1),
      view.getUint8(offset + 2),
      view.getUint8(offset + 3)
    );
    const chunkSize = view.getUint32(offset + 4, true);
    const bodyStart = offset + 8;
    if (bodyStart + chunkSize > buffer.byteLength) {
      break;
    }
    if (chunkId === "fmt " && chunkSize >= 16) {
      audioFormat = view.getUint16(bodyStart, true);
      channels = view.getUint16(bodyStart + 2, true);
      sampleRate = view.getUint32(bodyStart + 4, true);
      bitsPerSample = view.getUint16(bodyStart + 14, true);
    } else if (chunkId === "data") {
      dataOffset = bodyStart;
      dataSize = chunkSize;
    }
    offset = bodyStart + chunkSize + (chunkSize % 2);
  }

  if (channels === 0 || sampleRate === 0 || dataOffset < 0 || dataSize <= 0) {
    return null;
  }
  if (audioFormat !== 1 && audioFormat !== 3) {
    return null;
  }

  const bytesPerSample = bitsPerSample / 8;
  if (!Number.isInteger(bytesPerSample) || bytesPerSample <= 0) {
    return null;
  }
  const frameSize = bytesPerSample * channels;
  const frameCount = Math.floor(dataSize / frameSize);
  const mono = new Float32Array(frameCount);

  for (let i = 0; i < frameCount; i++) {
    let sum = 0;
    const frameBase = dataOffset + i * frameSize;
    for (let ch = 0; ch < channels; ch++) {
      const pos = frameBase + ch * bytesPerSample;
      let sample = 0;
      if (audioFormat === 3 && bitsPerSample === 32) {
        sample = view.getFloat32(pos, true);
      } else if (audioFormat === 1 && bitsPerSample === 8) {
        sample = (view.getUint8(pos) - 128) / 128;
      } else if (audioFormat === 1 && bitsPerSample === 16) {
        sample = view.getInt16(pos, true) / 32768;
      } else if (audioFormat === 1 && bitsPerSample === 24) {
        const b0 = view.getUint8(pos);
        const b1 = view.getUint8(pos + 1);
        const b2 = view.getUint8(pos + 2);
        let val = (b2 << 16) | (b1 << 8) | b0;
        if (val & 0x800000) {
          val |= ~0xffffff;
        }
        sample = val / 8388608;
      } else if (audioFormat === 1 && bitsPerSample === 32) {
        sample = view.getInt32(pos, true) / 2147483648;
      } else {
        return null;
      }
      sum += sample;
    }
    mono[i] = sum / channels;
  }

  return { sampleRate, channels, samplesMono: mono };
}

function resampleLinear(input: Float32Array, srcRate: number, dstRate: number): Float32Array {
  if (srcRate === dstRate || input.length === 0) {
    return input.slice();
  }
  const outLen = Math.max(1, Math.round((input.length * dstRate) / srcRate));
  const out = new Float32Array(outLen);
  const ratio = srcRate / dstRate;
  for (let i = 0; i < outLen; i++) {
    const srcPos = i * ratio;
    const idx = Math.floor(srcPos);
    const frac = srcPos - idx;
    const s0 = input[Math.min(idx, input.length - 1)];
    const s1 = input[Math.min(idx + 1, input.length - 1)];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

async function resampleViaOfflineContext(
  mono: Float32Array,
  srcRate: number,
  dstRate: number
): Promise<Float32Array> {
  if (srcRate === dstRate) {
    return mono.slice();
  }
  const OfflineCtx =
    window.OfflineAudioContext ||
    (window as unknown as { webkitOfflineAudioContext?: typeof OfflineAudioContext })
      .webkitOfflineAudioContext;
  if (!OfflineCtx) {
    return resampleLinear(mono, srcRate, dstRate);
  }
  try {
    const targetFrames = Math.max(1, Math.ceil((mono.length * dstRate) / srcRate));
    const offline = new OfflineCtx(1, targetFrames, dstRate);
    const buf = offline.createBuffer(1, mono.length, srcRate);
    buf.copyToChannel(new Float32Array(mono), 0);
    const src = offline.createBufferSource();
    src.buffer = buf;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    return rendered.getChannelData(0).slice();
  } catch {
    return resampleLinear(mono, srcRate, dstRate);
  }
}

export async function decodeAudioToMono24k(buffer: ArrayBuffer): Promise<DecodedReferenceAudio> {
  const wav = tryDecodeRiffWav(buffer);
  let monoRaw: Float32Array;
  let sourceSampleRate: number;
  let sourceChannels: number;

  if (wav) {
    monoRaw = wav.samplesMono;
    sourceSampleRate = wav.sampleRate;
    sourceChannels = wav.channels;
  } else {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) {
      throw new Error("Web Audio API is not available in this browser.");
    }
    const ctx = new AudioCtx();
    try {
      const decoded = await ctx.decodeAudioData(buffer.slice(0));
      sourceSampleRate = decoded.sampleRate;
      sourceChannels = decoded.numberOfChannels;
      const len = decoded.length;
      monoRaw = new Float32Array(len);
      for (let ch = 0; ch < sourceChannels; ch++) {
        const chData = decoded.getChannelData(ch);
        for (let i = 0; i < len; i++) {
          monoRaw[i] += chData[i] / sourceChannels;
        }
      }
    } finally {
      await ctx.close().catch(() => {});
    }
  }

  const samples24k = await resampleViaOfflineContext(
    monoRaw,
    sourceSampleRate,
    TARGET_SAMPLE_RATE
  );
  const rawDurationSec = samples24k.length / TARGET_SAMPLE_RATE;
  const trim = computeAutoTrimBounds(samples24k);

  return {
    samples24k,
    monoNative: monoRaw,
    sourceSampleRate,
    sourceChannels,
    rawDurationSec,
    autoTrimStartSec: trim.startSec,
    autoTrimEndSec: trim.endSec,
    autoTrimmed: trim.trimmed,
  };
}

/**
 * Matches voice-core's 20 ms RMS silence detector (`rms > 0.01`, `80 ms` pad).
 */
export function computeAutoTrimBounds(
  samples24k: Float32Array,
  rmsThresh = AUTO_TRIM_RMS_THRESH,
  padMs = AUTO_TRIM_PAD_MS
): AutoTrimResult {
  const duration = samples24k.length / TARGET_SAMPLE_RATE;
  if (samples24k.length <= TARGET_SAMPLE_RATE / 5) {
    return { startSec: 0, endSec: duration, trimmed: false };
  }
  const win = Math.floor((TARGET_SAMPLE_RATE * 20) / 1000);
  const nFrames = Math.floor(samples24k.length / win);
  if (nFrames <= 0) {
    return { startSec: 0, endSec: duration, trimmed: false };
  }

  let firstActive = -1;
  let lastActive = 0;
  for (let i = 0; i < nFrames; i++) {
    let sumSq = 0;
    const base = i * win;
    for (let j = 0; j < win; j++) {
      const v = samples24k[base + j];
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / win);
    if (rms > rmsThresh) {
      if (firstActive < 0) {
        firstActive = i;
      }
      lastActive = i;
    }
  }

  if (firstActive < 0) {
    return { startSec: 0, endSec: duration, trimmed: false };
  }
  const padFrames = Math.max(1, Math.round(padMs / 20));
  const startIdx = Math.max(0, firstActive - padFrames) * win;
  const endIdx = Math.min(samples24k.length, (lastActive + 1 + padFrames) * win);
  return {
    startSec: Math.round((startIdx / TARGET_SAMPLE_RATE) * 10000) / 10000,
    endSec: Math.round((endIdx / TARGET_SAMPLE_RATE) * 10000) / 10000,
    trimmed: true,
  };
}

export function sliceTrimmedSamples(
  samples24k: Float32Array,
  startSec: number,
  endSec: number
): Float32Array {
  return sliceTrimmedSamplesAtRate(samples24k, TARGET_SAMPLE_RATE, startSec, endSec);
}

export function sliceTrimmedSamplesAtRate(
  samples: Float32Array,
  sampleRate: number,
  startSec: number,
  endSec: number
): Float32Array {
  if (samples.length === 0) {
    return samples.slice();
  }
  const s = Math.max(0, Math.min(samples.length - 1, Math.round(startSec * sampleRate)));
  const e = Math.max(s + 1, Math.min(samples.length, Math.round(endSec * sampleRate)));
  return samples.slice(s, e);
}

export function encodeMonoWavPcm16(
  samples: Float32Array,
  sampleRate = TARGET_SAMPLE_RATE
): Uint8Array {
  const dataBytes = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeAscii = (off: number, text: string) => {
    for (let i = 0; i < text.length; i++) {
      view.setUint8(off + i, text.charCodeAt(i));
    }
  };

  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, "data");
  view.setUint32(40, dataBytes, true);

  let pos = 44;
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    const pcm = Math.max(-32768, Math.min(32767, Math.round(clamped * 32768)));
    view.setInt16(pos, pcm, true);
    pos += 2;
  }

  return new Uint8Array(buffer);
}

export function decodeOutputWavSamples(wavBytes: Uint8Array): Float32Array<ArrayBuffer> {
  const copy = wavBytes.slice().buffer;
  const parsed = tryDecodeRiffWav(copy);
  return parsed ? parsed.samplesMono : new Float32Array(0);
}

function prepareCanvas(canvas: HTMLCanvasElement): {
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
} | null {
  if (!canvas.dataset.logicalHeight) {
    canvas.dataset.logicalHeight = canvas.getAttribute("height") || "88";
  }
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(240, Math.round(rect.width || canvas.parentElement?.clientWidth || 600));
  const cssH = Math.max(72, Math.round(Number(canvas.dataset.logicalHeight) || 88));
  canvas.style.height = `${cssH}px`;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return null;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width: cssW, height: cssH };
}

export function drawEmptyWaveform(canvas: HTMLCanvasElement, label: string): void {
  const prep = prepareCanvas(canvas);
  if (!prep) {
    return;
  }
  const { ctx, width, height } = prep;
  ctx.fillStyle = "#0b111c";
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.stroke();

  ctx.fillStyle = "rgba(148, 163, 184, 0.65)";
  ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(label, width / 2, height / 2 - 12);
}

export function drawReferenceWaveform(
  canvas: HTMLCanvasElement,
  samples: Float32Array,
  trimStartSec: number,
  trimEndSec: number
): void {
  const prep = prepareCanvas(canvas);
  if (!prep) {
    return;
  }
  const { ctx, width, height } = prep;
  ctx.fillStyle = "#0b111c";
  ctx.fillRect(0, 0, width, height);

  const duration = Math.max(0.001, samples.length / TARGET_SAMPLE_RATE);
  const xStart = Math.max(0, Math.min(width, (trimStartSec / duration) * width));
  const xEnd = Math.max(xStart, Math.min(width, (trimEndSec / duration) * width));

  // Center line
  const mid = height / 2;
  ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(width, mid);
  ctx.stroke();

  // Compute peaks per pixel bucket
  const step = Math.max(1, Math.floor(samples.length / width));
  let maxPeak = 0.05;
  const peaks = new Float32Array(width);
  for (let x = 0; x < width; x++) {
    const start = Math.floor((x * samples.length) / width);
    const end = Math.min(samples.length, start + step);
    let peak = 0;
    for (let i = start; i < end; i++) {
      const abs = Math.abs(samples[i]);
      if (abs > peak) {
        peak = abs;
      }
    }
    peaks[x] = peak;
    if (peak > maxPeak) {
      maxPeak = peak;
    }
  }

  for (let x = 0; x < width; x++) {
    const norm = Math.min(1, peaks[x] / maxPeak);
    const barH = Math.max(2, norm * (height - 20));
    const active = x >= xStart && x <= xEnd;
    ctx.fillStyle = active ? "#34d399" : "rgba(148, 163, 184, 0.34)";
    ctx.fillRect(x, mid - barH / 2, 1.5, barH);
  }

  // Shaded trimmed curtains
  ctx.fillStyle = "rgba(2, 6, 23, 0.62)";
  ctx.fillRect(0, 0, xStart, height);
  ctx.fillRect(xEnd, 0, width - xEnd, height);

  // Active border lines
  ctx.strokeStyle = "#34d399";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(xStart, 0);
  ctx.lineTo(xStart, height);
  ctx.moveTo(xEnd, 0);
  ctx.lineTo(xEnd, height);
  ctx.stroke();

  // Handle tabs
  ctx.fillStyle = "#34d399";
  ctx.fillRect(Math.max(0, xStart - 3), 0, 6, 14);
  ctx.fillRect(Math.min(width - 6, xEnd - 3), 0, 6, 14);
}

export function drawOutputWaveform(canvas: HTMLCanvasElement, samples: Float32Array): void {
  const prep = prepareCanvas(canvas);
  if (!prep) {
    return;
  }
  const { ctx, width, height } = prep;
  ctx.fillStyle = "#0b111c";
  ctx.fillRect(0, 0, width, height);

  const mid = height / 2;
  ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(width, mid);
  ctx.stroke();

  if (samples.length === 0) {
    return;
  }

  const grad = ctx.createLinearGradient(0, 0, width, 0);
  grad.addColorStop(0, "#38bdf8");
  grad.addColorStop(0.5, "#60a5fa");
  grad.addColorStop(1, "#818cf8");
  ctx.fillStyle = grad;

  const step = Math.max(1, Math.floor(samples.length / width));
  let maxPeak = 0.05;
  const peaks = new Float32Array(width);
  for (let x = 0; x < width; x++) {
    const start = Math.floor((x * samples.length) / width);
    const end = Math.min(samples.length, start + step);
    let peak = 0;
    for (let i = start; i < end; i++) {
      const abs = Math.abs(samples[i]);
      if (abs > peak) {
        peak = abs;
      }
    }
    peaks[x] = peak;
    if (peak > maxPeak) {
      maxPeak = peak;
    }
  }

  for (let x = 0; x < width; x++) {
    const norm = Math.min(1, peaks[x] / maxPeak);
    const barH = Math.max(2, norm * (height - 18));
    ctx.fillRect(x, mid - barH / 2, 1.5, barH);
  }
}

export function drawLiveMicWaveform(canvas: HTMLCanvasElement, data: Uint8Array): void {
  const prep = prepareCanvas(canvas);
  if (!prep) {
    return;
  }
  const { ctx, width, height } = prep;
  ctx.fillStyle = "#160c14";
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "#fb7185";
  ctx.lineWidth = 2;
  ctx.beginPath();
  const slice = width / data.length;
  for (let i = 0; i < data.length; i++) {
    const v = data[i] / 128.0;
    const y = (v * height) / 2;
    if (i === 0) {
      ctx.moveTo(0, y);
    } else {
      ctx.lineTo(i * slice, y);
    }
  }
  ctx.stroke();
}

export class MicRecorder {
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private recorder: MediaRecorder | null = null;
  private chunks: Blob[] = [];
  private rafId = 0;
  private startedAtMs = 0;
  private timerId = 0;

  get isRecording(): boolean {
    return this.recorder !== null && this.recorder.state === "recording";
  }

  async start(
    canvas: HTMLCanvasElement,
    onElapsedSec: (sec: number) => void
  ): Promise<void> {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone recording is unavailable in this browser context.");
    }
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    this.audioCtx = new AudioCtx();
    const source = this.audioCtx.createMediaStreamSource(this.stream);
    this.analyser = this.audioCtx.createAnalyser();
    this.analyser.fftSize = 512;
    source.connect(this.analyser);

    this.chunks = [];
    this.recorder = new MediaRecorder(this.stream);
    this.recorder.ondataavailable = (ev) => {
      if (ev.data.size > 0) {
        this.chunks.push(ev.data);
      }
    };
    this.recorder.start();
    this.startedAtMs = performance.now();

    const buf = new Uint8Array(this.analyser.fftSize);
    const draw = () => {
      if (!this.analyser || !this.isRecording) {
        return;
      }
      this.analyser.getByteTimeDomainData(buf);
      drawLiveMicWaveform(canvas, buf);
      this.rafId = requestAnimationFrame(draw);
    };
    this.rafId = requestAnimationFrame(draw);

    this.timerId = window.setInterval(() => {
      onElapsedSec((performance.now() - this.startedAtMs) / 1000);
    }, 100);
  }

  async stop(): Promise<ArrayBuffer> {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    if (this.timerId) {
      window.clearInterval(this.timerId);
      this.timerId = 0;
    }
    const rec = this.recorder;
    if (!rec) {
      this.cleanup();
      return new ArrayBuffer(0);
    }
    const blob = await new Promise<Blob>((resolve) => {
      rec.onstop = () => resolve(new Blob(this.chunks, { type: rec.mimeType || "audio/webm" }));
      rec.stop();
    });
    this.cleanup();
    return blob.arrayBuffer();
  }

  private cleanup(): void {
    this.recorder = null;
    this.analyser = null;
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
  }
}
