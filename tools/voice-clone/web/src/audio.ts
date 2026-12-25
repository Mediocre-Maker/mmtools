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

export const PEAK_COUNT = 160;

/** Loudest sample per bucket, scaled so the clip's own peak is 1. */
export function computePeaks(samples: Float32Array, count = PEAK_COUNT): Float32Array {
  const peaks = new Float32Array(count);
  let loudest = 0.05;
  for (let i = 0; i < count; i++) {
    const end = Math.floor(((i + 1) * samples.length) / count);
    let peak = 0;
    for (let j = Math.floor((i * samples.length) / count); j < end; j++) {
      peak = Math.max(peak, Math.abs(samples[j]));
    }
    peaks[i] = peak;
    loudest = Math.max(loudest, peak);
  }
  return peaks.map((v) => v / loudest);
}

export interface BlockWaveStyle {
  /** Played part, 0..1. Blocks after it use `rest`. */
  progress?: number;
  on: string;
  rest: string;
  /** Kept range as fractions of the clip; everything outside is drawn in `cut`. */
  keep?: [number, number];
  cut?: string;
}

const BLOCK = 4;
const PITCH = 6;

/** Draws peaks as 4 px blocks with 2 px gaps, sized to the canvas's parent box. */
export function drawBlockWave(
  canvas: HTMLCanvasElement,
  peaks: ArrayLike<number>,
  style: BlockWaveStyle
): void {
  const width = canvas.parentElement?.clientWidth ?? 0;
  const height = canvas.parentElement?.clientHeight ?? 0;
  const ctx = canvas.getContext("2d");
  if (!ctx || width === 0 || height === 0) {
    return;
  }
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const count = Math.floor((width + PITCH - BLOCK) / PITCH);
  const progress = style.progress ?? 1;
  for (let i = 0; i < count; i++) {
    const from = Math.floor((i * peaks.length) / count);
    const to = Math.max(from + 1, Math.floor(((i + 1) * peaks.length) / count));
    let peak = 0;
    for (let j = from; j < to && j < peaks.length; j++) {
      peak = Math.max(peak, peaks[j]);
    }
    const barHeight = Math.max(BLOCK, Math.round((peak * height) / BLOCK) * BLOCK);
    const at = (i + 0.5) / count;
    const outside = style.keep !== undefined && (at < style.keep[0] || at > style.keep[1]);
    ctx.fillStyle = outside ? (style.cut ?? style.rest) : at <= progress ? style.on : style.rest;
    ctx.fillRect(i * PITCH, Math.round((height - barHeight) / 2), BLOCK, barHeight);
  }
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

  /** `onLevel` gets the input peak (0..1) about every frame while recording. */
  async start(
    onLevel: (peak: number) => void,
    onElapsedSec: (sec: number) => void
  ): Promise<void> {
    try {
      await this.open(onLevel, onElapsedSec);
    } catch (err) {
      // Never leave the microphone light on after a failed start.
      this.cleanup();
      throw err;
    }
  }

  private async open(
    onLevel: (peak: number) => void,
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
      let peak = 0;
      for (const v of buf) {
        peak = Math.max(peak, Math.abs(v - 128) / 128);
      }
      onLevel(peak);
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
