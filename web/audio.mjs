/** Browser-only audio capture and conversion. No MediaRecorder/container assumptions. */
export const SAMPLE_RATE = 16000;
export const MAX_SECONDS = 60;
export const MAX_FILE_BYTES = 32 * 1024 * 1024;
const MAX_DECODED_SAMPLES = 24_000_000;

function fourCC(view, offset) {
  return String.fromCharCode(...new Uint8Array(view.buffer, view.byteOffset + offset, 4));
}

/** Inspect container metadata before allowing a potentially expensive browser decode. */
export function inspectAudio(bytes) {
  const view = new DataView(bytes);
  if (view.byteLength < 12) throw new Error('This file is too short to contain WAV or FLAC audio.');
  if (fourCC(view, 0) === 'RIFF' && fourCC(view, 8) === 'WAVE') {
    let format = null;
    let dataBytes = null;
    for (let offset = 12; offset + 8 <= view.byteLength;) {
      const id = fourCC(view, offset);
      const size = view.getUint32(offset + 4, true);
      if (offset + 8 + size > view.byteLength) throw new Error('WAV contains a truncated chunk.');
      if (id === 'fmt ' && size >= 16) {
        format = { channels: view.getUint16(offset + 10, true), sampleRate: view.getUint32(offset + 12, true), blockAlign: view.getUint16(offset + 20, true) };
      }
      if (id === 'data') dataBytes = size;
      offset += 8 + size + (size % 2);
    }
    if (!format || !dataBytes || !format.blockAlign) throw new Error('WAV must have a valid format and nonempty audio chunk.');
    return { ...format, frames: dataBytes / format.blockAlign, type: 'WAV' };
  }
  if (fourCC(view, 0) === 'fLaC') {
    // FLAC's first block must be the 34-byte STREAMINFO block.
    const size = (view.getUint8(5) << 16) | (view.getUint8(6) << 8) | view.getUint8(7);
    if ((view.getUint8(4) & 127) !== 0 || size !== 34 || view.byteLength < 42) throw new Error('FLAC is missing a valid STREAMINFO block.');
    const hi = view.getUint32(18, false);
    const lo = view.getUint32(22, false);
    const sampleRate = hi >>> 12;
    const channels = ((hi >>> 9) & 7) + 1;
    const frames = (hi & 15) * 2 ** 32 + lo;
    if (!frames) throw new Error('FLAC must declare its sample count so its duration can be checked safely.');
    return { channels, sampleRate, frames, type: 'FLAC' };
  }
  throw new Error('Choose a WAV or FLAC file. Other audio containers are not supported.');
}

export function validateAudioInfo(info, maxSeconds = MAX_SECONDS) {
  if (!Number.isFinite(info.frames) || info.frames <= 0 || !Number.isInteger(info.frames) ||
      !Number.isInteger(info.channels) || info.channels < 1 || info.channels > 8 ||
      !Number.isInteger(info.sampleRate) || info.sampleRate < 8000 || info.sampleRate > 192000) {
    throw new Error('Audio metadata has an unsupported sample rate, channel count, or sample count.');
  }
  if (info.frames / info.sampleRate > maxSeconds) throw new Error(`Audio exceeds the ${maxSeconds}-second limit. Choose a shorter clip.`);
  if (info.frames * info.channels > MAX_DECODED_SAMPLES) throw new Error('Audio would use too much browser memory. Export a mono or stereo WAV first.');
  return info.frames / info.sampleRate;
}

export function encodeWav(samples) {
  if (!(samples instanceof Float32Array) || !samples.length || samples.length > SAMPLE_RATE * MAX_SECONDS) {
    throw new Error('WAV encoding requires nonempty mono audio within the 60-second limit.');
  }
  const bytes = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(bytes);
  const write = (offset, value) => { for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i)); };
  write(0, 'RIFF'); view.setUint32(4, bytes.byteLength - 8, true); write(8, 'WAVE'); write(12, 'fmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, SAMPLE_RATE, true); view.setUint32(28, SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true); write(36, 'data'); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    if (!Number.isFinite(samples[i])) throw new Error('Audio contains invalid samples.');
    const sample = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return bytes;
}

function checkAbort(signal) {
  if (signal?.aborted) throw new DOMException('Audio preparation cancelled.', 'AbortError');
}

export function mixToMono(buffer) {
  const mono = new Float32Array(buffer.length);
  for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
    const data = buffer.getChannelData(channel);
    for (let i = 0; i < mono.length; i++) mono[i] += data[i] / buffer.numberOfChannels;
  }
  return mono;
}

export async function resampleWav(samples, sourceRate, { signal, maxSeconds = MAX_SECONDS } = {}) {
  checkAbort(signal);
  const duration = validateAudioInfo({ frames: samples.length, sampleRate: sourceRate, channels: 1 }, maxSeconds);
  let mono = samples;
  if (sourceRate !== SAMPLE_RATE) {
    const Offline = globalThis.OfflineAudioContext || globalThis.webkitOfflineAudioContext;
    if (!Offline) throw new Error('This browser does not support offline audio resampling. Use a current browser on localhost.');
    const offline = new Offline(1, Math.max(1, Math.min(Math.floor(SAMPLE_RATE * maxSeconds), Math.round(duration * SAMPLE_RATE))), SAMPLE_RATE);
    const buffer = offline.createBuffer(1, samples.length, sourceRate);
    buffer.copyToChannel(samples, 0);
    const source = offline.createBufferSource();
    source.buffer = buffer;
    source.connect(offline.destination);
    source.start();
    try {
      // OfflineAudioContext has no close(); rendering completes without any output device.
      const rendered = await offline.startRendering();
      checkAbort(signal);
      mono = rendered.getChannelData(0);
    } finally {
      source.disconnect();
      source.buffer = null;
    }
  }
  checkAbort(signal);
  const bytes = encodeWav(mono);
  return { bytes, duration: mono.length / SAMPLE_RATE };
}

export class AudioTools {
  constructor() { this.contexts = new Set(); }

  async fromFile(file, { signal, maxSeconds = MAX_SECONDS, maxBytes = MAX_FILE_BYTES } = {}) {
    if (!file.size || file.size > maxBytes) throw new Error(`Choose a nonempty file under ${(maxBytes / 1024 / 1024).toFixed(1)} MiB.`);
    if (!/\.(wav|flac)$/i.test(file.name)) throw new Error('Choose a file ending in .wav or .flac.');
    const bytes = await file.arrayBuffer();
    checkAbort(signal);
    const info = inspectAudio(bytes);
    validateAudioInfo(info, maxSeconds);
    const Audio = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!Audio) throw new Error('This browser does not support Web Audio. Use a current browser on localhost.');
    const context = new Audio();
    this.contexts.add(context);
    const onAbort = () => { void context.close().catch(() => {}); };
    signal?.addEventListener('abort', onAbort, { once: true });
    try {
      let decoded;
      try { decoded = await context.decodeAudioData(bytes); }
      catch (error) {
        checkAbort(signal);
        throw new Error(`This browser could not decode the ${info.type} file. Export a PCM WAV and try again.`, { cause: error });
      }
      checkAbort(signal);
      validateAudioInfo({ frames: decoded.length, sampleRate: decoded.sampleRate, channels: decoded.numberOfChannels }, maxSeconds);
      return await resampleWav(mixToMono(decoded), decoded.sampleRate, { signal, maxSeconds });
    } finally {
      signal?.removeEventListener('abort', onAbort);
      this.contexts.delete(context);
      if (context.state !== 'closed') await context.close().catch(() => {});
    }
  }

  close() {
    for (const context of this.contexts) void context.close().catch(() => {});
    this.contexts.clear();
  }
}

export class MicrophoneCapture {
  constructor({ onLevel, onLimit, onEnded, onSamples, sampleRate, maxSeconds = MAX_SECONDS } = {}) {
    this.onLevel = onLevel;
    this.onLimit = onLimit;
    this.onEnded = onEnded;
    this.onSamples = onSamples;
    this.requestedSampleRate = sampleRate;
    this.maxSeconds = Math.min(MAX_SECONDS, maxSeconds);
    this.cancelled = false;
    this.chunks = [];
    this.frameCount = 0;
    this.stream = null;
    this.context = null;
    this.node = null;
    this.trackListeners = new Map();
    this.inputError = null;
  }

  async start() {
    if (!globalThis.isSecureContext || !navigator.mediaDevices?.getUserMedia) throw new Error('Microphone recording needs a secure browser context. Open the console on localhost.');
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false }, video: false });
    if (this.cancelled) { stream.getTracks().forEach(track => track.stop()); throw new DOMException('Recording cancelled.', 'AbortError'); }
    this.stream = stream;
    const Audio = globalThis.AudioContext || globalThis.webkitAudioContext;
    try {
      this.context = new Audio(this.requestedSampleRate ? { sampleRate: this.requestedSampleRate } : undefined);
      if (this.requestedSampleRate && this.context.sampleRate !== this.requestedSampleRate) throw new Error('This browser cannot record at the incremental sample rate. Use batch recording.');
      if (!this.context.audioWorklet || !globalThis.AudioWorkletNode) throw new Error('AudioWorklet is unavailable. Upload a WAV or FLAC recording instead.');
      const audioTracks = stream.getAudioTracks();
      const checkInput = () => {
        if (this.inputError) throw this.inputError;
        if (this.cancelled) throw new DOMException('Recording cancelled.', 'AbortError');
        if (!audioTracks.length || audioTracks.some(track => track.readyState !== 'live')) {
          throw new Error('Microphone access ended. The recording was discarded.');
        }
      };
      for (const track of audioTracks) {
        const onEnded = () => {
          if (this.cancelled || this.stopping) return;
          this.inputError = new Error('Microphone access ended. The recording was discarded.');
          this.cancel();
          this.onEnded?.(this.inputError.message);
        };
        this.trackListeners.set(track, onEnded);
        track.addEventListener('ended', onEnded);
      }
      checkInput();
      await this.context.audioWorklet.addModule(new URL('./recorder-worklet.js', import.meta.url));
      checkInput();
      this.node = new AudioWorkletNode(this.context, 'contextvoice-recorder', { processorOptions: { maxSeconds: this.maxSeconds }, numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
      this.node.port.onmessage = ({ data }) => {
        if (this.cancelled) return;
        if (data.samples) {
          const remaining = Math.floor(this.context.sampleRate * this.maxSeconds) - this.frameCount;
          const samples = data.samples.subarray(0, remaining);
          if (samples.length) { this.chunks.push(samples); this.frameCount += samples.length; this.onSamples?.(samples); }
          this.onLevel?.(Math.min(1, data.level * 4), this.frameCount / this.context.sampleRate);
        }
        if (data.finished) this.finishFlush?.();
        if (data.limit) this.onLimit?.();
      };
      this.node.onprocessorerror = () => {
        if (!this.cancelled && !this.stopping) this.onEnded?.('Microphone processing stopped unexpectedly. Try recording again.');
      };
      this.source = this.context.createMediaStreamSource(stream);
      this.source.connect(this.node);
      this.node.connect(this.context.destination); // Processor emits silence; microphone is never played back.
      await this.context.resume();
      checkInput();
      if (this.context.state !== 'running') throw new Error('Audio input did not start. Try again or upload a recording.');
      this.sampleRate = this.context.sampleRate;
    } catch (error) {
      this.cancel();
      throw error;
    }
  }

  async stop() {
    this.stopping = true;
    this.stream?.getTracks().forEach(track => track.stop());
    try {
      await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('Audio capture did not finish. Please record again.')), 1500);
        this.finishFlush = () => { clearTimeout(timer); resolve(); };
        this.node.port.postMessage({ stop: true });
      });
      if (this.cancelled) throw new DOMException('Recording cancelled.', 'AbortError');
      const samples = new Float32Array(this.frameCount);
      let offset = 0;
      for (const chunk of this.chunks) { samples.set(chunk, offset); offset += chunk.length; }
      return { samples, sampleRate: this.sampleRate };
    } finally {
      this.release();
    }
  }

  release() {
    for (const [track, listener] of this.trackListeners) track.removeEventListener('ended', listener);
    this.trackListeners.clear();
    this.stream?.getTracks().forEach(track => track.stop());
    this.source?.disconnect();
    this.node?.disconnect();
    if (this.node) this.node.port.close();
    if (this.context && this.context.state !== 'closed') void this.context.close().catch(() => {});
    this.stream = null;
    this.chunks = [];
  }

  cancel() { this.cancelled = true; this.release(); }
}
