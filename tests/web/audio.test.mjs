import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import { encodeWav, inspectAudio, validateAudioInfo, mixToMono, resampleWav, MicrophoneCapture, AudioTools } from '../../web/audio.mjs';

test('PCM16 RIFF bytes have correct sizes, mono rate, clipping and signed sample values', () => {
  const bytes = encodeWav(new Float32Array([-2, -1, -.5, 0, .5, 1, 2]));
  const view = new DataView(bytes);
  assert.equal(bytes.byteLength, 58);
  assert.equal(view.getUint32(4, true), 50);
  assert.equal(view.getUint16(20, true), 1);
  assert.equal(view.getUint16(22, true), 1);
  assert.equal(view.getUint32(24, true), 16000);
  assert.equal(view.getUint32(28, true), 32000);
  assert.equal(view.getUint16(32, true), 2);
  assert.equal(view.getUint16(34, true), 16);
  assert.equal(view.getUint32(40, true), 14);
  assert.deepEqual(Array.from({ length: 7 }, (_, i) => view.getInt16(44 + 2 * i, true)), [-32768, -32768, -16384, 0, 16384, 32767, 32767]);
  assert.deepEqual(inspectAudio(bytes), { channels: 1, sampleRate: 16000, blockAlign: 2, frames: 7, type: 'WAV' });
});

test('encoding rejects silence with no frames, invalid samples and clips beyond sixty seconds', () => {
  assert.throws(() => encodeWav(new Float32Array()), /nonempty/);
  assert.throws(() => encodeWav(new Float32Array([NaN])), /invalid/);
  assert.throws(() => encodeWav(new Float32Array([Infinity])), /invalid/);
  assert.throws(() => encodeWav(new Float32Array(960001)), /60-second/);
  assert.equal(encodeWav(new Float32Array(960000)).byteLength, 1920044);
});

test('WAV preflight rejects truncated chunks and unsupported containers', () => {
  const bytes = encodeWav(new Float32Array(8));
  assert.throws(() => inspectAudio(bytes.slice(0, -1)), /truncated/);
  assert.throws(() => inspectAudio(new ArrayBuffer(4)), /too short/);
  assert.throws(() => inspectAudio(new ArrayBuffer(20)), /WAV or FLAC/);
});

test('FLAC STREAMINFO sample count, channels and sample rate are read without decoder dependencies', () => {
  const bytes = new ArrayBuffer(42);
  const view = new DataView(bytes);
  new Uint8Array(bytes).set([102, 76, 97, 67, 128, 0, 0, 34]);
  const frames = 48000;
  view.setUint32(18, (48000 << 12) | (1 << 9) | (15 << 4), false);
  view.setUint32(22, frames, false);
  assert.deepEqual(inspectAudio(bytes), { sampleRate: 48000, channels: 2, frames, type: 'FLAC' });
  view.setUint32(22, 0, false);
  assert.throws(() => inspectAudio(bytes), /declare its sample count/);
});

test('metadata preflight enforces duration, decoded memory and channel bounds', () => {
  assert.equal(validateAudioInfo({ channels: 2, frames: 48000, sampleRate: 48000 }), 1);
  assert.throws(() => validateAudioInfo({ channels: 1, frames: 960001, sampleRate: 16000 }), /60-second/);
  assert.throws(() => validateAudioInfo({ channels: 1, frames: 16000, sampleRate: 16000 }, .5), /0.5-second/);
  assert.throws(() => validateAudioInfo({ channels: 8, frames: 192000 * 60, sampleRate: 192000 }), /memory/);
  assert.throws(() => validateAudioInfo({ channels: 9, frames: 1, sampleRate: 16000 }), /unsupported/);
});

test('stereo downmix preserves averaging, including anti-phase channels', () => {
  const channels = [new Float32Array([1, 0, -1]), new Float32Array([-1, 1, -1])];
  assert.deepEqual([...mixToMono({ length: 3, numberOfChannels: 2, getChannelData: i => channels[i] })], [0, .5, -1]);
});

test('16kHz conversion keeps exact frame count and respects cancellation', async () => {
  const result = await resampleWav(new Float32Array(16000), 16000);
  assert.equal(result.duration, 1);
  assert.equal(result.bytes.byteLength, 32044);
  const controller = new AbortController(); controller.abort();
  await assert.rejects(resampleWav(new Float32Array(160), 16000, { signal: controller.signal }), { name: 'AbortError' });
});

test('a late microphone stream is stopped after permission-wait cancellation', async () => {
  const originalNavigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  const originalSecure = Object.getOwnPropertyDescriptor(globalThis, 'isSecureContext');
  let resolveStream;
  let stops = 0;
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { mediaDevices: { getUserMedia: () => new Promise(resolve => { resolveStream = resolve; }) } } });
  Object.defineProperty(globalThis, 'isSecureContext', { configurable: true, value: true });
  try {
    const capture = new MicrophoneCapture();
    const starting = capture.start();
    capture.cancel();
    resolveStream({ getTracks: () => [{ stop: () => { stops++; } }] });
    await assert.rejects(starting, { name: 'AbortError' });
    assert.equal(stops, 1);
    assert.equal(capture.context, null);
  } finally {
    if (originalNavigator) Object.defineProperty(globalThis, 'navigator', originalNavigator); else delete globalThis.navigator;
    if (originalSecure) Object.defineProperty(globalThis, 'isSecureContext', originalSecure); else delete globalThis.isSecureContext;
  }
});

test('capture construction failure releases microphone tracks', async () => {
  const originalNavigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  const originalSecure = Object.getOwnPropertyDescriptor(globalThis, 'isSecureContext');
  const originalAudio = globalThis.AudioContext;
  let stops = 0;
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [{ stop: () => { stops++; } }] }) } } });
  Object.defineProperty(globalThis, 'isSecureContext', { configurable: true, value: true });
  globalThis.AudioContext = class { constructor() { throw new Error('unavailable'); } };
  try {
    await assert.rejects(new MicrophoneCapture().start(), /unavailable/);
    assert.equal(stops, 1);
  } finally {
    if (originalNavigator) Object.defineProperty(globalThis, 'navigator', originalNavigator); else delete globalThis.navigator;
    if (originalSecure) Object.defineProperty(globalThis, 'isSecureContext', originalSecure); else delete globalThis.isSecureContext;
    if (originalAudio) globalThis.AudioContext = originalAudio; else delete globalThis.AudioContext;
  }
});

test('failed file decode closes the live AudioContext and gives a format fallback', async () => {
  const originalAudio = globalThis.AudioContext;
  let closed = 0;
  globalThis.AudioContext = class {
    state = 'suspended';
    async decodeAudioData() { throw new Error('unsupported'); }
    async close() { this.state = 'closed'; closed++; }
  };
  try {
    const tools = new AudioTools();
    const bytes = encodeWav(new Float32Array(160));
    await assert.rejects(tools.fromFile({ name: 'fixture.wav', size: bytes.byteLength, arrayBuffer: async () => bytes }), /Export a PCM WAV/);
    assert.equal(closed, 1);
    assert.equal(tools.contexts.size, 0);
  } finally { if (originalAudio) globalThis.AudioContext = originalAudio; else delete globalThis.AudioContext; }
});

test('worklet enforces sample cap, averages channels, reports RMS and never emits sound', async () => {
  let Processor;
  const messages = [];
  class AudioWorkletProcessor { port = { postMessage: message => messages.push(message) }; }
  const scope = vm.createContext({ AudioWorkletProcessor, sampleRate: 16000, Float32Array, Math, registerProcessor: (_name, ctor) => { Processor = ctor; } });
  vm.runInContext(await readFile(new URL('../../web/recorder-worklet.js', import.meta.url), 'utf8'), scope);
  const processor = new Processor({ processorOptions: { maxSeconds: .01 } });
  const outputs = [[new Float32Array(128).fill(1)]];
  const inputs = [[new Float32Array(128).fill(1), new Float32Array(128).fill(0)]];
  processor.process(inputs, outputs);
  processor.process(inputs, outputs);
  const samples = messages.filter(message => message.samples).flatMap(message => [...message.samples]);
  assert.equal(samples.length, 160);
  assert.ok(samples.every(sample => sample === .5));
  assert.equal(messages[0].level, .5);
  assert.ok(outputs[0][0].every(sample => sample === 0));
  assert.deepEqual(structuredClone(messages.at(-1)), { finished: true, limit: true });
  processor.port.onmessage({ data: { stop: true } });
  assert.deepEqual(structuredClone(messages.at(-1)), { finished: true, limit: false });
});
