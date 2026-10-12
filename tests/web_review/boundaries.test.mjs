import test from 'node:test';
import assert from 'node:assert/strict';
import { AudioTools, MicrophoneCapture, encodeWav, resampleWav, validateAudioInfo } from '../../web/audio.mjs';
import { requestJSON, healthLimits, verifyResult } from '../../web/protocol.mjs';

test('one sample past 60 seconds fails before OfflineAudioContext allocation at all supported rates', async () => {
  const original = globalThis.OfflineAudioContext;
  globalThis.OfflineAudioContext = class { constructor() { assert.fail('No resampler should be allocated'); } };
  try {
    for (const rate of [8000, 16000, 44100, 48000, 96000, 192000]) {
      await assert.rejects(resampleWav(new Float32Array(rate * 60 + 1), rate), /60-second/);
    }
  } finally { globalThis.OfflineAudioContext = original; }
});

test('input size, empty, extension and metadata limits reject before allocating a live context', async () => {
  const original = globalThis.AudioContext;
  globalThis.AudioContext = class { constructor() { assert.fail('No context should be allocated'); } };
  try {
    const tools = new AudioTools();
    for (const [name, size, pattern] of [['a.wav', 0, /nonempty/], ['a.wav', 32 * 1024 * 1024 + 1, /under/], ['a.mp3', 1, /ending/]]) {
      await assert.rejects(tools.fromFile({ name, size, arrayBuffer() { assert.fail('No file should be read'); } }), pattern);
    }
    const bytes = encodeWav(new Float32Array(16001));
    await assert.rejects(tools.fromFile({ name: 'a.wav', size: bytes.byteLength, arrayBuffer: async () => bytes }, { maxSeconds: 1 }), /1-second/);
  } finally { globalThis.AudioContext = original; }
});

test('subsecond backend byte limit bounds prepared PCM duration to exact payload capacity', async () => {
  const limit = healthLimits({ limits: { max_audio_bytes: 1044 } });
  assert.equal(limit.maxSeconds, 500 / 16000);
  assert.equal((await resampleWav(new Float32Array(500), 16000, limit)).bytes.byteLength, 1044);
  await assert.rejects(resampleWav(new Float32Array(501), 16000, limit), /limit/);
  assert.equal(healthLimits({ limits: { max_audio_bytes: Infinity, max_duration_seconds: 999 } }).maxSeconds, 60);
});

test('decoded sample memory bound is inclusive and rejects one frame above allocation budget', () => {
  assert.equal(validateAudioInfo({ frames: 3_000_000, channels: 8, sampleRate: 192000 }), 15.625);
  assert.throws(() => validateAudioInfo({ frames: 3_000_001, channels: 8, sampleRate: 192000 }), /memory/);
});

test('decode cancellation closes context and cannot return a late decoded upload', async () => {
  const original = globalThis.AudioContext;
  const controller = new AbortController();
  let resolveDecode;
  let context;
  globalThis.AudioContext = class {
    constructor() { context = this; this.state = 'running'; }
    decodeAudioData() { return new Promise(resolve => { resolveDecode = resolve; }); }
    async close() { this.state = 'closed'; }
  };
  try {
    const bytes = encodeWav(new Float32Array(160));
    const tools = new AudioTools();
    const pending = tools.fromFile({ name: 'a.wav', size: bytes.byteLength, arrayBuffer: async () => bytes }, { signal: controller.signal });
    await new Promise(resolve => setImmediate(resolve));
    controller.abort();
    resolveDecode({ length: 160, sampleRate: 16000, numberOfChannels: 1 });
    await assert.rejects(pending, { name: 'AbortError' });
    assert.equal(context.state, 'closed');
    assert.equal(tools.contexts.size, 0);
  } finally { globalThis.AudioContext = original; }
});

test('timeout while receiving JSON is bounded and states continuing native processing', async () => {
  const original = globalThis.fetch;
  globalThis.fetch = async (_route, { signal }) => ({ status: 200, ok: true, json: () => new Promise((_resolve, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason), { once: true });
  }) });
  try { await assert.rejects(requestJSON('/transcribe', { timeoutMs: 15 }), /timed out.*still be processing/); }
  finally { globalThis.fetch = original; }
});

test('cancelling response-body parsing cannot publish JSON that arrives after abort', async () => {
  const original = globalThis.fetch;
  const controller = new AbortController();
  globalThis.fetch = async (_route, { signal }) => ({ status: 200, ok: true, json: () => new Promise((_resolve, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason), { once: true });
  }) });
  try {
    const pending = requestJSON('/transcribe', { signal: controller.signal });
    await new Promise(resolve => setImmediate(resolve)); controller.abort();
    await assert.rejects(pending, { name: 'AbortError' });
  } finally { globalThis.fetch = original; }
});

test('non-JSON and nested HTTP errors are bounded and do not echo arbitrary provider payloads', async () => {
  const original = globalThis.fetch;
  try {
    globalThis.fetch = async () => ({ status: 500, ok: false, json: async () => { throw new SyntaxError('bad'); } });
    await assert.rejects(requestJSON('/transcribe'), /HTTP 500 without valid JSON/);
    globalThis.fetch = async () => ({ status: 503, ok: false, json: async () => ({ detail: { private: 'do not echo' } }) });
    await assert.rejects(requestJSON('/transcribe'), error => error.message.includes('HTTP 503') && !error.message.includes('do not echo'));
  } finally { globalThis.fetch = original; }
});

test('oversized span counts and malformed candidate entries reject before rendering', () => {
  const result = { plain: 'x', annotated: 'x', rich: { spans: [] } };
  assert.throws(() => verifyResult({ ...result, rich: { spans: new Array(4097).fill({}) } }), /too large/);
  assert.throws(() => verifyResult({ ...result, rich: { spans: [{ heard: 'x', candidates: [{ text: 3 }] }] } }), /malformed/);
  assert.throws(() => verifyResult({ ...result, plain: 'x'.repeat(1_000_001) }), /too large/);
});

test('unresponsive worklet flush times out and releases tracks and live context', async () => {
  let stops = 0;
  let closed = 0;
  const capture = new MicrophoneCapture();
  capture.stream = { getTracks: () => [{ stop() { stops++; } }] };
  capture.context = { state: 'running', async close() { this.state = 'closed'; closed++; } };
  capture.node = { port: { postMessage() {}, close() {} }, disconnect() {} };
  await assert.rejects(capture.stop(), /did not finish/);
  assert.ok(stops > 0);
  assert.equal(closed, 1);
  assert.equal(capture.stream, null);
  assert.equal(capture.chunks.length, 0);
});

test('startup rejects a track that ends while worklet module is loading', { todo: 'P1: ended listener is installed after addModule; see REVIEW_WEB_CONSOLE.md' }, async () => {
  const descriptors = new Map(['navigator', 'isSecureContext', 'AudioContext', 'AudioWorkletNode'].map(key => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
  const track = new EventTarget();
  track.readyState = 'live'; track.stop = () => { track.readyState = 'ended'; };
  const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { mediaDevices: { getUserMedia: async () => stream } } });
  Object.defineProperty(globalThis, 'isSecureContext', { configurable: true, value: true });
  globalThis.AudioContext = class {
    state = 'suspended'; sampleRate = 48000;
    audioWorklet = { async addModule() { track.stop(); track.dispatchEvent(new Event('ended')); } };
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    async resume() { this.state = 'running'; }
    async close() { this.state = 'closed'; }
  };
  globalThis.AudioWorkletNode = class { port = { close() {} }; connect() {} disconnect() {} };
  const capture = new MicrophoneCapture();
  try { await assert.rejects(capture.start(), /ended|live|disconnected/i); }
  finally {
    capture.cancel();
    for (const [key, descriptor] of descriptors) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  }
});
