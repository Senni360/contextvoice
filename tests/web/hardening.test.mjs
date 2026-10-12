import test from 'node:test';
import assert from 'node:assert/strict';
import { MicrophoneCapture } from '../../web/audio.mjs';

function microphoneFixture() {
  const keys = ['navigator', 'isSecureContext', 'AudioContext', 'AudioWorkletNode'];
  const descriptors = new Map(keys.map(key => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
  const track = new EventTarget();
  track.readyState = 'live';
  track.stop = () => { track.readyState = 'ended'; };
  const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
  const contexts = [];
  const nodes = [];
  const hooks = { module: async () => {}, resume: async () => {} };
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { mediaDevices: { getUserMedia: async () => stream } } });
  Object.defineProperty(globalThis, 'isSecureContext', { configurable: true, value: true });
  globalThis.AudioContext = class {
    state = 'suspended'; sampleRate = 48000;
    closeCount = 0;
    source = { connect() {}, disconnect() { this.disconnected = true; } };
    audioWorklet = { addModule: () => hooks.module() };
    constructor() { contexts.push(this); }
    createMediaStreamSource() { return this.source; }
    async resume() { this.state = 'running'; await hooks.resume(); }
    async close() { this.state = 'closed'; this.closeCount++; }
  };
  globalThis.AudioWorkletNode = class {
    port = { close() { this.closed = true; } };
    constructor() { nodes.push(this); }
    connect() {}
    disconnect() { this.disconnected = true; }
  };
  return {
    track, stream, contexts, nodes, hooks,
    end(dispatch = true) { track.stop(); if (dispatch) track.dispatchEvent(new Event('ended')); },
    restore() {
      for (const [key, descriptor] of descriptors) {
        if (descriptor) Object.defineProperty(globalThis, key, descriptor);
        else delete globalThis[key];
      }
    },
  };
}

for (const stage of ['module', 'resume']) {
  for (const dispatch of [true, false]) {
    test(`track ending during ${stage} rejects startup and cleans resources (${dispatch ? 'event' : 'readyState only'})`, async () => {
      const fixture = microphoneFixture();
      const notices = [];
      const capture = new MicrophoneCapture({ onEnded: message => notices.push(message) });
      let resolveGate;
      const gate = new Promise(resolve => { resolveGate = resolve; });
      fixture.hooks[stage] = () => gate;
      try {
        const starting = capture.start();
        await new Promise(resolve => setImmediate(resolve));
        fixture.end(dispatch);
        // An ended event releases devices immediately, even while startup is blocked.
        if (dispatch) assert.equal(fixture.contexts[0].state, 'closed');
        resolveGate();
        await assert.rejects(starting, /Microphone access ended/);
        assert.equal(capture.stream, null);
        assert.equal(capture.chunks.length, 0);
        assert.equal(capture.trackListeners.size, 0);
        assert.equal(fixture.track.readyState, 'ended');
        assert.equal(fixture.contexts[0].state, 'closed');
        assert.equal(fixture.contexts[0].closeCount, 1);
        assert.equal(notices.length, dispatch ? 1 : 0);
        assert.equal(fixture.nodes.length, stage === 'module' ? 0 : 1);
        for (const node of fixture.nodes) {
          assert.equal(node.disconnected, true);
          assert.equal(node.port.closed, true);
        }
        fixture.track.dispatchEvent(new Event('ended'));
        assert.equal(notices.length, dispatch ? 1 : 0, 'released listener cannot notify an obsolete attempt');
      } finally { resolveGate(); capture.cancel(); fixture.restore(); }
    });
  }
}

for (const missing of [false, true]) {
  test(`startup rejects ${missing ? 'missing audio tracks' : 'an already ended permission stream'} before loading the worklet`, async () => {
    const fixture = microphoneFixture();
    const capture = new MicrophoneCapture();
    fixture.hooks.module = () => assert.fail('ended input must not load a worklet');
    if (missing) fixture.stream.getAudioTracks = () => [];
    else fixture.end(false);
    try {
      await assert.rejects(capture.start(), /Microphone access ended/);
      assert.equal(fixture.track.readyState, 'ended');
      assert.equal(fixture.contexts[0].state, 'closed');
      assert.equal(capture.trackListeners.size, 0);
    } finally { capture.cancel(); fixture.restore(); }
  });
}

test('explicit startup cancellation remains AbortError and detaches obsolete track callbacks', async () => {
  const fixture = microphoneFixture();
  let resolveGate;
  fixture.hooks.module = () => new Promise(resolve => { resolveGate = resolve; });
  const capture = new MicrophoneCapture({ onEnded: () => assert.fail('cancelled capture must not notify') });
  try {
    const starting = capture.start();
    await new Promise(resolve => setImmediate(resolve));
    capture.cancel();
    fixture.end();
    resolveGate();
    await assert.rejects(starting, { name: 'AbortError' });
    assert.equal(fixture.contexts[0].closeCount, 1);
    assert.equal(capture.trackListeners.size, 0);
  } finally { resolveGate?.(); capture.cancel(); fixture.restore(); }
});
