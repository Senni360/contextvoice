/** Run ONLY against serve_mock.py: real DOM/WebAudio, mocked API/mic/clipboard. */
import { resampleWav, inspectAudio } from '/console/audio.mjs';

const $ = id => document.getElementById(id);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function waitFor(predicate, label, timeout = 6000) {
  const start = performance.now();
  while (!predicate()) {
    if (performance.now() - start > timeout) throw new Error(`Timed out: ${label}`);
    await sleep(20);
  }
}
async function mode(value) {
  await fetch('/__mock/mode', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(value) });
}
async function recheck() {
  await waitFor(() => !$('check-health').disabled, 'health control');
  $('check-health').click();
  await waitFor(() => !$('check-health').disabled, 'health response');
}
async function submitAndWait(predicate) {
  await waitFor(() => !$('transcribe').disabled, 'transcribe available');
  $('transcribe').click();
  await waitFor(predicate, 'transcription response');
  await waitFor(() => !$('check-health').disabled, 'post-request health');
}

export async function runDOMChecks() {
  const checks = [];
  const ok = (condition, label) => { if (!condition) throw new Error(label); checks.push(label); };
  const before = await (await fetch('/__mock/state')).json();
  if (!before.mode || !location.hostname.match(/^(127\.0\.0\.1|localhost)$/)) throw new Error('These checks require the loopback mock server.');
  await mode({ health: 'ready', transcribe: 'success', delay: 0 });
  await recheck();
  ok($('transcribe').disabled && $('copy').disabled, 'sending and copying disabled before audio/result');
  ok($('residency').textContent === 'disabled', 'ASR residency comes from health');
  ok($('server-options').textContent.includes('MOCK / no model'), 'read-only server options match API evidence');

  const samples = Float32Array.from({ length: 48000 }, (_, i) => Math.sin(2 * Math.PI * 440 * i / 48000) * .5);
  const wav = await resampleWav(samples, 48000);
  const info = inspectAudio(wav.bytes);
  ok(info.channels === 1 && info.sampleRate === 16000 && info.frames === 16000 && wav.bytes.byteLength === 32044, 'real OfflineAudioContext converts 48kHz to exact one-second mono16k WAV');
  const view = new DataView(wav.bytes);
  let positiveCrossings = 0;
  let previous = view.getInt16(44 + 100 * 2, true);
  for (let i = 101; i < 15900; i++) {
    const current = view.getInt16(44 + i * 2, true);
    if (previous <= 0 && current > 0) positiveCrossings++;
    previous = current;
  }
  const frequency = positiveCrossings * 16000 / (15900 - 100);
  ok(Math.abs(frequency - 440) < 2, 'resampling preserves synthetic 440Hz tone frequency');

  const file = new File([await (await fetch('/fixture.wav')).arrayBuffer()], 'synthetic-stereo48k.wav', { type: 'audio/wav' });
  const transfer = new DataTransfer(); transfer.items.add(file);
  $('audio-file').files = transfer.files;
  $('audio-file').dispatchEvent(new Event('change', { bubbles: true }));
  await waitFor(() => !$('audio-summary').hidden && !$('transcribe').disabled, 'local file conversion');
  ok($('audio-detail').textContent.includes('1.00 s / MONO / 16 kHz / PCM16'), 'upload decoded, mixed and resampled locally');
  const prepared = await (await fetch('/__mock/state')).json();
  ok(prepared.requests.length === before.requests.length, 'preparing an upload sends no transcription request');
  $('repo').value = 'C:\\synthetic project\\demo&name';
  $('repo').dispatchEvent(new Event('input', { bubbles: true }));
  $('refresh-context').click();
  await waitFor(() => $('context-status').textContent === 'refreshed · 2 terms', 'context refresh');
  ok(true, 'context refresh shows exact API status and term count');
  await submitAndWait(() => $('transcript').textContent === 'rename useState in AuthProvider.tsx');
  ok(!$('copy').disabled && !$('alternatives-section').hidden, 'successful evidence enables copy and span alternatives');
  const requests = (await (await fetch('/__mock/state')).json()).requests;
  const request = requests.at(-1);
  ok(request.content_type === 'audio/wav' && request.audio.rate === 16000 && request.audio.channels === 1 && request.audio.width === 2 && request.audio.frames === 16000 && request.bytes === 32044, 'mock backend independently parses valid raw mono16k PCM16 bytes');
  ok(request.query.repo[0] === $('repo').value && request.query.output[0] === 'json', 'repository and output use exact backend query contract');
  const select = $('alternative-1'); select.value = '1'; select.dispatchEvent(new Event('change', { bubbles: true }));
  ok($('transcript').textContent === 'rename use state in AuthProvider.tsx', 'native alternative selection changes plain wording');
  document.querySelector('input[value="annotated"]').click();
  ok($('transcript').textContent.includes('useState 0.91 | use state 0.40'), 'annotated evidence is preserved after a plain choice');
  document.querySelector('input[value="plain"]').click();
  const clipboardDescriptor = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  const copied = [];
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText: async text => { copied.push(text); } } });
  try {
    ok(copied.length === 0, 'no automatic clipboard writes');
    $('copy').click();
    await waitFor(() => $('copy').textContent === 'Copied', 'mock clipboard');
    ok(copied.length === 1 && copied[0] === 'rename use state in AuthProvider.tsx', 'explicit Copy uses selected view without real clipboard access');
  } finally { if (clipboardDescriptor) Object.defineProperty(navigator, 'clipboard', clipboardDescriptor); else delete navigator.clipboard; }

  await mode({ health: 'busy' }); await recheck();
  ok($('transcribe').disabled && $('refresh-context').disabled && $('server-busy').textContent === 'Busy', 'server busy disables API writes');
  await mode({ health: '401' }); await recheck();
  ok($('connection-label').textContent === 'API unavailable' && $('notice').textContent.includes('HTTP 401') && $('notice').textContent.includes('cannot authenticate') && $('server-busy').textContent === 'Unknown', '401 shown clearly and stale connection claims removed');
  await mode({ health: 'invalid' }); await recheck();
  ok($('transcribe').disabled && $('notice').textContent.includes('Unexpected /health'), 'malformed health cannot establish successful connection');
  await mode({ health: 'ready', transcribe: '503' }); await recheck();
  await submitAndWait(() => $('notice').textContent.includes('HTTP 503'));
  ok($('copy').disabled && $('transcript').hidden && $('result-state').textContent === 'REQUEST FAILED', '503 error clears prior success and leaves nothing stale to copy');
  await mode({ transcribe: 'success', delay: 1.5 });
  await waitFor(() => !$('transcribe').disabled, 'retry control');
  $('transcribe').click();
  await waitFor(() => !$('cancel-request').hidden, 'cancel control');
  $('cancel-request').click();
  ok($('notice').textContent.includes('server may still be processing') && $('copy').disabled && $('result-state').textContent === 'REQUEST CANCELLED', 'cancelled POST explains continuing server work and cannot publish late result');
  await sleep(1700);
  await mode({ transcribe: 'injection', delay: 0 }); await recheck();
  await submitAndWait(() => $('transcript').textContent.includes('<img'));
  ok(!window.__injected && !$('transcript').querySelector('img') && !$('warnings').querySelector('img') && !$('alternatives-list').querySelector('img'), 'model text, warnings and candidates remain inert DOM text');
  await mode({ transcribe: 'empty' });
  await submitAndWait(() => $('transcript').textContent.includes('no speech text'));
  ok($('copy').disabled, 'empty API speech result cannot be copied');
  await mode({ transcribe: 'resolved' });
  await submitAndWait(() => !$('resolved-format').hidden);
  document.querySelector('input[value="resolved"]').click();
  ok($('transcript').textContent === 'Rename useState in AuthProvider.tsx.', 'optional resolved text remains separate from plain and annotated');

  const media = navigator.mediaDevices;
  const getUserMedia = media.getUserMedia;
  media.getUserMedia = async () => { throw new DOMException('Mock denial', 'NotAllowedError'); };
  try {
    $('record').click();
    await waitFor(() => $('notice').textContent.includes('permission was denied'), 'mock mic denial');
    ok(!$('record').disabled && $('audio-summary').hidden && $('copy').disabled, 'mock permission denial recovers without audio or stale transcript');
    let resolveLate;
    let stops = 0;
    media.getUserMedia = () => new Promise(resolve => { resolveLate = resolve; });
    $('record').click();
    await waitFor(() => !$('cancel-record').hidden, 'pending permission cancel');
    $('cancel-record').click();
    resolveLate({ getTracks: () => [{ stop: () => { stops++; } }] });
    await sleep(50);
    ok(stops === 1 && !$('record').disabled && $('audio-summary').hidden, 'cancel during mocked permission wait stops late stream');
  } finally { media.getUserMedia = getUserMedia; }

  ok(document.documentElement.scrollWidth <= innerWidth, 'review viewport has no horizontal overflow');
  await mode({ health: 'ready', transcribe: 'success', delay: 0 });
  await recheck();
  return { passed: checks.length, checks, measured: { convertedFrames: info.frames, wavBytes: wav.bytes.byteLength, toneHz: Number(frequency.toFixed(2)), viewport: [innerWidth, innerHeight] } };
}

/** Synthetic MediaStream only. Dispatches pagehide at the end; reload afterwards. */
export async function runSyntheticMicChecks() {
  const checks = [];
  const ok = (condition, label) => { if (!condition) throw new Error(label); checks.push(label); };
  const originalAudio = globalThis.AudioContext;
  const originalGetUserMedia = navigator.mediaDevices.getUserMedia;
  const contexts = [];
  const fixtures = [];
  globalThis.AudioContext = class extends originalAudio {
    constructor(...args) { super(...args); contexts.push(this); }
  };
  const makeStream = async () => {
    const context = new originalAudio();
    const source = context.createOscillator();
    const gain = context.createGain();
    const destination = context.createMediaStreamDestination();
    source.frequency.value = 440;
    gain.gain.value = .1;
    source.connect(gain).connect(destination);
    source.start();
    await context.resume();
    const fixture = { context, source, stream: destination.stream };
    fixtures.push(fixture);
    return fixture.stream;
  };
  navigator.mediaDevices.getUserMedia = makeStream;
  const start = async () => {
    $('record').click();
    await waitFor(() => !$('stop').hidden && $('audio-level').value > 0, 'synthetic recording');
    return fixtures.at(-1);
  };
  try {
    const first = await start();
    await waitFor(() => $('elapsed').textContent !== '00:00', 'elapsed timer');
    ok($('audio-level').value > 0 && $('record-indicator').classList.contains('active'), 'synthetic microphone shows live elapsed time and input level');
    $('stop').click();
    await waitFor(() => !$('audio-summary').hidden && contexts.at(-1).state === 'closed', 'stop preparation and context cleanup');
    ok(first.stream.getTracks().every(track => track.readyState === 'ended') && contexts.at(-1).state === 'closed', 'Stop ends all capture tracks and closes live AudioContext');
    ok($('audio-detail').textContent.includes('MONO / 16 kHz / PCM16') && $('audio-level').value === 0 && !$('record-indicator').classList.contains('active'), 'Stop prepares WAV and clears the final flushed input level');
    const second = await start();
    $('cancel-record').click();
    await waitFor(() => contexts.at(-1).state === 'closed', 'cancel cleanup');
    ok(second.stream.getTracks().every(track => track.readyState === 'ended') && $('audio-summary').hidden && $('audio-level').value === 0, 'Cancel stops synthetic input and discards audio');
    const third = await start();
    window.dispatchEvent(new PageTransitionEvent('pagehide'));
    await waitFor(() => contexts.at(-1).state === 'closed', 'pagehide cleanup');
    ok(third.stream.getTracks().every(track => track.readyState === 'ended') && $('audio-level').value === 0, 'pagehide stops synthetic tracks and closes capture context');
    return { passed: checks.length, checks, measured: { captureContextsClosed: contexts.filter(context => context.state === 'closed').length, syntheticStreamsEnded: fixtures.filter(fixture => fixture.stream.getTracks().every(track => track.readyState === 'ended')).length } };
  } finally {
    navigator.mediaDevices.getUserMedia = originalGetUserMedia;
    globalThis.AudioContext = originalAudio;
    for (const fixture of fixtures) {
      fixture.source.stop();
      fixture.stream.getTracks().forEach(track => track.stop());
      await fixture.context.close();
    }
    for (const context of contexts) if (context.state !== 'closed') await context.close();
  }
}
