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
  await submitAndWait(() => $('transcript').textContent === 'rename use state in AuthProvider.tsx');
  ok(!$('copy').disabled && !$('alternatives-section').hidden, 'successful evidence enables copy and span alternatives');
  const requests = (await (await fetch('/__mock/state')).json()).requests;
  const request = requests.at(-1);
  ok(request.content_type === 'audio/wav' && request.audio.rate === 16000 && request.audio.channels === 1 && request.audio.width === 2 && request.audio.frames === 16000 && request.bytes === 32044, 'mock backend independently parses valid raw mono16k PCM16 bytes');
  ok(request.query.repo[0] === $('repo').value && request.query.output[0] === 'json', 'repository and output use exact backend query contract');
  const row = $('alternatives-list').firstElementChild;
  ok($('result-state').textContent === '1 TO REVIEW' && document.activeElement === row, 'heard-first result focuses review without accepting a suggestion');
  row.dispatchEvent(new KeyboardEvent('keydown', { key: 'a', bubbles: true }));
  ok($('transcript').textContent === 'rename useState in AuthProvider.tsx' && row.querySelector('[data-choice="0"]').getAttribute('aria-pressed') === 'true', 'one-key accept updates plain copy and pressed state');
  row.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', bubbles: true }));
  ok($('transcript').textContent === 'rename use state in AuthProvider.tsx' && $('result-state').textContent === 'REVIEW COMPLETE', 'one-key safe keep restores heard wording and completes review');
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

/** Multiple uncertain spans, revision and explicit copy; mock server only. */
export async function runReviewDOMChecks() {
  const checks = [];
  const ok = (condition, label) => { if (!condition) throw new Error(label); checks.push(label); };
  await mode({ health: 'cloud', transcribe: 'review', delay: 0 }); await recheck();
  ok($('policy').textContent === 'Cloud permitted · usage not reported' && $('processing-notice').textContent === $('policy').textContent, 'cloud permission is visible before send without claiming cloud use');
  const transfer = new DataTransfer();
  transfer.items.add(new File([await (await fetch('/fixture.wav')).arrayBuffer()], 'review.wav', { type: 'audio/wav' }));
  $('audio-file').files = transfer.files;
  $('audio-file').dispatchEvent(new Event('change', { bubbles: true }));
  await waitFor(() => !$('transcribe').disabled, 'review audio preparation');
  await submitAndWait(() => $('result-state').textContent === '2 TO REVIEW');
  const [first, second] = $('alternatives-list').children;
  ok($('transcript').textContent === 'Ask cloud about use state.' && first.querySelectorAll('button').length === 3, 'pending copy uses heard text and deduplicates alternatives');
  ok(document.activeElement === first && first.querySelectorAll('[aria-pressed="true"]').length === 0, 'first review has focus with no implied acceptance');
  $('repo').focus();
  $('repo').dispatchEvent(new KeyboardEvent('keydown', { key: 'a', bubbles: true }));
  ok($('result-state').textContent === '2 TO REVIEW', 'typing outside review cannot accept wording');
  first.focus();
  first.dispatchEvent(new KeyboardEvent('keydown', { key: 'a', repeat: true, bubbles: true }));
  first.dispatchEvent(new KeyboardEvent('keydown', { key: 'a', ctrlKey: true, bubbles: true }));
  ok($('result-state').textContent === '2 TO REVIEW', 'repeat and modified keys leave decisions pending');
  first.dispatchEvent(new KeyboardEvent('keydown', { key: '2', bubbles: true }));
  ok($('transcript').textContent === 'Ask Claud about use state.' && document.activeElement === second, 'number key picks the displayed alternative and advances focus');
  second.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', bubbles: true }));
  ok($('result-state').textContent === 'REVIEW COMPLETE' && second.querySelector('[data-choice="-1"]').getAttribute('aria-pressed') === 'true', 'safe keep works when heard text is absent from candidates');
  document.querySelector('input[value="resolved"]').click();
  first.querySelector('[data-choice="0"]').click();
  ok(document.querySelector('input[value="plain"]').checked && $('transcript').textContent === 'Ask Claude about use state.' && $('copy').textContent === 'Copy plain ↗', 'revising a choice explicitly returns to updated plain copy');
  await submitAndWait(() => $('result-state').textContent === '2 TO REVIEW');
  first.focus(); // Detached rows must not remain the active review after a new result.
  ok(document.activeElement !== first && $('review-progress').textContent === '0 of 2 reviewed', 'new transcription resets decisions and old row focus');
  $('alternatives-list').firstElementChild.querySelector('[data-choice="0"]').click();
  $('keep-pending').click();
  ok($('transcript').textContent === 'Ask Claude about use state.' && $('review-progress').textContent === '2 of 2 reviewed', 'keep remaining preserves an earlier accepted suggestion');
  await submitAndWait(() => $('result-state').textContent === '2 TO REVIEW');
  const descriptor = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  const writes = [];
  let settle;
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText: text => { writes.push(text); return new Promise((resolve, reject) => { settle = { resolve, reject }; }); } } });
  try {
    ok(writes.length === 0, 'review never writes the clipboard automatically');
    $('copy').click(); settle.resolve();
    await waitFor(() => $('copy').textContent === 'Copied', 'safe draft copy');
    ok(writes[0] === 'Ask cloud about use state.' && $('notice').textContent.includes('2 unreviewed spans'), 'explicit copy keeps heard text for pending spans and explains it');
    $('copy').click();
    const row = $('alternatives-list').firstElementChild;
    row.querySelector('[data-choice="0"]').click();
    const notice = $('notice').textContent;
    const focus = document.activeElement;
    settle.reject(new Error('Synthetic stale choice failure'));
    await sleep(30);
    ok($('notice').textContent === notice && document.activeElement === focus, 'stale copy failure cannot override a newer wording decision or focus');
  } finally {
    if (descriptor) Object.defineProperty(navigator, 'clipboard', descriptor);
    else delete navigator.clipboard;
  }
  await mode({ health: 'unknown' }); await recheck();
  ok($('processing-notice').textContent === 'Processing policy not reported', 'missing local/cloud status remains unknown');
  ok(document.documentElement.scrollWidth <= innerWidth, 'review choices do not overflow the viewport');
  await mode({ health: 'ready', transcribe: 'success' }); await recheck();
  return { passed: checks.length, checks };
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

/** Delayed fake clipboard promises only; never reads or writes the OS clipboard. */
export async function runHardeningDOMChecks() {
  const checks = [];
  const ok = (condition, label) => { if (!condition) throw new Error(label); checks.push(label); };
  const descriptor = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  let settle;
  let writes = 0;
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: {
    writeText: () => { writes++; return new Promise((resolve, reject) => { settle = { resolve, reject }; }); },
  } });
  const upload = async () => {
    const transfer = new DataTransfer();
    transfer.items.add(new File([await (await fetch('/fixture.wav')).arrayBuffer()], 'clipboard-regression.wav', { type: 'audio/wav' }));
    $('audio-file').files = transfer.files;
    $('audio-file').dispatchEvent(new Event('change', { bubbles: true }));
    await waitFor(() => !$('transcribe').disabled, 'clipboard fixture ready');
  };
  const result = async () => {
    await mode({ health: 'ready', transcribe: 'success', delay: 0 }); await recheck();
    if ($('audio-summary').hidden) await upload();
    await submitAndWait(() => !$('copy').disabled);
  };
  const unchanged = async (notice, focused, label) => {
    await sleep(30);
    ok($('notice').textContent === notice && document.activeElement === focused, label);
  };
  try {
    const placeholder = getComputedStyle($('repo'), '::placeholder');
    const background = getComputedStyle($('repo')).backgroundColor;
    const luminance = color => color.match(/[\d.]+/g).slice(0, 3).map(Number).map(value => {
      const channel = value / 255;
      return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
    }).reduce((sum, value, index) => sum + value * [0.2126, 0.7152, 0.0722][index], 0);
    const contrast = (luminance(background) + 0.05) / (luminance(placeholder.color) + 0.05);
    ok(contrast >= 4.5 && Number(placeholder.opacity) === 1, 'computed repository placeholder meets 4.5:1 without transparency');

    await result();
    ok(writes === 0, 'preparing and transcribing never invokes clipboard');
    $('copy').click(); settle.reject(new Error('Synthetic current failure'));
    await waitFor(() => $('notice').textContent.includes('Clipboard access failed'), 'current copy rejection');
    ok(document.activeElement === $('transcript'), 'current copy failure announces manual recovery and focuses visible transcript');

    $('copy').click();
    document.querySelector('input[value="annotated"]').click();
    $('repo').focus();
    const formatNotice = $('notice').textContent;
    settle.reject(new Error('Synthetic old format failure'));
    await unchanged(formatNotice, $('repo'), 'old format rejection changes neither feedback nor focus');

    $('copy').click();
    $('remove-audio').click();
    const removedNotice = $('notice').textContent;
    settle.resolve();
    await unchanged(removedNotice, $('audio-file'), 'old successful copy cannot replace audio removal feedback');
    ok($('copy').disabled && $('transcript').hidden, 'removed transcript remains hidden and cannot be copied');

    await result();
    $('copy').click();
    await mode({ delay: 0.4 });
    $('transcribe').click();
    await waitFor(() => !$('cancel-request').hidden, 'new request cancel');
    $('cancel-request').click();
    const cancellationNotice = $('notice').textContent;
    settle.reject(new Error('Synthetic stale failure'));
    await unchanged(cancellationNotice, $('record'), 'delayed clipboard rejection preserves newer cancellation feedback and focus');
    ok($('transcript').hidden && $('copy').disabled && $('result-state').textContent === 'REQUEST CANCELLED', 'cancelled request keeps transcript cleared');
    await sleep(500);

    await result();
    $('copy').click();
    const disposalNotice = $('notice').textContent;
    $('repo').focus();
    window.dispatchEvent(new PageTransitionEvent('pagehide'));
    settle.reject(new Error('Synthetic disposed failure'));
    await unchanged(disposalNotice, $('repo'), 'clipboard rejection after pagehide changes neither feedback nor focus');
    ok(writes === 5, 'only five explicit simulated Copy clicks invoke fake writes');
    return { passed: checks.length, checks, measured: { placeholder: placeholder.color, background, contrast, fakeWrites: writes } };
  } finally {
    if (descriptor) Object.defineProperty(navigator, 'clipboard', descriptor);
    else delete navigator.clipboard;
    await mode({ health: 'ready', transcribe: 'success', delay: 0 });
  }
}
