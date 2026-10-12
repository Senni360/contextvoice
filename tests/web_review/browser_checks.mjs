/** Independent checks in a real console DOM, using the actual ASGI bridge. */
const $ = id => document.getElementById(id);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
export async function waitFor(predicate, label, timeout = 5000) {
  const start = performance.now();
  while (!predicate()) {
    if (performance.now() - start > timeout) throw new Error(`Timed out: ${label}`);
    await sleep(20);
  }
}
const mode = patch => fetch('/__review/mode', {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(patch),
}).then(response => response.json());
const serverState = () => fetch('/__review/state').then(response => response.json());
async function recheck() {
  await waitFor(() => !$('check-health').disabled, 'health control');
  $('check-health').click();
  await waitFor(() => !$('check-health').disabled, 'health result');
}
export async function uploadTone(name = 'independent-review.wav') {
  const response = await fetch('/__review/tone.wav');
  const file = new File([await response.arrayBuffer()], name, { type: 'audio/wav' });
  const transfer = new DataTransfer();
  transfer.items.add(file);
  $('audio-file').files = transfer.files;
  $('audio-file').dispatchEvent(new Event('change', { bubbles: true }));
  await waitFor(() => !$('record').disabled && !$('audio-summary').hidden, 'file ready');
}
async function submit() {
  await waitFor(() => !$('transcribe').disabled, 'transcription control');
  $('transcribe').click();
  await waitFor(() => $('cancel-request').hidden, 'transcription completion');
}
function collector() {
  const checks = [];
  return {
    check(condition, name, detail = null) { checks.push({ name, passed: !!condition, detail }); },
    finish(measured = {}) { return { passed: checks.filter(x => x.passed).length, failed: checks.filter(x => !x.passed), checks, measured }; },
  };
}

export async function runDOMReview() {
  const report = collector();
  const originalClipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  const originalFetch = window.fetch;
  const copied = [];
  let delayedWrite = null;
  let rejectWrite;
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: {
    writeText: text => { copied.push(text); return delayedWrite || Promise.resolve(); },
  } });
  const observations = [];
  try {
    await mode({ status: 200, delay: 0, injection: false, health: 'ready' });
    await recheck();
    const mount = await fetch('/console/', { redirect: 'manual' });
    const csp = mount.headers.get('content-security-policy');
    report.check(mount.ok && csp.includes("script-src 'self'") && csp.includes("frame-ancestors 'none'") && mount.headers.get('x-frame-options') === 'DENY', 'real mount applies strict response CSP and frame protection', csp);
    const health = await (await fetch('/health')).json();
    report.check(health.asr_residency.state === 'disabled' && health.asr_residency.device === null && $('residency').textContent === 'disabled', 'actual worker residency does not claim a loaded model/device');
    const before = (await serverState()).requests.length;
    await uploadTone();
    report.check((await serverState()).requests.length === before && copied.length === 0, 'local preparation sends no audio or clipboard write');
    $('repo').value = 'C:\\review project\\x&y#z';
    $('repo').dispatchEvent(new Event('input', { bubbles: true }));
    await submit();
    const request = (await serverState()).requests.at(-1);
    report.check(request.frames === 16000 && request.rate === 16000 && request.kwargs.repo === $('repo').value, 'real ASGI audio parser passes exactly 16000 mono frames and original repository to native fixture', request);
    report.check($('transcript').textContent === 'rename useState in App.tsx' && copied.length === 0, 'successful response remains review-only until Copy click');
    const select = $('alternative-1');
    select.value = '1'; select.dispatchEvent(new Event('change', { bubbles: true }));
    const plain = $('transcript').textContent;
    document.querySelector('input[value="annotated"]').click();
    const annotation = $('transcript').textContent;
    report.check(plain === 'rename use state in App.tsx' && annotation.includes('useState 0.90 | use state 0.40') && copied.length === 0, 'plain selection preserves exact annotated evidence and never auto-copies');
    $('copy').click();
    await waitFor(() => $('copy').textContent === 'Copied', 'annotation copy');
    report.check(copied.length === 1 && copied[0] === annotation, 'explicit annotation Copy collects annotation only');
    document.querySelector('input[value="plain"]').click();
    $('copy').click();
    await waitFor(() => $('copy').textContent === 'Copied', 'plain copy');
    report.check(copied.length === 2 && copied[1] === plain, 'explicit plain Copy collects selected plain wording only');

    for (const status of [401, 409, 415, 500, 503]) {
      await mode({ status });
      await submit();
      report.check($('notice').textContent.includes(`HTTP ${status}`) && $('copy').disabled && $('transcript').hidden && $('result-state').textContent === 'REQUEST FAILED', `HTTP ${status} shows bounded error with no stale result`);
      if (status === 401) report.check($('notice').textContent.includes('cannot authenticate'), '401 explains token-enabled console limitation');
      await mode({ status: 200 });
      await submit();
      report.check(!$('copy').disabled && $('transcript').textContent.includes('useState'), `retry after HTTP ${status} succeeds with retained prepared audio`);
    }
    await mode({ health: 'busy' }); await recheck();
    report.check($('transcribe').disabled && $('refresh-context').disabled && !$('record').disabled, 'busy server blocks sending while local input remains usable');
    await mode({ health: '401' }); await recheck();
    report.check($('policy').textContent.includes('Unknown') && $('residency').textContent.includes('Unknown') && $('server-busy').textContent === 'Unknown', 'failed health clears stale policy, residency and busy claims');
    await mode({ health: 'ready', delay: 0.8 }); await recheck();
    $('transcribe').click();
    await sleep(20);
    await waitFor(() => $('cancel-request').hidden === false, 'cancel available');
    await sleep(100);
    $('cancel-request').click();
    await waitFor(() => $('server-busy').textContent === 'Busy', 'real native worker remains busy after browser abort');
    report.check($('transcribe').disabled && $('copy').disabled && $('result-state').textContent === 'REQUEST CANCELLED', 'browser abort publishes no result and actual native worker gate blocks retry');
    const concurrent = await fetch('/transcribe?output=json', { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: new Uint8Array([0]) });
    report.check(concurrent.status === 409, 'actual bridge rejects concurrent request while cancelled native fixture drains');
    await sleep(900); await recheck();
    report.check($('transcript').hidden && !$('transcribe').disabled, 'late native completion cannot republish cancelled output; recheck unlocks retry');

    await mode({ delay: 0, injection: true }); await submit();
    report.check(!window.__reviewInjected && !document.querySelector('#transcript img,#warnings img,#alternatives-list img') && $('transcript').textContent.includes('<img'), 'model, candidate and warning markup stays inert text');
    await mode({ injection: false }); await submit();
    const realFetch = window.fetch;
    window.fetch = (route, options) => String(route).startsWith('/transcribe') ? Promise.reject(new TypeError('Synthetic network failure')) : realFetch(route, options);
    await submit();
    report.check($('notice').textContent.includes('Could not reach the API') && $('copy').disabled, 'network failure becomes actionable message and clears copy');
    window.fetch = originalFetch;
    await submit();

    // Repro: an earlier rejected Copy must not replace a newer request/cancel status.
    delayedWrite = new Promise((_resolve, reject) => { rejectWrite = reject; });
    $('copy').click();
    await mode({ delay: 0.6 });
    $('transcribe').click();
    await sleep(80);
    $('cancel-request').click();
    const newerNotice = $('notice').textContent;
    rejectWrite(new Error('Synthetic clipboard rejection'));
    await sleep(40);
    observations.push({ name: 'stale-copy-rejection', expected: newerNotice, actual: $('notice').textContent, activeElement: document.activeElement.id, transcriptHidden: $('transcript').hidden, reproduced: $('notice').textContent.includes('Clipboard access failed') });
    await sleep(700);
    await mode({ delay: 0 }); await recheck();
    report.check(copied.length === 3, 'only three explicit test Copy clicks invoked fake clipboard across success, failures, choices and cancellation');
    return report.finish({ viewport: [innerWidth, innerHeight], observations, csp });
  } finally {
    window.fetch = originalFetch;
    if (originalClipboard) Object.defineProperty(navigator, 'clipboard', originalClipboard);
    else delete navigator.clipboard;
    await mode({ status: 200, delay: 0, health: 'ready', injection: false });
  }
}
export async function inspectLayout() {
  const visible = element => element.getClientRects().length && getComputedStyle(element).visibility !== 'hidden';
  return {
    viewport: [innerWidth, innerHeight], scrollWidth: document.documentElement.scrollWidth,
    controls: [...document.querySelectorAll('button,input,select,summary,a')].filter(visible).map(element => {
      const box = element.getBoundingClientRect();
      return { id: element.id || element.getAttribute('name') || element.textContent.trim(), width: box.width, height: box.height, disabled: !!element.disabled };
    }),
    clipped: [...document.querySelectorAll('.section-heading,.audio-summary,.record-readout,.output-toolbar')].filter(visible).filter(element => element.scrollWidth > element.clientWidth + 1).map(element => ({ class: element.className, scroll: element.scrollWidth, client: element.clientWidth })),
    focus: { id: document.activeElement.id, tag: document.activeElement.tagName, visible: document.activeElement.matches(':focus-visible'), outline: getComputedStyle(document.activeElement).outline },
  };
}

export async function runAudioReview() {
  const report = collector();
  const { resampleWav, inspectAudio, AudioTools } = await import('/console/audio.mjs');
  const samples = new Float32Array(48000 * 60);
  for (let index = 0; index < samples.length; index++) samples[index] = 0.2 * Math.sin(2 * Math.PI * 440 * index / 48000);
  const start = performance.now();
  const output = await resampleWav(samples, 48000);
  const info = inspectAudio(output.bytes);
  report.check(info.frames === 960000 && output.duration === 60 && output.bytes.byteLength === 1920044, 'actual OfflineAudioContext resamples a full sixty-second clip into exact bounded WAV', info);
  report.check(info.channels === 1 && info.sampleRate === 16000 && info.blockAlign === 2, 'full-length output is mono 16 kHz PCM16');
  const view = new DataView(output.bytes);
  let crossings = 0;
  for (let index = 201; index < 15800; index++) if (view.getInt16(44 + (index - 1) * 2, true) < 0 && view.getInt16(44 + index * 2, true) >= 0) crossings++;
  const toneHz = crossings * 16000 / 15599;
  report.check(Math.abs(toneHz - 440) < 2, 'resampling preserves 440 Hz tone within zero-crossing estimate tolerance', toneHz);
  let tooLong = '';
  try { await resampleWav(new Float32Array(48000 * 60 + 1), 48000); }
  catch (error) { tooLong = error.message; }
  report.check(tooLong.includes('60-second limit'), 'one source frame above sixty seconds rejects before resampling');
  const tools = new AudioTools();
  const decoded = await tools.fromFile(new File([output.bytes], 'sixty-seconds.wav'));
  report.check(decoded.duration === 60 && decoded.bytes.byteLength === 1920044 && tools.contexts.size === 0, 'full-length PCM WAV browser decode keeps exact bound and retains no live contexts');
  return report.finish({ info, bytes: output.bytes.byteLength, duration: output.duration, toneHz, combinedResampleAndDecodeMs: performance.now() - start, tooLong });
}

/** Synthetic oscillator streams only; no hardware permissions or real mic calls. */
export async function runMicrophoneReview() {
  const report = collector();
  const RealAudio = globalThis.AudioContext;
  const RealOffline = globalThis.OfflineAudioContext;
  const originalGetUserMedia = navigator.mediaDevices.getUserMedia;
  const captures = [];
  const fixtures = [];
  let gateModule = null;
  let moduleEntered = false;
  let gateResume = null;
  let resumeEntered = false;
  let gateOffline = null;
  let offlineEntered = false;
  const deferred = () => {
    let resolve;
    const promise = new Promise(done => { resolve = done; });
    return { promise, resolve };
  };
  globalThis.AudioContext = class extends RealAudio {
    constructor(...args) {
      super(...args); captures.push(this);
      const addModule = this.audioWorklet.addModule.bind(this.audioWorklet);
      this.audioWorklet.addModule = async (...moduleArgs) => {
        await addModule(...moduleArgs);
        if (gateModule) { const gate = gateModule; gateModule = null; moduleEntered = true; await gate.promise; }
      };
    }
    async resume() {
      await super.resume();
      if (gateResume) { const gate = gateResume; gateResume = null; resumeEntered = true; await gate.promise; }
    }
  };
  globalThis.OfflineAudioContext = class extends RealOffline {
    async startRendering() {
      const result = await super.startRendering();
      if (gateOffline) { const gate = gateOffline; gateOffline = null; offlineEntered = true; await gate.promise; }
      return result;
    }
  };
  const makeStream = async () => {
    const context = new RealAudio();
    const source = context.createOscillator();
    const gain = context.createGain();
    const destination = context.createMediaStreamDestination();
    source.frequency.value = 440; gain.gain.value = 0.08;
    source.connect(gain).connect(destination); source.start();
    await context.resume();
    const fixture = { context, source, stream: destination.stream };
    fixtures.push(fixture);
    return fixture.stream;
  };
  const closed = () => captures.every(context => context.state === 'closed');
  const ended = () => fixtures.every(fixture => fixture.stream.getTracks().every(track => track.readyState === 'ended'));
  const recording = () => !$('stop').hidden && $('audio-level').value > 0;
  const start = async () => { $('record').click(); await waitFor(recording, 'synthetic recording'); };
  const cancelled = async () => {
    $('cancel-record').click();
    await waitFor(closed, 'capture contexts closed');
  };
  const observations = [];
  try {
    await mode({ health: 'ready', status: 200, delay: 0 }); await recheck();
    // Two permission attempts: the old stream resolves after a new recording starts.
    const late = deferred();
    navigator.mediaDevices.getUserMedia = () => late.promise;
    $('record').click();
    await waitFor(() => !$('cancel-record').hidden, 'permission cancel');
    $('cancel-record').click();
    navigator.mediaDevices.getUserMedia = makeStream;
    await start();
    const oldStream = await makeStream();
    late.resolve(oldStream);
    await sleep(50);
    report.check(recording() && oldStream.getTracks().every(track => track.readyState === 'ended'), 'late stream from cancelled permission ends without cancelling new recording');
    await cancelled();
    report.check(closed() && ended() && $('audio-summary').hidden, 'cancel after overlapping permission releases every capture track/context');

    // Cancellation while worklet loading and while AudioContext.resume resolves.
    const moduleGate = deferred(); gateModule = moduleGate;
    $('record').click();
    await waitFor(() => moduleEntered, 'module gate entered');
    await cancelled();
    await start(); moduleGate.resolve(); await sleep(50);
    report.check(recording(), 'cancelled worklet-loading completion cannot replace the new recording');
    await cancelled();

    // Repro: a track disconnects while addModule is still pending, before ended listeners exist.
    moduleEntered = false;
    const disconnectGate = deferred(); gateModule = disconnectGate;
    $('record').click();
    await waitFor(() => moduleEntered, 'disconnect module gate');
    const disconnectedTrack = fixtures.at(-1).stream.getAudioTracks()[0];
    disconnectedTrack.stop(); disconnectedTrack.dispatchEvent(new Event('ended'));
    disconnectGate.resolve();
    await waitFor(() => !$('stop').hidden || !$('record').disabled, 'disconnected startup settles');
    await sleep(100);
    observations.push({ name: 'track-ended-during-worklet-load', trackState: disconnectedTrack.readyState, audioState: $('audio-state').textContent, stopVisible: !$('stop').hidden, contextState: captures.at(-1).state, level: $('audio-level').value, reproduced: !$('stop').hidden && disconnectedTrack.readyState === 'ended' });
    if (!$('stop').hidden || !$('cancel-record').hidden) await cancelled();

    const resumeGate = deferred(); gateResume = resumeGate;
    $('record').click();
    await waitFor(() => resumeEntered, 'resume gate entered');
    await cancelled();
    await start(); resumeGate.resolve(); await sleep(50);
    report.check(recording(), 'cancelled resume completion cannot replace the new recording');
    await cancelled();

    // Stop is asynchronous; cancelling resampling must not remove a newer upload.
    await start(); await sleep(200);
    const renderGate = deferred(); gateOffline = renderGate;
    $('stop').click();
    await waitFor(() => offlineEntered, 'offline resample gate entered');
    $('cancel-request').click();
    await uploadTone('newer-upload.wav');
    renderGate.resolve(); await sleep(60);
    report.check($('audio-name').textContent === 'newer-upload.wav' && !$('transcribe').disabled && closed() && ended(), 'cancelled Stop/resample never publishes over newer upload and releases live capture');

    // Real track termination must discard the recording and return to usable controls.
    await start();
    const track = fixtures.at(-1).stream.getAudioTracks()[0];
    track.stop(); track.dispatchEvent(new Event('ended'));
    await waitFor(closed, 'ended cleanup');
    report.check($('audio-summary').hidden && !$('record').disabled && $('notice').textContent.includes('access ended'), 'unexpected track end discards audio and returns to Record');

    // The worklet cap is exercised in a real AudioContext with a shortened local cap.
    const { MicrophoneCapture } = await import('/console/audio.mjs');
    let reached = false;
    const direct = new MicrophoneCapture({ maxSeconds: 0.2, onLimit: () => { reached = true; } });
    await direct.start();
    await waitFor(() => reached, 'worklet frame limit');
    const limited = await direct.stop();
    await waitFor(closed, 'limited context closed');
    report.check(limited.samples.length === Math.floor(limited.sampleRate * 0.2) && closed(), 'real AudioWorklet stops at exact sample ceiling and stop flush closes context', { frames: limited.samples.length, rate: limited.sampleRate });

    // Rapid double Stop must yield one prepared recording, then a cancel stays empty.
    await start(); await sleep(130);
    $('stop').click(); $('stop').click();
    await waitFor(() => !$('audio-summary').hidden && !$('record').disabled, 'double-stop preparation');
    report.check(closed() && ended() && $('audio-detail').textContent.includes('MONO / 16 kHz / PCM16'), 'rapid double Stop produces one WAV and ends all capture resources');
    await start(); await cancelled();
    report.check($('audio-summary').hidden && $('audio-level').value === 0, 'new recording Cancel removes preceding prepared WAV and clears meter');

    // Repro: hidden controls should not cancel a current operation when an old event fires.
    await start();
    window.dispatchEvent(new PageTransitionEvent('pagehide'));
    await waitFor(closed, 'pagehide cleanup');
    report.check(closed() && ended(), 'pagehide stops all synthetic capture tracks and closes every live capture context');
    observations.push({ name: 'cleanup-total', contexts: captures.length, closed: captures.filter(x => x.state === 'closed').length, streams: fixtures.length, ended: fixtures.filter(x => x.stream.getTracks().every(t => t.readyState === 'ended')).length });
    return report.finish({ observations });
  } finally {
    gateModule?.resolve(); gateResume?.resolve(); gateOffline?.resolve();
    navigator.mediaDevices.getUserMedia = originalGetUserMedia;
    globalThis.AudioContext = RealAudio;
    globalThis.OfflineAudioContext = RealOffline;
    for (const fixture of fixtures) {
      fixture.source.stop(); fixture.stream.getTracks().forEach(track => track.stop());
      await fixture.context.close();
    }
    for (const context of captures) if (context.state !== 'closed') await context.close();
  }
}
