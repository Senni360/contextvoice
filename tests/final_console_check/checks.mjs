/** Independent final checks; run only on scripts/final_console_check.py. */
const $ = id => document.getElementById(id);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function wait(predicate, label) {
  const start = performance.now();
  while (!await predicate()) {
    if (performance.now() - start > 8000) throw new Error(`Timeout: ${label}`);
    await sleep(25);
  }
}
const state = () => fetch('/__final/state').then(r => r.json());
const mode = delay => fetch('/__final/mode', {method:'POST', headers:{'Content-Type':'application/json'},body:JSON.stringify({delay})});
const writes = s => s.requests.filter(r => r.method === 'POST' && !r.path.startsWith('/__final/'));
async function health() {
  await wait(() => !$('check-health').disabled, 'health available');
  $('check-health').click();
  await wait(() => !$('check-health').disabled, 'health completed');
}
async function upload(seconds) {
  const bytes = await (await fetch(`/__final/audio/${seconds}`)).arrayBuffer();
  const transfer = new DataTransfer();
  transfer.items.add(new File([bytes], `synthetic-${seconds}s.wav`, {type:'audio/wav'}));
  $('audio-file').files = transfer.files;
  $('audio-file').dispatchEvent(new Event('change', {bubbles:true}));
  await wait(() => !$('record').disabled, 'upload settled');
  return bytes;
}
async function submit() {
  await wait(() => !$('transcribe').disabled, 'submit available');
  $('transcribe').click();
  await wait(() => $('cancel-request').hidden, 'submit completed');
  await wait(() => !$('check-health').disabled, 'post-submit health');
}

export async function run() {
  if (location.hostname !== '127.0.0.1') throw new Error('Loopback fixture required');
  const checks = [], copied = [], errors = [], violations = [];
  const ok = (condition, label, detail=null) => {checks.push({label, passed:!!condition, detail}); if (!condition) throw new Error(label);};
  const clipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  const media = navigator.mediaDevices.getUserMedia;
  const exec = document.execCommand;
  const consoleError = console.error;
  let clipboardPending = null, rejectCopy, micCalls = 0, commands = 0, pasteEvents = 0;
  const onError = event => errors.push(event.message || String(event.reason));
  const onCSP = event => violations.push({directive:event.violatedDirective, blocked:event.blockedURI});
  const onPaste = () => pasteEvents++;
  window.addEventListener('error', onError); window.addEventListener('unhandledrejection', onError);
  document.addEventListener('securitypolicyviolation', onCSP); document.addEventListener('paste', onPaste);
  console.error = (...args) => { errors.push(args.map(String).join(' ')); consoleError(...args); };
  Object.defineProperty(navigator, 'clipboard', {configurable:true,value:{writeText:text => {copied.push(text); return clipboardPending || Promise.resolve();}}});
  navigator.mediaDevices.getUserMedia = async () => {micCalls++; throw new Error('Real microphone prohibited by final check');};
  document.execCommand = () => {commands++; throw new Error('OS clipboard/paste prohibited');};
  try {
    const initial = await state();
    ok(initial.server_import.includes('final-console-check') && initial.assets.includes('final-console-check'), 'server imports and assets originate in exact reviewer checkout', initial);
    await health();
    ok($('residency').textContent === 'disabled' && $('policy').textContent === 'Local-only policy', 'health reports disabled model residency and local policy');
    const headers = {};
    for (const asset of ['', 'console.mjs','audio.mjs','protocol.mjs','console.css','recorder-worklet.js','mark.svg']) {
      const response = await fetch('/console/' + asset);
      const csp = response.headers.get('content-security-policy');
      headers[asset || 'index.html'] = {status:response.status, type:response.headers.get('content-type'), csp};
      ok(response.ok && csp.includes("script-src 'self'") && !csp.includes('unsafe-inline') && response.headers.get('x-content-type-options') === 'nosniff', `actual CSP/assets: ${asset || 'index.html'}`);
    }
    const before = writes(await state()).length;
    await upload(1);
    ok($('audio-detail').textContent.includes('1.00 s / MONO / 16 kHz / PCM16'), 'stereo 48k WAV converts locally to mono16k PCM16');
    ok(writes(await state()).length === before && copied.length === 0, 'preparation performs no backend writes or automatic clipboard action');
    $('repo').value = 'C:\\synthetic project\\x&y#z'; $('repo').dispatchEvent(new Event('input',{bubbles:true}));
    await submit();
    let current = await state();
    ok(current.asr.at(-1).frames === 16000 && current.asr.at(-1).dtype === 'float32' && current.asr.at(-1).shape.length === 1, 'real pipeline fake ASR receives exact mono float32 one-second samples');
    ok(current.contexts.at(-1).repo === $('repo').value, 'real context cache receives exact encoded repository path');
    ok($('transcript').textContent === 'rename useState in App.tsx' && !$('alternatives-section').hidden && copied.length === 0, 'integrated result exposes alternatives without copying');
    const count = writes(current).length;
    $('alternative-1').value = '1'; $('alternative-1').dispatchEvent(new Event('change',{bubbles:true}));
    ok($('transcript').textContent === 'rename use state in App.tsx', 'alternative changes selected plain wording');
    document.querySelector('input[value="annotated"]').click();
    ok($('transcript').textContent.includes('useState 0.90 | use state 0.40'), 'annotated view retains original server alternatives and scores');
    $('copy').click(); await wait(() => $('copy').textContent === 'Copied', 'explicit copy');
    ok(copied.length === 1 && copied[0] === $('transcript').textContent, 'actual Copy button invokes synthetic clipboard with annotated view');
    document.querySelector('input[value="plain"]').click();
    $('copy').click(); await wait(() => $('copy').textContent === 'Copied', 'plain copy');
    ok(copied.length === 2 && copied[1] === 'rename use state in App.tsx' && writes(await state()).length === count, 'plain Copy uses chosen wording and view/choice/copy cause no HTTP writes');
    // Independent assertion of the fixed stale rejection after a new view selection.
    clipboardPending = new Promise((_resolve,reject) => {rejectCopy=reject;});
    $('copy').click();
    document.querySelector('input[value="annotated"]').click();
    const notice = $('notice').textContent;
    rejectCopy(new Error('synthetic stale rejection')); clipboardPending = null;
    await sleep(60);
    ok($('notice').textContent === notice && $('copy').textContent === 'Copy text ↗', 'stale Copy rejection cannot overwrite a newer view or feedback');
    await upload(60);
    ok($('audio-detail').textContent.includes('60.00 s') && !$('transcribe').disabled, 'exact sixty-second stereo48k upload prepares successfully');
    await submit();
    ok((await state()).asr.at(-1).frames === 960000, 'sixty-second browser WAV reaches actual pipeline as exact 960000 frames');
    const beforeReject = writes(await state()).length;
    const over = await upload(61);
    ok($('notice').textContent.includes('60-second limit') && $('audio-summary').hidden && $('transcribe').disabled, 'sixty-one-second upload rejected locally with usable controls');
    ok(writes(await state()).length === beforeReject, 'local duration rejection sends no transcription request');
    const asrCount = (await state()).asr.length;
    const rejected = await fetch('/transcribe?output=json', {method:'POST',headers:{'Content-Type':'audio/wav'},body:over});
    ok(rejected.status === 422 && (await state()).asr.length === asrCount, 'actual server also rejects bypassed sixty-one-second WAV before fake ASR');
    await mode(1.2);
    $('refresh-context').click();
    await wait(async () => (await state()).context_started, 'native context entered');
    $('cancel-request').click();
    await wait(() => !$('check-health').disabled, 'cancel health');
    ok($('context-status').textContent.includes('Refresh cancelled') && $('notice').textContent.includes('server may still be processing'), 'context Cancel explains browser-only cancellation');
    const during = await (await fetch('/health')).json();
    ok(during.busy && $('refresh-context').disabled && $('server-busy').textContent === 'Busy', 'cancelled context still holds real worker gate and UI reflects busy');
    await wait(async () => (await state()).context_finished, 'native context drain');
    await mode(0); await health();
    ok(!$('refresh-context').disabled && $('context-status').textContent.includes('Refresh cancelled'), 'late cancelled response cannot replace cancellation status; controls recover');
    $('refresh-context').click(); await wait(() => $('cancel-request').hidden, 'fresh context refresh');
    ok($('context-status').textContent === 'refresh · 1 terms', 'explicit context retry succeeds through real collector/cache');
    await health(); await upload(1); await submit();
    ok(micCalls === 0 && commands === 0 && pasteEvents === 0 && copied.length === 3, 'no hardware mic call, automatic clipboard write, execCommand or paste event across all flows');
    ok(errors.length === 0 && violations.length === 0, 'no application console.error, uncaught error, unhandled rejection or CSP violation', {errors,violations});
    ok(document.documentElement.scrollWidth <= innerWidth, 'viewport has no horizontal page overflow', {scrollWidth:document.documentElement.scrollWidth, width:innerWidth});
    return {passed:checks.length, checks, viewport:[innerWidth,innerHeight], userAgent:navigator.userAgent, headers, errors, violations, finalState:await state()};
  } finally {
    if (clipboard) Object.defineProperty(navigator,'clipboard',clipboard); else delete navigator.clipboard;
    navigator.mediaDevices.getUserMedia = media; document.execCommand = exec; console.error = consoleError;
    window.removeEventListener('error',onError); window.removeEventListener('unhandledrejection',onError);
    document.removeEventListener('securitypolicyviolation',onCSP); document.removeEventListener('paste',onPaste);
    await mode(0);
  }
}

/** Regression-specific synthetic track end while the worklet import is unresolved.
 * Asserts immediate cleanup, then publishes a new upload before the old await ends.
 * No real getUserMedia or OS microphone is called.
 */
export async function trackEndCheck() {
  const RealAudio = globalThis.AudioContext;
  const getUserMedia = navigator.mediaDevices.getUserMedia;
  const captures = [], checks = [];
  const producer = new RealAudio();
  const oscillator = producer.createOscillator();
  const destination = producer.createMediaStreamDestination();
  oscillator.connect(destination); oscillator.start();
  let entered = false, release;
  const gate = new Promise(resolve => {release=resolve;});
  const before = (await state()).asr.length;
  const check = (condition,label) => {checks.push({label,passed:!!condition}); if(!condition)throw new Error(label);};
  globalThis.AudioContext = class extends RealAudio {
    constructor(...args) {
      super(...args); captures.push(this);
      const add = this.audioWorklet.addModule.bind(this.audioWorklet);
      this.audioWorklet.addModule = async (...moduleArgs) => {
        await add(...moduleArgs); entered=true; await gate;
      };
    }
  };
  navigator.mediaDevices.getUserMedia = async () => destination.stream;
  try {
    await producer.resume();
    $('record').click(); await wait(() => entered, 'synthetic worklet awaiting');
    const track = destination.stream.getAudioTracks()[0];
    track.stop(); track.dispatchEvent(new Event('ended'));
    await wait(() => captures[0].state === 'closed', 'track immediate cleanup');
    check(!$('record').disabled && $('stop').hidden && $('audio-summary').hidden && $('notice').textContent.includes('access ended'), 'ended input immediately returns DOM to usable idle before worklet await resolves');
    check(track.readyState === 'ended' && captures[0].state === 'closed', 'pending startup immediately ends synthetic track and closes capture context');
    // Restore AudioContext for file decoding; the obsolete capture still awaits gate.
    globalThis.AudioContext = RealAudio;
    await upload(1);
    const newNotice = $('notice').textContent;
    release(); await sleep(80);
    check($('audio-name').textContent === 'synthetic-1s.wav' && !$('transcribe').disabled && $('notice').textContent === newNotice, 'old ended-worklet completion cannot erase a newer upload or its feedback');
    check((await state()).asr.length === before, 'track failure and replacement preparation submit no audio');
    check(captures.every(context => context.state === 'closed') && destination.stream.getTracks().every(track => track.readyState === 'ended'), 'all synthetic capture resources released');
    return {passed:checks.length,checks,viewport:[innerWidth,innerHeight],hardwareMicCalls:0};
  } finally {
    release(); navigator.mediaDevices.getUserMedia=getUserMedia; globalThis.AudioContext=RealAudio;
    oscillator.stop(); destination.stream.getTracks().forEach(track => track.stop());
    await producer.close();
    for (const context of captures) if(context.state !== 'closed') await context.close();
  }
}

export function placeholderCheck() {
  const input=$('repo'), pseudo=getComputedStyle(input,'::placeholder'), style=getComputedStyle(input);
  const rgb = color => color.match(/[\d.]+/g).slice(0,3).map(Number).map(v => {v/=255;return v<=.04045?v/12.92:((v+.055)/1.055)**2.4;});
  const luminance = color => {const v=rgb(color);return .2126*v[0]+.7152*v[1]+.0722*v[2];};
  const foreground=luminance(pseudo.color), background=luminance(style.backgroundColor);
  const ratio=(Math.max(foreground,background)+.05)/(Math.min(foreground,background)+.05);
  if(ratio<4.5 || Number(pseudo.opacity)!==1) throw new Error('Placeholder contrast below 4.5:1 or faded opacity');
  return {passed:1,color:pseudo.color,background:style.backgroundColor,opacity:pseudo.opacity,ratio};
}
