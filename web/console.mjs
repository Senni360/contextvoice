import { AudioTools, MicrophoneCapture, resampleWav } from './audio.mjs';
import { apiPath, requestJSON, healthLimits, verifyHealth, verifyResult, outputText, durationLabel, describeValue } from './protocol.mjs';

const $ = id => document.getElementById(id);
const audioTools = new AudioTools();
const state = { phase: 'idle', health: null, audio: null, result: null, resultState: 'AWAITING AUDIO', selections: new Map(), operation: null, capture: null, healthRequest: null, disposed: false };
let timerFrame = 0;
let recordingDeadline = 0;
let recordingStarted = 0;
let copyVersion = 0;

function announce(message, kind = 'info') {
  $('notice').textContent = message;
  $('notice').dataset.kind = kind;
  $('notice').hidden = !message;
}

function limits() { return healthLimits(state.health); }
function busy() { return state.phase !== 'idle'; }
function remoteAvailable() { return !!state.health && !state.health.busy; }
function format() { return document.querySelector('input[name="format"]:checked').value; }

function renderControls() {
  const locked = busy();
  const recording = state.phase === 'recording';
  const awaitingMic = state.phase === 'permission';
  $('audio-file').disabled = locked;
  $('record').disabled = locked;
  $('record').hidden = recording;
  $('record').textContent = awaitingMic ? 'Waiting for microphone…' : '● Record microphone';
  $('stop').hidden = !recording;
  $('cancel-record').hidden = !recording && !awaitingMic;
  $('remove-audio').disabled = locked;
  $('repo').disabled = locked;
  $('refresh-context').disabled = locked || !remoteAvailable();
  $('transcribe').disabled = locked || !state.audio || !remoteAvailable();
  $('transcribe').textContent = state.phase === 'transcribing' ? 'Transcribing…' : 'Transcribe audio ↗';
  $('cancel-request').hidden = !['reading', 'preparing', 'transcribing', 'refreshing'].includes(state.phase);
  $('cancel-request').textContent = ['reading', 'preparing'].includes(state.phase) ? 'Cancel preparation' : 'Cancel request';
  $('check-health').disabled = !!state.healthRequest;
  $('record-indicator').classList.toggle('active', recording);
  $('transcript-surface').setAttribute('aria-busy', String(state.phase === 'transcribing'));
  $('audio-state').textContent = ({ permission: 'MIC PERMISSION', recording: 'RECORDING', reading: 'PREPARING', preparing: 'PREPARING' })[state.phase] ?? (state.audio ? 'AUDIO READY' : 'NO AUDIO');
  if (!state.result) $('result-state').textContent = state.phase === 'transcribing' ? 'PROCESSING' : state.resultState;
  $('copy').disabled = !state.result || !outputText(state.result, format(), state.selections);
  const { maxSeconds, maxBytes, reported } = limits();
  $('upload-limit').textContent = `up to ${Number(maxSeconds.toFixed(2))} seconds / ${Number((maxBytes / 1024 / 1024).toFixed(1))} MiB`;
  $('record-limit').textContent = `/ ${durationLabel(maxSeconds)}`;
  if (state.phase === 'transcribing') $('submit-note').textContent = 'Waiting for the server. Cancelling stops waiting; server processing may continue.';
  else if (!state.health) $('submit-note').textContent = 'API connection required to send audio. Local preparation is available.';
  else if (state.health.busy) $('submit-note').textContent = 'The server reports busy. Wait for its current job to finish.';
  else if (!state.audio) $('submit-note').textContent = 'Choose audio to begin. Sending is always explicit.';
  else $('submit-note').textContent = `Ready to send mono 16 kHz WAV.${reported ? '' : ' Using default backend limits.'}`;
}

function resetResult() {
  state.result = null;
  state.resultState = 'AWAITING AUDIO';
  state.selections.clear();
  copyVersion++;
  $('transcript').textContent = '';
  $('transcript').hidden = true;
  $('empty-result').hidden = false;
  $('alternatives-section').hidden = true;
  $('alternatives-list').replaceChildren();
  $('warnings').replaceChildren();
  $('warnings').hidden = true;
  $('result-meta').hidden = true;
  $('resolved-format').hidden = true;
  document.querySelector('input[name="format"][value="plain"]').checked = true;
  $('copy').textContent = 'Copy text ↗';
  $('result-state').textContent = 'AWAITING AUDIO';
  $('format-note').textContent = 'Plain text uses the server’s best wording. Nothing is pasted automatically.';
}

function setAudio(audio) {
  state.audio = audio;
  resetResult();
  $('audio-summary').hidden = !audio;
  $('audio-name').textContent = audio?.name ?? '';
  $('audio-detail').textContent = audio ? `${audio.duration.toFixed(2)} s / MONO / 16 kHz / PCM16 / ${(audio.bytes.byteLength / 1024).toFixed(1)} KiB` : '';
  if (audio) $('upload-note').textContent = 'Converted in this browser to mono, 16 kHz WAV.';
  renderControls();
}

function displayOutput() {
  const text = outputText(state.result, format(), state.selections);
  $('transcript').textContent = text || (state.result ? '(The server returned no speech text.)' : '');
  $('transcript').hidden = !state.result;
  $('empty-result').hidden = !!state.result;
  $('result-state').textContent = state.selections.size ? 'SELECTION EDITED' : 'RESULT RECEIVED';
  $('format-note').textContent = format() === 'annotated' ? 'Original server annotation. Wording choices below change plain text only.' : format() === 'resolved' ? 'Resolved wording returned by the server. Alternative choices change plain text only.' : state.selections.size ? 'Plain text reflects your selections. No new model call was made.' : 'Plain text uses the server’s best wording. Nothing is pasted automatically.';
  $('copy').textContent = 'Copy text ↗';
  copyVersion++;
  renderControls();
}

function displayResult(data, repo) {
  state.result = data;
  state.selections.clear();
  $('resolved-format').hidden = typeof data.resolved !== 'string';
  const rows = [];
  data.rich.spans.forEach((span, index) => {
    if (span.candidates.length < 2) return;
    const row = document.createElement('div');
    row.className = 'alternative-row';
    const label = document.createElement('label');
    const select = document.createElement('select');
    select.id = `alternative-${index}`;
    label.htmlFor = select.id;
    const time = Number.isFinite(span.start) && Number.isFinite(span.end) ? `${span.start.toFixed(1)}–${span.end.toFixed(1)} s · ` : '';
    label.textContent = `${time}Heard “${span.heard}”`;
    span.candidates.forEach((candidate, i) => {
      const option = document.createElement('option');
      option.value = String(i);
      const score = Number.isFinite(candidate.score) ? candidate.score.toFixed(2) : 'unscored';
      option.textContent = `${candidate.text} · ${score} · ${candidate.source ?? 'unspecified'}`;
      select.append(option);
    });
    select.addEventListener('change', () => {
      if (select.value === '0') state.selections.delete(index);
      else state.selections.set(index, Number(select.value));
      displayOutput();
      announce('Wording choice applied to plain text.');
    });
    row.append(label, select);
    rows.push(row);
  });
  $('alternatives-list').replaceChildren(...rows);
  $('alternatives-section').hidden = !rows.length;
  const meta = [];
  if (Number.isFinite(data.timings_ms?.total)) meta.push(`Server time: ${Math.round(data.timings_ms.total)} ms`);
  if (Array.isArray(data.context?.terms)) meta.push(`${data.context.terms.length} context terms`);
  if (repo) meta.push(`Repository: ${repo}`);
  for (const [key, value] of Object.entries(data.stage_status ?? {})) meta.push(`${key}: ${describeValue(value)}`);
  $('result-meta').replaceChildren(...meta.map(text => { const span = document.createElement('span'); span.textContent = text; return span; }));
  $('result-meta').hidden = !meta.length;
  const warnings = Array.isArray(data.warnings) ? data.warnings.filter(w => typeof w === 'string') : [];
  $('warnings').replaceChildren(...warnings.map(text => { const p = document.createElement('p'); p.textContent = text; return p; }));
  $('warnings').hidden = !warnings.length;
  displayOutput();
}

function displayHealth(data) {
  state.health = data;
  $('connection-label').textContent = data.busy ? 'Connected · server busy' : 'Connected · API ready';
  $('connection-dot').classList.add('connected');
  $('connection-dot').classList.toggle('busy', data.busy);
  $('policy').textContent = data.local_only === true ? 'Local-only policy' : data.local_only === false ? 'Cloud permitted by server' : 'Not reported';
  $('server-busy').textContent = data.busy ? 'Busy' : 'Idle';
  const residency = data.asr_residency;
  $('residency').textContent = residency && typeof residency === 'object' ? [residency.state ?? 'Not reported', residency.device, residency.gpu_exclusive === true ? 'GPU reserved' : null].filter(Boolean).join(' · ') : 'Not reported';
  $('health-time').textContent = `Verified at ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}`;
  const options = [];
  for (const [key, value] of Object.entries(data.engines)) options.push([key, value]);
  if (residency && typeof residency === 'object') for (const [key, value] of Object.entries(residency)) options.push([`ASR residency · ${key}`, value]);
  $('server-options').replaceChildren(...options.flatMap(([key, value]) => {
    const dt = document.createElement('dt'); dt.textContent = key;
    const dd = document.createElement('dd'); dd.textContent = describeValue(value);
    return [dt, dd];
  }));
  if (state.audio && (state.audio.duration > limits().maxSeconds || state.audio.bytes.byteLength > limits().maxBytes)) {
    setAudio(null);
    announce('Prepared audio exceeds the server’s newly reported limits. Choose a shorter clip.', 'error');
  }
  renderControls();
}

async function checkHealth(explicit = false) {
  if (state.healthRequest || state.disposed) return;
  const controller = new AbortController();
  state.healthRequest = controller;
  renderControls();
  try {
    const data = verifyHealth(await requestJSON('/health', { signal: controller.signal, timeoutMs: 6000 }));
    if (state.disposed) return;
    displayHealth(data);
    if (explicit) announce('API health verified. Server options and activity updated.');
  } catch (error) {
    if (controller.signal.aborted) return;
    state.health = null;
    $('connection-label').textContent = 'API unavailable';
    $('connection-dot').classList.remove('connected', 'busy');
    $('policy').textContent = 'Unknown · API unavailable';
    $('residency').textContent = 'Unknown · API unavailable';
    $('server-busy').textContent = 'Unknown';
    $('health-time').textContent = 'Last check failed';
    const dt = document.createElement('dt'); dt.textContent = 'Connection';
    const dd = document.createElement('dd'); dd.textContent = error.message;
    $('server-options').replaceChildren(dt, dd);
    if (explicit || !state.audio) announce(error.message, 'error');
  } finally {
    if (state.healthRequest === controller) state.healthRequest = null;
    renderControls();
  }
}

function beginOperation(phase) {
  const controller = new AbortController();
  state.operation = controller;
  state.phase = phase;
  announce('');
  renderControls();
  return controller;
}

function finishOperation(controller) {
  if (state.operation !== controller) return false;
  state.operation = null;
  state.phase = 'idle';
  renderControls();
  return true;
}

async function loadFile() {
  const file = $('audio-file').files[0];
  if (!file || busy()) return;
  const controller = beginOperation('reading');
  $('upload-note').textContent = 'Preparing this file locally…';
  setAudio(null);
  announce('Preparing audio in this browser…');
  try {
    const audio = await audioTools.fromFile(file, { signal: controller.signal, ...limits() });
    if (controller.signal.aborted || state.operation !== controller) return;
    setAudio({ ...audio, name: file.name });
    announce('Audio prepared locally. Press Transcribe to send it.');
  } catch (error) { if (!controller.signal.aborted) { $('upload-note').textContent = error.message; announce(error.message, 'error'); } }
  finally { if (state.operation === controller) $('audio-file').value = ''; finishOperation(controller); }
}

function stopTimer() {
  cancelAnimationFrame(timerFrame);
  clearTimeout(recordingDeadline);
  timerFrame = 0;
  recordingDeadline = 0;
  $('audio-level').value = 0;
}

function updateTimer() {
  if (state.phase !== 'recording') return;
  const elapsed = Math.min(limits().maxSeconds, (performance.now() - recordingStarted) / 1000);
  $('elapsed').textContent = durationLabel(elapsed);
  timerFrame = requestAnimationFrame(updateTimer);
}

async function record() {
  if (busy()) return;
  setAudio(null);
  const controller = beginOperation('permission');
  const capture = new MicrophoneCapture({
    maxSeconds: limits().maxSeconds,
    onLevel: value => { if (state.phase === 'recording') $('audio-level').value = value; },
    onLimit: () => { if (state.phase === 'recording') void stopRecording(true); },
    onEnded: message => { cancelRecording(); $('record-note').textContent = message; announce(message, 'error'); },
  });
  state.capture = capture;
  $('record-note').textContent = 'Waiting for microphone permission. Cancel to discard this attempt.';
  $('elapsed').textContent = '00:00';
  announce('Waiting for microphone permission. You can cancel at any time.');
  try {
    await capture.start();
    if (controller.signal.aborted || state.capture !== capture) { capture.cancel(); return; }
    state.phase = 'recording';
    recordingStarted = performance.now();
    recordingDeadline = setTimeout(() => { if (state.phase === 'recording') void stopRecording(true); }, limits().maxSeconds * 1000);
    updateTimer();
    renderControls();
    $('stop').focus();
    $('record-note').textContent = `Recording locally. Stops at ${Number(limits().maxSeconds.toFixed(2))} seconds. Stop to prepare; Cancel to discard.`;
    announce('Microphone recording started. No audio has been sent.');
  } catch (error) {
    capture.cancel();
    if (!controller.signal.aborted) {
      const message = error.name === 'NotAllowedError' ? 'Microphone permission was denied. Allow access and try again, or upload a recording.' : error.name === 'NotFoundError' ? 'No microphone was found. Connect one or upload a recording.' : error.message;
      $('record-note').textContent = message;
      announce(message, 'error');
    }
    if (state.capture === capture) state.capture = null;
    finishOperation(controller);
  }
}

async function stopRecording(atLimit = false) {
  if (state.phase !== 'recording') return;
  const capture = state.capture;
  const controller = state.operation;
  state.phase = 'preparing';
  stopTimer();
  renderControls();
  announce('Microphone stopped. Preparing WAV locally…');
  try {
    const { samples, sampleRate } = await capture.stop();
    const audio = await resampleWav(samples, sampleRate, { signal: controller.signal, ...limits() });
    if (controller.signal.aborted || state.operation !== controller) return;
    setAudio({ ...audio, name: 'Microphone recording.wav' });
    $('elapsed').textContent = durationLabel(audio.duration);
    announce(`${atLimit ? 'Recording reached the duration limit. ' : ''}Audio prepared locally. Press Transcribe to send it.`);
  } catch (error) { if (!controller.signal.aborted) announce(error.message, 'error'); }
  finally {
    if (state.capture === capture) state.capture = null;
    if (state.operation === controller) {
      $('record-note').textContent = 'Microphone access starts only when you press Record.';
      $('audio-level').value = 0;
    }
    if (finishOperation(controller)) $('transcribe').disabled ? $('record').focus() : $('transcribe').focus();
  }
}

function cancelRecording() {
  state.operation?.abort();
  state.capture?.cancel();
  state.capture = null;
  state.operation = null;
  state.phase = 'idle';
  stopTimer();
  $('elapsed').textContent = '00:00';
  $('record-note').textContent = 'Microphone access starts only when you press Record.';
  setAudio(null);
  announce('Recording cancelled and discarded. Microphone access stopped.');
  $('record').focus();
}

function cancelOperation() {
  const phase = state.phase;
  state.operation?.abort();
  state.capture?.cancel();
  state.capture = null;
  audioTools.close();
  state.operation = null;
  state.phase = 'idle';
  stopTimer();
  if (phase === 'transcribing') state.resultState = 'REQUEST CANCELLED';
  if (phase === 'preparing') {
    $('record-note').textContent = 'Microphone access starts only when you press Record.';
    $('elapsed').textContent = '00:00';
  }
  if (phase === 'reading') $('upload-note').textContent = 'Preparation cancelled. Choose a recording to try again.';
  renderControls();
  if (phase === 'refreshing') $('context-status').textContent = 'Refresh cancelled · server may still be working';
  announce(['transcribing', 'refreshing'].includes(phase) ? 'Request cancelled in this browser. The server may still be processing. Its health readout will show when it is ready.' : 'Audio preparation cancelled. Nothing was sent.');
  void checkHealth();
  $('record').focus();
}

async function transcribe() {
  if (busy() || !state.audio || !remoteAvailable()) return;
  const controller = beginOperation('transcribing');
  resetResult();
  renderControls();
  const repo = $('repo').value.trim();
  try {
    const result = verifyResult(await requestJSON(apiPath('/transcribe', repo), { method: 'POST', body: state.audio.bytes, signal: controller.signal }));
    if (controller.signal.aborted || state.operation !== controller) return;
    displayResult(result, repo);
    announce(result.plain.trim() ? 'Transcript received. Review wording, then copy when ready.' : 'The API returned an empty transcript. No speech text to copy.');
  } catch (error) { if (!controller.signal.aborted) { state.resultState = 'REQUEST FAILED'; announce(error.message, 'error'); } }
  finally { if (finishOperation(controller)) void checkHealth(); }
}

async function refreshContext() {
  if (busy() || !remoteAvailable()) return;
  const controller = beginOperation('refreshing');
  $('context-status').textContent = 'Refreshing…';
  try {
    const data = await requestJSON(apiPath('/context/refresh', $('repo').value), { method: 'POST', signal: controller.signal });
    if (controller.signal.aborted || state.operation !== controller) return;
    if (typeof data.status !== 'string' || !Number.isInteger(data.terms) || data.terms < 0) throw new Error('Unexpected context refresh response.');
    $('context-status').textContent = `${data.status} · ${data.terms} terms`;
    announce(`Context refresh returned ${data.status}, with ${data.terms} terms.`);
  } catch (error) { if (!controller.signal.aborted) { $('context-status').textContent = 'Refresh failed'; announce(error.message, 'error'); } }
  finally { if (finishOperation(controller)) void checkHealth(); }
}

async function copyText() {
  const text = outputText(state.result, format(), state.selections);
  if (!text) return;
  const version = copyVersion;
  try {
    if (!navigator.clipboard?.writeText) throw new Error('Clipboard access is unavailable. Select the transcript and copy it manually.');
    await navigator.clipboard.writeText(text);
    if (version !== copyVersion || state.disposed) return;
    $('copy').textContent = 'Copied';
    announce('Text copied to the clipboard.');
  } catch {
    if (version !== copyVersion || state.disposed) return;
    announce('Clipboard access failed. Focus the transcript, select its text, and copy it manually.', 'error');
    $('transcript').focus();
  }
}

function dispose() {
  state.disposed = true;
  state.operation?.abort();
  state.healthRequest?.abort();
  state.capture?.cancel();
  state.capture = null;
  audioTools.close();
  stopTimer();
  state.audio = null;
  state.result = null;
  state.selections.clear();
  clearInterval(healthInterval);
}

$('endpoint').textContent = `${location.origin}/health`;
$('audio-file').addEventListener('change', () => { void loadFile(); });
$('record').addEventListener('click', () => { void record(); });
$('stop').addEventListener('click', () => { void stopRecording(); });
$('cancel-record').addEventListener('click', cancelRecording);
$('cancel-request').addEventListener('click', cancelOperation);
$('remove-audio').addEventListener('click', () => { setAudio(null); $('elapsed').textContent = '00:00'; announce('Audio removed from this workspace.'); $('audio-file').focus(); });
$('transcribe').addEventListener('click', () => { void transcribe(); });
$('refresh-context').addEventListener('click', () => { void refreshContext(); });
$('repo').addEventListener('input', () => { $('context-status').textContent = 'Path changed · refresh when ready'; });
$('check-health').addEventListener('click', () => { void checkHealth(true); });
$('copy').addEventListener('click', () => { void copyText(); });
document.querySelectorAll('input[name="format"]').forEach(input => input.addEventListener('change', () => { if (state.result) displayOutput(); }));
window.addEventListener('pagehide', dispose);
window.addEventListener('pageshow', event => { if (event.persisted) location.reload(); });
document.addEventListener('visibilitychange', () => { if (!document.hidden && !state.disposed) void checkHealth(); });
const healthInterval = setInterval(() => { if (!document.hidden) void checkHealth(); }, 10000);
renderControls();
void checkHealth();
