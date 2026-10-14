import { AudioTools, MicrophoneCapture, resampleWav } from './audio.mjs';
import { apiPath, requestJSON, healthLimits, verifyHealth, verifyResult, outputText, durationLabel, describeValue } from './protocol.mjs';
import { KEEP_HEARD, reviewOptions, reviewProgress, chooseWording, reviewShortcut, processingPolicy } from './review.mjs';
import { StreamClient } from './stream.mjs';

const $ = id => document.getElementById(id);
const audioTools = new AudioTools();
const state = { phase: 'idle', health: null, audio: null, result: null, resultState: 'AWAITING AUDIO', selections: new Map(), operation: null, capture: null, stream: null, healthRequest: null, disposed: false };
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
  $('incremental-record').disabled = locked || state.health?.incremental_asr_enabled !== true;
  $('incremental-note').textContent = state.health?.incremental_asr_enabled === true ? 'Audio goes to this local server while you speak. Cloud correction follows its explicit server policy.' : 'Available when the server enables incremental ASR.';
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
  $('raw-format').hidden = true;
  $('agent-format').hidden = true;
  $('proposal-review').hidden = true;
  $('proposal-list').replaceChildren();
  document.querySelector('input[name="format"][value="plain"]').checked = true;
  $('copy').textContent = 'Copy plain ↗';
  $('result-state').textContent = 'AWAITING AUDIO';
  $('format-note').textContent = 'Plain text keeps heard wording until you choose a suggestion. Nothing is pasted automatically.';
  $('review-progress').textContent = '';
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
  const progress = reviewProgress(state.result, state.selections);
  $('result-state').textContent = progress.pending.length ? `${progress.pending.length} TO REVIEW` : progress.total ? 'REVIEW COMPLETE' : 'RESULT RECEIVED';
  $('format-note').textContent = format() === 'annotated' ? 'Original server annotation, including unaccepted suggestions. Copy uses this evidence, not your plain-text choices.' : format() === 'resolved' ? 'Resolved wording returned by the server, including unreviewed changes. Copy uses this view, not your plain-text choices.' : progress.pending.length ? `Plain copy keeps heard wording for ${progress.pending.length} unreviewed span${progress.pending.length === 1 ? '' : 's'}. Suggestions change it only when you choose them.` : progress.total ? 'Plain text reflects your review. No new model call was made.' : 'Plain text returned by the server. Nothing is pasted automatically.';
  if (format() === 'raw') $('format-note').textContent = 'Original ASR text, before correction. Review choices do not change this view.';
  if (format() === 'agent') $('format-note').textContent = 'Heard wording with unaccepted alternatives marked for the agent. Markers do not certify accuracy.';
  $('review-progress').textContent = `${progress.reviewed} of ${progress.total} reviewed`;
  $('keep-pending').disabled = !progress.pending.length;
  $('review-next').disabled = !progress.pending.length;
  for (const row of $('alternatives-list').children) {
    const index = Number(row.dataset.index);
    const choice = state.selections.get(index);
    row.dataset.reviewed = String(choice !== undefined);
    row.querySelector('.review-status').textContent = choice === undefined ? 'Needs review · heard wording in plain copy' : choice === KEEP_HEARD ? 'Reviewed · kept heard wording' : 'Reviewed · suggestion accepted';
    row.querySelectorAll('[data-choice]').forEach(button => button.setAttribute('aria-pressed', String(choice === Number(button.dataset.choice))));
  }
  $('copy').textContent = ({ plain: 'Copy plain ↗', annotated: 'Copy evidence ↗', resolved: 'Copy corrected ↗', raw: 'Copy raw ↗', agent: 'Copy agent ↗' })[format()];
  copyVersion++;
  renderControls();
}

function focusPending() {
  const next = reviewProgress(state.result, state.selections).pending[0];
  const row = [...$('alternatives-list').children].find(row => Number(row.dataset.index) === next);
  row?.focus();
}

function applyChoice(index, choice) {
  if (state.disposed || !chooseWording(state.result, state.selections, index, choice)) return;
  document.querySelector('input[name="format"][value="plain"]').checked = true;
  displayOutput();
  const span = state.result.rich.spans[index];
  if (choice === KEEP_HEARD) {
    for (const candidate of reviewOptions(span)) void saveReview(state.result, 'rich', index, candidate.index, 'reject');
  } else void saveReview(state.result, 'rich', index, choice, 'accept');
  announce(`${choice === KEEP_HEARD ? `Kept “${span.heard}”` : `Accepted “${span.candidates[choice].text}”`}. Plain copy updated. ${reviewProgress(state.result, state.selections).pending.length ? 'Next span ready for review.' : 'Review complete.'}`);
  focusPending();
}

async function saveReview(result, kind, index, candidate, action, status) {
  if (!result?.review_memory_enabled || !result.review_result_id) return;
  if (status) status.textContent = 'Saving your explicit review…';
  try {
    await requestJSON('/review/actions', { method: 'POST', contentType: 'application/json',
      body: JSON.stringify({ result_id: result.review_result_id, event_id: crypto.randomUUID(),
        span_kind: kind, span_index: index, candidate_index: candidate, action }), timeoutMs: 8000 });
    if (status) status.textContent = action === 'accept' ? 'Accepted for personal memory.' : 'Rejected for personal memory.';
  } catch {
    if (status) status.textContent = 'Review was not saved. Retry this action.';
    else announce('Wording updated here; personal memory could not save the review. Retry the choice to save it.', 'error');
  }
}

function displayResult(data, repo) {
  state.result = data;
  state.selections.clear();
  $('resolved-format').hidden = typeof data.resolved !== 'string';
  $('raw-format').hidden = typeof data.raw !== 'string';
  $('agent-format').hidden = typeof data.agent !== 'string';
  const proposalRows = [];
  for (const [index, decision] of (data.proposals ?? []).entries()) {
    const span = decision.span ?? decision;
    if (typeof span.heard !== 'string' || typeof span.proposed !== 'string') continue;
    const row = document.createElement('fieldset'); row.className = 'alternative-row';
    const title = document.createElement('legend'); title.textContent = `Heard “${span.heard}” → proposed “${span.proposed}”`;
    const evidence = document.createElement('p'); evidence.className = 'caption';
    evidence.textContent = `${decision.accepted ? 'Gate accepted' : 'Gate kept heard'} · ${decision.reason ?? 'support not reported'}`;
    const actions = document.createElement('div'); actions.className = 'button-row';
    if (data.review_memory_enabled) {
      for (const [action, label] of [['accept', 'Accept for memory'], ['reject', 'Reject for memory'], ['clear', 'Undo memory choice']]) {
        const button = document.createElement('button'); button.type = 'button'; button.className = 'text-button'; button.textContent = label;
        button.addEventListener('click', () => { void saveReview(data, 'proposal', index, 0, action, evidence); });
        actions.append(button);
      }
    }
    row.append(title, evidence, actions); proposalRows.push(row);
  }
  $('proposal-list').replaceChildren(...proposalRows);
  $('proposal-review').hidden = !proposalRows.length;
  $('memory-note').textContent = data.review_memory_enabled ? 'Accept or reject a proposal to update personal memory. This does not change the displayed transcript.' : 'Personal memory is disabled. Start the server with --personal-memory to save explicit reviews.';
  const rows = [];
  data.rich.spans.forEach((span, index) => {
    const options = reviewOptions(span);
    if (!options.length) return;
    const row = document.createElement('fieldset');
    row.className = 'alternative-row';
    row.dataset.index = String(index);
    row.tabIndex = -1;
    const label = document.createElement('legend');
    const time = Number.isFinite(span.start) && Number.isFinite(span.end) ? `${span.start.toFixed(1)}–${span.end.toFixed(1)} s · ` : '';
    label.textContent = `${time}Heard “${span.heard}”`;
    const status = document.createElement('p');
    status.className = 'caption review-status';
    status.id = `review-status-${index}`;
    row.setAttribute('aria-describedby', status.id);
    const actions = document.createElement('div');
    actions.className = 'review-choices';
    const addChoice = (choice, text, evidence) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'review-choice';
      button.dataset.choice = String(choice);
      button.setAttribute('aria-pressed', 'false');
      const wording = document.createElement('strong'); wording.textContent = text;
      const detail = document.createElement('span'); detail.className = 'caption'; detail.textContent = evidence;
      button.append(wording, detail);
      button.addEventListener('click', () => applyChoice(index, choice));
      actions.append(button);
    };
    addChoice(KEEP_HEARD, `Keep “${span.heard}”`, 'K · safe keep');
    options.forEach((candidate, order) => {
      const score = Number.isFinite(candidate.score) ? `score ${candidate.score.toFixed(2)}` : 'unscored';
      const key = order === 0 ? 'A / 1' : order < 9 ? String(order + 1) : 'Click';
      addChoice(candidate.index, `Use “${candidate.text}”`, `${key} · ${score} · ${candidate.source ?? 'source not reported'}`);
    });
    row.addEventListener('keydown', event => {
      const choice = reviewShortcut(event, span);
      if (choice === null) return;
      event.preventDefault();
      applyChoice(index, choice);
    });
    row.append(label, status, actions);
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
  $('policy').textContent = processingPolicy(data);
  $('processing-notice').textContent = processingPolicy(data);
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
    $('processing-notice').textContent = 'Processing policy unknown · API unavailable';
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
    sampleRate: $('incremental-record').checked ? 16000 : undefined,
    onSamples: samples => { state.stream?.push(samples); },
  });
  state.capture = capture;
  $('record-note').textContent = 'Waiting for microphone permission. Cancel to discard this attempt.';
  $('elapsed').textContent = '00:00';
  announce('Waiting for microphone permission. You can cancel at any time.');
  try {
    if ($('incremental-record').checked) {
      state.stream = new StreamClient({ signal: controller.signal });
      await state.stream.start($('repo').value);
      if (controller.signal.aborted) { void state.stream?.cancel(); return; }
    }
    await capture.start();
    if (controller.signal.aborted || state.capture !== capture) { capture.cancel(); return; }
    state.phase = 'recording';
    recordingStarted = performance.now();
    recordingDeadline = setTimeout(() => { if (state.phase === 'recording') void stopRecording(true); }, limits().maxSeconds * 1000);
    updateTimer();
    renderControls();
    $('stop').focus();
    $('record-note').textContent = `Recording locally. Stops at ${Number(limits().maxSeconds.toFixed(2))} seconds. Stop to prepare; Cancel to discard.`;
    announce(state.stream ? 'Recording started. Incremental audio goes to the local server while you speak.' : 'Microphone recording started. No audio has been sent.');
  } catch (error) {
    void state.stream?.cancel(); state.stream = null;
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
  const stopStarted = performance.now();
  state.phase = 'preparing';
  stopTimer();
  renderControls();
  announce('Microphone stopped. Preparing WAV locally…');
  try {
    const { samples, sampleRate } = await capture.stop();
    if (state.stream) {
      const data = verifyResult(await state.stream.stop());
      if (controller.signal.aborted || state.operation !== controller) return;
      displayResult(data, $('repo').value);
      $('transcript').dataset.stopEditableMs = String(performance.now() - stopStarted);
      announce('Transcript received. Review wording before copying.');
      state.stream = null;
      return;
    }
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
  void state.stream?.cancel(); state.stream = null;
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
  void state.stream?.cancel(); state.stream = null;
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
    focusPending();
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
  const text = outputText(state.result, format(), state.selections) ? $('transcript').textContent : '';
  if (!text) return;
  const version = copyVersion;
  const copiedFormat = format();
  const pending = reviewProgress(state.result, state.selections).pending.length;
  try {
    if (!navigator.clipboard?.writeText) throw new Error('Clipboard access is unavailable. Select the transcript and copy it manually.');
    await navigator.clipboard.writeText(text);
    if (version !== copyVersion || state.disposed) return;
    $('copy').textContent = 'Copied';
    announce(copiedFormat === 'plain' ? `Plain text copied.${pending ? ` Heard wording kept for ${pending} unreviewed span${pending === 1 ? '' : 's'}.` : ''}` : `${copiedFormat === 'annotated' ? 'Original server evidence' : 'Server-resolved text'} copied. Plain-text review choices were not included.`);
  } catch {
    if (version !== copyVersion || state.disposed) return;
    announce('Clipboard access failed. Focus the transcript, select its text, and copy it manually.', 'error');
    $('transcript').focus();
  }
}

function dispose() {
  void state.stream?.cancel(); state.stream = null;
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
if (new URLSearchParams(location.search).get('replay') === '1') {
  document.addEventListener('contextvoice-replay-result', event => {
    displayResult(verifyResult(event.detail), '');
    document.querySelector('input[name="format"][value="resolved"]').checked = typeof event.detail.resolved === 'string';
    if (typeof event.detail.resolved !== 'string') document.querySelector('input[name="format"][value="plain"]').checked = true;
    displayOutput();
  });
}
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
$('transcript').addEventListener('input', () => {
  $('format-note').textContent = 'Your edit is ready to copy. Manual edits do not update personal memory.';
  $('copy').disabled = !$('transcript').textContent?.trim();
  copyVersion++;
});
$('review-next').addEventListener('click', focusPending);
$('keep-pending').addEventListener('click', () => {
  if (state.disposed || !state.result) return;
  for (const index of reviewProgress(state.result, state.selections).pending) {
    chooseWording(state.result, state.selections, index, KEEP_HEARD);
    for (const candidate of reviewOptions(state.result.rich.spans[index])) void saveReview(state.result, 'rich', index, candidate.index, 'reject');
  }
  document.querySelector('input[name="format"][value="plain"]').checked = true;
  displayOutput();
  announce('Kept heard wording for all remaining spans. Plain copy updated; review complete.');
  $('transcript').focus();
});
document.querySelectorAll('input[name="format"]').forEach(input => input.addEventListener('change', () => { if (state.result) displayOutput(); }));
window.addEventListener('pagehide', dispose);
window.addEventListener('pageshow', event => { if (event.persisted) location.reload(); });
document.addEventListener('visibilitychange', () => { if (!document.hidden && !state.disposed) void checkHealth(); });
const healthInterval = setInterval(() => { if (!document.hidden) void checkHealth(); }, 10000);
renderControls();
void checkHealth();
