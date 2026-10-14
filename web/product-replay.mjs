/** Saved-audio replay into the real editable console. Never prints private text. */
import { encodeWav } from './audio.mjs';
import { verifyResult } from './protocol.mjs';

async function post(path, body, contentType) {
  const response = await fetch(path, { method: 'POST', body, headers: contentType ? { 'Content-Type': contentType } : {},
    signal: AbortSignal.timeout(45000), redirect: 'error' });
  if (!response.ok) throw new Error('Replay request failed.');
  return response.json();
}

export async function runClip(index, streaming = false, paced = true) {
  const source = await fetch(`/replay/audio/${index}`);
  const samples = new Float32Array(await source.arrayBuffer());
  let stream;
  let stopStarted;
  let result;
  const row = { index, paced, status: 'failed', stop_editable_ms: null };
  try {
    if (streaming) {
      stream = (await post(`/replay/start/${index}`)).stream_id;
      const recordingStarted = performance.now();
      let sequence = 0;
      for (let offset = 0; offset < samples.length; offset += 16000) {
        const chunk = samples.slice(offset, Math.min(samples.length, offset + 16000));
        if (paced) {
          const due = recordingStarted + Math.min(samples.length, offset + chunk.length) / 16;
          await new Promise(resolve => setTimeout(resolve, Math.max(0, due - performance.now())));
        }
        const final = offset + chunk.length === samples.length;
        if (final) stopStarted = performance.now();
        await post(`/stream/${stream}/audio?sequence=${sequence++}`, chunk.buffer, 'application/x-contextvoice-f32');
      }
      result = await post(`/stream/${stream}/stop`);
    } else {
      stopStarted = performance.now();
      const wav = encodeWav(samples);
      row.encode_ms = performance.now() - stopStarted;
      result = await post('/transcribe?output=json', wav, 'audio/wav');
    }
    row.stop_text_ms = performance.now() - stopStarted;
    verifyResult(result);
    document.dispatchEvent(new CustomEvent('contextvoice-replay-result', { detail: result }));
    const editor = document.getElementById('transcript');
    if (!editor.isContentEditable || editor.hidden || editor.textContent !== result.text) {
      throw new Error('Replay did not reach the editable product surface.');
    }
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    row.stop_editable_ms = performance.now() - stopStarted;
    row.server_ms = result.timings_ms?.total;
    row.stream_metrics = result.stream_metrics;
    row.asr_metadata = result.asr_metadata;
    row.text = result.text;
    row.status = 'ok';
  } catch {
    row.failure = 'replay_failed_or_timed_out';
    if (stream) {
      try { await post(`/stream/${stream}/cancel`); } catch { /* Server retains native ownership while draining. */ }
    }
  }
  return row;
}

export async function save(rows) {
  return post('/replay/results', JSON.stringify({ rows }), 'application/json');
}
