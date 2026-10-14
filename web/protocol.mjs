/** Exact HTTP/query and rich-output contracts, kept independent of the UI. */
import { MAX_SECONDS, MAX_FILE_BYTES, SAMPLE_RATE } from './audio.mjs';
import { reviewPlain } from './review.mjs';

export function apiPath(route, repo = '') {
  const params = new URLSearchParams();
  if (route === '/transcribe') params.set('output', 'json');
  if (repo.trim()) params.set('repo', repo.trim());
  return route + (params.size ? `?${params}` : '');
}

export async function requestJSON(route, { signal, method = 'GET', body, contentType = 'audio/wav', timeoutMs = 120000 } = {}) {
  const timer = new AbortController();
  const timeout = setTimeout(() => timer.abort(new DOMException('Request timed out.', 'TimeoutError')), timeoutMs);
  try {
    const response = await fetch(route, {
      method,
      body,
      signal: signal ? AbortSignal.any([signal, timer.signal]) : timer.signal,
      credentials: 'same-origin',
      cache: 'no-store',
      headers: { Accept: 'application/json', ...(body ? { 'Content-Type': contentType } : {}) },
    });
    let data;
    try { data = await response.json(); }
    catch { throw new Error(`API returned HTTP ${response.status} without valid JSON. Check the local server and /console mount.`); }
    if (!response.ok) {
      const detail = typeof data.detail === 'string' ? data.detail : 'The API rejected this request.';
      const extra = response.status === 401 ? ' This alpha console cannot authenticate to a token-enabled server.' : '';
      throw new Error(`HTTP ${response.status}: ${detail}${extra}`);
    }
    return data;
  } catch (error) {
    if (signal?.aborted) throw new DOMException('Request cancelled.', 'AbortError');
    if (timer.signal.aborted) throw new Error('The API request timed out. The server may still be processing; check its busy state before retrying.');
    if (error instanceof TypeError) throw new Error('Could not reach the API. Check that the local server is running and this page is served from /console/.');
    throw error;
  } finally { clearTimeout(timeout); }
}

export function healthLimits(health) {
  const reported = health?.limits;
  const seconds = reported?.max_duration_seconds ?? health?.max_duration_seconds;
  const bytes = reported?.max_audio_bytes ?? health?.max_audio_bytes;
  const maxBytes = typeof bytes === 'number' && Number.isFinite(bytes) && bytes > 44 ? Math.min(MAX_FILE_BYTES, bytes) : MAX_FILE_BYTES;
  const byteSeconds = (maxBytes - 44) / (SAMPLE_RATE * 2);
  return {
    maxSeconds: Math.min(MAX_SECONDS, byteSeconds, typeof seconds === 'number' && Number.isFinite(seconds) && seconds > 0 ? seconds : MAX_SECONDS),
    maxBytes,
    reported: typeof seconds === 'number' || typeof bytes === 'number',
  };
}

export function verifyHealth(data) {
  if (!data || data.status !== 'ok' || typeof data.busy !== 'boolean' || !data.engines || typeof data.engines !== 'object') throw new Error('Unexpected /health response. No connection has been verified.');
  return data;
}

export function verifyResult(data) {
  if (!data || typeof data.plain !== 'string' || typeof data.annotated !== 'string' || !Array.isArray(data.rich?.spans)) throw new Error('Unexpected transcription response. Expected plain, annotated, and rich.spans JSON fields.');
  if (data.rich.spans.length > 4096 || data.plain.length > 1_000_000 || data.annotated.length > 1_000_000) throw new Error('Transcript response is too large to review in this console.');
  for (const span of data.rich.spans) {
    if (typeof span?.heard !== 'string' || !Array.isArray(span.candidates) || span.candidates.length > 128 || span.candidates.some(candidate => typeof candidate?.text !== 'string')) throw new Error('Transcription contains malformed wording alternatives.');
  }
  return data;
}

export function selectedPlain(result, selections) {
  return reviewPlain(result, selections);
}

export function outputText(result, format, selections = new Map()) {
  if (!result) return '';
  if (format === 'annotated') return result.annotated;
  if (format === 'resolved') return typeof result.resolved === 'string' ? result.resolved : '';
  if (format === 'raw') return typeof result.raw === 'string' ? result.raw : result.rich?.base?.text ?? '';
  if (format === 'agent') return typeof result.agent === 'string' ? result.agent : '';
  return selectedPlain(result, selections);
}

export function durationLabel(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(whole / 60)).padStart(2, '0')}:${String(whole % 60).padStart(2, '0')}`;
}

export function describeValue(value) {
  if (value === null || value === undefined) return 'Not reported';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}
