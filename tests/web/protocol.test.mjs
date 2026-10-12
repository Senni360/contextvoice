import test from 'node:test';
import assert from 'node:assert/strict';
import { apiPath, requestJSON, healthLimits, verifyHealth, verifyResult, outputText } from '../../web/protocol.mjs';

test('exact query contract safely encodes Windows paths and excludes empty repo', () => {
  const path = ' C:\\my projects\\demo&a?x#z ';
  const url = new URL(apiPath('/transcribe', path), 'http://127.0.0.1');
  assert.equal(url.pathname, '/transcribe');
  assert.equal(url.searchParams.get('output'), 'json');
  assert.equal(url.searchParams.get('repo'), path.trim());
  assert.equal(apiPath('/transcribe'), '/transcribe?output=json');
  assert.equal(apiPath('/context/refresh', ' '), '/context/refresh');
});

test('HTTP upload uses raw bytes, same-origin credentials and audio/wav', async () => {
  const original = globalThis.fetch;
  const body = new ArrayBuffer(44);
  globalThis.fetch = async (route, options) => {
    assert.equal(route, '/transcribe?output=json');
    assert.equal(options.method, 'POST');
    assert.equal(options.body, body);
    assert.equal(options.headers['Content-Type'], 'audio/wav');
    assert.equal(options.credentials, 'same-origin');
    assert.equal(options.cache, 'no-store');
    return new Response(JSON.stringify({ received: true }), { status: 200 });
  };
  try { assert.deepEqual(await requestJSON(apiPath('/transcribe'), { method: 'POST', body }), { received: true }); }
  finally { globalThis.fetch = original; }
});

test('401 and busy errors retain server evidence and explain alpha authentication', async () => {
  const original = globalThis.fetch;
  try {
    globalThis.fetch = async () => new Response(JSON.stringify({ detail: 'Bearer token required.' }), { status: 401 });
    await assert.rejects(requestJSON('/health'), /HTTP 401.*cannot authenticate/);
    globalThis.fetch = async () => new Response(JSON.stringify({ detail: 'Transcription busy; retry later' }), { status: 409 });
    await assert.rejects(requestJSON('/transcribe', { method: 'POST' }), /HTTP 409: Transcription busy/);
    globalThis.fetch = async () => new Response('<html>not an API</html>', { status: 200 });
    await assert.rejects(requestJSON('/health'), /without valid JSON/);
  } finally { globalThis.fetch = original; }
});

test('cancel and timeout abort fetch with distinct actionable messages', async () => {
  const original = globalThis.fetch;
  globalThis.fetch = (_route, { signal }) => new Promise((_resolve, reject) => {
    if (signal.aborted) reject(signal.reason);
    else signal.addEventListener('abort', () => reject(signal.reason), { once: true });
  });
  try {
    const controller = new AbortController();
    const waiting = requestJSON('/health', { signal: controller.signal });
    controller.abort();
    await assert.rejects(waiting, { name: 'AbortError' });
    await assert.rejects(requestJSON('/health', { timeoutMs: 5 }), /timed out.*server may still/);
  } finally { globalThis.fetch = original; }
});

test('untrusted health is not accepted and local bounds stay below sixty seconds', () => {
  assert.throws(() => verifyHealth({ status: 'ok', busy: false }), /Unexpected/);
  assert.throws(() => verifyHealth({ status: 'wrong', busy: false, engines: {} }), /Unexpected/);
  assert.equal(healthLimits({ limits: { max_duration_seconds: 120 } }).maxSeconds, 60);
  assert.equal(healthLimits({ limits: { max_duration_seconds: 15 } }).maxSeconds, 15);
  assert.equal(healthLimits({ limits: { max_audio_bytes: 32044 } }).maxSeconds, 1);
  assert.equal(healthLimits({ limits: { max_duration_seconds: '120' } }).maxSeconds, 60);
});

test('plain selections preserve original exact text until changed; annotated evidence stays untouched', () => {
  const result = verifyResult({ plain: 'rename  useState', annotated: 'rename [[heard "use state" | useState 0.9 | use state 0.4]]', rich: { spans: [{ heard: 'rename', candidates: [] }, { heard: 'use state', candidates: [{ text: 'useState' }, { text: 'use state' }] }] } });
  assert.equal(outputText(result, 'plain'), 'rename  useState');
  const choices = new Map([[1, 1]]);
  assert.equal(outputText(result, 'plain', choices), 'rename use state');
  assert.equal(outputText(result, 'annotated', choices), result.annotated);
  assert.equal(outputText(result, 'resolved'), '');
  assert.throws(() => verifyResult({ plain: 'a', annotated: 'b', rich: { spans: [{ heard: 'c', candidates: [{ text: {} }] }] } }), /malformed/);
});
