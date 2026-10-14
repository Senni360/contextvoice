/** Ordered local PCM pushes. No browser storage or transcript logging. */
export class StreamClient {
  constructor({ signal, fetchFn = fetch } = {}) {
    this.signal = signal;
    this.fetch = fetchFn;
    this.sequence = 0;
    this.queue = Promise.resolve();
    this.queuedBytes = 0;
    this.error = null;
  }

  async request(path, body, type = 'application/json') {
    const response = await this.fetch(path, { method: 'POST', body,
      headers: { 'Content-Type': type }, signal: this.signal, credentials: 'same-origin', redirect: 'error' });
    if (!response.ok) throw new Error(`Incremental dictation returned HTTP ${response.status}. Cancel and retry.`);
    return response.json();
  }

  async start(repo = '') {
    const result = await this.request('/stream/start', JSON.stringify(repo.trim() ? { repo: repo.trim() } : {}));
    if (!/^[A-Za-z0-9_-]{32}$/.test(result.stream_id)) throw new Error('Invalid local stream identifier.');
    this.id = result.stream_id;
    return result;
  }

  push(samples) {
    if (!this.id || this.error || this.signal?.aborted) return;
    const body = samples.slice().buffer;
    this.queuedBytes += body.byteLength;
    if (this.queuedBytes > 4 * 1024 * 1024) {
      this.error = new Error('Local streaming queue exceeded its limit. Cancel and retry.');
      return;
    }
    this.queue = this.queue.then(async () => {
      if (this.error) return;
      try {
        await this.request(`/stream/${this.id}/audio?sequence=${this.sequence++}`, body, 'application/x-contextvoice-f32');
      } catch {
        this.error = new Error('Incremental audio upload failed. Cancel and retry.');
      } finally { this.queuedBytes -= body.byteLength; }
    });
  }

  async stop() {
    await this.queue;
    if (this.error) { void this.cancel(); throw this.error; }
    return this.request(`/stream/${this.id}/stop`);
  }

  async cancel() {
    if (!this.id) return;
    // Capture's abort signal may already be cancelled: cleanup uses a fresh bound.
    try {
      await this.fetch(`/stream/${this.id}/cancel`, { method: 'POST', credentials: 'same-origin',
        signal: AbortSignal.timeout(5000), redirect: 'error' });
    } catch { /* Server idle timeout releases the session if transport is unavailable. */ }
  }
}
