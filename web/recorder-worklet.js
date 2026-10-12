/* Loaded only after an explicit Record click. Captures PCM; output is silent. */
class ContextVoiceRecorder extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.maxFrames = Math.floor(sampleRate * Math.min(60, options.processorOptions.maxSeconds));
    this.total = 0;
    this.pending = new Float32Array(4096);
    this.offset = 0;
    this.done = false;
    this.port.onmessage = ({ data }) => { if (data.stop) this.finish(false); };
  }

  flush() {
    if (!this.offset) return;
    const samples = this.pending.slice(0, this.offset);
    let energy = 0;
    for (const sample of samples) energy += sample * sample;
    this.port.postMessage({ samples, level: Math.sqrt(energy / samples.length) }, [samples.buffer]);
    this.offset = 0;
  }

  finish(limit) {
    this.flush();
    this.done = true;
    this.port.postMessage({ finished: true, limit });
  }

  process(inputs, outputs) {
    // Explicitly silence the output so the capture graph cannot cause feedback.
    for (const output of outputs) for (const channel of output) channel.fill(0);
    if (this.done) return true; // Keep port responsive until main thread disconnects it.
    const channels = inputs[0];
    if (!channels?.length || !channels[0].length) return true;
    for (let i = 0; i < channels[0].length; i++) {
      if (this.total >= this.maxFrames) { this.finish(true); break; }
      let sample = 0;
      for (const channel of channels) sample += channel[i] / channels.length;
      this.pending[this.offset++] = sample;
      this.total++;
      if (this.offset === this.pending.length) this.flush();
    }
    if (this.total >= this.maxFrames && !this.done) this.finish(true);
    return true;
  }
}
registerProcessor('contextvoice-recorder', ContextVoiceRecorder);
