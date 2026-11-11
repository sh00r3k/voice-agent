// AudioWorklet: microphone at the context rate -> 8 kHz PCM16 frames of 20 ms (160 samples).
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 8000;
    this.position = 0;
    this.frame = new Int16Array(160);
    this.filled = 0;
  }

  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input) return true;
    // Linear resampling: telephone band needs nothing better.
    while (this.position < input.length - 1) {
      const i = Math.floor(this.position);
      const t = this.position - i;
      const value = input[i] * (1 - t) + input[i + 1] * t;
      this.frame[this.filled++] = Math.max(-1, Math.min(1, value)) * 32767;
      if (this.filled === this.frame.length) {
        this.port.postMessage(this.frame.buffer.slice(0));
        this.filled = 0;
      }
      this.position += this.ratio;
    }
    this.position -= input.length;
    return true;
  }
}

registerProcessor("capture-8k", Capture);
