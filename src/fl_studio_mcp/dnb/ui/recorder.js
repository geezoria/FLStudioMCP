// Hands the microphone over in blocks, each with the time of its first sample.
class Recorder extends AudioWorkletProcessor {
  process([input]) {
    if (input[0]) this.port.postMessage({ at: currentTime, x: input[0].slice() });
    return true;
  }
}
registerProcessor("recorder", Recorder);
