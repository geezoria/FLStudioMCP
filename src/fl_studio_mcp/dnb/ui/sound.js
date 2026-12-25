// Everything that sounds: the loop of the track, the click, the microphone and the notes of a take.

let ctx, workletReady = null;
export const audio = () => (ctx ??= new AudioContext({ latencyHint: "interactive" }));
/** Create and resume the AudioContext inside a user gesture before async fetches run. */
export const unlock = () => {
  const c = audio();
  if (c.state === "suspended") c.resume().catch(() => {});
  return c;
};
const FADE = 0.02;

// --- the loop -------------------------------------------------------------------------------------

/** Plays one loop at a time; the next one takes over at the same place in the bar. */
export class Player extends EventTarget {
  #cache = new Map();
  #now = null; // { source, gain, buffer, began }
  #at = 0; // Where it stands while it is paused, in seconds.

  constructor(fetchSound) {
    super();
    this.fetchSound = fetchSound;
  }

  async buffer(id) {
    let found = this.#cache.get(id);
    if (!found) {
      found = this.fetchSound(id).then((bytes) => audio().decodeAudioData(bytes));
      found.catch(() => this.#cache.delete(id));
    }
    this.#cache.delete(id);
    this.#cache.set(id, found);
    // The oldest go first; a whole track takes about 80 MB.
    if (this.#cache.size > 24) this.#cache.delete(this.#cache.keys().next().value);
    return found;
  }

  /** Another track has other sounds under the same names. */
  forget() { this.#cache.clear(); }

  get playing() { return this.#now !== null; }

  get position() {
    if (!this.#now) return this.#at;
    const { began, buffer } = this.#now;
    const gone = audio().currentTime - began;
    return gone < 0 ? 0 : gone % buffer.duration;
  }

  /** Play `buffer`. `at`: from there; without it from where the last one is. */
  play(buffer, { at = null, gainDb = 0, loop = true, delay = 0 } = {}) {
    if (!buffer || !(buffer.duration > 0)) return 0;
    const c = unlock();
    const start = c.currentTime + 0.01 + Math.max(0, delay);
    const rawFrom = at ?? this.position + (this.#now ? 0.01 : 0);
    const from = ((rawFrom % buffer.duration) + buffer.duration) % buffer.duration;
    this.#silence(delay > 0 ? c.currentTime : start);
    const source = new AudioBufferSourceNode(c, { buffer, loop });
    const gain = new GainNode(c, { gain: 0 });
    source.connect(gain).connect(c.destination);
    const target = Number.isFinite(gainDb) ? 10 ** (gainDb / 20) : 1;
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(target, start + FADE);
    source.start(start, from);
    const mine = { source, gain, buffer, began: start - from };
    source.onended = () => {
      try { gain.disconnect(); } catch {}
      if (this.#now === mine) { this.#now = null; this.#at = 0; this.#say(); }
    };
    this.#now = mine;
    this.#say();
    return start;
  }

  #silence(at = audio().currentTime) {
    if (!this.#now) return;
    const { source, gain } = this.#now;
    const t = Math.max(at, audio().currentTime);
    if (typeof gain.gain.cancelAndHoldAtTime === "function") {
      gain.gain.cancelAndHoldAtTime(t);
    } else {
      gain.gain.cancelScheduledValues(t);
      gain.gain.setValueAtTime(gain.gain.value, t);
    }
    gain.gain.linearRampToValueAtTime(0, t + FADE);
    try { source.stop(t + FADE + 0.01); } catch {}
    this.#now = null;
  }

  pause() {
    this.#at = this.position;
    this.#silence();
    this.#say();
  }

  /** Start from `at` the next time. */
  stand(at) { this.#at = at; }

  #say() { this.dispatchEvent(new Event("change")); }
}

// --- the click ------------------------------------------------------------------------------------

function thump(t, out, from, to, long, level) {
  const c = audio();
  const osc = new OscillatorNode(c, { frequency: from });
  const gain = new GainNode(c, { gain: level });
  osc.frequency.exponentialRampToValueAtTime(to, t + long / 2);
  gain.gain.setValueAtTime(level, t);
  gain.gain.exponentialRampToValueAtTime(1e-3, t + long);
  osc.connect(gain).connect(out);
  osc.start(t);
  osc.stop(t + long);
}

let hiss;
function noise(t, out, hz, long, level) {
  const c = audio();
  if (!hiss) {
    hiss = new AudioBuffer({ length: c.sampleRate / 2, sampleRate: c.sampleRate });
    const x = hiss.getChannelData(0);
    for (let i = 0; i < x.length; i++) x[i] = 2 * Math.random() - 1;
  }
  const source = new AudioBufferSourceNode(c, { buffer: hiss });
  const filter = new BiquadFilterNode(c, { type: "highpass", frequency: hz });
  const gain = new GainNode(c, { gain: level });
  gain.gain.setValueAtTime(level, t);
  gain.gain.exponentialRampToValueAtTime(1e-3, t + long);
  source.connect(filter).connect(gain).connect(out);
  source.start(t);
  source.stop(t + long);
}

const DRUMS = {
  kick: (t, out) => thump(t, out, 160, 45, 0.18, 0.9),
  kick2: (t, out) => thump(t, out, 160, 45, 0.18, 0.9),
  snare: (t, out) => { thump(t, out, 240, 170, 0.12, 0.4); noise(t, out, 1500, 0.16, 0.5); },
  top: (t, out) => noise(t, out, 7000, 0.05, 0.3),
  top_long: (t, out) => noise(t, out, 6000, 0.22, 0.28),
};

/** A half-time beat to sing to: kick on one, snare on three, hats between. Returns how to stop it. */
export function click(bpm, start, bars) {
  const c = audio();
  const out = new GainNode(c, { gain: 0.5 });
  out.connect(c.destination);
  const eighth = 30 / bpm;
  let i = 0;
  const plan = () => {
    // Long takes are planned bit by bit, a second ahead.
    for (; i < bars * 8 && start + i * eighth < c.currentTime + 1; i++) {
      const t = start + i * eighth;
      if (i % 8 === 0) DRUMS.kick(t, out);
      else if (i % 8 === 4) DRUMS.snare(t, out);
      else DRUMS.top(t, out);
    }
  };
  plan();
  const timer = setInterval(plan, 200);
  return () => { clearInterval(timer); out.gain.setTargetAtTime(0, c.currentTime, 0.01); setTimeout(() => out.disconnect(), 100); };
}

// --- a take, played back --------------------------------------------------------------------------

/** Play what was heard in a take. Returns how to stop it and how long it is. */
export function playTake(take, bpm, recording) {
  const c = unlock();
  const out = new GainNode(c, { gain: 0.5 });
  out.connect(c.destination);
  const step = 15 / bpm;
  const t0 = c.currentTime + 0.05;
  const nodes = [];
  for (const hit of take.hits ?? []) DRUMS[hit.drum]?.(t0 + hit.step * step, out);
  for (const part of take.parts ?? []) {
    if (!recording) break;
    const source = new AudioBufferSourceNode(c, { buffer: recording });
    source.connect(out);
    source.start(t0 + part.step * step, part.start_s, part.length_s);
    nodes.push(source);
  }
  const beats = (take.bars * 4) / (take.chords?.length || 1);
  (take.chords ?? []).forEach((name, i) => {
    for (const midi of chordNotes(name)) nodes.push(tone(t0 + i * beats * 4 * step, beats * 4 * step * 0.96, midi, 0.07, "sawtooth", out));
  });
  for (const note of take.notes ?? []) nodes.push(tone(t0 + note.step * step, note.length * step * 0.95, note.midi, 0.4, "triangle", out));
  const long = take.bars * 16 * step;
  return {
    long,
    stop: () => {
      out.gain.setTargetAtTime(0, c.currentTime, 0.01);
      setTimeout(() => {
        for (const node of nodes) { try { node.stop(); } catch {} }
        try { out.disconnect(); } catch {}
      }, 80);
    },
  };
}

export function ping(midi) {
  const c = unlock();
  tone(c.currentTime + 0.01, 0.18, midi, 0.25, "triangle", c.destination);
}

export const drumPing = (drum) => {
  const c = unlock();
  DRUMS[drum]?.(c.currentTime + 0.01, c.destination);
};

const ROOTS = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
function chordNotes(name) {
  const said = /^([A-G])([#b]?)(m(?!aj))?/.exec(name);
  if (!said) return [];
  const root = 48 + ((ROOTS[said[1]] + ({ "#": 1, b: -1 }[said[2]] ?? 0) + 12) % 12);
  return [root, root + (said[3] ? 3 : 4), root + 7];
}

function tone(t, long, midi, level, type, out) {
  const c = audio();
  const osc = new OscillatorNode(c, { type, frequency: 440 * 2 ** ((midi - 69) / 12) });
  const filter = new BiquadFilterNode(c, { type: "lowpass", frequency: 1800 });
  const gain = new GainNode(c, { gain: 0 });
  gain.gain.setValueAtTime(0, t);
  gain.gain.linearRampToValueAtTime(level, t + 0.012);
  gain.gain.setValueAtTime(level, Math.max(t + 0.012, t + long - 0.03));
  gain.gain.linearRampToValueAtTime(0, t + Math.max(0.05, long));
  osc.connect(filter).connect(gain).connect(out);
  osc.start(t);
  osc.stop(t + long + 0.1);
  return osc;
}

// --- the microphone -------------------------------------------------------------------------------

/** The microphone as it is: what browsers do for calls would eat a hum. */
export class Mic {
  #stream = null;
  #source = null;
  #node = null;
  #taking = null;
  onlevel = () => {};

  async open(deviceId) {
    this.close();
    if (!navigator.mediaDevices?.getUserMedia) {
      const err = new Error("This browser has no microphone access on this address.");
      err.name = "NotFoundError";
      throw err;
    }
    const c = audio();
    await c.resume();
    this.#stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1, ...(deviceId ? { deviceId: { exact: deviceId } } : {}) },
    });
    try {
      workletReady ??= c.audioWorklet.addModule("/recorder.js").catch((err) => { workletReady = null; throw err; });
      await workletReady;
      this.#node = new AudioWorkletNode(c, "recorder", { numberOfOutputs: 0 });
      this.#node.port.onmessage = ({ data }) => {
        let top = 0;
        for (const v of data.x) top = Math.max(top, Math.abs(v));
        this.onlevel(top);
        this.#taking?.push(data);
      };
      this.#source = c.createMediaStreamSource(this.#stream);
      this.#source.connect(this.#node);
    } catch (err) {
      this.close();
      throw err;
    }
  }

  get deviceId() { return this.#stream?.getAudioTracks()[0]?.getSettings().deviceId; }
  get on() { return this.#stream?.active ?? false; }

  start() { this.#taking = []; }

  /** What was taken since `start`, from `from` on: `{ wav, began }`, times of the audio clock. */
  stop(from = -Infinity) {
    const parts = (this.#taking ?? []).filter((part) => part.at >= from);
    this.#taking = null;
    if (!parts.length) return null;
    const x = new Float32Array(parts.reduce((n, part) => n + part.x.length, 0));
    let i = 0;
    for (const part of parts) { x.set(part.x, i); i += part.x.length; }
    return { wav: wavOf(x, audio().sampleRate), began: parts[0].at, seconds: x.length / audio().sampleRate };
  }

  close() {
    this.#stream?.getTracks().forEach((track) => track.stop());
    if (this.#node) this.#node.port.onmessage = null;
    try { this.#source?.disconnect(); } catch {}
    try { this.#node?.disconnect(); } catch {}
    this.#stream = this.#source = this.#node = this.#taking = null;
  }
}

function wavOf(x, rate, channels = 1) {
  const out = new DataView(new ArrayBuffer(44 + 2 * x.length));
  const text = (at, s) => [...s].forEach((ch, i) => out.setUint8(at + i, ch.charCodeAt(0)));
  text(0, "RIFF"); out.setUint32(4, 36 + 2 * x.length, true); text(8, "WAVEfmt ");
  out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, channels, true);
  out.setUint32(24, rate, true); out.setUint32(28, 2 * channels * rate, true); out.setUint16(32, 2 * channels, true); out.setUint16(34, 16, true);
  text(36, "data"); out.setUint32(40, 2 * x.length, true);
  for (let i = 0; i < x.length; i++) out.setInt16(44 + 2 * i, 32767 * Math.max(-1, Math.min(1, x[i])), true);
  return new Blob([out], { type: "audio/wav" });
}

/** Any recording the browser can read, a phone's too, as a WAV the server can read. */
export async function asWav(file) {
  const buffer = await audio().decodeAudioData(await file.arrayBuffer());
  const channels = Math.min(2, buffer.numberOfChannels);
  const x = new Float32Array(buffer.length * channels);
  for (let c = 0; c < channels; c++) {
    const data = buffer.getChannelData(c);
    for (let i = 0; i < data.length; i++) x[i * channels + c] = data[i];
  }
  return wavOf(x, buffer.sampleRate, channels);
}

/** Play a stretch of a recording, with a click at `ticks`: `[seconds in the recording, whether it is a one]`. Returns how to stop it and how long it is. */
export function playPart(buffer, from, long, ticks = []) {
  const c = unlock();
  const offset = Math.max(0, from);
  const span = Math.max(0, Math.min(long + Math.min(0, from), buffer.duration - offset));
  if (!(span > 0)) return { long: 0, stop: () => {} };
  const source = new AudioBufferSourceNode(c, { buffer });
  const gain = new GainNode(c, { gain: ticks.length ? 0.6 : 0.8 });
  source.connect(gain).connect(c.destination);
  const t0 = c.currentTime + 0.03 - from; // when the recording would have begun
  // The first bar of a song may begin before its file does.
  source.start(t0 + offset, offset, span);
  for (const [at, one] of ticks) {
    if (t0 + at >= c.currentTime) thump(t0 + at, gain, one ? 2100 : 1400, one ? 2000 : 1350, 0.06, one ? 0.9 : 0.5);
  }
  return {
    long: Math.max(0, Math.min(long, buffer.duration - from)),
    stop: () => {
      gain.gain.setTargetAtTime(0, c.currentTime, 0.01);
      try { source.stop(c.currentTime + 0.1); } catch {}
      setTimeout(() => { try { gain.disconnect(); } catch {} }, 100);
    },
  };
}

/** How late a singer is heard who sings exactly with what the loudspeakers play. */
export const latency = () => (audio().outputLatency || audio().baseLatency || 0) + (audio().baseLatency || 0);
