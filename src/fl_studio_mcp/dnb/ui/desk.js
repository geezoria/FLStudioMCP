// Recordings and songs: hum something, see what was heard, correct it, and write the track from it.

import { api, choice, h, KEYS, main, notesOf, plain, quiet, s, select, sentence, sharp, tell, toast } from "/lib.js";
import { roll } from "/roll.js";
import { asWav, audio, click, latency, Mic, playPart, playTake, unlock } from "/sound.js";
import { act, backing, jam, on, player, target, where, working } from "/store.js";

const box = document.getElementById("desk");
const KINDS = {
  melody: ["Melody", "Hum, sing or whistle the tune. Any key will do, it is moved into the track's."],
  bass: ["Bass", "Hum the bass line. The octave doesn't matter."],
  drums: ["Drums", "Say the beat: “b” for the kick, “k” or “pf” for the snare, “ts” for the hats."],
  voice: ["Voice", "Sing, rap or shout. The track plays you: a hook in the quiet parts, a shout before the drop and chops in it."],
  growl: ["Growl", "Say it the way the bass should: “wow”, “yoi”, “rrraa”. The bass copies your mouth."],
};
const HOW = [
  ["free", "Free", "At your own speed. The tempo is worked out from what you do."],
  ["click", "With a beat", "A drum & bass beat counts you in and goes on. Best for rhythm."],
  ["over", "Over the loop", "The selected part of the track plays while you hum."],
];
const BARS = [[2, "2 bars"], [4, "4 bars"], [8, "8 bars"]];
const kept = (key, other) => { try { return localStorage.getItem(`jam.${key}`) ?? other; } catch { return other; } };
const keep = (key, value) => { try { localStorage.setItem(`jam.${key}`, value); } catch {} };

// --- recording ------------------------------------------------------------------------------------

const mic = new Mic();
const dock = { kind: "melody", how: kept("how", "free"), bars: +kept("bars", 4), mics: [], is: "idle", text: "" };
let stopIt = null, sleep;

/** Get ready to record a part of this kind over what is selected. */
export function hum(kind) {
  Object.assign(dock, { kind, how: player.playing ? "over" : dock.how });
  drawDock();
  dockBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  dockBox.querySelector(".record").focus();
}

const meter = h("i"), dockBox = h("section", { className: "dock", "aria-label": "Record" });
let loudest = 0;
mic.onlevel = (top) => {
  loudest = Math.max(loudest, top);
  // -60 dB to full scale.
  meter.style.transform = `scaleX(${Math.max(0, 1 + (20 * Math.log10(top + 1e-6)) / 60)})`;
  meter.classList.toggle("hot", top > 0.98);
};

async function openMic(deviceId) {
  try {
    await mic.open(deviceId);
  } catch (error) {
    if (deviceId && error.name === "OverconstrainedError") {
      await openMic(null); // The one from last time is unplugged.
      keep("mic", mic.deviceId ?? "");
      return;
    }
    throw new Error({
      NotAllowedError: "The browser may not use the microphone. Allow it at the left end of the address bar.",
      SecurityError: "The browser may not use the microphone on this address.",
      NotFoundError: "There is no microphone.",
      NotReadableError: "The microphone is busy in another program.",
    }[error.name] ?? `The microphone doesn't open: ${error.message}`);
  }
  dock.mics = (await navigator.mediaDevices.enumerateDevices()).filter((one) => one.kind === "audioinput" && one.deviceId !== "communications");
}

/** Leave the microphone alone when nobody hums for a while. */
function rest() {
  clearTimeout(sleep);
  sleep = setTimeout(() => { if (dock.is === "idle") { mic.close(); mic.onlevel(0); drawDock(); } }, 90000);
}

export async function record() {
  if (dock.is === "taking") return stopIt?.();
  if (dock.is !== "idle" || !jam.map) return;
  unlock();
  const { kind, how } = dock, { bpm, bar_s } = jam.map, track = jam.track;
  Object.assign(dock, { is: "opening", text: "Opening the microphone" });
  drawDock();
  try {
    hush();
    if (!mic.on) await openMic(kept("mic", null));
    if (track !== jam.track) return;
    let sound = null, bars = dock.bars;
    if (how === "over") {
      dock.text = "Mixing the loop";
      drawDock();
      sound = await backing();
      if (track !== jam.track) return;
      bars = Math.round(sound.duration / bar_s);
    }
    player.pause();
    const c = audio();
    const start = c.currentTime + 0.15, first = start + 2 * bar_s, end = first + bars * bar_s;
    const quit = how === "free" ? null : click(bpm, start, how === "click" ? bars + 2 : 2);
    if (sound) player.play(sound, { at: 0, loop: false, delay: first - c.currentTime });
    loudest = 0;
    mic.start();
    dock.is = "taking";
    drawDock();
    let aborted = false;
    await new Promise((done) => {
      const timer = setInterval(() => {
        const now = c.currentTime;
        const bar = Math.floor((now - first) / bar_s);
        const text = how === "free" ? `${Math.max(0, now - start).toFixed(1)} s` : now < first ? `In ${Math.ceil((first - now) / (bar_s / 2))}` : `Bar ${Math.min(bars, bar + 1)} of ${bars}`;
        clock.textContent = text;
        if (how !== "free" && now > end + 0.25) stopIt();
      }, 50);
      stopIt = (cancel = false) => { aborted = cancel; clearInterval(timer); done(); };
    });
    stopIt = null;
    quit?.();
    if (sound) player.pause();
    if (aborted || track !== jam.track || (how !== "free" && c.currentTime < first)) return void mic.stop();
    // A beat before the first bar belongs to it, the count before that doesn't.
    const got = mic.stop(how === "free" ? undefined : first - bar_s / 4);
    if (!got) throw new Error("Nothing came from the microphone.");
    if (loudest < 0.01) toast("That was very quiet. Come closer to the microphone or choose another one.", true);
    Object.assign(dock, { is: "hearing", text: "Listening to it" });
    drawDock();
    await send(track, kind, got.wav, how === "free" ? {} : { bpm, at_s: (first + latency() - got.began).toFixed(4), bars, over: how === "over" ? 1 : 0 });
  } finally {
    dock.is = "idle";
    rest();
    drawDock();
  }
}

async function send(track, kind, wav, query) {
  const one = await api("take", undefined, { query: { track, kind, ...query }, body: wav });
  if (track !== jam.track) return;
  opened = one.id;
  if (jam.state?.takes.some((each) => each.id === one.id)) drawTakes();
}

const fromFile = () => pickFile("audio/*,video/*", (file) => tell(async () => {
  if (dock.is !== "idle" || !jam.track) return;
  const track = jam.track, kind = dock.kind;
  Object.assign(dock, { is: "hearing", text: "Listening to it" });
  drawDock();
  try { await send(track, kind, await asWav(file), {}); } finally { dock.is = "idle"; drawDock(); }
}));

function pickFile(accept, work) {
  h("input", { type: "file", accept, onchange: (event) => event.target.files[0] && work(event.target.files[0]) }).click();
}

const clock = h("span", { className: "clock", "aria-live": "off" });
function drawDock() {
  const set = (change) => { Object.assign(dock, change); keep("how", dock.how); keep("bars", dock.bars); drawDock(); };
  const taking = dock.is === "taking", busy = dock.is === "opening" || dock.is === "hearing";
  clock.textContent = busy ? `${dock.text}…` : "";
  const focused = dockBox.contains(document.activeElement) && document.activeElement.classList.contains("record");
  dockBox.replaceChildren(
    h("div", { className: "tools" },
      h("button", { type: "button", className: `record${taking ? " taking" : ""}`, disabled: busy, onclick: () => tell(record), title: "R" }, h("i"), taking ? "Stop" : "Record"),
      choice("What you record", Object.entries(KINDS).map(([key, [name, about]]) => [key, name, about]), dock.kind, (kind) => set({ kind })),
      choice("How you record", HOW, dock.how, (how) => set({ how })),
      dock.how === "click" ? select("Length", BARS, dock.bars, (bars) => set({ bars: +bars })) : null,
      clock,
      h("span", { className: "meter", title: "Level of the microphone", "aria-hidden": "true" }, meter),
      dock.mics.length > 1 ? select("Microphone", dock.mics.map((one) => [one.deviceId, one.label || "Microphone"]), mic.deviceId ?? kept("mic", ""), (id) => { keep("mic", id); tell(() => openMic(id)); }) : null,
      quiet("Use a recording", fromFile, { disabled: busy || taking, title: "An audio file, for example from your phone" })),
    h("p", { className: "hint" }, KINDS[dock.kind][1], dock.how === "free" ? "" : " Wear headphones, or the microphone hears the beat too."));
  if (focused) dockBox.querySelector(".record").focus();
}

// --- playing a take -------------------------------------------------------------------------------

/** Whether a line of a voice begins inside a take of `size` steps; its last word may ring on for a bar, as the server allows. */
const fits = (line, size) => line.at < size && line.at + Math.max(line.length, line.warp.at(-1)[0]) <= size + 16;

let sounding = null, ends, playTurn = 0;
/** One thing at a time; the same button stops it. */
function play(name, start) {
  const again = sounding?.name === name;
  hush();
  if (again) return;
  unlock();
  player.pause();
  const mine = ++playTurn;
  tell(async () => {
    const one = await start();
    if (mine !== playTurn) { one.stop(); return; }
    sounding = { name, ...one };
    ends = setTimeout(hush, one.long * 1000 + 100);
    marks();
  });
}
function hush() {
  playTurn++;
  clearTimeout(ends);
  sounding?.stop();
  sounding = null;
  marks();
}
player.addEventListener("change", () => { if (player.playing && sounding) hush(); });
const marks = () => box.querySelectorAll("[data-play]").forEach((el) => el.setAttribute("aria-pressed", String(el.dataset.play === sounding?.name)));
const playButton = (name, label, start) => { const el = plain(label, () => play(name, start), { "aria-pressed": "false" }); el.dataset.play = name; return el; };

// --- takes ----------------------------------------------------------------------------------------

const takesBox = h("section", { className: "takes", "aria-label": "Takes" });
const cards = new Map(); // id -> { el, is }: a card is only drawn anew when somebody else changed the take
let opened = null;

const lines = (take) => take.voice?.lines?.length ?? 0;
const heardAs = (take) => [
  take.kind === "voice" ? (lines(take) ? `${lines(take)} line${lines(take) > 1 ? "s" : ""}` : "only chops") : take.kind === "drums" ? `${take.hits.length} hits` : take.kind === "growl" ? `${take.parts.length} sounds` : `${take.notes.length} notes`,
  take.kind === "song" && take.voice ? "with its voice" : null, `${take.bars} bars`, take.key, take.heard?.heard_bpm ? `heard at ${Math.round(take.heard.heard_bpm)} BPM` : null,
].filter(Boolean).join(", ");

function drawTakes() {
  const takes = [...jam.state.takes].reverse();
  const ids = new Set(takes.map((one) => one.id));
  for (const id of cards.keys()) if (!ids.has(id)) cards.delete(id);
  takesBox.replaceChildren(...takes.map((one) => {
    const open = one.id === opened, is = JSON.stringify([one, open, jam.map.key]);
    if (cards.get(one.id)?.is !== is) cards.set(one.id, { is, el: card(one, open) });
    return cards.get(one.id).el;
  }));
  places();
  marks();
}

function card(one, open) {
  const head = h("button", { type: "button", className: "name", "aria-expanded": String(open), onclick: () => { opened = open ? null : one.id; drawTakes(); } }, h("b", {}, one.name), h("small", {}, heardAs(one.take)));
  if (!open) return h("article", { className: "take" }, head);
  const { take } = one, rolls = h("div", { className: "scroll" }), sung = take.kind === "voice";
  const change = (part) => {
    const prev = structuredClone(take);
    const next = { ...take, ...part };
    Object.assign(take, part);
    const entry = cards.get(one.id);
    if (entry) entry.is = JSON.stringify([{ ...one, take: next }, true, jam.map.key]);
    tell(async () => {
      try {
        await act("edit_take", { take: one.id, change: part });
      } catch (error) {
        Object.assign(take, prev);
        cards.delete(one.id);
        drawTakes();
        throw error;
      }
    });
  };
  // Changes everything at once, and shows it.
  const redraw = (part) => { change(part); cards.delete(one.id); drawTakes(); };
  const what = take.kind === "drums" ? "hits" : take.kind === "growl" ? "parts" : "notes";
  const size = take.bars * 16;
  const revoiced = (change) => redraw({ voice: { ...take.voice, ...change } });
  const shift = (by) => () => sung ? revoiced({ lines: (take.voice.lines ?? []).map((line) => ({ ...line, at: line.at + by })).filter((line) => line.at >= -16 && fits(line, size)) }) : redraw({ [what]: take[what].map((item) => ({ ...item, step: (item.step + by + size) % size })).sort((a, b) => a.step - b.step) });
  const octave = (by) => () => redraw({ notes: take.notes.map((note) => ({ ...note, midi: note.midi + by })) });
  const canOctave = (by) => Boolean(take.notes?.length) && take.notes.every((note) => note.midi + by >= 12 && note.midi + by <= 115);
  const spread = (part, by) => ({ ...part, length: Math.max(1, Math.round(part.length * by)), warp: part.warp.map(([step, second]) => [step * by, second]) });
  const speed = (by) => () => {
    const nextBars = Math.max(1, Math.round(take.bars * by));
    return sung ? redraw({ bars: nextBars, voice: { ...take.voice,
      lines: (take.voice.lines ?? []).map((line) => ({ ...spread(line, by), at: Math.floor(line.at * by) })).filter((line) => line.at >= -16 && fits(line, nextBars * 16)),
      shout: take.voice.shout ? spread(take.voice.shout, by) : null, chops: (take.voice.chops ?? []).map((chop) => spread(chop, by)) } }) : redraw({ bars: nextBars, [what]: take[what].map((item) => ({ ...item, step: Math.floor(item.step * by), ...(item.length ? { length: Math.max(1, Math.round(item.length * by)) } : {}) })) });
  };
  const long = (bars) => redraw(sung ? { bars: +bars, voice: { ...take.voice, lines: (take.voice.lines ?? []).filter((line) => fits(line, +bars * 16)) } } : { bars: +bars, [what]: take[what].filter((item) => item.step < bars * 16).map((item) => (item.length ? { ...item, length: Math.min(item.length, bars * 16 - item.step) } : item)) });
  const own = take.kind !== "song", pitched = take.kind === "melody" || take.kind === "bass" || take.kind === "song";
  const maxBars = pitched || sung ? 16 : take.kind === "drums" ? 4 : 2;
  const recording = one.file ? () => player.buffer(one.id) : null;
  const voices = take.voice && !sung ? h("div", { className: "scroll" }) : null;
  requestAnimationFrame(() => { roll(rolls, take, change); if (voices) roll(voices, { kind: "voice", bars: take.bars, voice: take.voice }, change); });
  return h("article", { className: "take open" }, head, rolls, voices, take.voice ? voiceTools(take.voice, Boolean(take.key), revoiced) : null,
    h("div", { className: "tools" },
      take.voice ? playButton(`${one.id} tried`, "Hear it in the track", () => tried(one)) : null,
      sung ? null : playButton(`${one.id} notes`, "Play what was heard", async () => playTake(take, jam.map.bpm, take.kind === "growl" ? await recording() : null)),
      recording ? playButton(`${one.id} file`, "Play the recording", async () => { const buffer = await recording(); return playPart(buffer, 0, buffer.duration); }) : null,
      pitched ? [plain("−8ve", octave(-12), { disabled: !canOctave(-12), title: "An octave down" }), plain("+8ve", octave(12), { disabled: !canOctave(12), title: "An octave up" })] : null,
      own ? [plain("← beat", shift(-4), { title: "Everything a beat earlier" }), plain("beat →", shift(4), { title: "Everything a beat later" })] : null,
      own && take.heard?.heard_bpm ? [plain("Half speed", speed(2), { disabled: take.bars * 2 > maxBars }), plain("Double speed", speed(0.5), { disabled: take.bars < 2 })] : null,
      own ? select("Length of the take", [1, 2, 4, 8, 16].filter((bars) => bars <= maxBars).map((bars) => [bars, bars === 1 ? "1 bar" : `${bars} bars`]), take.bars, long) : null,
      quiet("Delete", () => tell(() => act("edit_take", { take: one.id, change: null })))),
    h("p", { className: "hint" }, take.kind === "growl" ? "Drag to move a sound, double-click to drop it." : sung ? "Drag a line to move it, double-click to drop it." : "Drag notes to move them, pull their right end to stretch, double-click to add or drop one. Pale notes are guesses."),
    take.key && notesOf(take.key) !== notesOf(jam.map.key) ? h("p", { className: "hint" }, `It is in ${take.key} and will be played in ${jam.map.key}, like the rest of the track.${take.voice ? " Written from it, the track takes the key of the voice." : ""}`, quiet(`Move the track to ${take.key}`, () => tell(() => working(() => act("tune", { what: "key", value: take.key }))))) : null,
    h("div", { className: "tools use" },
      main("Write the track from it", () => tell(() => working(() => act("use", { take: one.id })))),
      plain("", () => tell(() => working(() => act("use", { take: one.id, sections: target() ?? jam.sections }))), { className: "here" })));
}

/** What the track makes of a voice, and how straight its notes are. */
function voiceTools(voice, pitched, change) {
  const without = voice.without ?? [];
  const uses = [["lines", "Hook", "Sung in the quiet parts"], ["shout", "Shout", "Leads into the drop"], ["chops", "Chops", "Syllables played in the build and the drop"]].filter(([name]) => (Array.isArray(voice[name]) ? voice[name].length : voice[name]));
  return h("div", { className: "tools" },
    h("div", { className: "choice", role: "group", "aria-label": "What the track uses of the voice" }, uses.map(([name, label, title]) => {
      const used = !without.includes(name);
      return h("button", { type: "button", "aria-pressed": String(used), title, disabled: used && uses.filter(([each]) => !without.includes(each)).length < 2, onclick: () => change({ without: used ? [...without, name] : without.filter((each) => each !== name) }) }, label);
    })),
    pitched ? choice("Notes of the voice", [[0, "As sung", "The notes stay as they are"], [0.5, "Cleaner", "Notes move half of the way to the right pitch"], [1, "Hard tune", "Every note exactly on pitch, the robot sound"]], voice.tune ?? 0, (tune) => change({ tune })) : null);
}

/** The part of the track that a take would be heard in, as it would be then. */
async function tried(one) {
  const facts = await working(() => api("loop", { track: jam.track, take: one.id }));
  if (!facts.id) throw new Error("It isn't heard anywhere in this track.");
  const buffer = await player.buffer(`loop:${facts.id}`);
  return playPart(buffer, 0, buffer.duration);
}

const places = () => box.querySelectorAll(".here").forEach((el) => (el.textContent = jam.scope === "all" ? `Only in ${jam.sections.join(", ")}` : `Only in ${where()}`));

// --- songs ----------------------------------------------------------------------------------------

const songsBox = h("section", { className: "songs", "aria-label": "Songs" });
const NATIVE = /\.(wav|flac|mp3|ogg)$/i;
const sheets = new Map(); // id -> { is, sheet, first, bars }
const voiceBoxes = new Map(); // id -> the element that tells about the voice of a song
let songCards = "";

export const pickSong = (work) => pickFile("audio/*,video/*", work);

/** Send a file along, as a `song` to build on or as the `reference`. What the server can't read goes as a WAV. */
export async function bring(verb, file, track = jam.track) {
  await working(async () => {
    const native = NATIVE.test(file.name);
    await api(verb, undefined, { query: { track, name: native ? file.name : `${file.name.replace(/\.[^.]*$/, "")}.wav` }, body: native ? file : await asWav(file) });
  });
}
export const addSong = (file, track = jam.track) => bring("song", file, track);

function drawSongs() {
  // How far a voice is changes every second and is drawn on its own.
  const is = JSON.stringify(jam.state.songs.map((one) => ({ ...one, parts: [one.parts?.is, one.parts?.voice] })));
  if (is === songCards) { jam.state.songs.forEach(drawVoice); return; }
  songCards = is;
  voiceBoxes.clear();
  songsBox.replaceChildren(...[...jam.state.songs].reverse().map((one) => {
    const el = h("article", { className: "song" }, h("div", { className: "name" }, h("b", {}, one.name), h("small", {}, { reading: `${one.stage ? sentence(one.stage) : "Listening to it, that takes 10 to 30 seconds"}…`, ready: one.key ? `${one.key}, ${Math.round(one.bpm)} BPM, ${one.bars} bars${one.beats === 3 ? " in 3/4" : ""}` : "", unreadable: `Can't be used: ${one.why}` }[one.is])));
    if (one.is !== "ready") return el;
    const voiceBox = h("div", { className: "tools voice" });
    voiceBoxes.set(one.id, voiceBox);
    drawVoice(one);
    tell(async () => {
      await timeline(one, el);
      if (el.isConnected) el.append(voiceBox);
    });
    return el;
  }));
}

const drawVoice = (one) => voiceBoxes.get(one.id)?.replaceChildren(...voiceOf(one));

/** The voice of a song: how to get it out, how far that is, and what it is good for. */
function voiceOf(one) {
  const { ready, installable } = jam.state.separator ?? {}, parts = one.parts ?? {};
  const hint = (text) => h("p", { className: "hint" }, text);
  if (parts.is === "working") return [h("p", { role: "status" }, `Taking the voice out: ${parts.stage ?? "getting ready"}…`)];
  if (parts.is === "ready") return [hint(parts.voice ? "Its voice is out. Bars you take bring it along, and the track sings them." : "There is no voice in it.")];
  const failed = parts.is === "failed" ? [h("p", { className: "bad" }, `The voice didn't come out: ${parts.why}`)] : [];
  if (!ready && !installable) return [...failed, hint('To use its voice, run: pip install "flmcp-studio[stems]"')];
  const start = plain(ready ? "Take the voice out of it" : "Get the separator and take the voice out", (event) => {
    const btn = event.currentTarget;
    btn.disabled = true;
    tell(async () => {
      try { await act("split_song", { song: one.id, install: !ready }); } finally { btn.disabled = jam.state?.songs.some((each) => each.parts?.is === "working") ?? false; }
    });
  }, { disabled: jam.state.songs.some((each) => each.parts?.is === "working") });
  return [...failed, start, hint(`Then the track can sing it, and its tune is read more reliably. ${ready ? "Takes a minute or two with a graphics card, longer without." : "This downloads about 3 GB, once."}`)];
}

async function timeline(one, el) {
  const track = jam.track;
  const is = JSON.stringify([one.right, one.key, one.bpm, one.bars, one.parts?.is, one.parts?.voice]), last = sheets.get(one.id);
  if (last?.is !== is) {
    const sheet = await api("sheet", undefined, { query: { track, song: one.id } });
    if (track !== jam.track || !el.isConnected) return;
    const best = one.best?.[0] ?? { bar: 0, bars: sheet.sizes.at(-1) ?? 4 }, bars = sheet.sizes.includes(best.bars) ? best.bars : sheet.sizes.at(-1);
    // The same bars stay chosen, unless the song has others now.
    const same = last && Math.abs(last.sheet.bars - sheet.bars) < 3;
    sheets.set(one.id, { is, sheet, first: same ? last.first : best.bar, bars: sheet.sizes.includes(last?.bars) ? last.bars : bars, counting: last?.counting });
  }
  if (!el.isConnected) return;
  const now = sheets.get(one.id), { sheet } = now, per = sheet.beats ?? 4;
  const wide = 1000, bar = wide / Math.max(1, sheet.bars), tall = 74;
  const levels = sheet.level_db.length ? sheet.level_db : [-20];
  const low = Math.min(...levels), top = Math.max(...levels);
  const range = sheet.notes.length ? [Math.min(...sheet.notes.map((note) => note.midi)), Math.max(...sheet.notes.map((note) => note.midi))] : [60, 61];
  const window_ = s("rect", { class: "window", y: 0, height: tall, rx: 3 });
  const svg = s("svg", { viewBox: `0 0 ${wide} ${tall}`, preserveAspectRatio: "none", class: "timeline" },
    s("path", { class: "level", d: sheet.level_db.map((db, i) => { const height = 8 + 30 * ((db - low) / Math.max(1, top - low)); return `M${i * bar + 0.5} ${tall}v-${height}h${bar - 1}v${height}z`; }).join("") }),
    s("path", { class: "tune", d: sheet.notes.map((note) => `M${(note.step / 16) * bar} ${4 + 30 * (1 - (note.midi - range[0]) / Math.max(1, range[1] - range[0]))}h${Math.max(1, (note.length / 16) * bar)}v2.5h-${Math.max(1, (note.length / 16) * bar)}z`).join("") }),
    window_);
  const slider = h("input", { type: "range", min: 0, max: Math.max(0, sheet.bars - now.bars), value: now.first, "aria-label": "First bar", oninput: (event) => { now.first = +event.target.value; show(); } });
  const said = h("p", { className: "hint" });
  const picks = h("div", { className: "tools" });
  const show = () => {
    const maxFirst = Math.max(0, sheet.bars - now.bars);
    now.first = Math.max(0, Math.min(now.first, maxFirst));
    slider.max = maxFirst;
    window_.setAttribute("x", now.first * bar);
    window_.setAttribute("width", now.bars * bar);
    slider.value = now.first;
    const chords = sheet.chords.slice(now.first * per, (now.first + now.bars) * per).filter((name, i, all) => name !== all[i - 1]);
    said.textContent = `Bars ${now.first + 1} to ${now.first + now.bars}: ${chords.slice(0, 12).join(" ")}${chords.length > 12 ? " …" : ""}`;
    picks.replaceChildren(...(one.best ?? []).map((best) => plain(`Bar ${best.bar + 1}${best.times > 1 ? `, comes ${best.times}×` : ""}`, () => { now.first = best.bar; show(); }, { "aria-pressed": String(best.bar === now.first) })),
      choice("Length", sheet.sizes.filter((size) => size > 1).map((size) => [size, `${size} bars`]), now.bars, (bars) => { now.bars = bars; show(); }));
  };
  const until = (at) => sheet.bar_s[at] ?? sheet.bar_s.at(-1) + ((60 * per) / sheet.bpm) * (at - sheet.bar_s.length + 1);
  const these = async (name, ticks) => playPart(await player.buffer(name), until(now.first), until(now.first + now.bars) - until(now.first), ticks);
  const beats = () => Array.from({ length: Math.min(now.bars, sheet.bars - now.first) }, (_, i) => now.first + i).flatMap((bar) => {
    const played = sheet.short?.find(([at]) => at === bar)?.[1] ?? per, from = until(bar);
    return Array.from({ length: played }, (_, beat) => [from + ((until(bar + 1) - from) * beat) / played, !beat]);
  });
  const { tempo = 0, shift = 0, key } = one.right ?? {};
  const correct = (right) => () => tell(() => working(() => act("correct_song", { song: one.id, right })));
  const counting = h("details", { className: "counting", open: now.counting ?? false, ontoggle: (event) => { now.counting = event.target.open; } },
    h("summary", {}, "Is it heard right?"),
    h("div", { className: "tools" },
      playButton(`${one.id} beats`, "Play them with a click", () => these(one.id, beats())),
      plain("← 1", correct({ shift: shift - 1 }), { title: "The first beat of every bar comes one beat earlier" }),
      plain("1 →", correct({ shift: shift + 1 }), { title: "The first beat of every bar comes one beat later" }),
      choice("Beats in a bar", [[4, "4/4"], [3, "3/4"]], per, (beats) => correct({ beats })()),
      plain("Half time", correct({ tempo: tempo - 1 }), { disabled: tempo < 0 }),
      plain("Double time", correct({ tempo: tempo + 1 }), { disabled: tempo > 0 }),
      h("label", {}, "Key", select("Key of the song", [["", key ? "as it was heard" : `${sheet.key}, as heard`], ...KEYS.map((key) => [key, key])], key ? sharp(key) : "", (key) => correct({ key: key || null })()))),
    h("p", { className: "hint" }, "The high click belongs on the first beat of every bar."));
  el.append(h("div", { className: "strip" }, svg, slider), picks, said, counting,
    h("div", { className: "tools use" },
      playButton(`${one.id} part`, "Play these bars", () => these(one.id)),
      one.parts?.voice ? playButton(`${one.id} voice`, "Only the voice", () => these(`${one.id}:voice`)) : null,
      main("Take these bars", () => tell(() => working(async () => { opened = (await act("song_part", { song: one.id, first: now.first, bars: now.bars })).id; if (jam.state.takes.some((take) => take.id === opened)) drawTakes(); })))));
  show();
}

// --- all of it ------------------------------------------------------------------------------------

box.append(
  h("div", { className: "title" }, h("h2", {}, "Bring something along"), plain("Add a song", () => pickSong((file) => tell(() => addSong(file))), { title: "Its key, chords and tune are written down, and you choose the bars to build on" })),
  dockBox, takesBox, songsBox);
drawDock();
on("state map", () => { if (jam.map && jam.state) { drawTakes(); drawSongs(); } });
on("chosen", places);

/** Another track: nothing of the last one stays open. */
export function clear() {
  stopIt?.(true);
  hush();
  opened = null;
  cards.clear();
  sheets.clear();
  voiceBoxes.clear();
  songCards = "";
  takesBox.replaceChildren();
  songsBox.replaceChildren();
}
