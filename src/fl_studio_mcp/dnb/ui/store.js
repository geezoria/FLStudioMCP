// The one track the page is about: what the server says about it, what is selected, and what plays.

import { api, h, listed, tell, toast } from "/lib.js";
import { Player, unlock } from "/sound.js";

export const jam = {
  track: null,
  state: null, // the session, see jam.py
  map: null, // the arrangement of the current version
  layer: null, // the selected layer
  sections: [], // the selected sections; they are the loop
  scope: "here", // what a change goes to: "here", "kind" (every drop...) or "all"
  whole: false, // the whole track plays, not the loop
  trying: null, // heard instead of the track: { offer, i }, { version } or { reference, first }, `first` being a bar of the reference
  comparing: null, // what the track is compared with, also while the track as it is plays: the id of an offer, or { reference, first }
  plays: null, // the bars of the reference that are heard: [{ first, bars }]
};

const events = new EventTarget();
/** `state`, `map`, `chosen` or `heard`: call `work` whenever that changes. */
export const on = (names, work) => names.split(" ").forEach((name) => events.addEventListener(name, () => work()));
const say = (name) => events.dispatchEvent(new Event(name));

export const player = new Player((name) => api("sound", undefined, { query: { track: jam.track, name }, raw: true }));

/** Do something to the track; the server answers with the new session or with a part of it. */
export async function act(verb, said = {}) {
  const track = jam.track;
  const made = await api(verb, { track, ...said });
  if (track !== jam.track) return made;
  if (made.versions) await take(made);
  // The rest of the session comes with the next answer of the long poll; an offer is heard at once.
  else if (made.options && !jam.state.offers.some((one) => one.id === made.id)) jam.state = { ...jam.state, offers: [...jam.state.offers, made] };
  return made;
}

let mapTurn = 0;

/** A newer state of the session came in. */
export async function take(state) {
  const old = jam.state;
  if (old && state.rev < old.rev) return;
  jam.state = {
    ...(old ? { listening: old.listening, now: old.now, separator: old.separator } : {}),
    ...state,
  };
  if (!old || old.at !== state.at || !jam.map) {
    const track = jam.track, mine = ++mapTurn;
    const map = await api("map", undefined, { query: { track } });
    if (track !== jam.track || mine !== mapTurn) return;
    jam.map = map;
    const names = map.sections.map((section) => section.name);
    jam.sections = jam.sections.filter((name) => names.includes(name));
    if (!jam.sections.length) jam.sections = [names.find((name) => name.startsWith("Drop")) ?? names[0]];
    if (jam.trying && !(jam.trying.offer && open(jam.trying.offer))) jam.trying = null;
    if (jam.comparing && !open(jam.comparing)) jam.comparing = null;
    say("map");
    tell(() => listen());
  } else if ((jam.trying && !(jam.trying.offer && open(jam.trying.offer)) && !(jam.trying.reference && open(jam.trying)) && jam.trying.version === undefined)
             || (jam.comparing && !open(jam.comparing))) {
    jam.trying = jam.comparing = null;
    say("chosen");
    tell(() => listen());
  }
  say("state");
}

const open = (what) => (what.reference ? jam.state.reference?.id === what.reference : jam.state.offers.some((one) => one.id === what && one.picked === null));

export function choose(change) {
  const before = jam.sections.join() + jam.whole;
  Object.assign(jam, change);
  // A place in the reference was chosen for the part before; this one is held against its own counterpart.
  if (change.sections && jam.comparing?.first !== undefined) {
    jam.comparing = { reference: jam.comparing.reference };
    jam.trying &&= jam.comparing;
  }
  say("chosen");
  if (before === jam.sections.join() + jam.whole) return;
  moved = true;
  tell(() => listen());
}

/** The sections a change goes to; null is the whole track. */
export function target() {
  if (jam.scope === "all") return null;
  if (jam.scope === "here") return jam.sections;
  const kinds = new Set(jam.sections.map(kindOf));
  return jam.map.sections.map((section) => section.name).filter((name) => kinds.has(kindOf(name)));
}
export const kindOf = (name) => name.split(" ")[0];
export const where = () => (jam.scope === "all" ? "the whole track" : listed(target()));

export const cellsOf = (layer) => {
  const wanted = target();
  const cells = jam.map.layers.find((one) => one.name === layer).cells;
  return cells.filter((_, i) => !wanted || wanted.includes(jam.map.sections[i].name));
};

// --- hearing it -----------------------------------------------------------------------------------

const made = new Map();
/** The facts of a loop, `{ id, length_s, lufs }`, mixed by the server when nobody asked for it yet. */
function mixed(sections, trying) {
  const key = JSON.stringify([jam.track, jam.state.at, sections, trying]);
  let asked = made.get(key);
  if (!asked) {
    asked = api("loop", { track: jam.track, sections, ...trying });
    asked.catch(() => made.delete(key));
  }
  made.delete(key);
  made.set(key, asked);
  if (made.size > 150) made.delete(made.keys().next().value);
  return asked;
}

let turn = 0, busy = 0, warmed = null;
let moved = false; // Another part was selected since something was last put on.
export const isBusy = () => busy > 0;
export async function working(work) {
  busy++;
  say("heard");
  try { return await work(); } finally { busy--; say("heard"); }
}

export const loopSections = () => (jam.whole ? null : jam.map.sections.map((one) => one.name).filter((name) => jam.sections.includes(name)));

/** Get what is selected ready, and play it if `start`, or if something plays already. */
export async function listen({ start = false } = {}) {
  const track = jam.track, mine = ++turn;
  const sections = loopSections(), trying = jam.trying;
  await working(async () => {
    const facts = await mixed(sections, trying);
    if (mine !== turn || track !== jam.track) return;
    jam.plays = facts.plays ?? null;
    if (!facts.id) {
      player.pause();
      if (start) toast("Nothing plays in this part");
      return;
    }
    const buffer = await player.buffer(`loop:${facts.id}`);
    if (mine !== turn || track !== jam.track) return;
    const gainDb = await evenly(sections, facts);
    if (mine !== turn || track !== jam.track) return;
    const from = jam.whole ? (jam.map.sections.find((one) => jam.sections.includes(one.name))?.start ?? 0) * jam.map.bar_s : 0;
    // Another part comes in on the same beat; the same part goes on where it is.
    const at = moved ? from + (player.playing ? player.position % jam.map.bar_s : 0) : null;
    moved = false;
    if (start || player.playing) player.play(buffer, { at, loop: !jam.whole, gainDb });
    else if (at !== null) player.stand(at);
    if (warmed !== jam.track) {
      warmed = jam.track;
      api("warm", { track: jam.track }).catch(() => {});
    }
  });
}

/** Louder always sounds better, so takes that are compared are all as loud as the quietest. */
async function evenly(sections, facts) {
  const against = jam.trying?.offer ?? jam.comparing;
  if (!against || (jam.whole && !against.reference) || typeof facts.lufs !== "number" || !Number.isFinite(facts.lufs)) return 0;
  let rivals;
  if (against.reference) {
    rivals = [against];
  } else {
    const offer = jam.state?.offers.find((each) => each.id === against);
    if (!offer) return 0;
    rivals = offer.options.map((_, i) => ({ offer: against, i }));
  }
  const all = await Promise.all([null, ...rivals].map((one) => mixed(sections, one)));
  const levels = all.map((each) => each.lufs).filter((v) => typeof v === "number" && Number.isFinite(v));
  return levels.length ? Math.max(-9, Math.min(...levels) - facts.lufs) : 0;
}

/** Hear the track with an option of an offer, as an earlier version or the reference in its place; null is how it is now. */
export async function attempt(trying, against = null) {
  unlock();
  if (against?.first !== jam.comparing?.first) moved = true;
  jam.trying = trying;
  jam.comparing = against;
  const wanted = jam.state.offers.find((each) => each.id === against)?.sections;
  // The option has to play in what is heard. The reference has a counterpart to everything, but a place in it is a loop.
  if ((jam.whole && (!against?.reference || trying?.first !== undefined)) || (wanted?.length && !jam.sections.some((name) => wanted.includes(name)))) {
    if (wanted?.length) jam.sections = [wanted[0]];
    jam.whole = false;
    moved = true;
  }
  say("chosen");
  await listen({ start: true });
}

/** The selected part as the track is now, to hum over. */
export const backing = () => working(async () => {
  jam.whole = false;
  const facts = await mixed(loopSections(), null);
  if (!facts.id) throw new Error("Nothing plays in this part. Choose another one to hum over.");
  return player.buffer(`loop:${facts.id}`);
});

export function playPause() {
  if (player.playing) { turn++; player.pause(); }
  else { unlock(); tell(() => listen({ start: true })); }
}

/** Where in the arrangement it plays, in bars from the start. */
export function barNow() {
  let bar = player.position / jam.map.bar_s;
  if (jam.whole) return bar;
  for (const section of jam.map.sections.filter((one) => jam.sections.includes(one.name))) {
    if (bar < section.bars) return section.start + bar;
    bar -= section.bars;
  }
  return null;
}

export async function saveWav() {
  await working(async () => {
    const facts = await mixed(null, null);
    if (!facts.id) { toast("Nothing plays in this track", true); return; }
    const bytes = await api("sound", undefined, { query: { track: jam.track, name: `loop:${facts.id}` }, raw: true });
    const url = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
    h("a", { href: url, download: `${jam.track}.wav` }).click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  });
}

// --- following the session ------------------------------------------------------------------------

let following;
export function follow(track, onlost) {
  following?.abort();
  turn++;
  mapTurn++;
  made.clear();
  onlost(false);
  Object.assign(jam, { track, state: null, map: null, layer: null, sections: [], scope: "here", whole: false, trying: null, comparing: null, plays: null });
  player.pause();
  player.forget();
  if (!track) return;
  const { signal } = (following = new AbortController());
  (async () => {
    while (!signal.aborted) {
      try {
        const query = { track, since: jam.state?.rev ?? -1, listening: jam.state?.listening ? 1 : 0 };
        const state = await api("state", undefined, { query, signal });
        onlost(false);
        await take(state);
      } catch (error) {
        if (signal.aborted) return;
        if (!jam.state && !(error instanceof TypeError) && error.constructor === Error) { toast(error.message, true); location.hash = ""; return; }
        onlost(true);
        await new Promise((done) => setTimeout(done, 1500));
      }
    }
  })();
}
