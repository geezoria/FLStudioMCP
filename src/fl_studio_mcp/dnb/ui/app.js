// The page: what is on top, the notes beside it, the start, and the keys.

import { ago, api, h, KEYS, main, plain, quiet, select, sentence, sharp, tell, toast } from "/lib.js";
import "/map.js";
import { about, offerCard, partKey } from "/part.js";
import { addSong, bring, clear, hum, pickSong, record } from "/desk.js";
import { hearReference } from "/reference.js";
import { closeRelease, openRelease } from "/release.js";
import { act, attempt, choose, follow, isBusy, jam, on, player, playPause, saveWav, working } from "/store.js";

const $ = (id) => document.getElementById(id);
/** The AI on the other side, by the name its program goes by. */
const ai = () => jam.state.agent.name ?? "Your AI";

// --- the bar on top -------------------------------------------------------------------------------

let building = false;

function bar() {
  if (!jam.map || !jam.state) return;
  const { state, map } = jam;
  const barEl = $("bar");
  const active = barEl.contains(document.activeElement) ? document.activeElement : null;
  const focusKey = active ? (active.dataset.focus ?? active.getAttribute("aria-label") ?? active.textContent) : null;
  const now = state.versions.find((one) => one.id === state.at);
  const later = state.versions.some((one) => one.after === state.at);
  const before = jam.trying?.version;
  barEl.replaceChildren(
    quiet("Tracks", () => (location.hash = "")),
    h("h1", {}, map.title),
    select("Key", KEYS.map((key) => [key, key]), sharp(map.key), (key) => tell(() => working(() => act("tune", { what: "key", value: key })))),
    h("span", { className: "bpm" }, `${map.bpm} BPM`),
    h("div", { className: "transport" },
      h("button", { type: "button", className: `play${isBusy() ? " busy" : ""}`, "data-focus": "play", "aria-label": player.playing ? "Pause" : "Play", title: "Space", onclick: playPause }, h("i", { className: player.playing ? "pause" : "" })),
      h("div", { className: "choice", role: "group", "aria-label": "What plays" },
        [[false, "Loop"], [true, "Whole track"]].map(([whole, text]) => h("button", { type: "button", "aria-pressed": String(jam.whole === whole), onclick: () => choose({ whole }) }, text)))),
    h("div", { className: "tools" },
      plain("Undo", () => go("undo"), { disabled: !now?.after, title: now?.after ? `Take back: ${now.what} (Ctrl+Z)` : "" }),
      plain("Redo", () => go("redo"), { disabled: !later, title: "Ctrl+Shift+Z" }),
      plain("Before", () => hearBefore(), { "aria-pressed": String(before !== undefined), disabled: !now?.after, title: "Hear the version before this one (B)" }),
      state.reference?.track ? plain("Reference", hearReference, { "aria-pressed": String(Boolean(jam.trying?.reference)), title: `Hear ${state.reference.name} in its place, equally loud (X)` }) : null,
      versions()),
    h("div", { className: "tools end" },
      plain("Save WAV", () => tell(saveWav), { title: "A mix of the whole track" }),
      plain(state.release?.is === "working" ? "Finishing…" : "Finish…", openRelease, { "data-focus": "release", title: "Masters for clubs and streaming, an MP3, an instrumental and stems" }),
      main(building ? "Building the project…" : "Open in FL Studio", () => tell(build), { "data-focus": "build", disabled: building })));
  barEl.append(state.broken ? h("p", { className: "bad" }, `Somebody's edit of the track file can't be read, so the last good version goes on: ${state.broken}`) : "");
  if (focusKey) {
    const again = [...barEl.querySelectorAll("button, select")].find((el) => !el.disabled && (el.dataset.focus ?? el.getAttribute("aria-label") ?? el.textContent) === focusKey);
    again?.focus();
  }
}

const go = (where) => tell(() => act("go", { where }));

function versions() {
  const { state } = jam;
  const list = [...state.versions].reverse().slice(0, 200).map((one) => [one.id, `${one.id}. ${one.what}${one.by === "agent" ? ` (${ai()})` : ""}`]);
  return select("Versions", list, state.at, (id) => go(+id));
}

function hearBefore() {
  if (jam.trying?.version !== undefined) return tell(() => attempt(null));
  const now = jam.state.versions.find((one) => one.id === jam.state.at);
  if (now?.after) tell(() => attempt({ version: now.after }));
}

async function build() {
  if (building) return;
  building = true;
  bar();
  try {
    const made = await act("build");
    toast(made.opened?.ok === false ? `The project is saved, but FL Studio didn't open it: ${made.opened.error ?? made.opened.reason ?? ""} ${made.flp_path}` : `Opened in FL Studio: ${made.flp_path}`, made.opened?.ok === false);
  } finally {
    building = false;
    bar();
  }
}

on("state map chosen heard", bar);
player.addEventListener("change", bar);

// --- notes ----------------------------------------------------------------------------------------

let general = false;

function agent() {
  const { listening, now } = jam.state, { at } = jam.state.agent;
  if (listening) return h("p", { className: "agent on" }, `${ai()} is listening.`);
  if (at) return h("p", { className: "agent" }, `${ai()} last looked ${ago(at, now)}. New notes wait until you say “look at the jam” in the chat.`);
  return h("p", { className: "agent" }, "Your AI isn't here yet. Say “look at the jam” in the chat, and it reads your notes and hears what you hummed.");
}

function feed() {
  const { state } = jam;
  const by = (one) => (one.by === "agent" ? ai() : "You");
  const items = [
    ...state.talk.map((one) => ({
      at: one.at,
      el: h("article", { className: one.by }, h("small", {}, by(one), one.layer || one.sections.length ? quiet(` ${[one.layer, one.sections.join(", ")].filter(Boolean).join(" in ")}`, () => {
        const valid = one.sections.filter((name) => jam.map.sections.some((each) => each.name === name));
        choose({ ...(one.layer ? { layer: one.layer } : {}), ...(valid.length ? { sections: valid } : {}) });
      }) : null), h("p", {}, one.text)),
    })),
    ...state.offers.filter((one) => one.by === "agent").map((one) => ({ at: one.at, el: h("article", { className: "agent" }, h("small", {}, ai()), one.text ? h("p", {}, one.text) : null, offerCard(one)) })),
    ...state.versions.filter((one) => one.by === "agent" && one.after).map((one) => ({ at: one.at, el: h("p", { className: "did" }, `${ai()}: ${one.what}`) })),
  ].sort((a, b) => a.at - b.at).slice(-60);
  const box = $("feed"), low = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  box.replaceChildren(agent(), ...items.map((item) => item.el));
  if (low || !box.scrollTop) box.scrollTop = box.scrollHeight;
}

const chip = h("button", { type: "button", className: "chip", onclick: () => { general = !general; pin(); } });
$("say").prepend(chip);
function pin() {
  if (!jam.map) return;
  chip.textContent = general ? "About the whole track" : `About ${about()}`;
  chip.title = "What your note is about. Click to change.";
}
$("words").placeholder = "Say what you hear: “less sharp”, “like a siren”, “more space before the snare”";
$("words").addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); $("say").requestSubmit(); } });
let sending = false;
$("say").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = $("words").value.trim();
  if (!text || sending) return;
  const whole = general || jam.scope === "all";
  const submit = $("say").querySelector("button[type=submit]");
  sending = true;
  if (submit) submit.disabled = true;
  tell(async () => {
    try {
      await act("say", { text, layer: general ? null : jam.layer, sections: whole ? [] : jam.sections });
      $("words").value = "";
    } finally {
      sending = false;
      if (submit) submit.disabled = false;
    }
  });
});

on("state map chosen", () => { if (jam.map && jam.state) { feed(); pin(); } });
setInterval(() => { if (jam.state && jam.map) feed(); }, 60000);

// --- the start ------------------------------------------------------------------------------------

async function start() {
  const [{ tracks, styles, forms }, taste] = await Promise.all([api("tracks"), liking()]);
  if (location.hash.length > 1) return;
  const said = { style: "roller", form: "short", title: "", key: "" };
  const first = (text) => text.split(/[:(]/)[0].trim();
  const about = h("p", { className: "hint" }, styles[said.style]);
  let starting = false;
  const actions = [];
  const begin = (after, title) => {
    if (starting) return;
    starting = true;
    actions.forEach((btn) => (btn.disabled = true));
    tell(async () => {
      try {
        const { track } = await api("new", { ...said, title: said.title || title });
        open(track);
        after?.(track);
      } finally {
        starting = false;
        actions.forEach((btn) => (btn.disabled = false));
      }
    });
  };
  const lift = (file) => begin((track) => tell(() => addSong(file, track)), file.name.replace(/\.[^.]*$/, ""));
  actions.push(
    main("Give me an idea", () => begin()),
    plain("I'll hum it", () => begin(() => setTimeout(() => hum("melody"), 400))),
    plain("Build it on a song", () => pickSong(lift)),
  );
  $("start").replaceChildren(
    h("h1", {}, "Jam"),
    h("p", {}, "Make a drum & bass track piece by piece: hum it, bring a song, choose by ear, or tell your AI what you hear."),
    h("section", { className: "fresh" },
      h("h2", {}, "New track"),
      h("div", { className: "tools" },
        h("label", {}, "Style", select("Style", Object.keys(styles).map((name) => [name, name.replaceAll("_", "-")]), said.style, (style) => { said.style = style; about.textContent = styles[style]; })),
        h("label", {}, "Form", select("Form", Object.entries(forms).map(([name, doc]) => [name, `${name}: ${first(doc)}`]), said.form, (form) => (said.form = form))),
        h("label", {}, "Key", select("Key", [["", "any"], ...KEYS.map((key) => [key, key])], "", (key) => (said.key = key))),
        h("label", {}, "Title", h("input", { type: "text", maxLength: 60, placeholder: "optional", oninput: (event) => (said.title = event.target.value) }))),
      about,
      h("div", { className: "tools" }, ...actions)),
    tracks.length ? h("section", {}, h("h2", {}, "Go on with"),
      h("div", { className: "tracks" }, tracks.map((one) => h("button", { type: "button", onclick: () => open(one.name) }, h("b", {}, one.name), h("small", {}, `${one.key}, ${one.bpm} BPM, ${ago(one.at, Date.now() / 1000)}`))))) : "", taste);
}

/** What the picks taught, in sentences that can be taken back. */
async function liking() {
  const box = h("section", { className: "taste" });
  const show = ({ on, picks, leans, said }) => {
    const correct = (what) => () => tell(async () => show(await api("correct", what)));
    box.replaceChildren(
      h("h2", {}, "Your taste"),
      h("p", { className: "hint" }, !on ? "Switched off: your picks aren't remembered, and new tracks start in the middle."
        : leans.length ? `Learned from what you picked, ${picks} times so far. New tracks and other takes lean this way.`
          : `Every take and sound you pick teaches it a little.${picks ? " Nothing is clear yet." : ""}`),
      ...[leans.length && on ? h("ul", {}, leans.map((one) => h("li", {}, sentence(one.text), quiet("Not true", correct({ forget: one.trait }))))) : null,
        said.length ? h("ul", {}, said.map((one) => h("li", {}, one.text, quiet("Remove", correct({ forget: one.id }))))) : null].filter(Boolean),
      h("div", { className: "tools" }, plain(on ? "Switch it off" : "Switch it on", correct({ on: !on }))));
  };
  show(await api("taste"));
  return box;
}

const open = (track) => (location.hash = encodeURIComponent(track));

function route() {
  let track = "";
  try { track = decodeURIComponent(location.hash.slice(1)); } catch { location.hash = ""; return; }
  $("start").hidden = Boolean(track);
  $("jam").hidden = !track;
  document.title = track ? `${track} · Jam` : "Jam";
  closeRelease();
  clear();
  follow(track || null, (lost) => ($("offline").hidden = !lost));
  if (!track) tell(start);
}
addEventListener("hashchange", route);

// --- keys and dropped files -----------------------------------------------------------------------

// A button that was clicked keeps the focus, but Enter then belongs to what is being tried out.
let clicked = null;
addEventListener("click", (event) => { clicked = event.detail ? event.target.closest("button") : null; }, true);
addEventListener("keydown", (event) => {
  if (!jam.map || event.target.matches("textarea, input:not([type=range]), select") || event.altKey || document.querySelector("dialog[open]")) return;
  const key = event.key.toLowerCase();
  if (event.ctrlKey || event.metaKey) {
    if (key === "z") go(event.shiftKey ? "redo" : "undo");
    else if (key === "y") go("redo");
    else return;
  } else if (key === " ") playPause();
  else if (key === "r") tell(record);
  else if (key === "b") hearBefore();
  else if (key === "x") hearReference();
  else if (key === "enter" && event.target.matches("button, summary") && event.target !== clicked) return;
  else if (!partKey(event.key === "Enter" ? "Enter" : key)) return;
  event.preventDefault();
});
// Space means play, also while a button has the focus.
addEventListener("keyup", (event) => { if (event.key === " " && jam.map && event.target.matches("button")) event.preventDefault(); });

addEventListener("dragover", (event) => event.preventDefault());
addEventListener("drop", (event) => {
  event.preventDefault();
  const file = event.dataTransfer.files[0];
  if (file && jam.track) tell(() => bring(event.target.closest?.("#reference") ? "reference" : "song", file));
});

route();
