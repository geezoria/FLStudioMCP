// A finished track to hold this one against: hear both in turns, see what differs, take it over.

import { h, main, plain, quiet, sentence, tell } from "/lib.js";
import { bring, pickSong } from "/desk.js";
import { act, attempt, jam, on, working } from "/store.js";

const box = document.getElementById("reference");
let drawn = "";

/** The track and the reference in turns, at the same place and equally loud. */
export function hearReference() {
  const { reference } = jam.state;
  if (!reference?.track) return;
  const against = jam.comparing?.reference ? jam.comparing : { reference: reference.id };
  tell(() => attempt(jam.trying?.reference ? null : against, against));
}

function hearFrom(part) {
  const there = { reference: jam.state.reference.id, first: part.start };
  tell(() => attempt(there, there));
}

/** The versions that led to this one. What was taken over in another branch isn't in it. */
function ancestry() {
  const { versions, at } = jam.state, found = new Set();
  for (let one = versions.find((each) => each.id === at); one && !found.has(one.id); one = versions.find((each) => each.id === one.after)) found.add(one.id);
  return found;
}

function draw() {
  if (!jam.map || !jam.state) { drawn = ""; return; }
  const one = jam.state.reference, heard = jam.trying?.reference ? jam.plays : null;
  const is = JSON.stringify([jam.track, jam.state.at, one, heard]);
  if (is === drawn) return;
  drawn = is;
  const choose = plain(one ? "Choose another" : "Choose a track", () => pickSong((file) => tell(() => bring("reference", file))));
  box.replaceChildren(h("div", { className: "title" }, h("h2", {}, "Hold it against a finished track"), choose),
    one ? card(one, heard) : h("p", { className: "hint" }, "Bring a track that sounds the way yours should. You hear both in turns, equally loud, and see what yours does differently."));
}

function card(one, heard) {
  const { track } = one, busy = one.is === "working", old = one.version !== undefined && one.version !== jam.state.at;
  const facts = track && [`${Math.round(track.bpm)} BPM`, `${track.bars} bars`, `${track.lufs} LUFS`, one.lufs === undefined ? null : `yours ${one.lufs} LUFS`].filter(Boolean).join(", ");
  return h("article", { className: "song" },
    h("div", { className: "name" }, h("b", {}, one.name), h("small", {}, facts), quiet("Remove", () => tell(() => act("compare", { forget: true })))),
    track ? h("div", { className: "parts", role: "group", "aria-label": `Parts of ${one.name}` }, track.parts.map((part) => piece(part, heard))) : null,
    track ? h("p", { className: "hint" }, "Click a part to hear it. X changes between it and your track.") : null,
    one.is === "failed" ? h("p", { className: "bad" }, `That didn't work: ${one.why}`) : null,
    one.advice ? differences(one.advice, busy) : null,
    h("div", { className: "tools" },
      busy ? h("p", { role: "status" }, `${sentence(one.stage ?? "getting ready")}…`)
        : one.is === "failed" ? plain("Try again", again) : (old ? main : quiet)("Compare again", again),
      old && !busy ? h("p", { className: "hint" }, "Your track has changed since.") : null));
}

const again = () => tell(() => act("compare"));

function piece(part, heard) {
  const [, name, number = ""] = part.name.match(/^(.*?)(?: (\d\w*))?$/);
  const on = Boolean(heard?.some((run) => run.first < part.start + part.bars && part.start < run.first + run.bars));
  const el = h("button", { type: "button", className: `head ${part.kind}${on ? " on" : ""}`, title: `${part.name}, ${part.bars} bars`, "aria-pressed": String(on), onclick: () => hearFrom(part) }, h("small", {}, name), h("b", {}, number));
  el.style.flexGrow = part.bars;
  return el;
}

function differences(advice, busy) {
  if (!advice.length) return h("p", {}, "Nothing stands out: levels, drums and space are close to it.");
  const line = ancestry(), done = (item) => line.has(item.taken), open = advice.filter((item) => item.can && !done(item));
  const follow = (said) => () => tell(() => working(() => act("follow", said)));
  return [
    h("ul", { className: "advice" }, advice.map((item, i) => h("li", { className: done(item) ? "done" : "" },
      h("div", {}, h("b", {}, sentence(item.do)), h("p", { className: "hint" }, sentence(item.why))),
      done(item) ? h("span", {}, "Done") : item.can ? plain("Apply", follow({ which: [i] }), { disabled: busy }) : null))),
    open.length > 1 ? h("div", { className: "tools" }, plain(`Apply all ${open.length}`, follow({}), { disabled: busy })) : null,
  ];
}

on("state map chosen heard", draw);
