// The selected part: mute it, level it, hear other takes of it, and what the track is written from.

import { choice, h, listed, main, plain, quiet, select, sentence, tell } from "/lib.js";
import { act, attempt, cellsOf, choose, jam, kindOf, listen, on, target, where, working } from "/store.js";
import { hum } from "/desk.js";

const box = document.getElementById("part");
const HUM = { drums: "drums", sub: "bass", growl: "growl", vocal: "voice", music: "melody", lead: "melody", fx: "growl" };
const ABOUT = {
  drums: "kick, snare and hats", sub: "the low riff", growl: "the bass that barks back", vocal: "shouts and words",
  music: "pads and chords", lead: "the tune", fx: "risers, hits and noise",
};
const DROPS = [["none", "Leave it out"], ["answer", "Basses answer with it"], ["riff", "The sub plays its rhythm"]];
const DRUMS = ["kick", "snare", "hats"].map((name) => [name, name]);
const STEP_DB = 2;
let drum = "snare"; // Which of them "Find the sound" is about.

function part() {
  const { layer } = jam;
  const kinds = [...new Set(jam.sections.map(kindOf))];
  const scopes = [["here", listed(jam.sections)], ["kind", `Every ${kinds.join(" and ").toLowerCase()}`], ["all", "Whole track"]];
  const scope = choice("Where a change goes", scopes, jam.scope, (value) => choose({ scope: value }));
  if (!layer) {
    return [h("h2", {}, listed(jam.sections)), h("p", { className: "hint" }, "Click a cell in the map to work on one layer, or say below what this part needs."), scope, layers(),
      h("div", { className: "tools" }, plain("Three other ways through", others, { title: "Another second drop, other fills and other answers of the bass (O)" })),
      offers("form")];
  }
  const cells = cellsOf(layer), off = cells.some((cell) => cell.off), plays = cells.some((cell) => cell.hits.length);
  const louder = (db) => () => tell(() => act("louder", { layer, db, sections: target() }));
  return [
    h("h2", { className: layer }, layer, h("small", {}, ABOUT[layer])),
    scope,
    h("div", { className: "tools" },
      plain(off ? "Bring back" : "Mute", () => tell(() => act("switch", { layer, on: off, sections: target() })), { disabled: !off && !plays, title: "M" }),
      plain("Quieter", louder(-STEP_DB), { disabled: !plays, title: `${STEP_DB} dB down` }),
      plain("Louder", louder(STEP_DB), { disabled: !plays, title: `${STEP_DB} dB up` })),
    h("div", { className: "tools" },
      plain("Three other takes", others, { disabled: !plays, title: "What it plays, played differently (O)" }),
      plain(layer === "vocal" ? "Sing it" : "Hum it", () => hum(HUM[layer]), { title: "Record how it should go" })),
    layer === "vocal" ? null : h("div", { className: "tools" },
      plain("Find the sound", find, { disabled: !plays, title: "The same notes on other sounds, closer with every round (F)" }),
      layer === "drums" ? select("Which drum", DRUMS, drum, (value) => (drum = value)) : null),
    !plays && !off ? h("p", { className: "hint" }, layer === "lead" && !jam.map.theme.melody ? "There is no tune yet. Hum one, or take one from a song." : `The ${layer} rests in ${where()}.`) : null,
    offers(layer),
  ];
}

let offering = false;
const once = (work) => () => {
  if (offering) return;
  offering = true;
  tell(async () => {
    try { await working(work); } finally { offering = false; }
  });
};

const others = once(async () => {
  const one = await act("others", { layer: jam.layer ?? "form", sections: target() });
  await attempt({ offer: one.id, i: 0 }, one.id);
});

const find = once(async () => {
  const one = await act("hunt", { layer: jam.layer, sections: target(), part: jam.layer === "drums" ? drum : null });
  await attempt({ offer: one.id, i: 0 }, one.id);
});

/** The next round of a search: nearer to option `i` (-1: to how it is now), or others like these (null). */
const closer = (one, i) => once(async () => {
  const next = await act("closer", { offer: one.id, i });
  // The one liked comes along as the first; what is new is after it.
  await attempt({ offer: next.id, i: next.options.length > 1 && Object.keys(next.search.center).length ? 1 : 0 }, next.id);
});

function layers() {
  const cells = jam.map.layers.map((one) => [one.name, cellsOf(one.name)]).filter(([, found]) => found.some((cell) => cell.off || cell.hits.length));
  return h("div", { className: "layers" }, cells.map(([name, found]) => {
    const off = found.every((cell) => cell.off || !cell.hits.length);
    return h("button", { type: "button", className: name, "aria-pressed": String(!off), title: off ? `Bring the ${name} back` : `Mute the ${name}`, onclick: () => tell(() => act("switch", { layer: name, on: off, sections: target() })) }, name);
  }));
}

/** The takes of an offer, to be compared by ear at the same place and the same level. */
export function offerCard(one) {
  const letter = (i) => String.fromCharCode(65 + i);
  if (one.picked !== null) return h("p", { className: "hint" }, one.picked < 0 ? "Kept what there was." : `Took ${letter(one.picked)}: ${one.options[one.picked]}.`);
  const mine = jam.trying?.offer === one.id ? jam.trying.i : null;
  const now = jam.comparing === one.id && !jam.trying;
  const hear = (i) => () => tell(() => attempt(i === null ? null : { offer: one.id, i }, one.id));
  const { search } = one, like = mine === null ? "how it is" : letter(mine);
  return h("div", { className: "offer" },
    search ? h("h3", {}, `Sound of the ${search.part ?? one.layer}`, h("small", {}, `round ${search.round}`)) : null,
    h("div", { className: "choice", role: "group", "aria-label": "Takes to compare" },
      h("button", { type: "button", "aria-pressed": String(now), onclick: hear(null), title: "0" }, "Now"),
      one.options.map((name, i) => h("button", { type: "button", "aria-pressed": String(mine === i), onclick: hear(i), title: `${i + 1}` }, letter(i)))),
    h("p", {}, mine === null ? (now ? "How it is now" : "Play each one. They switch without a gap and are equally loud.") : sentence(one.options[mine])),
    search ? h("div", { className: "tools" },
      plain(`More like ${like}`, closer(one, mine ?? -1), { disabled: mine === null && !now, title: "Closer to this one (C)" }),
      plain("Others", closer(one, null), { title: "Others, just as far away" })) : null,
    h("div", { className: "tools" },
      main(mine === null ? "Take it" : `Take ${letter(mine)}`, () => tell(() => act("pick", { offer: one.id, i: mine })), { disabled: mine === null, title: "Enter" }),
      quiet("None of these", () => tell(async () => { await act("pick", { offer: one.id, i: null }); if (jam.trying?.offer === one.id || jam.comparing === one.id) { jam.trying = jam.comparing = null; await listen(); } }))));
}

const openOffer = () => jam.state.offers.findLast((one) => one.picked === null && (one.id === (jam.trying?.offer ?? jam.comparing) || (one.by === "you" && one.layer === (jam.layer ?? "form"))));

function offers(layer) {
  const one = jam.state.offers.findLast((each) => each.layer === layer && each.by === "you" && each.picked === null);
  return one ? offerCard(one) : null;
}

function origin() {
  const { theme, leads } = jam.map;
  const parts = ["voice", "melody", "chords", "bass", "drums", "growl"].filter((name) => theme[name]);
  if (!parts.length) return h("div", { className: "origin" }, h("h3", {}, "Written from"), h("p", { className: "hint" }, "Nothing of yours yet. Hum a tune or bring a song, and the track is written around it."));
  const tune = (what, value) => tell(() => act("tune", { what, value }));
  return h("div", { className: "origin" }, h("h3", {}, "Written from"),
    h("div", { className: "chips" }, parts.map((name) => h("span", {}, `your ${name}`, quiet("×", () => tune(name), { "aria-label": `Write the track without your ${name}` })))),
    theme.melody ? h("label", {}, "The tune is played by", select("Sound of the tune", [...(theme.sound ? [] : [["", "a sound of its own"]]), ...leads.map((name) => [name, name.replaceAll("_", " ")])], theme.sound ?? "", (value) => tune("sound", value))) : null,
    theme.melody ? h("label", {}, "In the drops", select("The tune in the drops", DROPS, theme.drop, (value) => tune("drop", value))) : null);
}

function draw() {
  if (!jam.map || !jam.state) return;
  box.replaceChildren(...[part(), origin()].flat().filter(Boolean));
}

on("map state chosen", draw);

/** The keys that work on the selected part. Returns whether `key` was one of them. */
export function partKey(key) {
  const one = openOffer();
  if (one && /^[0-9]$/.test(key) && +key <= one.options.length) tell(() => attempt(+key ? { offer: one.id, i: key - 1 } : null, one.id));
  else if (one && key === "Enter" && jam.trying?.offer === one.id) tell(() => act("pick", { offer: one.id, i: jam.trying.i }));
  else if (one?.search && key === "c" && jam.comparing === one.id) closer(one, jam.trying ? jam.trying.i : -1)();
  else if (jam.layer && key === "m") box.querySelector(".tools button")?.click();
  else if (key === "o") others();
  else if (jam.layer && jam.layer !== "vocal" && key === "f") find();
  else return false;
  return true;
}

export const about = () => (jam.layer ? `${jam.layer} in ${where()}` : where());
