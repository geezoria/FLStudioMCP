// The files that go out: make them, watch them being made, see what they measured.

import { api, h, main, plain, quiet, tell } from "/lib.js";
import { act, jam, on } from "/store.js";

const box = h("dialog", { className: "sheet", "aria-labelledby": "out" });
document.body.append(box);
const readArtist = () => { try { return localStorage.getItem("jam.artist") ?? ""; } catch { return ""; } };
const saveArtist = (value) => { try { localStorage.setItem("jam.artist", value); } catch {} };
const said = { artist: readArtist(), stems: true };
let starting = false;

export function openRelease() {
  draw();
  box.showModal();
}

export function closeRelease() {
  if (box.open) box.close();
}

function draw() {
  if (!jam.state) return;
  const found = jam.state.release ?? {};
  const busy = starting || found.is === "working";
  const old = found.is === "ready" && found.version !== jam.state.at;
  const start = () => {
    if (starting) return;
    starting = true;
    draw();
    tell(async () => {
      try { await act("release", said); } finally { starting = false; if (box.open) draw(); }
    });
  };
  box.replaceChildren(h("div", {},
    h("div", { className: "title" }, h("h2", { id: "out" }, "Finish the track"), quiet("Close", () => box.close())),
    h("p", { className: "hint" }, "Makes a loud master for clubs, a less pressed one for streaming, an MP3 to send around, an instrumental if there are voices, and stems. Every file is measured. FL Studio does the mix if it is closed. About three minutes with FL, two without."),
    h("div", { className: "tools" },
      h("label", {}, "Artist", h("input", { type: "text", maxLength: 80, value: said.artist, placeholder: "optional", oninput: (event) => { said.artist = event.target.value; saveArtist(said.artist); } })),
      h("label", { className: "tick" }, h("input", { type: "checkbox", checked: said.stems, onchange: (event) => (said.stems = event.target.checked) }), "Stems")),
    h("div", { className: "tools" },
      main(busy ? "Working…" : found.is === "ready" ? "Make them again" : "Make the files", start, { disabled: busy }),
      busy ? h("p", { role: "status" }, `${found.stage ?? "getting ready"}…`) : null),
    found.is === "failed" ? h("p", { className: "bad" }, `That didn't work: ${found.why}`) : null,
    found.is === "ready" ? [
      old ? h("p", { className: "hint" }, "The track has changed since these were made.") : null,
      found.note ? h("p", { className: "hint" }, found.note) : null,
      h("ul", { className: "files" }, (found.files ?? []).map(file)),
      h("div", { className: "tools" }, plain("Show in folder", () => tell(() => api("show", { track: jam.track })))),
    ] : null));
}

function file({ path, what, facts, wrong }) {
  const issues = wrong ?? [];
  const loud = facts?.integrated_lufs === undefined ? null : `${facts.integrated_lufs} LUFS, true peak ${facts.true_peak_dbtp} dB`;
  return h("li", { className: issues.length ? "bad" : "" },
    h("b", {}, path.split(/[\\/]/).pop()), h("small", {}, ` ${what}`),
    loud ? h("p", { className: "hint" }, loud) : null,
    issues.map((text) => h("p", { className: "bad" }, `Check this: ${text}`)));
}

on("state map", () => { if (box.open) draw(); });
