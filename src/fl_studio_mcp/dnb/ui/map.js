// The arrangement: layers down, sections across. A click on it chooses what is heard and changed.

import { h, s } from "/lib.js";
import { barNow, choose, jam, on, player } from "/store.js";

const HEIGHTS = { drums: 46, sub: 34, growl: 34, vocal: 26, music: 30, lead: 30, fx: 24 };
const box = document.getElementById("map");
const line = h("div", { className: "playhead", hidden: true });
let heads = [], rows = [], cells = [], raf = 0;

/** What a layer plays in a section, as one path in a box of 16ths by 100. */
function drawn(layer, cell, bars) {
  const flat = layer === "drums" ? 16 : 14;
  const path = cell.hits.map(([step, length, height]) => {
    const wide = layer === "drums" ? 1.2 : Math.max(1.2, length - 0.4);
    return `M${step} ${((1 - height) * (100 - flat)).toFixed(1)}h${wide.toFixed(1)}v${flat}h-${wide.toFixed(1)}z`;
  }).join("");
  return s("svg", { viewBox: `0 0 ${bars * 16} 100`, preserveAspectRatio: "none", "aria-hidden": "true" }, s("path", { d: path }));
}

function build() {
  const { sections, layers } = jam.map;
  const grid = h("div", { className: "grid", role: "group", "aria-label": "Layers and sections of the track", onkeydown: move });
  grid.style.gridTemplateColumns = `76px ${sections.map((one) => `minmax(${Math.max(42, one.bars * 5)}px, ${one.bars}fr)`).join(" ")}`;
  const pick = (layer, name) => (event) => {
    if (!event.shiftKey) return choose({ layer, sections: [name] });
    const names = sections.map((one) => one.name);
    const ends = [names.indexOf(name), ...jam.sections.map((one) => names.indexOf(one))];
    choose({ layer: layer ?? jam.layer, sections: names.slice(Math.min(...ends), Math.max(...ends) + 1) });
  };
  heads = sections.map((one) => h("button", {
    type: "button", className: `head ${one.name.split(" ")[0].toLowerCase()}`, "aria-pressed": "false", onclick: pick(null, one.name), title: `${one.name}, ${one.bars} bars. Shift-click to loop several sections.`,
  }, h("small", {}, one.name.split(" ")[0]), h("b", {}, one.name.split(" ")[1] ?? "")));
  grid.append(h("div", { className: "corner" }), ...heads);
  rows = [];
  cells = [];
  for (const layer of layers) {
    const rowBtn = h("button", { type: "button", className: `row ${layer.name}`, "aria-pressed": "false", onclick: () => choose({ layer: layer.name }), title: `Work on ${layer.name}` },
      layer.name, layer.db ? h("small", {}, `${layer.db > 0 ? "+" : ""}${Math.round(layer.db * 10) / 10}`) : null);
    rowBtn.layerName = layer.name;
    rows.push(rowBtn);
    grid.append(rowBtn);
    layer.cells.forEach((cell, i) => {
      const { name, bars } = sections[i];
      const is = cell.off ? "muted" : cell.hits.length ? "plays" : "silent";
      const el = h("button", { type: "button", className: `cell ${layer.name} ${is}`, tabIndex: -1, "aria-pressed": "false", "aria-label": `${layer.name} in ${name}, ${is}`, onclick: pick(layer.name, name) }, drawn(layer.name, cell, bars));
      el.style.height = `${HEIGHTS[layer.name]}px`;
      if (cell.level[0] || cell.level[1]) el.append(h("i", {}, levelText(cell.level)));
      el.spot = { layer: layer.name, section: name };
      cells.push(el);
      grid.append(el);
    });
  }
  box.replaceChildren(h("div", { className: "scroll" }, grid, line));
  mark();
}

const levelText = ([from, to]) => (from === to ? `${from > 0 ? "+" : ""}${Math.round(from * 10) / 10}` : to > from ? "rises" : "falls");

function mark() {
  if (!jam.map) return;
  heads.forEach((el, i) => {
    const on = jam.sections.includes(jam.map.sections[i].name);
    el.classList.toggle("on", on);
    el.setAttribute("aria-pressed", String(on));
  });
  rows.forEach((el) => el.setAttribute("aria-pressed", String(el.layerName === jam.layer)));
  let stop = null;
  for (const el of cells) {
    const inside = jam.sections.includes(el.spot.section);
    const chosen = inside && el.spot.layer === jam.layer;
    el.classList.toggle("on", chosen);
    el.classList.toggle("in", inside);
    el.setAttribute("aria-pressed", String(chosen));
    el.tabIndex = -1;
    if (chosen) stop ??= el;
  }
  // One stop for the Tab key; the arrows go on from there.
  if (stop ?? cells[0]) (stop ?? cells[0]).tabIndex = 0;
}

function move(event) {
  const at = cells.indexOf(event.target), wide = heads.length;
  const by = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -wide, ArrowDown: wide }[event.key];
  if (at < 0 || !by || !cells[at + by]) return;
  event.preventDefault();
  cells[at + by].focus();
  cells[at + by].click();
}

function follow() {
  raf = 0;
  const bar = jam.map && player.playing ? barNow() : null;
  line.hidden = bar === null;
  if (bar !== null) {
    const i = jam.map.sections.findIndex((one) => bar < one.start + one.bars);
    const head = heads[i], section = jam.map.sections[i];
    if (head) line.style.transform = `translateX(${head.offsetLeft + ((bar - section.start) / section.bars) * head.offsetWidth}px)`;
    raf = requestAnimationFrame(follow);
  }
}

on("map", build);
on("chosen", mark);
player.addEventListener("change", () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(follow); });
