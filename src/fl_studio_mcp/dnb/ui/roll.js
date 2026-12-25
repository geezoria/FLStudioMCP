// The notes of a take on a small piano roll: drag to move, pull the end to stretch, double-click to add or delete.

import { drumPing, ping } from "/sound.js";

const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const noteName = (midi) => NAMES[midi % 12] + (Math.floor(midi / 12) - 1);
const DRUMS = [["top_long", "Open hat"], ["top", "Hat"], ["snare", "Snare"], ["kick", "Kick"]];
const SVG = "http://www.w3.org/2000/svg";
const ROW = 14, LEFT = 58, TOP = 18;

/** Draw `take` into `box`; `changed(part)` gets the new notes, hits or sung lines after every edit. */
export function roll(box, take, changed) {
  const drums = take.kind === "drums", voice = take.kind === "voice", growl = take.kind === "growl" || voice;
  const part = drums ? "hits" : growl ? "parts" : "notes";
  // A line that is sung may begin in the bar before.
  const items = (voice ? take.voice.lines ?? [] : take[part] ?? []).map((item) => ({ ...item, step: item.step ?? item.at }));
  const size = take.bars * 16, before = items.some((item) => item.step < 0) ? 16 : 0;
  const names = drums ? DRUMS.map(([, name]) => name) : growl ? ["The voice"] : null;
  const pitches = names || !items.length ? [60] : items.map((item) => item.midi);
  const [low, high] = [Math.max(0, Math.min(...pitches) - 3), Math.min(127, Math.max(...pitches) + 3)];
  const rows = names?.length ?? high - low + 1;
  const width = Math.max(560, box.clientWidth || 560);
  const step = (width - LEFT - 8) / (size + before);
  const rowOf = (item) => (growl ? 0 : drums ? Math.max(0, DRUMS.findIndex(([name]) => name === item.drum.replace("kick2", "kick"))) : high - item.midi);
  const x = (s) => LEFT + (s + before) * step;
  const y = (row) => TOP + row * ROW;
  const make = (name, attrs, parent) => {
    const el = document.createElementNS(SVG, name);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    parent?.append(el);
    return el;
  };
  const svg = make("svg", { class: "roll", viewBox: `0 0 ${width} ${TOP + rows * ROW + 4}`, tabindex: 0, role: "application", "aria-label": "Notes of the take" });
  for (let row = 0; row < rows; row++) {
    const midi = high - row;
    const black = !names && [1, 3, 6, 8, 10].includes(midi % 12);
    make("rect", { x: LEFT, y: y(row), width: width - LEFT - 8, height: ROW - 1, class: black ? "row black" : "row" }, svg);
    if (names || midi % 12 === 0 || row === 0 || row === rows - 1) make("text", { x: LEFT - 6, y: y(row) + 10, class: "key" }, svg).textContent = names ? names[row] : noteName(midi);
  }
  for (let s = -before; s <= size; s += take.bars > 8 ? 4 : 2) make("line", { x1: x(s), x2: x(s), y1: TOP, y2: y(rows), class: s % 16 === 0 ? "bar" : s % 4 === 0 ? "beat" : "half" }, svg);
  for (let bar = 0; bar < take.bars; bar++) make("text", { x: x(bar * 16) + 4, y: 12, class: "count" }, svg).textContent = bar + 1;
  (take.chords ?? []).forEach((name, i, all) => (make("text", { x: x((i * size) / all.length) + 18, y: 12, class: "chord" }, svg).textContent = name));

  const layer = make("g", {}, svg);
  let chosen = null;
  const draw = () => {
    layer.replaceChildren();
    for (const item of items) {
      const el = make("rect", {
        x: x(item.step) + 0.5, y: y(rowOf(item)) + 1, width: Math.max(4, (drums ? 1 : item.length) * step - 1.5), height: ROW - 3, rx: 2,
        class: `note${(item.sure ?? 1) < 0.5 ? " unsure" : ""}${item === chosen ? " chosen" : ""}`,
      }, layer);
      make("title", {}, el).textContent = `${names ? names[rowOf(item)] : noteName(item.midi)}${(item.sure ?? 1) < 0.5 ? " - not sure about this one" : ""}`;
      el.item = item;
    }
  };
  const save = () => {
    items.sort((a, b) => a.step - b.step);
    changed(voice ? { voice: { ...take.voice, lines: items.map(({ step, ...line }) => ({ ...line, at: step })) } } : { [part]: items });
  };
  const at = (event) => {
    const frame = svg.getBoundingClientRect();
    const scale = width / (frame.width || 1);
    return { s: ((event.clientX - frame.left) * scale - LEFT) / step - before, row: Math.floor(((event.clientY - frame.top) * scale - TOP) / ROW) };
  };
  const heard = (item) => { if (drums) drumPing(item.drum); else if (!growl) ping(item.midi); };
  const put = (item, row) => { if (growl) return; if (drums) item.drum = DRUMS[row][0]; else item.midi = high - row; };
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  // The last line of a voice may ring on into the bar after the take.
  const maxStep = (item) => (voice ? Math.max(-before, Math.min(size - 1, Math.floor(size + 16 - Math.max(item.length, item.warp?.at(-1)?.[0] ?? 0)))) : size - 1);

  svg.addEventListener("pointerdown", (event) => {
    const item = event.target.item;
    chosen = item ?? null;
    draw();
    if (!item) return;
    const from = at(event), was = { ...item, row: rowOf(item) };
    const pull = !drums && !voice && from.s > item.step + item.length - Math.min(0.8, item.length / 3);
    let moved = false;
    svg.setPointerCapture(event.pointerId);
    const move = (e) => {
      const to = at(e);
      const ds = Math.round(to.s - from.s), row = clamp(was.row + to.row - from.row, 0, rows - 1);
      const prev = [item.step, item.length, rowOf(item)].join();
      if (pull) item.length = clamp(was.length + ds, 1, size - item.step);
      else { item.step = clamp(was.step + ds, -before, maxStep(item)); if (row !== rowOf(item)) { put(item, row); heard(item); } }
      if ([item.step, item.length, rowOf(item)].join() !== prev) { moved = true; item.sure = 1; draw(); }
    };
    const up = () => {
      svg.removeEventListener("pointermove", move);
      svg.removeEventListener("pointerup", up);
      svg.removeEventListener("pointercancel", up);
      if (moved) save();
    };
    svg.addEventListener("pointermove", move);
    svg.addEventListener("pointerup", up);
    svg.addEventListener("pointercancel", up);
  });
  svg.addEventListener("dblclick", (event) => {
    const item = event.target.item, { s, row } = at(event);
    if (item) items.splice(items.indexOf(item), 1);
    else if (!growl && s >= 0 && s < size && row >= 0 && row < rows) {
      const fresh = { step: Math.floor(s), length: 2, sure: 1 };
      put(fresh, row);
      items.push(fresh);
      heard(fresh);
    } else return;
    chosen = null;
    draw();
    save();
  });
  svg.addEventListener("keydown", (event) => {
    if (!chosen) {
      if ((event.key === "ArrowRight" || event.key === "ArrowLeft") && items.length) {
        chosen = items[0];
        event.preventDefault();
        event.stopPropagation();
        draw();
      }
      return;
    }
    const moves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (event.key === "Delete" || event.key === "Backspace") { items.splice(items.indexOf(chosen), 1); chosen = null; }
    else if (moves) {
      chosen.step = clamp(chosen.step + moves[0], -before, maxStep(chosen));
      const nextRow = clamp(rowOf(chosen) + moves[1], 0, rows - 1);
      if (nextRow !== rowOf(chosen)) { put(chosen, nextRow); heard(chosen); }
      chosen.sure = 1;
    } else return;
    event.preventDefault();
    event.stopPropagation();
    draw();
    save();
  });
  draw();
  box.replaceChildren(svg);
}
