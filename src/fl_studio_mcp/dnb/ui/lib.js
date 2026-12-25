// Small things every part of the page uses.

const token = document.querySelector("meta[name=token]").content;

/** An element with properties, `on...` listeners, attributes and children. */
export function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key in el) el[key] = value;
    else if (value !== false && value != null) el.setAttribute(key, value === true ? "" : value);
  }
  el.append(...kids.flat(Infinity).filter((kid) => kid != null && kid !== false));
  return el;
}

const SVG = "http://www.w3.org/2000/svg";
export function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value);
  }
  el.append(...kids.filter((kid) => kid != null));
  return el;
}

const button = (className) => (label, onclick, props = {}) => h("button", { type: "button", className, onclick, ...props }, label);
export const plain = button("");
export const main = button("main");
export const quiet = button("quiet");

/** A row of choices of which one holds. `options`: `[value, label, title]`. */
export function choice(label, options, value, onpick) {
  return h("div", { className: "choice", role: "group", "aria-label": label }, options.map(([key, text, title]) =>
    h("button", { type: "button", "aria-pressed": String(key === value), title: title ?? "", onclick: () => onpick(key) }, text)));
}

export function select(label, options, value, onpick) {
  return h("select", { "aria-label": label, onchange: (event) => onpick(event.target.value) },
    options.map(([key, text]) => h("option", { value: key, selected: key === value }, text)));
}

export class Lost extends Error {}

/** Ask the server: a GET, or a POST when there is something to say or to send. Throws what it complains about. */
export async function api(verb, said, { query = {}, body = null, raw = false, signal } = {}) {
  const asked = Object.fromEntries(Object.entries(query).filter(([, value]) => value != null));
  const send = body ?? (said === undefined ? null : JSON.stringify(said));
  const headers = { "X-FLMCP-Token": token, ...(body === null && send !== null ? { "Content-Type": "application/json" } : {}) };
  let answer;
  try {
    answer = await fetch(`/api/${verb}?${new URLSearchParams(asked)}`, { method: send === null ? "GET" : "POST", body: send, signal, headers });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Lost("The server is gone");
  }
  // Another server took over with a token of its own: its page knows it.
  if (answer.status === 403) {
    location.reload();
    throw new Lost("Reloading…");
  }
  if (raw && answer.ok) return answer.arrayBuffer();
  let found;
  try {
    found = await answer.json();
  } catch {
    throw new Error(answer.statusText || `Request failed (${answer.status})`);
  }
  if (!found.ok) throw new Error(found.error || `Request failed (${answer.status})`);
  return found;
}

let hide;
export function toast(text, bad = false) {
  const el = document.getElementById("toast");
  el.textContent = text;
  el.className = bad ? "shown bad" : "shown";
  clearTimeout(hide);
  hide = setTimeout(() => (el.className = ""), bad ? 9000 : 4000);
}

/** Run what a click started and tell when it fails. */
export async function tell(work) {
  try {
    return await work();
  } catch (error) {
    if (!(error instanceof Lost) && error.name !== "AbortError") toast(sentence(error.message), true);
  }
}

const ROOTS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
export const KEYS = ["minor", "major"].flatMap((mode) => ROOTS.map((root) => `${root} ${mode}`));
/** "Bb minor" as "A# minor", the way `KEYS` has it. */
export const sharp = (key) => key.replace(/^([A-G])b/, (_, root) => ROOTS[(ROOTS.indexOf(root) + 11) % 12]);
/** Keys with the same notes, such as C major and A minor, give the same number. */
export const notesOf = (key) => { const [root, mode] = sharp(key).split(" "); return (ROOTS.indexOf(root) + (mode === "major" ? 9 : 0)) % 12; };

export const sentence = (text) => (text ? text[0].toUpperCase() + text.slice(1) : "");
export const listed = (names) => (names.length > 3 ? `${names.slice(0, 2).join(", ")} and ${names.length - 2} more` : names.join(", "));

export function ago(at, now) {
  const minutes = Math.round((now - at) / 60);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  return minutes < 60 * 24 ? `${Math.round(minutes / 60)} h ago` : new Date(at * 1000).toLocaleDateString();
}
