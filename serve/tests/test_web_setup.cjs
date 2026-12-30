"use strict";
/* The setup's page: what serve/setup.py's view() says is drawn over a small DOM, and what is chosen when it opens. */
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");

const src = fs.readFileSync(path.join(__dirname, "../web/setup.js"), "utf8");
const settle = () => new Promise(r => setImmediate(r));

function node(tag) {
  const listeners = {}, n = {
    tag, children: [], style: {}, textContent: "", className: "", hidden: false,
    append(...xs) { this.children.push(...xs); },
    replaceChildren(...xs) { this.children = xs; },
    addEventListener(name, fn) { listeners[name] = fn; },
    querySelector: () => null,
    get firstChild() { return this.children[0]; },
  };
  return n;
}
const all = (n, out = []) => { if (n && n.children) { out.push(n); n.children.forEach(c => all(c, out)); } return out; };
const shown = (n, out = []) => { if (n && n.children && !n.hidden) { out.push(n); n.children.forEach(c => shown(c, out)); } return out; };
const words = n => typeof n === "string" ? n : n.textContent + n.children.map(words).join("");

async function open(view) {
  const ids = {}, get = id => ids[id] ||= node("div");
  const ctx = {
    document: { querySelector: () => ({ content: "token" }), querySelectorAll: () => [], getElementById: get, createElement: node },
    fetch: async () => ({ ok: true, json: async () => view }), location: { replace() {} }, setTimeout: () => 0, clearTimeout() {}, console,
  };
  vm.runInNewContext(src, ctx);
  await settle(); await settle();
  return get("step");
}

const size = (id, more = {}) => ({ id, title: "UD-IQ4_XS by a", fit: "good", takes: "5.3 GB VRAM, 19 GB RAM", verdict: "Fits", note: "", size: "19 GB to download",
  download_text: "Downloads 19 GB", recommended: false, ask: "", installed: false, ...more });
const model = (id, more = {}) => ({ id, name: id, title: "UD-IQ4_XS by a", about: "", page: "https://huggingface.co/a/b", licence_text: "Licence: mit", fit: "good",
  takes: "5.3 GB VRAM, 19 GB RAM", verdict: "Fits", note: "", size: `${id}/1`, sizes: [size(`${id}/1`)], installed: false, ...more });
const view = (models, more = {}) => ({ state: "choose", step: "choose", error: null, heading: "Which model?", stages: [], notes: [], pc: { lines: [] }, basis: "",
  link: { title: "Another model", text: "A link", button: "Look at it" }, found: null, leftovers: [],
  names: { here: "On this PC", poor: "Not recommended on this PC", not_here: "Does not fit this PC" }, models, ...more });
const chosen = step => all(step).filter(n => n.type === "radio" && n.name === "model" && n.checked).map(n => n.value);
const buttons = step => shown(step).filter(n => n.tag === "button").map(n => n.textContent);

(async () => {
  // the first model is chosen and its button shows, with the heading of the models that are advised against and without it
  const poor = model("muse", { fit: "poor", verdict: "Very slow here", sizes: [size("muse/1", { fit: "poor", ask: "It writes very slowly." })] });
  for (const models of [[model("qwen4"), model("nemo")], [model("qwen4"), model("nemo"), poor]]) {
    const step = await open(view(models));
    assert.deepEqual(chosen(step), ["qwen4"], `${models.length} models`);
    assert.deepEqual(buttons(step), ["Set this model up"]);
  }
  // what a link has brought is chosen in place of the first
  assert.deepEqual(chosen(await open(view([model("qwen4"), poor, model("a/b")], { found: "a/b" }))), ["a/b"]);
  // what a size owes stands in the colour of a warning, only "Fits" in that of a good fit
  const noted = await open(view([model("qwen36", { note: "Clearly less accurate" })]));
  const spans = name => all(noted).filter(n => n.className === name).map(n => n.textContent);
  assert.deepEqual([...new Set(spans("fits"))], ["Fits"]);
  assert.ok(spans("but").includes("Clearly less accurate"));
  assert.ok(words(noted).includes("19 GB RAM. Fits. Clearly less accurate"));
  // a full disk: the way to another one, above the models that have no room, and no radio button for them
  const full = await open(view([model("qwen4", { size: null, fit: "no", disk_short: true, why: "needs 38 GB of disk, 12 GB are free", sizes: [size("qwen4/1", { fit: "no" })] })],
    { other_disk: "Another disk can take the models", names: { here: "", poor: "", no_room: "Not enough free disk", not_here: "Does not fit this PC" } }));
  assert.match(words(full), /Another disk can take the models.*Not enough free disk.*needs 38 GB of disk, 12 GB are free/);
  assert.ok(!words(full).includes("Does not fit this PC"));
  assert.deepEqual(chosen(full), ["link"]);
  // the size of a radio button is not that of the field for a link, which stands in a list as well
  const css = fs.readFileSync(path.join(__dirname, "../web/setup.css"), "utf8");
  assert.ok(/\.choice input\[type=radio\] \{/.test(css) && !/\.choice input[ ,{]/.test(css));
  console.log("Web setup: passed");
})().catch(e => { console.error(e); process.exit(1); });
