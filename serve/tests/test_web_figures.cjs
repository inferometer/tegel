"use strict";
/* The figures of the Console: each is said of the request it belongs to, a missing one says why, a context is written one way, and a
   lookup is a peer card's only where there is one. topbar.js and the console's files run over a small DOM. */
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");

const web = f => fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8");
// the console's files are wrapped: their code runs at the top level here, so that the test reaches its functions (as in test_web_logs.cjs)
const unwrap = src => src.replace(/\r\n/g, "\n").replace(/^(?:\(globalThis\.BTViews|const BTConsole\w+ = )[^\n]*\n/m, "").replace(/\nreturn \{[^\n]*\n\}\)\(\);\s*$/, "\n").replace(/^const \{[^\n]*\} = BTConsole\w+;\n/gm, "");
const enCtx = { window: {} };
vm.runInNewContext(web("i18n-en.js"), enCtx);
const en = enCtx.window.BASALT_LOCALES.en;

const node = () => ({ children: [], dataset: {}, style: {}, textContent: "", innerHTML: "", title: "", hidden: false,
  classList: { toggle() {}, add() {}, remove() {}, contains: () => false }, addEventListener() {}, setAttribute() {}, removeAttribute() {}, hasAttribute: () => false,
  querySelector: () => null, querySelectorAll: () => [], append() {}, get lastElementChild() { return { title: "" }; }, get firstElementChild() { return { style: {} }; } });
const els = new Map(), get = sel => { if (!els.has(sel)) els.set(sel, node()); return els.get(sel); };
const ctx = vm.createContext({
  document: { querySelector: get, addEventListener() {}, createElement: node, hidden: false },
  sessionStorage: { getItem: () => null, setItem() {} }, location: { hash: "", host: "localhost" }, fetch: () => new Promise(() => {}),
  ResizeObserver: class { observe() {} }, matchMedia: () => ({ matches: true }), requestAnimationFrame() {}, setTimeout: () => 1, clearTimeout() {},
  performance: { now: () => 0 }, devicePixelRatio: 1, window: { addEventListener() {} }, console, TextDecoder, AbortController,
  BTI18N: {
    t: (key, params) => { assert.ok(key in en.strings, key); return en.strings[key].replace(/\{(\w+)\}/g, (m, k) => params && params[k] != null ? params[k] : m); },
    stateLabel: s => s, num: (v, d) => v.toLocaleString("en-US", { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }),
    date: String, tag: "en-US", lang: "en", onChange() {}, apply() {},
  },
});
vm.runInContext(["topbar.js", "lock.js", "console-kit.js", "console-panes.js", "app.js"].map(f => /^(?:console-|app)/.test(f) ? unwrap(web(f)) : web(f)).join("\n"), ctx);
const run = (code, input) => { ctx.input = input; return vm.runInContext(code, ctx); };

/* ---- the prefill figure and the line under it ---- */
const req = (id, more) => ({ id, time: 1, path: "/v1/chat/completions", prompt_tokens: 41, reused: 0, prompt_ms: 610, output_tokens: 45, decode_tok_s: 62, duration_s: 1, slot: 0, ...more });
const long = req("r_1", { prompt_tokens: 12000, reused: 2000, prompt_ms: 15552 }), few = req("r_2");
const hero = (reqs, live = { state: "idle" }) => {
  run("M = { conversation: {} }; drawHero(input.live, {}, input.reqs, {}, [], 1)", { live, reqs });
  return { rate: get("#pre-v").innerHTML || get("#pre-v").textContent, label: get("#pre-k").innerHTML, line: get("#pre-sub").textContent, tip: get("#pre-v").title };
};
const reset = () => els.clear();

let h = hero([]);
assert.deepEqual([h.rate, h.line], ["-", "shown when a prompt has 512 or more new tokens"]);
reset(); h = hero([few]);
assert.deepEqual([h.rate, h.line], ["-", "shown when a prompt has 512 or more new tokens"]);
assert.match(h.tip, /Last prompt 41 tok in 0\.61 s/);
reset(); h = hero([long]);                                          // the last request's own rate and prompt
assert.match(h.rate, /^643</); assert.match(h.label, /last request/);
assert.equal(h.line, "last prompt 12,000 tok in 15.55 s · 17% cached");
reset(); h = hero([few, long]);                                     // an earlier read: the line is that one's too, 10,000 / 15.55 = 643
assert.match(h.rate, /^643</); assert.match(h.label, /last read/);
assert.equal(h.line, "10,000 tok in 15.55 s");
reset(); h = hero([few, long], { state: "reading", prefill_tok_s_mean: 700 });
assert.match(h.rate, /^700</); assert.equal(h.line, "last prompt 41 tok in 0.61 s · 0% cached");

// the server prints a read rate from the same number of tokens on
const core = fs.readFileSync(path.join(__dirname, "../service_core.py"), "utf8");
assert.equal(run("MIN_READ"), +/^MIN_PP_RATE_TOKENS = (\d+)/m.exec(core)[1]);

/* ---- one way to write a context ---- */
for (const [n, text] of [[0, "0"], [900, "900"], [4096, "4K"], [18173, "17.7K"], [40960, "40K"], [131072, "128K"], [262144, "256K"], [1048575, "1M"], [1048576, "1M"], [1572864, "1.5M"]])
  assert.equal(run("ctxText(input)", n), text);
assert.deepEqual([8192, 32768, 41200, 131072].map(n => run("lim(input)", n)), ["8,192", "32K", "41.2k", "128K"]);
const slot = { id: 0, n_ctx: 131072, ctx_used: 18173, is_processing: false, state: "idle", hit: { vram: .72, peer: .013, cpu: .267, lookups_s: 120, peer_s: 4, ram_s: 30 } };
const slots = peers => { run("drawSlots([input.slot], [[]], [], 1, input.peers)", { slot, peers }); return get("#p-slots").innerHTML; };
assert.ok(slots(0).includes('<b>17.7K</b><span class="u"> / 128K · 14%</span>'), slots(0));
assert.ok(run("slotRows([input], [[]])", slot).includes('17.7K<span class="u">/128K</span>'));

/* ---- a peer card only where another card computes experts ---- */
assert.ok(slots(0).includes("<dt>PCIe</dt><dd>1.3%</dd>") && !slots(0).includes("Peer card"));
assert.ok(slots(1).includes("<dt>Peer card</dt><dd>1.3%</dd>"));
const gpus = [{ index: 0, bus: "00000000:0A:00.0" }, { index: 1, bus: "00000000:0B:00.0" }];
const peers = (cards, engine, more) => run("peerCards(input)", { hardware_static: { gpus: gpus.slice(0, cards) }, engine: { model: "m", ...engine }, ...more });
assert.equal(peers(1, { gpus: "0000:0a:00.0" }), 0);
assert.equal(peers(2, { gpus: "0000:0a:00.0" }), 0, "the other card is not the engine's");
assert.equal(peers(2, { gpus: "0000:0a:00.0,0000:0b:00.0", two_cards: "peer" }), 1);
assert.equal(peers(2, { gpus: "0000:0a:00.0,0000:0b:00.0", two_cards: "split:20/40" }), 0);
assert.equal(peers(2, {}, { replicas: [{ gpu: 0 }, { gpu: 1 }] }), 0);
assert.equal(run("peerCards(null)"), 0);

/* ---- the experts in RAM: a part of the bar when the engine says them, a dash when it does not ---- */
const GiB = 1024 ** 3, hw = experts => { run("drawHw(input, {}, {}, {})", { gpus: [], cpu: 1, ram_used: 30 * GiB, ram_total: 64 * GiB,
  ram_parts: { experts, other: 30 * GiB - (experts || 0), page_cache: GiB } }); return get("#p-hw").innerHTML; };
assert.ok(hw(17 * GiB).includes('title="Experts 17.0 GiB"') && !hw(17 * GiB).includes("Experts (RAM)"));
assert.ok(hw(null).includes("<dt>Experts (RAM)</dt><dd>-</dd>") && !/Experts [\d.-]+ GiB/.test(hw(null)) && hw(null).includes('title="Other 30.0 GiB"'));

/* ---- the model menu ends with the way to another model, About names this build and Basalt's ---- */
const menu = run("BTBar.modelMenu(input)", { models: [{ id: "m", status: { value: "loaded" } }], live: {} });
assert.ok(menu.includes("<code>bin/tegel setup --web</code>") && menu.indexOf("bin/tegel setup") > menu.indexOf('data-id="m"'), menu);
assert.equal(run("BTBar.modelMenu(input)", { models: [], live: {} }), "");
const on = os => { run("BTBar.update(input)", { hardware_static: { os }, models: [], live: {} });
  return run("BTBar.modelMenu(input)", { models: [{ id: "m", status: { value: "loaded" } }], live: {} }); };
assert.ok(on("windows").includes("<code>bin\\tegel.exe setup --web</code>") && on("linux").includes("<code>bin/tegel setup --web</code>"));
get("#about-dlg").showModal = () => {};
const about = build => { run("M = { build: input }; openAbout()", build); return [get("#about-build").textContent, get("#about-basalt").textContent]; };
assert.deepEqual(about({ version: "0.16.0", commit: "4503d9a78a" }), ["v0.16.0 (4503d9a78a)", "Based on Basalt 0.10.0"]);
assert.deepEqual(about(null), ["", "Based on Basalt 0.10.0"]);

console.log("Web figures: passed");
