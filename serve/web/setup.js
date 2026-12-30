"use strict";
/* The setup's page: shows what /api/setup says and posts the choices. Every sentence and every decision comes from serve/setup.py;
   here are only the elements, the buttons' names and what is ticked. A load of the page changes nothing on the server. */
(function () {
  const TOKEN = document.querySelector('meta[name="setup-token"]').content;
  const $ = id => document.getElementById(id);
  let shown = "", timer = 0, ticked = {}, typed = "", found = null;

  function el(tag, props, ...inside) {
    const e = Object.assign(document.createElement(tag), props);
    e.append(...inside.filter(x => x != null));
    return e;
  }
  const lines = (texts, name) => texts.map(text => el("p", { className: name || "", textContent: text }));
  function button(text, act, quiet) { return el("button", { type: "button", className: quiet ? "btn q" : "btn", textContent: text, onclick: act }); }
  const bar = (...buttons) => el("div", { className: "acts" }, ...buttons);

  async function post(action, values) {
    refuse("");
    document.querySelectorAll("#step button").forEach(b => { b.disabled = true; });
    let answer = null;
    try {
      const r = await fetch("api/setup/" + action, { method: "POST", headers: { "Content-Type": "application/json", "X-Setup-Token": TOKEN }, body: JSON.stringify(values || {}) });
      answer = await r.json();
      if (r.ok) { show(answer); return null; }
      refuse(answer.exists ? "" : answer.error);
    } catch (_) { gone(true); }
    document.querySelectorAll("#step button").forEach(b => { b.disabled = false; });
    return answer;
  }
  function refuse(text) { $("refused").hidden = !text; $("refused").textContent = text; }
  function gone(is) { $("gone").hidden = !is; }

  // a list to choose one from: the row's radio button, its title, what stands at the right, what stands below, and `more`,
  // shown while the row is chosen. A row with `off` cannot be chosen.
  function choice(name, rows, first) {
    if (!rows.some(r => r.id && r.id === ticked[name] && !r.off)) ticked[name] = first || rows.find(r => r.id && !r.off).id;
    const all = rows.map(r => {
      if (r.head) return { head: el("div", { className: "head", textContent: r.head }) };
      const input = el("input", { type: "radio", name, value: r.id, checked: r.id === ticked[name], disabled: !!r.off, onchange: () => { ticked[name] = r.id; mark(); } });
      const more = r.more ? el("div", { className: "more" }, ...r.more) : null;
      return { r, more, row: el("div", { className: r.off ? "row off" : "row" }, el("label", {}, input, el("span", { className: "t" }, el("span", {}, el("b", { textContent: r.title }), r.tag ? el("i", { className: "tag", textContent: r.tag }) : null), r.side), el("span", { className: "s" }, ...r.below)), more) };
    });
    const mark = () => all.forEach(({ r, more }) => { if (more) more.hidden = r.id !== ticked[name]; });
    mark();
    return el("div", { className: "choice", role: "radiogroup" }, ...all.map(x => x.head || x.row));
  }
  const LINK = "link";
  const need = x => el("p", {}, x.takes ? x.takes + ". " : null, el("span", { className: x.fit === "good" ? "fits" : "but", textContent: x.verdict }),
    ...(x.note ? [". ", el("span", { className: "but", textContent: x.note })] : []));
  const num = text => el("span", { className: "num", textContent: text });
  function sizes(m) {
    return choice("size " + m.id, m.sizes.map(s => ({ id: s.id, title: s.title, tag: s.recommended ? "Recommended" : "", off: s.fit === "no",
      side: num(s.size), below: [need(s)],
      more: lines([s.download_text], "dl") })), m.size);
  }

  const steps = {
    choose(v) {
      const can = v.models.filter(m => m.size), cannot = v.models.filter(m => !m.size);
      const left = (head, models) => models.length ? el("details", { open: !can.length }, el("summary", { textContent: head }),
        ...models.map(m => el("p", {}, el("b", { textContent: m.name }), " \u00b7 " + m.title + ": " + m.why))) : null;
      const link = el("input", { type: "text", className: "link", value: typed, spellcheck: false, ariaLabel: v.link.text, oninput: () => { typed = link.value; } });
      const look = () => post("look", { link: link.value });
      link.onkeydown = e => { if (e.key === "Enter") look(); };
      // the button that sets a size up; a size that is not recommended says why first
      const take = (m, text, size) => {
        const box = el("div", { className: "box", hidden: true }), begin = () => post("begin", { model: size().id });
        return [bar(button(text, () => {
          if (!size().ask) return begin();
          box.replaceChildren(...lines([size().ask]), bar(button("Set it up all the same", begin), button("Choose another", () => { box.hidden = true; }, true)));
          box.hidden = false;
        })), box];
      };
      const row = m => ({ id: m.id, title: m.name, tag: m.installed ? v.names.here : "", below: [...lines([m.about]), el("div", { className: "brief" }, el("b", { textContent: m.title }), need(m))],
        more: m.installed ? take(m, "Use this model", () => m.sizes[0]) : [el("p", {}, el("a", { href: m.page, target: "_blank", rel: "noreferrer", textContent: m.page.replace("https://", "") }), " \u00b7 " + m.licence_text),
          sizes(m), ...take(m, "Set this model up", () => m.sizes.find(s => s.id === ticked["size " + m.id]))] });
      const rows = can.filter(m => m.fit !== "poor").map(row), poor = can.filter(m => m.fit === "poor").map(row);
      rows.push({ id: LINK, title: v.link.title, below: [], more: [...lines([v.link.text]), link, bar(button(v.link.button, look))] });
      if (poor.length) rows.push({ head: v.names.poor }, ...poor);
      return [pc(v), ...lines(v.other_disk ? [v.other_disk] : [], "but"), ...lines([v.basis]), choice("model", rows),
        left(v.names.no_room, cannot.filter(m => m.disk_short)), left(v.names.not_here, cannot.filter(m => !m.disk_short)),
        ...lines(v.leftovers, "note")];
    },
    confirm(v) {
      const m = v.chosen;
      return [el("p", {}, el("b", { textContent: m.name }), " \u00b7 " + m.title), need(m), ...lines([m.download_text]),
        bar(button("Start the download", () => post("begin", { model: m.id })), button("Choose another model", () => post("back"), true))];
    },
    use(v) {
      const m = v.chosen, text = el("p"), drafts = el("input", { type: "checkbox" }), pictures = el("input", { type: "checkbox" }), out = [];
      const go = button("", () => post("answer", { use: v.uses ? ticked.use : "mix", drafts: drafts.checked, pictures: pictures.checked }));
      const say = () => { text.textContent = v.downloads[+drafts.checked][+pictures.checked]; go.textContent = text.textContent ? "Start the download" : "Go on"; };
      const tick = (box, title) => el("label", { className: "tick" }, box, el("span", { textContent: title }));
      if (v.drafter) {
        const list = choice("use", v.uses.map(u => ({ id: u.id, title: u.title, below: lines(u.text ? [u.text] : []) })), v.uses[v.uses.length - 1].id);
        const advise = () => { drafts.checked = v.uses.find(u => u.id === ticked.use).drafts; say(); };
        list.addEventListener("change", advise);
        advise();
        out.push(...lines([v.drafter.text]), list, tick(drafts, v.drafter.title));
      }
      if (v.pictures) out.push(...lines([v.pictures.text]), tick(pictures, v.pictures.title));
      drafts.onchange = pictures.onchange = say;
      say();
      return [el("p", {}, el("b", { textContent: m.name }), " \u00b7 " + m.title), ...out, text,
        bar(go, button("Choose another model", () => post("back"), true))];
    },
    settings(v) {
      const own = v.presets.find(p => p.details), inputs = {};
      const fields = el("div", { className: "fields" }, ...own.details.map(f => {
        const input = f.choices ? el("select", {}, ...f.choices.map(c => el("option", { value: c, textContent: c, selected: c === f.value })))
          : el("input", { type: "number", min: f.min, max: f.max, value: f.value });
        inputs[f.key] = () => f.choices ? input.value : input.valueAsNumber;
        return el("label", {}, el("span", { textContent: f.label }), input);
      }));
      const mark = () => { fields.hidden = ticked.preset !== own.id; };
      const list = choice("preset", v.presets.map(p => ({ id: p.id, title: p.title, below: lines(p.text ? [p.text] : []) })));
      list.addEventListener("change", mark);
      mark();
      const ask = el("div", { className: "box", hidden: true });
      const chats = v.chats && el("div", { className: "box", hidden: true }, ...lines(v.chats.text, "part"), choice("drive", v.chats.drives.map(d => ({ id: d.id, title: d.title,
        below: lines([d.text]), more: [choice("size " + d.id, d.sizes.map(s => ({ id: s.id, title: s.title, below: lines([s.text]) })))] }))), ...lines([v.chats.page_folder], "part"));
      const disk = v.chats && el("input", { type: "checkbox", onchange: () => { chats.hidden = !disk.checked; } });
      const save = async existing => {
        const changes = {};
        if (ticked.preset === own.id) for (const f of own.details) if (inputs[f.key]() !== f.value) changes[f.key] = inputs[f.key]();
        const no = await post("save", { preset: ticked.preset, changes, existing,
          chats: disk && disk.checked ? { drive: ticked.drive, gib: ticked["size " + ticked.drive] } : null });
        if (no && no.exists) ask.hidden = false;
      };
      if (v.config_exists) ask.append(...lines([v.config_exists.text]), bar(button(v.config_exists.beside, () => save("beside")), button(v.config_exists.replace, () => save("replace"), true)));
      const gguf = v.can_delete.length ? el("div", { className: "box" }, ...lines([v.delete_text]), ...lines(v.can_delete, "path"),
        bar(button("Delete the downloaded files", () => post("delete"), true))) : null;
      return [gguf, list, fields, disk && el("label", { className: "tick" }, disk, el("span", { textContent: v.chats.title })), chats, bar(button("Save the settings", () => save(null)), button("Choose another model", () => post("back"), true)), ask];
    },
    ready(v) {
      return [...lines([v.later.text]), el("pre", { textContent: v.later.command }),
        ...(v.tune ? [...lines([v.tune.text]), el("pre", { textContent: v.tune.command })] : []), bar(button("Start Tegel", () => post("start")), button("Set up another model", () => post("back"), true))];
    },
    running(v) { return [el("p", {}, el("a", { href: v.url, textContent: v.url }))]; },
    failed(v) {
      return [el("pre", { className: "why", textContent: v.error }), ...lines(v.notes, "note"),
        bar(button(v.step === "check" ? "Check again" : "Try again", () => post("retry")), v.step === "check" ? null : button("Go back", () => post("back"), true))];
    },
  };
  function pc(v) { return el("div", { className: "pc" }, ...lines(v.pc.lines), ...lines(v.notes, "note")); }

  function working(v) {
    const p = v.progress, known = p && p.total;
    const track = el("div", { className: known ? "track" : "track busy", role: "progressbar" }, el("i"));
    if (known) { track.firstChild.style.width = 100 * p.done / p.total + "%"; track.ariaValueNow = Math.floor(100 * p.done / p.total); }
    return [...lines(p ? [p.text] : []), track, ...lines(p ? [p.numbers] : [], "num"), ...lines(v.hint ? [v.hint] : [], "note"),
      v.step === "check" ? null : bar(button("Stop", () => post("cancel"), true))];
  }

  function show(v) {
    gone(false);
    if (v.found && v.found !== found) ticked.model = v.found;      // what a link has brought is chosen at once
    found = v.found || found;
    const now = [v.found, v.state, v.step, v.error, v.config, (v.can_delete || []).length].join("\n");
    if (now !== shown || !steps[v.state]) {          // a step with choices is drawn once, so that nothing ticked or typed is lost
      if (now !== shown) refuse("");
      $("heading").textContent = v.heading;
      $("stages").replaceChildren(...v.stages.map(s => el("li", { className: s.is, textContent: s.title, ariaCurrent: s.is === "now" ? "step" : null })));
      if (steps[v.state] || now !== shown) $("step").replaceChildren(...(steps[v.state] || working)(v).filter(x => x));
      else update(v);
      shown = now;
      if (v.state === "running") location.replace(v.url);
    }
    clearTimeout(timer);
    timer = setTimeout(poll, steps[v.state] ? 3000 : 1000);
  }
  // the running step is redrawn around its button, so that a click on it is never lost
  function update(v) {
    const fresh = working(v).filter(x => x), acts = $("step").querySelector(".acts");
    if (acts) fresh[fresh.length - 1] = acts;
    $("step").replaceChildren(...fresh);
  }
  async function poll() {
    try { show(await (await fetch("api/setup")).json()); }
    catch (_) { gone(true); clearTimeout(timer); timer = setTimeout(poll, 3000); }
  }
  poll();
})();
