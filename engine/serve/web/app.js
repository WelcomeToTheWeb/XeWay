// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// serve/web/app.js - the Strata web app: Images, Tools, Video, Translate, Monitor, About. No framework, no network beyond this server.
// The Monitor tab rebuilds PR #22's dashboard idea (code-martin) on the server's own /metrics.
/* global tr, StrataI18n */   // i18n.js, loaded before this file
// serve/web/i18n.js, math.js, math-adapter.js, preview.js and mermaid-view.js, loaded before this file
"use strict";

const $ = (id) => document.getElementById(id);
const SPRITE = "web/sprite.svg";
const icon = (name, cls = "st-icon") => `<svg class="${cls}" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–" : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d}));
const gb = (b, d = 1) => (b == null ? "–" : fmt(b / 1073741824, d));   // memory in binary GB

const store = {
  get(k, d) { try { const v = localStorage.getItem("xestrata." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("xestrata." + k, JSON.stringify(v)); return true; } catch (e) { return false; } },
  del(k) { try { localStorage.removeItem("xestrata." + k); } catch (e) { /* ignore */ } },
};

// ------------------------------------------------------------------ toasts
function toast(kind, title, text = "", ms = 3500, action = null) {
  const names = {info: "info", success: "check", warn: "warning", error: "error"};
  const el = document.createElement("div");
  el.className = `st-toast st-toast--${kind}`;
  el.innerHTML = `${icon(names[kind] || "info")}<div><div class="st-toast__title"></div><div class="t-text"></div></div>`;
  el.querySelector(".st-toast__title").textContent = title;
  el.querySelector(".t-text").textContent = text;
  // XeWay: the text shows two lines (xeway.css); a tap opens the rest, and an opened notice stays until closed
  el.querySelector(".t-text").onclick = () => { el.classList.add("is-open"); clearTimeout(timer); };
  if (action) {
    const b = document.createElement("button");
    b.className = "st-btn st-btn--secondary";
    b.style.height = "32px";
    b.style.marginLeft = "auto";
    b.textContent = action.label;
    b.onclick = () => { action.run(); el.remove(); };
    el.appendChild(b);
  }
  // closed by hand too (×), before its time is up
  const x = document.createElement("button");
  x.type = "button";
  x.className = "st-btn st-btn--icon st-toast__close";
  x.setAttribute("aria-label", tr("close", "Close"));
  x.title = tr("close", "Close");
  x.innerHTML = `<svg class="st-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6L18 18M18 6L6 18" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>`;
  const timer = setTimeout(() => el.remove(), ms);
  x.onclick = () => { clearTimeout(timer); el.remove(); };
  el.appendChild(x);
  $("toasts").appendChild(el);
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {                                   // http on another host: no async clipboard
    const ta = document.createElement("textarea");
    ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
  if (btn) {
    const use = btn.querySelector("use");
    use.setAttribute("href", `${SPRITE}#i-check`);
    setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
  }
  toast("success", tr("toast.copied", "Copied to clipboard"), "", 1800);
}

// ------------------------------------------------------------------ theme and tabs
// the system's theme until the user picks one (only a click is saved)
function setTheme(t, save) {
  document.documentElement.dataset.theme = t;
  if (save) try { localStorage.setItem("xestrata.theme", t); } catch (e) { /* ignore */ }
  $("dark-toggle").setAttribute("aria-checked", String(t === "dark"));
}
const flipTheme = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark", true);
$("dark-toggle").onclick = flipTheme;
setTheme(document.documentElement.dataset.theme || "light", false);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => {
  let saved = null;
  try { saved = localStorage.getItem("xestrata.theme"); } catch (err) { /* ignore */ }
  if (!saved) setTheme(e.matches ? "dark" : "light", false);
});

// XeWay's release (GET api/xeway, from the release's BUILDINFO): the header's tag and About
let xeway = null;
fetch("api/xeway").then((r) => (r.ok ? r.json() : null)).then((v) => {
  xeway = v;
  const el = document.getElementById("xw-ver");
  if (el && v && v.version) { el.textContent = v.version; el.title = `${v.release}${v.engine ? ` · engine ${v.engine}` : ""}`; el.hidden = false; }
}).catch(() => {});
// XeWay's router (one address for every model, xeway_router.py): the page's model picker. The choice is a cookie the
// router reads for the page's own requests (status, Monitor, About, pictures); a chat names its model itself.
// Read again every 15 s: a model that was loading when the page opened can be picked once it is ready, and one that was
// started or stopped since comes or goes.
let routesShown = "";
const loadRoutes = () => fetch("api/router", {cache: "no-store"}).then((r) => {
  if (r.status === 404) clearInterval(routesTimer);     // a model's own port: no router to ask
  return r.ok ? r.json() : null;
}).then((v) => {
  if (!v) return;
  const models = Array.isArray(v.models) ? v.models : [], sel = $("route-select"), key = JSON.stringify(models);
  if (key === routesShown || document.activeElement === sel) return;    // (an open list is not pulled from under a click)
  routesShown = key;
  $("route-switch").hidden = models.length < 2;
  if (models.length < 2) return;
  sel.innerHTML = models.map((m) => `<option value="${esc(m.id)}"${m.current ? " selected" : ""}${m.ready ? "" : " disabled"}>` +
    `${esc(m.label || m.id)}${m.ready ? "" : ` (${esc(tr("model.loading", "Loading…"))})`}</option>`).join("");
  sel.onchange = () => {
    document.cookie = `xeway_model=${encodeURIComponent(sel.value)}; path=/; max-age=31536000; samesite=lax`;
    location.reload();
  };
  sel.title = sel.selectedOptions[0] ? sel.selectedOptions[0].textContent : "";
}).catch(() => {});
const routesTimer = setInterval(() => { if (!document.hidden) loadRoutes(); }, 15000);
loadRoutes();
// "1.0.1 · release xeway-r12-qwen4, 2026-12-04" for About (XeWay's version, else the release alone)
function xewayWords() {
  if (!xeway || !(xeway.version || xeway.release)) return null;
  const rel = xeway.release ? `release ${xeway.release}${xeway.built ? `, ${xeway.built.slice(0, 10)}` : ""}` : "";
  return xeway.version && xeway.release && xeway.version !== xeway.release.replace(/^xeway-/, "") ? `${xeway.version} · ${rel}`
                                                                                                    : rel || xeway.version;
}
let tab = "images";   // the page opens on Images: the Chat tab is gone
let aboutSub = "overview";   // About's own tabs: overview, terms (the models' terms), licenses (the software's)
let noteShown = false;
function showTab(name) {
  const [main, sub] = String(name || "").split("/");
  tab = ["images", "tools", "video", "translate", "monitor", "about"].includes(main) ? main : "images";
  if (tab === "about") aboutSub = ["terms", "licenses"].includes(sub) ? sub : "overview";
  // XeWay: the Monitor's parts (#monitor/xpus, #monitor/requests; /dashboard and /api-monitor send the browser there)
  if (tab === "monitor") monSub = ["xpus", "requests"].includes(sub) ? sub : "overview";
  for (const b of document.querySelectorAll(".st-header .st-tab")) b.setAttribute("aria-selected", String(b.dataset.tab === tab));
  fitHeader();                                       // on a phone the open tab shows its name: the row's room changes
  for (const v of ["images", "tools", "video", "translate", "monitor", "about"]) $(`view-${v}`).hidden = v !== tab;
  if (tab === "images") {
    $("img-prompt").focus();
    if (health.image_note && !noteShown) {   // once a page load: setup lowered the image model's size for the RAM
      noteShown = true;
      toast("info", tr("img.noteToast", "Image model size lowered"), health.image_note, 12000);
    }
  }
  const where = tab === "about" && aboutSub !== "overview" ? `about/${aboutSub}`             // #about/terms opens that tab
              : tab === "monitor" && monSub !== "overview" ? `monitor/${monSub}` : tab;
  if (location.hash.slice(1) !== where) history.replaceState(null, "", `#${where}`);
  if (tab === "monitor") { loadMcp(); showMonSub(); }
  if (tab === "about") { loadConfig(); loadUpdate(); showAboutSub(); }
  if (tab === "video") vidJobs();
  if (tab === "translate") { trnLoad(); trnSetupLoad(); $("trn-input").focus(); }
  if (lastMetrics) render(lastMetrics);
}
for (const b of document.querySelectorAll(".st-header .st-tab")) b.onclick = () => showTab(b.dataset.tab);
window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));

// ------------------------------------------------------------------ server access
let apiKey = store.get("apikey", "");
function headers(json = false) {
  const h = {};
  if (apiKey) h.Authorization = "Bearer " + apiKey;
  if (json) h["Content-Type"] = "application/json";
  return h;
}
$("api-key").value = apiKey;
function saveApiKey(notify = false) {
  apiKey = $("api-key").value.trim();                // usable even when browser storage is blocked or full
  const saved = store.set("apikey", apiKey);
  if (notify) {
    if (saved) toast("success", tr("about.keySaved", "API key saved"), tr("about.keySavedText", "Kept in this browser only."));
    else toast("warn", tr("about.keyPageOnly", "API key used for this page only"),
               tr("about.keyPageOnlyText", "Browser storage is unavailable. Enter it again after reloading."));
  }
}
$("api-key").oninput = () => saveApiKey();
$("api-key").onchange = () => saveApiKey(true);

let health = {model: "xestrata", images: false, max_context: 0};
async function loadHealth() {
  for (;;) {
    try {
      health = await (await fetch("health")).json();
      $("tab-btn-images").hidden = !health.image_generation;
      $("img-note").hidden = !health.image_note;
      $("img-note").textContent = health.image_note || "";
      // before the first /metrics poll: /health's short line has no volume path in it
      if (health.disk_warning && $("disk-note")) {
        $("disk-note").hidden = false;
        $("disk-note").dataset.level = health.disk_warning.startsWith("Disk is critically") ? "danger" : "warn";
        $("disk-note").textContent = health.disk_warning;
      }
      imgModels();
      thinkingButtons();
      if (["#images", "#tools"].includes(location.hash) && health.image_generation) showTab(location.hash.slice(1));
      $("tab-btn-translate").hidden = !health.translation;
      if (location.hash === "#translate" && health.translation) showTab("translate");
      return;                            // the callers wait for the real health
    } catch (e) {
      await new Promise((ok) => setTimeout(ok, 2000));
    }
  }
}

// ------------------------------------------------------------------ the model menu
// A host that swaps models on one GPU (config model_switcher): this page offers the ones served here. Switching
// stops THIS server and starts the other on the same port, so the page waits for /health to name the new model.
let switching = null;
async function loadSwitcher() {
  let sw;
  try { sw = await (await fetch("switcher", {headers: headers()})).json(); } catch (e) { return; }
  const keys = Object.keys(sw.choices || {});
  if (!sw.enabled || sw.error || keys.length < 2) { $("model-switch").hidden = true; return; }
  const sel = $("model-select");
  sel.replaceChildren(...keys.map((k) => {
    const o = document.createElement("option");
    o.value = k;
    o.textContent = sw.choices[k].replace(/ \(Strata SYCL engine\)$/, "");   // the label upstream's switch gives
    o.selected = k === (sw.starting || sw.mode);
    return o;
  }));
  sel.disabled = !!sw.starting || !!switching;
  $("model-switch").hidden = false;
  if (sw.starting && !switching) setPill("reading", tr("switch.loading", "Loading {name}…", {name: sw.choices[sw.starting] || sw.starting}));
}
$("model-select").onchange = async () => {
  const mode = $("model-select").value, name = $("model-select").selectedOptions[0].textContent;
  if (!confirm(tr("switch.confirm", "Load {name}? The current model is unloaded first; it takes about 2 minutes and stops any answer in progress.", {name}))) {
    loadSwitcher();
    return;
  }
  switching = {mode, from: health.model, t0: Date.now()};
  $("model-select").disabled = true;
  setPill("reading", tr("switch.switching", "Switching to {name}… (about 2 minutes)", {name}), true);
  try {
    await fetch("switcher", {method: "POST", headers: headers(true), body: JSON.stringify({mode})});
  } catch (e) { /* this server may already be going down */ }
  const wait = async () => {
    try {
      const h = await (await fetch("health", {cache: "no-store"})).json();
      if (h.model && h.model !== switching.from) { location.reload(); return; }
    } catch (e) { /* down while the models swap */ }
    if (Date.now() - switching.t0 > 6 * 60 * 1000) {
      setPill("error", tr("switch.failed", "{name} did not come up in 6 minutes", {name}), true);
      switching = null;
      return;
    }
    setPill("reading", tr("switch.switchingFor", "Switching to {name}… {s} s", {name, s: Math.round((Date.now() - switching.t0) / 1000)}), true);
    setTimeout(wait, 3000);
  };
  setTimeout(wait, 5000);
};

// ------------------------------------------------------------------ Monitor
// an image job's step for the header and the state card: "step 3/8", or its stage before and after the sampling
function imageStep(img) {
  return img.stage === "sampling" ? tr("img.step", "step {i}/{n}", {i: img.step, n: img.steps})
    : img.stage === "upscale" || img.stage === "segment" ? `${img.label} ${Math.round(100 * (img.progress || 0))}%` : img.label;
}
let lastMetrics = null, metricsFailures = 0, keyWarned = false, mcpTick = 0;
let failureSeen = null;   // issue #10: the engine failure already shown as a toast (its time)
let diskSeenAt = 0;       // the last disk warning/recovery event shown as a toast
let metricsEpoch = 0;
// After Load or Unload returns, a poll that started earlier can still say the opposite. Hold the POST's state until a later
// poll agrees, or until the first poll that started after the POST arrives. (PR #3550 by sakuumomo)
let metricsHold = null;
let reqShowAll = false;   // the Monitor's request table: the last 12, or every one the server keeps (issue #35)
function metricsAgree(live, state) {
  const s = (live && live.state) || "";
  if (state === "unloaded") return s === "unloaded";
  return s !== "" && s !== "unloaded";
}
async function poll() {
  const epoch = ++metricsEpoch;
  try {
    const r = await fetch(reqShowAll ? "metrics?requests=all" : "metrics", {headers: headers()});
    if (r.status === 401) {
      setPill("error", tr("pill.keyNeeded", "API key needed"));
      if (!keyWarned) { keyWarned = true; toast("warn", tr("pill.keyNeeded", "API key needed"), tr("toast.keyAbout", "This server needs a key: add it under About > Settings.") + " " + tr("toast.keyFrom", "It is the key the server was started with (--api-key, XESTRATA_API_KEY, or the run config's api_key)."), 6000); }
    } else if (r.ok) {
      const m = await r.json();
      if (metricsHold && epoch <= metricsHold.after && !metricsAgree(m.live, metricsHold.state)) {
        setTimeout(poll, 1000);
        return;
      }
      if (metricsHold && (metricsAgree(m.live, metricsHold.state) || epoch > metricsHold.after)) metricsHold = null;
      lastMetrics = m;
      metricsFailures = 0;
      render(lastMetrics);
    } else {
      throw new Error(`HTTP ${r.status}`);
    }
  } catch (e) {
    if (++metricsFailures === 3) setPill("error", tr("pill.unreachable", "Server not reachable"));
  }
  if (tab === "monitor" && ++mcpTick % 10 === 0) loadMcp();       // server states change rarely: every 10 s
  setTimeout(poll, 1000);
}

function setPill(state, text, force = false, lanes = []) {
  if (switching && !force) return;   // while the models swap, the menu owns the pill
  $("pill").dataset.state = state === "error" ? "queued" : state;
  $("pill-text").textContent = text;
  $("pill").title = text;
  // the marks: one for each thing that runs (pillLanes); the sentence stays for a screen reader and the title
  const marks = lanes.map(([name, value]) => `<span class="pill-lane">${icon(name, "st-icon")}${esc(value)}</span>`).join("");
  $("pill").classList.toggle("has-lanes", lanes.length > 0);
  if ($("pill-lanes").innerHTML !== marks) $("pill-lanes").innerHTML = marks;
  // a poll re-sets the sentence every second; refit only when its text changed
  if (text + marks !== lastPillText) { lastPillText = text + marks; fitHeader(); }
}
let lastPillText = null;
// What runs at once, for the pill: the text model's turn (its tok/s, or how much of the prompt is read), the requests
// waiting for it, an image job (its step). Each is [icon, value, its sentence]; none: the pill says Idle or Unloaded.
function pillLanes(live) {   // the lanes are the model's, the image job's and the video job's
  const lanes = [];
  if (modelOp === "load") lanes.push(["chat", "…", tr("model.loading", "Loading…")]);
  else if (modelOp === "unload") lanes.push(["chat", "…", tr("model.unloading", "Unloading…")]);
  else if (live.state === "reading") {
    const pct = live.prompt_total ? Math.round((100 * live.prompt_read) / live.prompt_total) : null;
    lanes.push(["chat", pct != null ? `${pct}%` : "…", pct != null ? tr("pill.readingPct", "Reading prompt · {pct}%", {pct}) : tr("pill.reading", "Reading prompt")]);
  } else if (live.state === "generating") {
    lanes.push(["chat", `${fmt(live.tok_s, 1)} tok/s`, tr("pill.generating", "Generating · {rate} tok/s", {rate: fmt(live.tok_s, 1)})]);
  }
  if (live.queued > 0) lanes.push(["clock", String(live.queued), tr("pill.queued", "{n} queued", {n: live.queued})]);
  if (live.video) {   // a video job (it is the image engine's job too)
    const v = live.video;
    lanes.push(["image", `${v.done}/${v.total}`, tr("vid.pill", "Video · frame {i} of {n}", {i: v.done, n: v.total})]);
  } else if (live.image) {
    const img = live.image;
    lanes.push(["image", img.stage === "sampling" ? `${img.step}/${img.steps}` : "…", tr("img.pill", "Image · {step}", {step: imageStep(img)})]);
  } else if (imageBusy) {
    lanes.push(["image", "…", tr("pill.image", "Generating image…")]);
  }
  return lanes;
}
// the pill's list (a tap on it): each thing that runs on a row, and the Monitor for the rest
let pillLive = null;
function renderPillPop() {
  const pop = $("pill-pop");
  if (pop.hidden || !pillLive) return;
  const {lanes, idle} = pillLive;
  const row = (name, html) => `<div class="pill-pop__row">${icon(name, "st-icon")}<span>${html}</span></div>`;
  let html = lanes.length ? lanes.map(([name, , sentence]) => row(name, esc(sentence) + (name === "image" ? ` <span class="muted">· ${esc(imageWhere())}</span>` : ""))).join("")
                          : row("chat", esc(idle));
  html += `<div class="pill-pop__foot"><button type="button" class="st-btn st-btn--secondary" data-pill-monitor>${esc(tr("pill.monitor", "Details in Monitor"))}</button></div>`;
  if (pop.innerHTML !== html) pop.innerHTML = html;
}
// where image jobs run (imageGpu), in words
function imageWhere() {
  const g = imageGpu();
  return g === "separate" ? tr("pill.imageSeparate", "on a GPU of its own, beside the chat")
       : g === "helper" ? tr("pill.imageHelper", "on the text model's second GPU, beside the chat")
       : tr("pill.imageShared", "on the text model's GPU, in its turn");
}
function openPill(open) {
  $("pill-pop").hidden = !open;
  $("pill").setAttribute("aria-expanded", String(open));
  if (open) renderPillPop();
}
$("pill").onclick = (e) => { e.stopPropagation(); openPill($("pill-pop").hidden); };
$("pill-pop").addEventListener("click", (e) => {
  e.stopPropagation();
  if (e.target.closest("[data-pill-monitor]")) { openPill(false); showTab("monitor"); }
});
document.addEventListener("click", () => { if (!$("pill-pop").hidden) openPill(false); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("pill-pop").hidden) { openPill(false); $("pill").focus(); } });
// The pill's sentence is the first thing the header row can spare when it runs out of room.
// the header row as far as it fits: the pill's text goes first, then the name (XeStrata), before the tabs scroll
const railQuery = window.matchMedia("(min-width: 900px)");   // XeWay: the header is a side rail there (xeway.css)
function fitHeader() {
  const header = document.querySelector(".st-header");
  if (!header) return;
  if (railQuery.matches) { header.classList.remove("st-header--clip", "st-header--noname"); return; }
  const tabs = header.querySelector(".st-tabs");
  const over = () => header.scrollWidth > header.clientWidth || (tabs && tabs.scrollWidth > tabs.clientWidth + 1);
  header.classList.remove("st-header--clip", "st-header--noname");
  if (over()) header.classList.add("st-header--clip");
  if (over()) header.classList.add("st-header--noname");
}
window.addEventListener("resize", fitHeader);

// ------------------------------------------------------------------ Load / Unload (POST /load, /unload: About's button)
// Metrics stay "unloaded" until the engine is READY, so a turn or an image job on this page has to paint Loading itself.
// modelOp covers the button's own POST, which returns before the next poll can agree.
let modelOp = null;
let imageBusy = false;
// where the image jobs run (/metrics engine.image_gpu): "separate" (a card of their own) and "helper" (the text model's
// second card, its helper expert cache closed for the job) beside the chat, "shared" on the text model's card in turn
function imageGpu() { return (lastMetrics && lastMetrics.engine && lastMetrics.engine.image_gpu) || "shared"; }
const imageBeside = () => imageGpu() === "separate" || imageGpu() === "helper";
// an image job holds the text model's Load / Unload, unless it runs on a card of its own: on the text model's card it has
// the GPU's turn, on the helper card the engine's helper
const imageHoldsModel = () => imageGpu() !== "separate";
function pageBusy() { return imageBusy && imageHoldsModel(); }   // this page's own image job (its chat replies were busy too)
// live.image (the image engine's job, on the metrics) is the job a refresh can see. imageBusy is this page's POST before
// that job is published. A model turn already on the metrics wins on a shared card: it can still be stopped.
function imageLive(live) {
  if (live && live.image) return true;
  const state = live && live.state;
  if (!imageBeside() && (state === "reading" || state === "generating")) return false;
  return imageBusy;
}
const imageBlocksModel = (live) => imageHoldsModel() && imageLive(live);
function paintLive() { if (lastMetrics) render(lastMetrics); }
function turnBlocksUnload(live) {
  const state = (live && live.state) || "";
  return pageBusy() || imageBlocksModel(live) || state === "reading" || state === "generating" || (live && live.queued > 0);
}
function setModelButton(text, title, disabled) {
  const btn = $("unload-btn");
  btn.textContent = text; btn.title = title; btn.disabled = disabled;
}
function modelButton(live) {
  if (modelOp === "load") return setModelButton(tr("model.loading", "Loading…"), tr("model.loadingTitle", "The model is loading"), true);
  if (modelOp === "unload") return setModelButton(tr("model.unloading", "Unloading…"), tr("model.unloadingTitle", "The model is unloading"), true);
  const state = (live && live.state) || "";
  const metricsBusy = state === "reading" || state === "generating" || (live && live.queued > 0);
  const imageNow = imageBlocksModel(live);
  const unload = tr("model.unload", "Unload");
  if (state === "unloaded") {
    // an image job runs on its own engine beside the unloaded text model: Load waits until it has finished
    if (imageNow) return setModelButton(tr("model.load", "Load"), tr("model.imageBusy", "An image is generating. It finishes on its own."), true);
    if (pageBusy()) return setModelButton(tr("model.loading", "Loading…"), tr("model.replyLoading", "A reply is already loading the model"), true);
    return setModelButton(tr("model.load", "Load"), tr("model.loadTitle", "Load the model now. A message also loads it."), false);
  }
  if (imageNow) return setModelButton(unload, tr("model.imageBusy", "An image is generating. It finishes on its own."), true);
  if (!state) return setModelButton("…", tr("model.waiting", "Waiting for the server"), true);
  if (metricsBusy || pageBusy()) return setModelButton(unload, tr("model.stopFirst", "Stop the reply, then unload"), true);
  return setModelButton(unload, tr("model.unloadTitle", "Unload the model and free the GPU"), false);
}
$("unload-btn").onclick = async () => {
  if (modelOp) return;
  const live = (lastMetrics && lastMetrics.live) || {};
  const loading = live.state === "unloaded";
  const busyCopy = (sample, stillLoading) => stillLoading
    ? (imageBlocksModel(sample) ? tr("model.imageBusy", "An image is generating. It finishes on its own.") : tr("model.replyLoadingDot", "A reply is already loading the model."))
    : (imageBlocksModel(sample) ? tr("model.imageBusy", "An image is generating. It finishes on its own.") : tr("model.stopFirstDot", "Stop the reply, then unload."));
  if (loading ? pageBusy() || imageBlocksModel(live) : turnBlocksUnload(live)) {
    toast("warn", tr("model.busy", "Model is busy"), busyCopy(live, loading));
    return;
  }
  if (!loading && !confirm(tr("model.confirmUnload", "Unload the model and free the GPU? Load, or the next message, brings it back."))) return;
  // confirm() blocks the poll. Yield so a sample that arrived during the dialog is applied. A confirmed Unload stays an unload.
  if (!loading) {
    modelOp = "unload";
    modelButton(live);
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  const now = (lastMetrics && lastMetrics.live) || {};
  const loadingNow = loading;
  if (loadingNow ? pageBusy() || imageBlocksModel(now) : turnBlocksUnload(now)) {
    modelOp = null;
    if (lastMetrics) render(lastMetrics); else modelButton(now);
    toast("warn", tr("model.busy", "Model is busy"), busyCopy(now, loadingNow));
    return;
  }
  modelOp = loadingNow ? "load" : "unload";
  modelButton(now);
  if (loadingNow) toast("info", tr("model.loadingToast", "Loading the model"), tr("model.fewMinutes", "This can take a few minutes."));
  const remember = (state) => {
    if (!lastMetrics) lastMetrics = {};
    lastMetrics.live = Object.assign({}, lastMetrics.live, {state, queued: 0});
    metricsHold = {state, after: metricsEpoch};
  };
  try {
    const r = await fetch(loadingNow ? "load" : "unload", {method: "POST", headers: headers(true), body: "{}"});
    let body = {};
    try { body = await r.json(); } catch (e) { /* the connection dropped */ }
    const status = body.status || "";
    const msg = (body.error && body.error.message) ||
                (r.status === 401 ? tr("toast.keyAbout2", "API key needed: add it under About > Settings.") + " " + tr("toast.keyFrom", "It is the key the server was started with (--api-key, XESTRATA_API_KEY, or the run config's api_key).") : tr("toast.httpAnswer", "The server answered HTTP {code}.", {code: r.status}));
    const failTitle = loadingNow ? tr("model.loadFailed", "Load failed") : tr("model.unloadFailed", "Unload failed");
    if (loadingNow) {
      if (r.ok && status === "loaded") {
        remember("idle");
        toast("success", tr("model.loaded", "Model loaded"), tr("model.gpuInUse", "The GPU is in use."));
      } else {
        toast("error", failTitle, msg);
      }
    } else if (status === "unloaded" || status === "not loaded") {
      remember("unloaded");
      toast(status === "unloaded" ? "success" : "info",
            status === "unloaded" ? tr("model.unloaded", "Model unloaded") : tr("model.alreadyUnloaded", "Already unloaded"),
            tr("model.gpuFree", "The GPU is free. Load, or the next message, brings it back."));
    } else if (r.status === 409 || status === "busy") {
      let sample = (lastMetrics && lastMetrics.live) || {};
      try {
        const mr = await fetch("metrics", {headers: headers()});
        if (mr.ok) {
          const m = await mr.json();
          if (m && m.live) { sample = m.live; lastMetrics = m; }
        }
      } catch (e) { /* the 409 body has no phase */ }
      toast("warn", tr("model.busy", "Model is busy"), imageBlocksModel(sample)
        ? tr("model.imageBusy", "An image is generating. It finishes on its own.") : tr("model.stopFirstDot", "Stop the reply, then unload."));
    } else if (status === "unsupported") {
      toast("error", tr("model.unsupported", "Unload is not available"), "");
    } else {
      toast("error", failTitle, msg);
    }
  } catch (e) {
    toast("error", loadingNow ? tr("model.loadFailed", "Load failed") : tr("model.unloadFailed", "Unload failed"), tr("model.noAnswer", "The server did not answer."));
  } finally {
    modelOp = null;
    if (lastMetrics) render(lastMetrics); else modelButton({});
  }
};

// /metrics' disk block: a standing note while space is short, one toast per event (the server repeats danger events).
function renderDisk(d) {
  const el = $("disk-note");
  if (!el) return;
  const short = d && d.measured && (d.level === "warn" || d.level === "danger");
  if (!short) {
    el.hidden = true;
    const event = d && (d.event_at || d.at);
    if (event && event !== diskSeenAt && d.level === "ok") {
      diskSeenAt = event;
      toast("info", tr("disk.recovered", "Disk space recovered"), "", 6000);
    }
    return;
  }
  const vars = {free: fmt(d.free_gib, 1), total: fmt(d.total_gib, 1), volume: d.volume || "volume"};
  const title = d.level === "danger" ? tr("disk.danger", "Disk is critically full")
                                     : tr("disk.warn", "Disk is nearly full");
  const detail = tr("disk.detail", "{free} GiB free of {total} GiB on {volume}.", vars);
  el.hidden = false;
  el.dataset.level = d.level;
  el.textContent = title + " \u2014 " + detail;
  const event = d.event_at || d.at;
  if (event && event !== diskSeenAt) {
    diskSeenAt = event;
    toast(d.level === "danger" ? "error" : "warn", title, detail, 12000);
  }
}

function render(m) {
  const live = m.live || {}, hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {}, h = m.history || {};
  renderDisk(m.disk);
  const last = (m.requests || []).find((r) => r.kind !== "image");   // the text model's last request (image jobs aside)
  // the header pill. modelOp wins over "N queued": with parallel requests, queued stays up through ensure_loaded(),
  // and metrics stay "unloaded" until the engine is READY. An image job runs beside an unloaded text model,
  // on an engine of its own.
  // everything that runs at once, side by side: the text model's turn, the requests waiting, an image job (pillLanes);
  // the dot's colour is the busiest of them
  const lanes = pillLanes(live);
  const idle = live.state === "unloaded" ? tr("pill.unloaded", "Unloaded") : tr("pill.idle", "Idle");
  const state = lanes.some((l) => l[0] === "image") || live.state === "generating" ? "generating"
              : live.state === "reading" ? "reading" : live.queued > 0 ? "queued" : "idle";
  setPill(state, lanes.length ? lanes.map((l) => l[2]).join(" · ") : idle, false, lanes.map((l) => [l[0], l[1]]));
  pillLive = {lanes, idle};
  renderPillPop();
  modelButton(live);
  // issue #10: an engine that stopped in a request says why once (the server starts it again for the next one)
  const fail = m.engine_failure;
  if (fail && fail.at !== failureSeen) {
    if (failureSeen !== null || Date.now() / 1000 - fail.at < 600) toast("error", tr("engine.stopped", "The engine stopped"), fail.message, 15000);
    failureSeen = fail.at;
  }
  // Intel's compiler 2.27 to 2.30: the engine works around a bug of it (INFO igc_workaround); said once a version
  if (eng.igc_workaround && eng.igc_workaround !== "none" && store.get("igc-told", "") !== eng.igc_workaround) {
    store.set("igc-told", eng.igc_workaround);
    toast("warn", tr("igc.toast", "Intel's compiler slows the decode"), tr("igc.toastText", "IGC {version} has a bug XeWay works around; the decode of short prompts is up to 10% slower. For full speed, use Fedora 44 or 45 (their IGC is 2.32 or later), or install with Podman (Fedora 45 inside).", {version: eng.igc_workaround}), 12000,
          {label: tr("show", "Show"), run: () => showTab("about")});
  }
  // a kernel whose xe driver lacks the fix of CVE-2026-68264 (serve/kernel_check.py); said once a release
  if (m.xe_kernel && store.get("xekernel-told", "") !== m.xe_kernel) {
    store.set("xekernel-told", m.xe_kernel);
    toast("warn", tr("xekernel.toast", "Update the Linux kernel"), tr("xekernel.toastText", "Linux {version} lacks the fix of the xe driver's CVE-2026-68264: a GPU memory bind that is retried can crash the driver. Update the kernel. A container (Podman, incus) runs on the host's kernel, so update the host's.", {version: m.xe_kernel}), 15000,
          {label: tr("show", "Show"), run: () => showTab("about")});
  }
  // Ubuntu's 7.0.0 kernel (ABI 40 and later): the engine tells the user to leave it (INFO svm_workaround);
  // said once a release
  if (eng.svm_workaround && eng.svm_workaround !== "none" && store.get("svm-told", "") !== eng.svm_workaround) {
    store.set("svm-told", eng.svm_workaround);
    toast("warn", tr("svm.toast", "The xe driver's SVM is broken on this Linux kernel"), tr("svm.toastText", "Linux {version} has the xe driver's drm/pagemap bug (Ubuntu's 7.0.0 from ABI 40 on): a page its SVM moves can oops the kernel or leak memory silently. XeWay works around nothing; switch to Ubuntu 26.04's HWE kernel (linux-hwe-7.3), use Fedora 44 or 45, or stay on a kernel without the error (Ubuntu's 7.0.0-38 or earlier, or the build with the fix).", {version: eng.svm_workaround}), 15000,
          {label: tr("show", "Show"), run: () => showTab("about")});
  }
  if (tab === "monitor") renderMonitor(live, hw, st, eng, h, last, m.requests || [], m.totals, m.requests_kept, fail);
  if (tab === "monitor") renderConvCache(m.conversation_cache);
  // Windows: a GPU that supports hardware-accelerated GPU scheduling runs without it (serve/telemetry.py's hags);
  // said once a state ("disabled", then "pending_reboot" once it is turned on)
  if (m.hags && store.get("hags-told", "") !== m.hags) {
    store.set("hags-told", m.hags);
    toast("warn", hagsTitle(m.hags), hagsText(m.hags), 15000, {label: tr("show", "Show"), run: () => showTab("about")});
  }
  if (tab === "about") renderAbout(eng, hw, st, m.xe_kernel, m.hags);
}
function hagsTitle(state) {
  return state === "pending_reboot" ? tr("hags.rebootToast", "Restart Windows")
                                    : tr("hags.toast", "Turn on hardware-accelerated GPU scheduling");
}
function hagsText(state) {
  return state === "pending_reboot"
    ? tr("hags.rebootText", "Hardware-accelerated GPU scheduling is turned on in Windows' settings, but it takes effect only after Windows restarts.")
    : tr("hags.toastText", "The GPU supports Windows' hardware-accelerated GPU scheduling, but it is off. Turn it on in Settings > System > Display > Graphics > Default graphics settings (ms-settings:display-advancedgraphics), then restart Windows.");
}

// #596: the conversation cache - the prompt's state the engine keeps between requests (always), and the whole
// conversations it parks in RAM when "--conversation-cache-mib N" is in the run config's args (opt-in)
function since(t) {
  if (!t) return "";
  const s = Math.max(0, Date.now() / 1000 - t);
  return s < 60 ? tr("mon.justNow", "just now") : s < 3600 ? tr("mon.minAgo", "{n} min ago", {n: fmt(s / 60)})
                                                     : tr("mon.hAgo", "{n} h ago", {n: fmt(s / 3600, 1)});
}
function renderConvCache(c) {
  $("cc-card").hidden = !c;
  if (!c) return;                                  // an older server
  const pct = (a, b) => (b ? `${Math.min(100, (100 * a) / b)}%` : "0%");
  $("cc-bars").hidden = !c.enabled;
  if (c.enabled) {
    // the engine's default slots (9999) leave the count to the memory: the number parked alone, no bar
    const counted = c.slots && c.slots < 9999;
    $("cc-slots-text").textContent = counted ? `${fmt(c.parked)} / ${fmt(c.slots)}` : fmt(c.parked);
    $("cc-slots-bar").parentElement.hidden = !counted;
    $("cc-slots-bar").style.width = counted ? pct(c.parked, c.slots) : "0%";
    const budget = c.budget_mib * 1048576;
    $("cc-mem-text").textContent = `${gb(c.bytes)} / ${gb(budget)} GB`;
    $("cc-mem-bar").style.width = pct(c.bytes, budget);
  }
  $("cc-sum").textContent = c.requests ? tr("mon.ccSum", "{reused} of {requests} requests reused part of their prompt",
                                            {reused: fmt(c.requests_reused), requests: fmt(c.requests)}) : "";
  const share = c.prompt_tokens ? tr("mon.ccShare", " ({pct}% of all prompt tokens)", {pct: fmt((100 * c.reused_tokens) / c.prompt_tokens)}) : "";
  const event = !c.last_event ? null : c.last_event === "parked"
    ? tr("mon.ccParked", "Parked {n} tokens, {when}", {n: fmt(c.last_tokens), when: since(c.last_at)})
    : tr("mon.ccRestored", "Restored {n} tokens, {when}", {n: fmt(c.last_tokens), when: since(c.last_at)});
  facts($("cc-facts"), [
    [tr("mon.ccLast", "Last request"), c.last_prompt != null ? tr("mon.ccLastValue", "{reused} of {prompt} prompt tokens reused",
                                                                  {reused: fmt(c.last_reused || 0), prompt: fmt(c.last_prompt)}) : null],
    [tr("mon.ccSince", "Reused since start"), c.requests ? tr("mon.ccSinceValue", "{n} tokens{share}", {n: fmt(c.reused_tokens), share}) : null],
    [tr("mon.ccParks", "Parked / restored"), c.enabled ? `${fmt(c.parks)} / ${fmt(c.restores)}` +
      (c.evictions ? tr("mon.ccEvicted", " · {n} evicted", {n: fmt(c.evictions)}) : "") : null],
    [tr("mon.ccSwitch", "Last switch"), c.enabled ? event : null],
  ]);
  $("cc-note").textContent = c.enabled
    ? tr("mon.ccNoteOn", "A request that continues a parked conversation gets its state back instead of reading it again; the oldest goes when the slots or the memory are full.")
    : tr("mon.ccNoteOff", "The engine keeps the last conversation's state, so a follow-up reads only what is new. To keep several conversations (agents taking turns), add \"--conversation-cache-mib\", \"8192\" to the run config's args (docs/DETAILS.md).");
}

function renderTotals(t) {
  if (!t || !t.requests) return "";
  const since = new Date(t.since * 1000).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit"});
  const read = t.prompt_tokens - t.reused;
  const pSpeed = t.prompt_ms > 0 && read > 0 ? tr("mon.atRate", " at {rate} tok/s", {rate: fmt(read / (t.prompt_ms / 1000))}) : "";
  const oSpeed = t.decode_ms > 0 && t.output_tokens > 0 ? tr("mon.atRate", " at {rate} tok/s", {rate: fmt(t.output_tokens / (t.decode_ms / 1000), 1)}) : "";
  return tr("mon.totals", "Since {since}: {requests} requests · {read} prompt tokens read{prefill} ({reused} reused) · {written} written{decode}",
            {since, requests: fmt(t.requests), read: fmt(read), prefill: pSpeed, reused: fmt(t.reused), written: fmt(t.output_tokens), decode: oSpeed});
}
// the server's phase of a turn (serve/server.py), in the language of the moment; another one as the server says it
function phaseText(phase) {
  if (!phase) return tr("mon.generating", "Generating");
  const tool = /^writing a tool call: (.*)$/.exec(phase);
  if (tool) return tr("mon.phaseTool", "Writing a tool call: {name}", {name: tool[1]});
  const known = {thinking: () => tr("mon.phaseThinking", "Thinking"), answering: () => tr("mon.phaseAnswering", "Answering"),
                 "tool call complete": () => tr("mon.phaseToolDone", "Tool call complete"),
                 "reading the prompt": () => tr("pill.reading", "Reading prompt")};
  return known[phase] ? known[phase]() : phase[0].toUpperCase() + phase.slice(1);
}
// an image job's line on the state card: [label, detail, progress %]
function imageState(img) {
  // a tiled drawing's tile, the parts' fix's part; the steps only while they are what moves the bar
  const piece = img.pieces > 1 ? (img.piece_kind === "part" ? tr("img.partOf", "part {i} of {n}", {i: img.piece, n: img.pieces})
                                                            : tr("img.tileOf", "tile {i} of {n}", {i: img.piece, n: img.pieces})) : null;
  const label = img.label + (img.images > 1 ? ` · ${tr("img.nOf", "image {i} of {n}", {i: img.image, n: img.images})}` : "") +
    (piece ? ` · ${piece}` : "");
  const stepped = img.stage === "sampling" || img.stage === "decode";
  const detail = [stepped ? tr("img.step", "step {i}/{n}", {i: img.step, n: img.steps}) : null,
                  stepped && img.step_s != null ? `${fmt(img.step_s, 2)} s/step` : null,
                  `${fmt(img.elapsed_s, 0)} s`, img.size,
                  img.refs ? tr("img.refs", {one: "{n} reference", other: "{n} references"}, {n: img.refs}) : null]
    .filter(Boolean).join(" · ");
  return [label, detail, 100 * (img.progress || 0)];
}

// ------------------------------------------------------------------ the Monitor's parts (XeWay)
// Overview (the state, the streams, the conversation cache, MCP), XPUs (every card: dashboard.js) and Requests (the
// table and, for a row, its prompt and answer from the server's request monitor, GET /api/requests)
let monSub = "overview";
function showMonSub() {
  for (const b of document.querySelectorAll("#mon-tabs [data-mon]")) b.setAttribute("aria-selected", String(b.dataset.mon === monSub));
  for (const k of ["overview", "xpus", "requests"]) $(`mon-${k}`).hidden = k !== monSub;
  if (monSub === "requests") reqLoad();
  if (window.xewayDash) window.xewayDash.redraw();
}
for (const b of document.querySelectorAll("#mon-tabs [data-mon]")) b.onclick = () => showTab(b.dataset.mon === "overview" ? "monitor" : `monitor/${b.dataset.mon}`);

let reqRecords = null, reqPicked = null, reqDetail = null, reqPane = "input";
async function reqLoad() {                         // the monitor's records: matched to the table's rows by their start
  try {
    const r = await fetch("api/requests", {headers: headers(), cache: "no-store"});
    reqRecords = r.ok ? (await r.json()).requests || [] : null;
  } catch (e) { reqRecords = null; }
  $("req-monitor-note").textContent = reqRecords ? tr("mon.reqPick", "Click a request to see its prompt and answer.")
    : tr("mon.reqOff", "The request monitor is off (\"api_monitor\": false in the run config), so prompts and answers are not kept.");
}
function reqRecordAt(time) {
  let best = null;
  for (const r of reqRecords || []) if (Math.abs(r.started_at - time) < 1 && (!best || Math.abs(r.started_at - time) < Math.abs(best.started_at - time))) best = r;
  return best;
}
$("req-body").addEventListener("click", async (e) => {
  const row = e.target.closest("tr[data-req]");
  if (!row) return;
  reqPicked = row.dataset.req;
  for (const tr_ of $("req-body").querySelectorAll("tr[data-req]")) tr_.setAttribute("aria-selected", String(tr_ === row));
  await reqLoad();
  const rec = reqRecordAt(Number(reqPicked));
  if (!rec) {
    $("req-detail").hidden = true;
    toast("info", tr("mon.reqNone", "No prompt kept for this request"),
          reqRecords ? tr("mon.reqNoneText", "The request monitor keeps the last 100 API requests; this one is not among them.") : $("req-monitor-note").textContent);
    return;
  }
  try {
    const r = await fetch(`api/requests?id=${encodeURIComponent(rec.id)}`, {headers: headers(), cache: "no-store"});
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    reqDetail = await r.json();
  } catch (err) { toast("error", tr("mon.reqFailed", "The request could not be read"), String(err.message || err)); return; }
  reqShow();
});
$("req-detail-close").onclick = () => {
  $("req-detail").hidden = true; reqPicked = null;
  for (const tr_ of $("req-body").querySelectorAll("tr[data-req]")) tr_.removeAttribute("aria-selected");
};
for (const b of document.querySelectorAll("#req-detail-panes [data-pane]")) b.onclick = () => { reqPane = b.dataset.pane; reqShow(); };
// the detail: textContent only (a prompt and an answer are the API's callers' text, never markup)
function reqShow() {
  const d = reqDetail;
  if (!d) return;
  $("req-detail").hidden = false;
  $("req-detail-title").textContent = `${d.id} · ${d.path}`;
  $("req-detail-state").textContent = d.state;
  $("req-detail-state").className = `st-badge${d.state === "error" ? " st-badge--error" : d.state === "completed" ? "" : " st-badge--queued"}`;
  const s = (v) => (typeof v === "number" ? `${v.toFixed(2)} s` : null);
  const t = d.timings || {};
  facts($("req-detail-facts"), [
    [tr("mon.reqStarted", "Started"), d.started_at ? new Date(d.started_at * 1000).toLocaleString() : null],
    [tr("mon.reqWall", "Wall-clock"), s(d.wallclock_s)], [tr("mon.reqQueue", "Queue wait"), s(d.queue_s)],
    [tr("mon.reqLoad", "Model load"), s(d.load_s)], [tr("mon.reqFirst", "First token"), s(d.first_token_s)],
    [tr("mon.prefillRate", "Prefill t/s"), typeof t.prompt_per_second === "number" ? fmt(t.prompt_per_second) : null],
    [tr("mon.decodeRate", "Decode t/s"), typeof t.predicted_per_second === "number" ? fmt(t.predicted_per_second, 1) : null],
    ["HTTP", d.http_status != null ? String(d.http_status) : null], [tr("mon.reqStream", "Stream"), d.stream ? tr("about.on", "on") : tr("img.off", "off")]]);
  $("req-detail-error").hidden = !d.error;
  $("req-detail-error").textContent = d.error || "";
  for (const b of document.querySelectorAll("#req-detail-panes [data-pane]")) b.setAttribute("aria-selected", String(b.dataset.pane === reqPane));
  let value = d[reqPane] || (reqPane === "response" && d.stream ? tr("mon.reqStreamed", "A streamed response: see Output.") : tr("mon.reqEmpty", "Nothing kept."));
  if (reqPane === "output") { try { value = JSON.stringify(JSON.parse(value), null, 2); } catch (e) { /* not JSON: as it is */ } }
  $("req-detail-content").textContent = value;
  $("req-detail-note").textContent = d[`${reqPane}_truncated`] ? tr("mon.reqTruncated", "Kept up to 256K characters; the API's answer was not shortened.") : "";
}

function renderMonitor(live, hw, st, eng, h, last, requests, totals, kept, fail) {
  // model state. An image job on a card of its own (or the helper card) runs beside the chat: the row under it says
  // its state, and the state above stays the chat's. On the text model's card the job takes the state in its turn.
  // A local turn keeps metrics on "unloaded" for the whole engine start.
  // a job on the chat model's GPU, lent to the images (its live.image on_text), takes the state as on a shared card
  const beside = imageBeside() && !(live.image && live.image.on_text);
  const image = beside ? null : live.image;
  const imageNow = !beside && imageLive(live);
  const starting = modelOp === "load";
  const on = !modelOp && live.queued > 0 ? "queued" : image ? "generating" : live.state;
  for (const b of document.querySelectorAll("#state-badges .st-badge")) {
    const lit = (b.dataset.s === on || (!image && b.dataset.s === live.state)) && !(starting && b.dataset.s === "unloaded");
    b.classList.toggle("on", lit);
  }
  const prog = $("state-progress");
  const auxNow = ((lastMetrics && lastMetrics.image_aux) || []).filter(d => d.status === "downloading");
  let label = tr("mon.waiting", "Waiting for a request"), detail = "", pct = 0;
  if (image) {
    [label, detail, pct] = imageState(image);
    delete prog.dataset.tone;
  } else if (modelOp === "load") {
    label = tr("mon.loading", "Loading");
    delete prog.dataset.tone;
    detail = tr("mon.loadingDetail", "The model is loading.");
  } else if (imageNow) {
    label = tr("img.generating", "Generating image");
    delete prog.dataset.tone;
    detail = tr("model.imageBusy", "An image is generating. It finishes on its own.");
  } else if (modelOp === "unload") {
    label = tr("mon.unloading", "Unloading");
    delete prog.dataset.tone;
    detail = tr("mon.unloadingDetail", "Freeing the GPU.");
  } else if (live.state === "reading") {
    label = tr("pill.reading", "Reading prompt");
    prog.dataset.tone = "info";
    if (live.prompt_total) {
      pct = (100 * live.prompt_read) / live.prompt_total;
      detail = tr("mon.readProgress", "{read} / {total} tokens · {pct}%", {read: fmt(live.prompt_read), total: fmt(live.prompt_total), pct: fmt(pct)});
    } else {
      detail = tr("chat.tokens", "{n} tokens", {n: fmt(live.prompt_tokens)});
    }
  } else if (live.state === "generating") {
    label = phaseText(live.phase);
    delete prog.dataset.tone;
    pct = live.max_tokens ? Math.min(100, (100 * live.generated) / live.max_tokens) : 0;
    detail = tr("mon.genProgress", "{n} tokens · {rate} tok/s", {n: fmt(live.generated), rate: fmt(live.tok_s, 1)});
  } else if (live.state === "unloaded") {
    label = tr("pill.unloaded", "Unloaded");
    delete prog.dataset.tone;
    detail = tr("mon.unloadedDetail", "Load brings it back. A message does too.");
  } else if (auxNow.length) {   // the image tools' weights the server is downloading (image_aux)
    const got = auxNow.reduce((a, d) => a + (d.bytes || 0), 0), all = auxNow.reduce((a, d) => a + (d.total || 0), 0);
    label = tr("mon.auxDownloading", "Downloading the image tools' weights");
    prog.dataset.tone = "info";
    pct = all ? (100 * got) / all : 0;
    detail = `${auxNow.map(d => d.name).join(", ")} · ${fmt(got / 1048576, 0)} / ${fmt(all / 1048576, 0)} MiB`;
  } else if (last) {
    delete prog.dataset.tone;
    detail = last.decode_tok_s ? tr("mon.lastAt", "last: {n} tokens at {rate} tok/s", {n: fmt(last.output_tokens), rate: fmt(last.decode_tok_s, 1)})
                               : tr("mon.last", "last: {n} tokens", {n: fmt(last.output_tokens)});
  }
  if (fail && live.state === "idle") {   // issue #10: the last engine that stopped, until a request runs again
    label = tr("engine.stoppedAt", "Engine stopped at {time}", {time: new Date(fail.at * 1000).toLocaleTimeString()});
    detail = fail.message;
    for (const b of document.querySelectorAll("#state-badges .st-badge")) b.classList.toggle("on", b.dataset.s === "error");
  }
  $("state-label").textContent = label;
  $("state-detail").textContent = detail;
  $("state-bar").style.width = `${pct}%`;
  const side = beside && (live.image || imageBusy);
  $("state-image").hidden = !side;
  if (side) {
    const [l, d, p] = live.image ? imageState(live.image) : [tr("img.generating", "Generating image"), "", 0];
    $("state-image-label").textContent = `${tr("gpu.image", "Image")} · ${l}`;
    $("state-image-detail").textContent = d;
    $("state-image-bar").style.width = `${p}%`;
  }

  // recent requests
  const body = $("req-body");
  if (!requests.length) {
    body.innerHTML = `<tr><td colspan="9" class="muted">${esc(tr("mon.noRequests", "No requests yet"))}</td></tr>`;
  } else {
    const badge = {stop: ["", tr("tool.done", "Done")], length: ["", tr("drawer.maxTokens", "Max tokens")],
                   cancel: ["st-badge--queued", tr("chat.stopped", "Stopped")], disconnect: ["st-badge--queued", tr("mon.closed", "Closed")],
                   error: ["st-badge--error", tr("tool.error", "Error")], timeout: ["st-badge--queued", tr("mon.timeout", "Timeout")]};
    body.innerHTML = requests.slice(0, reqShowAll ? requests.length : 12).map((r) => {
      const [cls, text] = badge[r.finish] || ["", r.finish || "–"];
      const t = new Date(r.time * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
      if (r.kind === "image") {   // an image job: its size, references and stages in place of the token columns
        const what = [r.edit ? tr("img.rowEdit", "Edit {size}", {size: r.size}) : tr("img.rowImage", "Image {size}", {size: r.size}),
                      r.n > 1 ? tr("img.rowCount", {one: "{n} image", other: "{n} images"}, {n: r.n}) : null,
                      r.refs ? tr("img.refs", {one: "{n} reference", other: "{n} references"}, {n: r.refs}) : null].filter(Boolean).join(" · ");
        const stages = r.error ? r.error
          : [r.text_encode_ms != null ? tr("img.stageText", "text {s} s", {s: fmt(r.text_encode_ms / 1000, 1)}) : null,
             r.sampling_s != null ? tr("img.stageSampling", "sampling {s} s", {s: fmt(r.sampling_s, 1)}) : null,
             r.vae_decode_s != null ? tr("img.stageVae", "VAE {s} s", {s: fmt(r.vae_decode_s, 1)}) : null].filter(Boolean).join(" · ");
        return `<tr data-req="${r.time}"><td>${esc(t)}</td><td><span class="st-badge ${cls}">${esc(text)}</span> <span class="st-badge st-badge--reading">${esc(tr("img.badge", "Image"))}</span></td>
          <td colspan="6" class="req-image${r.error ? " req-image--error" : ""}">${esc(what)}${stages ? ` <span class="muted">· ${esc(stages)}</span>` : ""}</td>
          <td class="num">${fmt(r.seconds != null ? r.seconds : r.duration_s, 1)} s</td></tr>`;
      }
      const proj = r.projection == null ? "" : ` <span class="st-badge${r.projection ? " st-badge--reading" : ""}" title="${esc(r.projection ? tr("mon.projOn", "experimental speed projection on") : tr("mon.projOff", "experimental speed projection off"))}">${r.projection ? "ESP" : esc(tr("mon.stock", "stock"))}</span>`;
      // #588: the VRAM share; the PCIe share (--pcie-frac) beside it when there is one
      const hit = r.hit_rate == null ? "–" : `${(r.hit_rate * 100).toFixed(1)}%` +
        (r.pcie_share ? ` <span class="muted" title="${esc(tr("mon.pcieShare", "routed experts the GPU read over PCIe (--pcie-frac) or another GPU computed"))}">+${(r.pcie_share * 100).toFixed(1)}% PCIe</span>` : "") +
        // the experts below VRAM: taken from the RAM copy and read from the model files (the SSD), as the engine counts them
        ([r.ram_blobs ? `RAM ${fmt(r.ram_blobs)}` : null,
          r.file_blobs ? `SSD ${fmt(r.file_blobs)}${r.file_mb ? ` (${fmt(r.file_mb / 1000, 1)} GB)` : ""}` : null]
          .filter(Boolean).map((t) => ` <span class="muted" title="${esc(tr("mon.belowVram", "experts taken from the RAM copy and read from the model files"))}">${t}</span>`).join(""));
      // Reused tokens are not prefetched again. Match the Monitor's existing Prefill metric.
      const fresh = r.prompt_tokens == null ? null : Math.max(0, r.prompt_tokens - (r.reused || 0));
      const prefillRate = fresh > 0 && r.prompt_ms > 0 ? fresh / (r.prompt_ms / 1000) : null;
      return `<tr data-req="${r.time}"${String(r.time) === reqPicked ? ' aria-selected="true"' : ""}><td>${esc(t)}</td><td><span class="st-badge ${cls}">${esc(text)}</span>${proj}</td><td class="num">${fmt(r.prompt_tokens)}</td>
        <td class="num">${fmt(r.reused)}</td><td class="num">${fmt(r.output_tokens)}</td><td class="num">${fmt(prefillRate)}</td><td class="num">${fmt(r.decode_tok_s, 1)}</td>
        <td class="num">${hit}</td><td class="num">${fmt(r.duration_s, 1)} s</td></tr>`;
    }).join("");
  }
  const all = $("req-all");
  kept = kept == null ? requests.length : kept;
  all.hidden = kept <= 12;
  all.textContent = reqShowAll ? tr("mon.showFewer", "Show fewer") : tr("mon.showAll", "Show all ({n})", {n: kept});
  $("req-wrap").classList.toggle("all", reqShowAll);
  $("req-totals").textContent = renderTotals(totals);
}

function facts(el, rows) {
  el.innerHTML = rows.filter((r) => r[1] != null && r[1] !== "").map(([k, v, copy]) =>
    `<dt>${esc(k)}</dt><dd>${copy ? `<code>${esc(v)}</code><button class="st-btn st-btn--icon" data-copy="${esc(v)}" aria-label="${esc(tr("chat.copy", "Copy"))}">${icon("copy")}</button>` : esc(v)}</dd>`).join("");
}
// INFO cvec=block-project:0-47[:singleL] | project:A-B[:singleL] | add:A-B | 0
function projectionText(c) {
  if (!c || c === "0" || c === 0) return null;
  const [mode, range, single] = String(c).split(":");
  const [a, b] = (range || "").split("-");
  const vars = {a, b, single: single ? tr("about.projSingle", " (layer {n}'s direction)", {n: single.replace("single", "")}) : ""};
  return mode === "project" || mode === "block-project"
    ? tr("about.projProject", "Refusal-removal projection control vector on layers {a}–{b}{single}. Toggle per chat in Settings.", vars)
    : tr("about.projAdd", "Additive refusal-removal control vector on layers {a}–{b}{single}. Toggle per chat in Settings.", vars);
}
// the picture reader that serves: where it runs and how many tokens a picture becomes (an older server: on or off)
function visionText(eng) {
  const v = eng.vision;
  if (v === undefined) return eng.images ? tr("about.on", "on") : tr("img.off", "off");
  if (!v) return tr("img.off", "off");
  if (v.error) return tr("about.visionOff", "off: {error}", {error: v.error});
  const vars = {n: fmt(v.max_tokens), fallback: v.fallback ? tr("about.visionFallback", " (the configured encoder did not start: {why})", {why: v.fallback}) : ""};
  return /GPU/.test(v.encoder || "") ? tr("about.visionGpu", "on the GPU, up to {n} tokens a picture{fallback}", vars)
                                     : tr("about.visionCpu", "on the CPU, up to {n} tokens a picture{fallback}", vars);
}
// one row a model, the default first: its quantizations, steps and whether it edits
function imageModelRows(models) {
  if (!Array.isArray(models)) return [];
  const title = tr("about.imageGen", "Image generation");
  if (!models.length) return [[title, tr("img.off", "off")]];
  return models.map((m, i) => [i ? "" : title,
    `${m.id}${i ? "" : ` ${tr("drawer.thinkDefault", "(default)")}`}: ${[m.quant ? `DiT ${m.quant}` : null,
      m.text_quant ? tr("about.textEncoder", "text encoder {quant}", {quant: m.text_quant}) : null,
      m.steps ? tr("about.steps", "{n} steps", {n: m.steps}) : null, m.edits ? tr("about.edits", "edits images") : null].filter(Boolean).join(", ")}`]);
}
// How the GPUs share the work (/metrics hardware.gpus: each card's roles, layer split stage and replica, from
// serve/server.py's gpu_roles; engine.image_gpu: where the image jobs run): a sentence, then a row for each card
function gpuPlanRows(eng, hw, st) {
  const title = tr("about.gpuPlan", "GPUs");
  const images = Array.isArray(eng.image_models) && eng.image_models.length > 0, where = eng.image_gpu || "";
  let cards = Array.isArray(hw.gpus) ? hw.gpus : [];
  if (!cards.length) {                       // one card (or an older server): the text model's, the images on it too
    if (!st.gpu_name) return [];
    cards = [{index: 0, name: st.gpu_name, mem_total: hw.gpu_mem_total, roles: ["text", ...(images ? ["image"] : [])]}];
  }
  const has = (r) => cards.filter((c) => (c.roles || []).includes(r));
  const text = has("text"), stages = new Set(text.map((c) => c.stage).filter((x) => x != null)).size;
  const replicas = new Set(text.map((c) => c.replica).filter((x) => x != null)).size;
  const parts = [];
  if (replicas > 1) parts.push(tr("about.gpuPlanReplicas", "the text model runs as {n} copies, the requests shared between them", {n: replicas}));
  else if (has("prefill").length && has("decode").length) parts.push(tr("about.gpuPlanSplitServe", "prefill and decode on different GPUs"));
  else if (stages > 1) parts.push(tr("about.gpuPlanStages", "the text model's layers shared by {n} GPUs", {n: stages}));
  if (images && where === "separate" && !parts.length && text.length === 1) {
    parts.push(tr("about.gpuPlanApart", "text and images on GPUs of their own, side by side"));
  } else if (images) {
    parts.push(where === "separate" ? tr("about.gpuPlanSeparate", "the images on a GPU of their own, beside the text")
             : where === "helper" ? tr("about.gpuPlanHelper", "the images on the text model's helper GPU, lent to them for each image")
             : cards.length === 1 ? tr("about.gpuPlanOneBoth", "text and images on one GPU, in turn")
             : tr("about.gpuPlanShared", "the images on the text model's GPU, in turn"));
  } else if (cards.length === 1) {
    parts.push(tr("about.gpuPlanOneText", "the text model on one GPU"));
  }
  if (!parts.length) parts.push(tr("about.gpuPlanText", "the text model on {n} GPUs", {n: text.length}));
  const sentence = parts.join(tr("about.gpuPlanAnd", "; "));
  const roleName = (c, r) => {
    const name = ROLES[r] ? ROLES[r]() : r;
    if (r !== "text") return r === "helper" && where === "helper" ? tr("about.gpuPlanLent", "{role} (lent to the images)", {role: name}) : name;
    const more = [c.replica != null && replicas > 1 ? tr("gpu.replica", "Replica {n}", {n: c.replica + 1}) : null,
                  c.stage != null && stages > 1 ? tr("gpu.stage", "Stage {n}", {n: c.stage + 1}) : null].filter(Boolean);
    return more.length ? tr("about.gpuPlanRole", "{role} ({more})", {role: name, more: more.join(tr("about.gpuPlanComma", ", "))}) : name;
  };
  return [[title, sentence], ...cards.map((c) => ["", `GPU ${c.index ?? 0} · ${String(c.name || "").replace(/ at [0-9a-f:.]+$/i, "")}` +
    `${c.mem_total ? `, ${gb(c.mem_total, 0)} GB` : ""}: ${(c.roles || []).filter((r) => r !== "text" || !(c.roles || []).some((x) => x === "prefill" || x === "decode"))
      .map((r) => roleName(c, r)).join(tr("about.gpuPlanComma", ", "))}`])];
}
// a GPU's roles in About's plan (gpuPlanRows): its names from the GPU tabs' words. XeWay: this was referenced but not
// defined, so About stopped at the plan on a machine with more than one card and left its cards empty
const ROLES = {text: () => tr("gpu.text", "Text"), image: () => tr("gpu.image", "Image"), helper: () => tr("gpu.helper", "Helper"),
               prefill: () => tr("gpu.prefill", "Prefill"), decode: () => tr("gpu.decode", "Decode")};
function renderAbout(eng, hw, st, xeKernel, hags) {
  const kv = {int8: tr("about.kv8", "8-bit"), q4_0: tr("about.kv4", "4-bit (Hadamard-rotated)"), fp16: tr("about.kv16", "16-bit")}[eng.kv] || eng.kv;
  const drafts = Math.max(0, (eng.mtp_max || eng.spec) - 1);
  facts($("facts-engine"), [
    [tr("switch.model", "Model"), health.model_label || eng.model],
    // XeWay: its version, then the release that runs and when it was built ("1.0.1 · release xeway-r12-qwen4, 2026-12-04")
    ["XeWay", xewayWords()],
    [tr("about.engine", "Engine"), eng.version ? `XeStrata ${eng.version}` : tr("about.fromSource", "built from source")],
    [tr("about.context", "Context"), eng.max_context ? tr("chat.tokens", "{n} tokens", {n: fmt(eng.max_context)}) : null],
    [tr("about.kv", "KV cache"), !kv ? null : eng.kv_resident
      ? tr("about.kvStreamed", "{kv}, streamed: {n} positions per layer in VRAM, the rest in RAM", {kv, n: fmt(eng.kv_resident)})
      : tr("about.kvAll", "{kv}, all in VRAM", {kv})],
    [tr("mon.expertsVram", "Experts in VRAM"), eng.expert_slots ? `${fmt(eng.expert_slots)} (${gb((eng.expert_cache_mib || 0) * 1048576)} GB)` : null],
    [tr("about.spec", "Speculation"), !eng.spec ? null : eng.lookup ? tr("about.specLookup", "MTP drafts up to {n} tokens, prompt lookup on", {n: drafts})
                                                                     : tr("about.specMtp", "MTP drafts up to {n} tokens", {n: drafts})],
    ...gpuPlanRows(eng, hw, st),
    [tr("about.vision", "Reading images"), visionText(eng)],
    ...imageModelRows(eng.image_models),
    [tr("about.projection", "Refusal removal"), projectionText(eng.cvec)],
    [tr("igc.label", "Intel compiler"), eng.igc_workaround && eng.igc_workaround !== "none" ? tr("igc.about", "IGC {version} has a bug (2.27 to 2.30 miscompile some reads for Xe2 and later GPUs); XeWay works around it, the decode of short prompts up to 10% slower. For full speed, use Fedora 44 or 45 (their IGC is 2.32 or later), or install with Podman (Fedora 45 inside).", {version: eng.igc_workaround}) : null],
    [tr("xekernel.label", "Linux kernel"), xeKernel ? tr("xekernel.about", "Linux {version} lacks the fix of the xe driver's CVE-2026-68264 (a GPU memory bind that is retried can crash the driver). Update the kernel; a container (Podman, incus) runs on the host's kernel.", {version: xeKernel}) : null],
    [tr("hags.label", "GPU scheduling"), hags ? hagsText(hags) : null],
    [tr("svm.label", "xe driver's SVM"), eng.svm_workaround && eng.svm_workaround !== "none" ? tr("svm.about", "Linux {version} has the xe driver's drm/pagemap bug (Ubuntu's 7.0.0 from ABI 40 on): a page its SVM moves can oops the kernel or leak memory silently. XeWay works around nothing here; switch to Ubuntu 26.04's HWE kernel (linux-hwe-7.3), use Fedora 44 or 45, or stay on a kernel without the error (Ubuntu's 7.0.0-38 or earlier, or the build with the fix).", {version: eng.svm_workaround}) : null],
  ]);
  facts($("facts-hw"), [
    ["GPU", st.gpu_name ? `${st.gpu_name}${hw.gpu_mem_total ? `, ${gb(hw.gpu_mem_total, 0)} GB` : ""}` : tr("about.gpuUnreadable", "not readable (xe driver)")],
    ["CPU", !st.cpu_name ? null : st.threads ? tr("about.cpuThreads", "{name}, {threads} threads", {name: st.cpu_name, threads: st.threads}) : st.cpu_name],
    ["RAM", hw.ram_total ? `${gb(hw.ram_total, 0)} GB` : null],
  ]);
  const base = location.origin;
  facts($("facts-api"), [
    [tr("about.openaiUrl", "OpenAI base URL"), `${base}/v1`, true],
    [tr("about.anthropicUrl", "Anthropic base URL"), base, true],
    [tr("about.modelName", "Model name"), eng.model, true],
  ]);
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-copy]");
  if (b) copyText(b.dataset.copy, b);
});
$("req-all").addEventListener("click", () => { reqShowAll = !reqShowAll; if (lastMetrics) render(lastMetrics); });

// ------------------------------------------------------------------ a newer release (GET/POST /update)
// The server asks GitHub (at most every six hours, or now from the button); this page never leaves this server.
// ------------------------------------------------------------------ About > Model terms, Licenses (GET /v1/licenses/*)
for (const b of document.querySelectorAll("#about-tabs [data-about]")) b.onclick = () => showTab(b.dataset.about === "overview" ? "about" : `about/${b.dataset.about}`);
function showAboutSub() {
  for (const b of document.querySelectorAll("#about-tabs [data-about]")) b.setAttribute("aria-selected", String(b.dataset.about === aboutSub));
  for (const k of ["overview", "terms", "licenses"]) $(`about-${k}`).hidden = k !== aboutSub;
  if (aboutSub === "terms") loadTerms();
  if (aboutSub === "licenses") loadLicenses();
}
// one license text, folded: its name and where it is published
function textBlock(t) {
  const link = t.url ? ` · <a href="${esc(t.url)}" target="_blank" rel="noopener noreferrer">${esc(tr("terms.original", "original"))}</a>` : "";
  return t.text != null
    ? `<details><summary>${esc(t.name)}${t.source ? ` (${esc(t.source)})` : ""}</summary><pre>${esc(t.text)}</pre></details>${link ? `<p class="muted small">${link.slice(3)}</p>` : ""}`
    : `<p class="muted small">${esc(t.name)}: ${esc(tr("terms.notHere", "not on this PC yet"))}${link}</p>`;
}
const TERM_ROLES = {model: () => tr("terms.roleModel", "Text model"), mmproj: () => tr("terms.roleMmproj", "Picture reader of the text model"),
  image: () => tr("terms.roleImage", "Image model"), tool: () => tr("terms.roleTool", "Image tool"), lora: () => tr("terms.roleLora", "LoRA"),
  translation: () => tr("terms.roleTranslation", "Translation model"),
  refusal_removal: () => tr("about.projection", "Refusal removal"),
  speed_projection: () => tr("about.projection", "Refusal removal")};
let termsTimer = null;
async function loadTerms() {
  let got;
  try {
    const r = await fetch("v1/licenses/models", {headers: headers()});
    if (!r.ok) return;
    got = await r.json();
  } catch (e) { return; }
  const el = $("terms-list");
  el.innerHTML = (got.models || []).map((m) => {
    const role = (TERM_ROLES[m.role] || (() => m.role))();
    if (m.own) {
      return `<div class="st-card"><span class="card-title">${esc(role)} · ${esc(m.name)}${m.model ? ` (${esc(m.model)})` : ""}</span>
        <p class="muted">${esc(tr("terms.own", "A file of your own: its terms are those of whoever made it."))}</p>
        ${m.source ? `<p class="small">${esc(tr("terms.fetchedFrom", "Fetched from"))} <a href="${esc(m.source)}" target="_blank" rel="noopener noreferrer">${esc(m.source)}</a></p>` : ""}</div>`;
    }
    const head = [m.title, m.tool, m.model].filter(Boolean).join(" · ");
    const rows = [
      [tr("terms.repo", "Published as"), m.repo],
      [tr("terms.by", "By"), m.maker || m.by],
      [tr("terms.revision", "Revision"), m.revision ? String(m.revision).slice(0, 12) : null],
      [tr("terms.license", "License"), m.license],
      [tr("terms.cardLicense", "The model card's license field"), m.card_license],
      [tr("terms.agreed", "You agreed to it"), m.agreed],
    ].filter((r) => r[1]);
    return `<div class="st-card"><span class="card-title">${esc(role)}${head ? ` · ${esc(head)}` : ""}</span>
      <dl class="facts">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>
      ${m.card ? `<p class="small"><a href="${esc(m.card)}" target="_blank" rel="noopener noreferrer">${esc(tr("terms.card", "The model card"))}</a></p>` : ""}
      ${(m.texts || []).map(textBlock).join("") || `<p class="muted small">${esc(tr("terms.noText", "Its publisher gives no text of the license beside the name above."))}</p>`}</div>`;
  }).join("") || `<p class="muted">${esc(tr("terms.none", "No model is set up."))}</p>`;
  clearTimeout(termsTimer);
  if (got.fetching && tab === "about" && aboutSub === "terms") termsTimer = setTimeout(loadTerms, 5000);   // the texts being fetched
}
let licensesLoaded = false;
async function loadLicenses() {
  if (licensesLoaded) return;
  let got;
  try {
    const r = await fetch("v1/licenses/software", {headers: headers()});
    if (!r.ok) return;
    got = await r.json();
  } catch (e) { return; }
  licensesLoaded = true;
  const part = (p) => {
    const rows = [[tr("terms.version", "Version"), p.version], [tr("terms.license", "License"), p.license],
                  [tr("lic.carried", "In this build"), p.bundled === false ? tr("lic.notCarried", "not carried: opened where you installed it, under its maker's terms") : null]]
      .filter((r) => r[1]);
    return `<div class="st-card"><span class="card-title">${esc(p.name)}</span>
      <dl class="facts">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>
      ${p.source ? `<p class="small"><a href="${esc(p.source)}" target="_blank" rel="noopener noreferrer">${esc(p.source)}</a></p>` : ""}
      ${(p.texts || []).map(textBlock).join("")}</div>`;
  };
  $("lic-list").innerHTML = part(got.xestrata) +
    `<h3>${esc(tr("lic.free", "Free software"))}</h3>` + (got.free || []).map(part).join("") +
    ((got.nonfree || []).length ? `<h3>${esc(tr("lic.nonfree", "Not free software"))}</h3>` + got.nonfree.map(part).join("") : "");
}

async function loadUpdate(force = false) {
  let u;
  try {
    const r = await fetch("update", force ? {method: "POST", headers: headers(true), body: "{}"} : {headers: headers()});
    if (!r.ok) return false;
    u = await r.json();
  } catch (e) { return false; /* an older server: no check */ }
  renderUpdate(u);
  if (u.newer && store.get("update-told", "") !== u.tag) {   // once for each release
    store.set("update-told", u.tag);
    toast("info", tr("update.out", "XeStrata {tag} is out", {tag: u.tag}), tr("update.outText", "About > Updates says how to update."), 8000,
          {label: tr("show", "Show"), run: () => showTab("about")});
  }
  return true;
}
function renderUpdate(u) {
  const when = u.checked_at ? new Date(u.checked_at * 1000).toLocaleString([], {dateStyle: "medium", timeStyle: "short"}) : null;
  facts($("facts-update"), [
    [tr("update.version", "This version"), xewayWords() || (u.current ? `xe${u.current}` : null)],
    [tr("update.latest", "Latest release"), u.tag ? `${u.tag} ${u.newer ? tr("update.newer", "(newer)") : tr("update.isLatest", "(up to date)")}` : null],
    [tr("update.checked", "Checked"), when ? `${when}${u.automatic ? "" : ` ${tr("update.autoOffNote", "(automatic checks off)")}`}`
                                           : (u.automatic ? tr("update.notYet", "not yet") : tr("update.autoOff", "automatic checks off"))],
  ]);
  $("update-dot").hidden = !u.newer;
  $("update-how").hidden = !u.newer;
  if (u.newer) {
    $("update-how").innerHTML = `<a href="${esc(u.url)}" target="_blank" rel="noopener noreferrer">${esc(tr("update.notes", "Release notes of {tag}", {tag: u.tag}))}</a>. ` +
                                esc(tr("update.how", "To update: {how}.", {how: u.how}));
  }
  $("update-msg").textContent = u.error || "";
}
$("update-check").onclick = async () => {
  $("update-check").disabled = true;
  $("update-msg").textContent = tr("update.checking", "Checking…");
  if (!await loadUpdate(true)) $("update-msg").textContent = tr("model.noAnswer", "The server did not answer.");
  $("update-check").disabled = false;
};

// ------------------------------------------------------------------ MCP servers (GET /mcp)
// Tools from the MCP servers in the run config: the chat offers them to the model (opt-in per request,
// "strata_mcp": true, which only this page sends); the Monitor lists the servers and what they offer.
let mcpInfo = {servers: [], tools: 0}, mcpRetry = null;
async function loadMcp() {
  try {
    const r = await fetch("mcp", {headers: headers()});
    if (!r.ok) return;
    mcpInfo = await r.json();
  } catch (e) { return; /* an older server: no MCP */ }
  renderMcp();
  clearTimeout(mcpRetry);                          // right after the start, servers may still be starting (npx downloads)
  if ((mcpInfo.servers || []).some((s) => s.status === "starting")) mcpRetry = setTimeout(loadMcp, 3000);
}
const MCP_STATE = {ready: ["st-badge--generating", () => tr("mon.mcpConnected", "Connected")],
                   starting: ["st-badge--reading", () => tr("mon.mcpStarting", "Starting")],
                   failed: ["st-badge--error", () => tr("mon.mcpFailed", "Failed")], stopped: ["st-badge--queued", () => tr("chat.stopped", "Stopped")],
                   idle: ["", () => tr("mon.mcpWaiting", "Waiting")]};
function renderMcp() {
  const servers = mcpInfo.servers || [];
  $("mcp-card").hidden = !servers.length;
  $("mcp-row").hidden = !servers.length;
  const ready = servers.filter((s) => s.status === "ready" || s.status === "stopped");
  $("mcp-sum").textContent = servers.length ? tr("mon.mcpSum", "{tools} tools · {ready} of {servers} servers connected",
                                                {tools: fmt(mcpInfo.tools), ready: ready.length, servers: servers.length}) : "";
  $("mcp-row-sub").textContent = mcpInfo.tools ? tr("drawer.mcpTools", "{n} tools from {names}; the model calls them when it decides to",
                                                    {n: fmt(mcpInfo.tools), names: ready.map((s) => s.name).join(", ")})
                                               : tr("drawer.mcpNone", "no server is connected yet (see the Monitor)");
  $("mcp-list").innerHTML = servers.map((s) => {
    const [cls, label] = MCP_STATE[s.status] || ["", () => s.status];
    const text = label();
    const info = s.info && s.info.name ? ` · ${s.info.name}${s.info.version ? ` ${s.info.version}` : ""}` : "";
    return `<div class="mcp-server"><div class="mcp-server__head"><span class="st-badge ${cls}">${esc(text)}</span>` +
      `<strong>${esc(s.name)}</strong><span class="muted small">${esc(s.transport)} · ${esc(tr("mon.mcpTools", "{n} tools", {n: fmt(s.tools.length)}))}${esc(info)}</span></div>` +
      (s.error ? `<div class="msg-error">${esc(s.error)}</div>` : "") +
      (s.tools.length ? `<div class="mcp-server__tools">${s.tools.map((t) => `<span class="chip" title="${esc(t.description || "")}">${esc(t.tool)}</span>`).join("")}</div>` : "") +
      `</div>`;
  }).join("");
}

// ------------------------------------------------------------------ Skills (GET / POST /skills, serve/skills.py)
// Agent Skills' SKILL.md files the user adds here (kept in the server's data folder, the same from every browser) and
// XeStrata's own (the image tools'): each switched on or off; the user's added, edited, imported and deleted.  The
// chat sends "xestrata_skills": true while one of the user's is on: the model sees their names and reads the bodies it
// needs with load_skill.
let skillsInfo = {skills: [], broken: []};
async function loadSkills() {
  try {
    const r = await fetch("skills", {headers: headers()});
    if (!r.ok) return;
    skillsInfo = await r.json();
  } catch (e) { return; /* an older server: no skills */ }
  renderSkills();
}
async function skillsPost(body) {
  const r = await fetch("skills", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
  skillsInfo = j;
  renderSkills();
  return j;
}
function skillRow(s) {
  const row = document.createElement("div");
  row.className = "skill-row";
  row.innerHTML = `<div class="skill-row__text"><span class="skill-row__name"></span><span class="muted small"></span>` +
    `<div class="skill-row__acts"></div></div><button class="st-toggle" role="switch"></button>`;
  row.querySelector(".skill-row__name").textContent = s.name;
  row.querySelector(".muted").textContent = s.description;
  const sw = row.querySelector(".st-toggle");
  sw.setAttribute("aria-checked", String(!!s.on));
  sw.setAttribute("aria-label", tr("skills.switch", "Use {name}", {name: s.name}));
  sw.onclick = async () => {
    try { await skillsPost({action: "switch", name: s.name, on: !s.on}); } catch (e) { toast("error", s.name, String(e.message || e), 6000); }
  };
  const acts = row.querySelector(".skill-row__acts");
  const btn = (label, fn) => { const b = document.createElement("button"); b.type = "button"; b.className = "st-btn st-btn--secondary"; b.textContent = label; b.onclick = fn; acts.appendChild(b); };
  btn(s.builtin ? tr("skills.view", "View") : tr("skills.edit", "Edit"), () => openSkill(s.name, s.builtin));
  if (!s.builtin) btn(tr("skills.delete", "Delete"), async () => {
    if (!confirm(tr("skills.deleteAsk", "Delete the skill {name}?", {name: s.name}))) return;
    try { await skillsPost({action: "delete", name: s.name}); } catch (e) { toast("error", s.name, String(e.message || e), 6000); }
  });
  return row;
}
function renderSkills() {
  const all = skillsInfo.skills || [];
  const mine = all.filter((s) => !s.builtin), own = all.filter((s) => s.builtin);
  const list = $("skills-list");
  list.replaceChildren(...mine.map(skillRow));
  for (const b of skillsInfo.broken || []) {
    const e = document.createElement("div");
    e.className = "msg-error small";
    e.textContent = `${b.name}: ${b.error}`;
    list.appendChild(e);
  }
  if (!mine.length && !(skillsInfo.broken || []).length) {
    const e = document.createElement("span");
    e.className = "muted small";
    e.textContent = tr("skills.none", "No skill is added yet.");
    list.appendChild(e);
  }
  $("skills-own-list").replaceChildren(...own.map(skillRow));
  $("skills-own-sum").textContent = tr("skills.ownN", "XeWay's skills ({n}; they can be switched off)", {n: own.length});
  $("skills-dir").textContent = skillsInfo.dir ? tr("skills.dir", "Kept in {dir}", {dir: skillsInfo.dir}) : "";
}
const SKILL_TEMPLATE = "---\nname: my-skill\ndescription: What it does, and when the model should read it.\n---\n" +
  "Write the instructions here.\n";
async function openSkill(name, builtin) {
  let text = SKILL_TEMPLATE;
  if (name) {
    try {
      const r = await fetch("skills/" + encodeURIComponent(name), {headers: headers()});
      const j = await r.json();
      if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
      text = j.text;
    } catch (e) { toast("error", name, String(e.message || e), 6000); return; }
  }
  const d = document.createElement("dialog");
  d.className = "attach-preview skill-editor";
  d.innerHTML = `<div class="attach-preview__head"><span class="attach-preview__name"></span></div>` +
    `<div class="attach-preview__body"><textarea spellcheck="false"></textarea><p class="msg-error small" hidden></p></div>` +
    `<div class="attach-preview__foot"><button type="button" class="st-btn st-btn--primary" data-save></button> <button type="button" class="st-btn" data-close></button></div>`;
  d.querySelector(".attach-preview__name").textContent = name ? name + (builtin ? " · " + tr("skills.readOnly", "XeWay's, read only") : "") : tr("skills.add", "Add a skill");
  const ta = d.querySelector("textarea");
  ta.value = text;
  ta.readOnly = !!builtin;
  ta.setAttribute("aria-label", "SKILL.md");
  const save = d.querySelector("[data-save]");
  save.textContent = tr("skills.save", "Save");
  save.hidden = !!builtin;
  d.querySelector("[data-close]").textContent = tr("close", "Close");
  d.querySelector("[data-close]").onclick = () => d.close();
  save.onclick = async () => {
    const err = d.querySelector(".msg-error");
    try {
      await skillsPost({action: "save", text: ta.value, ...(name ? {old: name} : {})});
      d.close();
    } catch (e) { err.hidden = false; err.textContent = String(e.message || e); }
  };
  d.addEventListener("close", () => d.remove());
  document.body.appendChild(d);
  d.showModal();
}
$("skills-add").onclick = () => openSkill(null, false);
$("skills-import").onclick = () => $("skills-file").click();
$("skills-file").onchange = async () => {
  const f = $("skills-file").files[0];
  $("skills-file").value = "";
  if (!f) return;
  try {
    const buf = new Uint8Array(await f.arrayBuffer());
    let bin = "";
    for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode(...buf.subarray(i, i + 0x8000));
    const j = await skillsPost({action: "import", filename: f.name, data: btoa(bin)});
    toast("info", tr("skills.title", "Skills"), tr("skills.imported", "Added {name}", {name: j.saved}), 4000);
  } catch (e) { toast("error", tr("skills.import", "Import a file…"), String(e.message || e), 8000); }
};

// ------------------------------------------------------------------ Model settings (GET / POST /config, #564)
// A few documented keys of the run config (xestrata-<model>.json), for every client, from the next start on.  The
// server lists them, checks every value and keeps every other key of the file as it is.  A key that can also be set
// for every model (scopes: global) gets a second field for the user's settings (settings.json); the model's field
// then overrides it, and "off" there turns an address off for this model alone.  A secret (deepseek_api_key) is set
// for every model only and is write-only: the server says whether it is set, an empty field leaves it, Clear removes it.
let cfgKeys = [], cfgGlobalFile = "settings.json";
// the keys' help in the language of the moment: the English text is serve/runconfig.py's (a key not here shows the server's)
const CFG_HELP = {
  sampling_mode: () => tr("about.cfgSamplingMode", "Default sampling policy for requests that send none: auto (phase-linked Thinking/Answer/Tool temperatures + dynamic Answer temperature), card (the model card's fixed set), or greedy (temperature 0)"),
  "sampling.temperature": () => tr("about.cfgTemperature", "Default temperature for requests that send none (0 = greedy; without it the model card's: 1.0 thinking, 0.7 not)"),
  "sampling.top_p": () => tr("about.cfgTopP", "Default top_p for requests that send none"),
  "sampling.top_k": () => tr("about.cfgTopK", "Default top_k for requests that send none (1-64)"),
  "sampling.min_p": () => tr("about.cfgMinP", "Default min_p for requests that send none"),
  "sampling.thinking_temperature": () => tr("about.cfgThinkingTemp", "Default Thinking-phase temperature for requests that send none (empty: 0.9 x base in auto mode)"),
  reasoning_budget_tokens: () => tr("about.cfgBudget", "Cap the thinking of every request at this many tokens (0 or empty: no cap)"),
  fit_max_tokens: () => tr("about.cfgFit", "Shorten a max_tokens that does not fit the context (on by default); off: answer 400 like llama.cpp"),
  anthropic_thinking: () => tr("about.cfgAnthropic", "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)"),
  effort_position: () => tr("about.cfgEffort", "Where a non-default reasoning effort goes: start (the default) or end (keeps the cache when it changes)"),
  script_guard: () => tr("about.cfgScript", "Keep other languages' characters out of the answers of requests that name none: auto (soft suppression for detected CJK prose, no hard bans), ja, en (English and the like: no CJKV), ko, zh-cn or zh-tw; off: as the model writes"),
  script_guard_soft: () => tr("about.cfgScriptSoft", "CJK (ja/ko/zh-cn/zh-tw) soft logit-bias strength outside code blocks: strong-dic (ja default), strong-strict-dic / strong-strict (ja only), strong (ko/zh default), mild, or off"),
  context_compress: () => tr("about.cfgContextCompress", "Compress large tool outputs in API requests (BETA) for requests that name none: auto (compress tool outputs past 75% of the context), lossless, tool or off"),
  aliases: () => tr("about.cfgAliases", "Other model names the server lists and answers to (comma-separated)"),
  idle_unload_s: () => tr("about.cfgIdle", "Unload the model after this many seconds without requests (0 or empty: never)"),
  lazy_load: () => tr("about.cfgLazy", "Start without loading the model; the first request loads it (text only)"),
  engine_silence_s: () => tr("about.cfgSilence", "End a request when the engine says nothing for this long (default 300 s, 0 = wait)"),
  api_monitor: () => tr("about.cfgMonitor", "Keep the last 100 requests' prompts and answers in memory for /api-monitor (on by default; false turns it off)"),
  open_browser: () => tr("about.cfgBrowser", "Open the chat page in the browser when the model is ready"),
  vram_reserve_mib: () => tr("about.cfgReserve", "VRAM in MiB the engine leaves free for other programs (engine default 700)"),
};
function cfgInput(k, id, v, placeholder) {
  if (k.kind === "bool" || k.kind === "enum") {
    const opts = k.kind === "bool" ? [["true", tr("about.on", "on")], ["false", tr("img.off", "off")]] : k.choices.map((x) => [x, x]);
    const cur = v == null ? "" : String(v);
    return `<select class="st-input" id="${id}"><option value=""${cur === "" ? " selected" : ""}>${esc(placeholder)}</option>` +
      opts.map(([val, text]) => `<option value="${esc(val)}"${cur === val ? " selected" : ""}>${esc(text)}</option>`).join("") + `</select>`;
  }
  if (k.kind === "secret")
    // one grid cell for the field and its Clear button (XeWay: a third cell moved every row after it)
    return `<span class="cfg-secret"><input class="st-input" id="${id}" type="password" value="" placeholder="${esc(k.set ? tr("about.cfgSecretSet", "set (type to replace)") : tr("about.cfgSecretUnset", "not set"))}" autocomplete="off">` +
      (k.set ? `<button class="st-btn st-btn--secondary" type="button" data-cfg-clear="${esc(k.key)}">${esc(tr("about.cfgClear", "Clear"))}</button>` : "") + `</span>`;
  // the stored empty value has one spelling in every language: a translated word would come back as that word and
  // be saved as a URL, a name or a number (the selects carry their own value, so their labels may be translated)
  const text = v == null ? "" : v === "" ? "off" : Array.isArray(v) ? v.join(", ") : String(v);
  return `<input class="st-input" id="${id}" ${k.kind === "number" ? 'type="number" step="any" min="0"' : 'type="text"'} ` +
    `value="${esc(text)}" placeholder="${esc(placeholder)}" autocomplete="off">`;
}
async function loadConfig() {
  let r;
  try { r = await fetch("config", {headers: headers()}); } catch (e) { return; }
  if (!r.ok) { $("cfg-card").hidden = true; return; }       // no run config, an older server, or no key yet
  const c = await r.json();
  cfgKeys = c.keys || [];
  $("cfg-file").textContent = c.file || "";
  cfgGlobalFile = c.global_file || "settings.json";
  renderConfig(false);
  $("cfg-card").hidden = false;
}
// the form in the language of the moment; again after a language switch (keep: the values typed and not saved stay)
function renderConfig(keep) {
  const ids = cfgKeys.flatMap((k, i) => [`cfg-${i}`, `cfg-g-${i}`]);
  const typed = keep ? ids.map((id) => ($(id) ? $(id).value : null)) : [];
  const every = tr("about.cfgEvery", "Every model ({file})", {file: cfgGlobalFile});
  $("cfg-form").innerHTML = cfgKeys.map((k, i) => {
    const scopes = k.scopes || ["model"], id = `cfg-${i}`, gid = `cfg-g-${i}`, help = CFG_HELP[k.key] ? CFG_HELP[k.key]() : k.help;
    const label = (forId, extra) => `<label for="${forId}" title="${esc(help)}">${esc(help)}<code>${esc(k.key)}${extra}</code></label>`;
    if (!scopes.includes("model")) return label(gid, ` &middot; ${esc(every)}`) + cfgInput(k, gid, null, "");
    const row = (extra) => label(id, extra) + cfgInput(k, id, k.value, scopes.includes("global")
      ? tr("about.cfgAsEvery", "as for every model") : tr("about.cfgDefault", "default"));
    if (!scopes.includes("global")) return row("");
    const inUse = k.effective != null && k.effective !== ""
      ? tr("about.cfgInUse", "in use: {value} ({from})", {value: k.effective,
        from: k.from === "model" ? tr("about.cfgThisModel", "this model") : tr("about.cfgEveryModel", "every model")})
      : tr("about.cfgInUseNone", "in use: none");
    return label(gid, ` &middot; ${esc(every)}`) + cfgInput(k, gid, k.global, tr("about.cfgNone", "none")) +
      row(` &middot; ${esc(tr("about.cfgThisModel", "this model"))} &middot; ${esc(inUse)}`);
  }).join("");
  $("cfg-form").querySelectorAll("[data-cfg-clear]").forEach((b) => b.addEventListener("click", () => saveConfig({[b.dataset.cfgClear]: null}, {})));
  typed.forEach((v, i) => { if (v != null && $(ids[i])) $(ids[i]).value = v; });
}
function configValue(k, el) {
  const s = el.value.trim();
  if (s === "") return null;
  if (k.kind === "bool") return s === "true";
  if (k.kind === "enum") return s;                  // script_guard's own value is "off"
  if (s.toLowerCase() === "off") return "";        // the field's spelling of the stored empty value
  if (k.kind === "number") return Number(s);
  return s;                                         // secret or names (the server splits them at commas)
}
async function saveConfig(globalSet, set) {
  if (!Object.keys(set).length && !Object.keys(globalSet).length) { $("cfg-msg").textContent = tr("about.cfgNothing", "Nothing changed."); return; }
  try {
    const saved = [];
    for (const [scope, keys] of [["global", globalSet], ["model", set]]) {
      if (!Object.keys(keys).length) continue;
      const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify({set: keys, scope})});
      const b = await r.json();
      if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
      if (b.changed.length) saved.push(scope === "global" ? tr("about.cfgSavedEvery", "{keys} for every model", {keys: b.changed.join(", ")})
        : tr("about.cfgSavedModel", "{keys}; the earlier file is {file}.bak", {keys: b.changed.join(", "), file: b.file}));
    }
    $("cfg-msg").textContent = saved.length
      ? tr("about.cfgSaved", "Saved ({keys}). Start the model again to use it.", {keys: saved.join("; ")})
      : tr("about.cfgNothing", "Nothing changed.");
  } catch (e) {
    $("cfg-msg").textContent = "";
    toast("error", tr("about.cfgNotSaved", "Not saved"), String(e.message || e), 6000);
  }
  loadConfig();
}
$("cfg-save").addEventListener("click", () => {
  const set = {}, globalSet = {};
  cfgKeys.forEach((k, i) => {
    const m = $(`cfg-${i}`), g = $(`cfg-g-${i}`);
    if (m) {
      const v = configValue(k, m);
      const old = Array.isArray(k.value) ? k.value.join(", ") : k.value;
      if (JSON.stringify(v) !== JSON.stringify(old ?? null)) set[k.key] = v;
    }
    if (g) {
      const gv = configValue(k, g);
      if (k.kind === "secret") { if (gv != null) globalSet[k.key] = gv; }   // empty: left as it is
      else if (JSON.stringify(gv) !== JSON.stringify(k.global ?? null)) globalSet[k.key] = gv;
    }
  });
  saveConfig(globalSet, set);
});

// ------------------------------------------------------------------ the sampling the server is told to use
// The sampling shown until the user changes it is the model card's thinking set. Untouched, the page sends NO sampling
// fields: the server picks the card's set for the request's thinking state (thinking 1.0 / 0.95 / 20, not thinking
// 0.7 / 0.8 / 20 with a presence penalty). Before 0.1.45 the page sent 0.6 itself; a stored 0.6 with the other two
// values untouched counts as "not set" too.
const DEFAULTS = {thinking: "", samplingMode: "", temperature: 1.0, thinking_temperature: "", top_p: 0.95, top_k: 20, min_p: "", max: "", seed: "", show: true, esp: true,
                  mcp: true, math: true,
                  script: "", scriptContext: true, scriptSoft: "", compress: ""};
const OLD_DEFAULT_TEMPERATURE = 0.6;
// the script guard (serve/script_guard.py): "" defaults to "auto" (soft suppression for detected CJK prose, no hard bans)
const scriptChoice = (s) => s.script || "auto";
const scriptHasSoft = (lang) => ["auto", "ja", "ko", "zh-cn", "zh-tw"].includes(lang);
const scriptAllowsJaSoft = (lang) => lang === "ja" || lang === "auto";
const scriptDefaultSoft = (lang) => scriptAllowsJaSoft(lang) ? "strong-dic" : "strong";
const scriptSoftJaOnly = (v) => ["strong-strict-dic", "strong-dic", "strong-strict"].includes(v);
function scriptGuard(s) {
  const lang = scriptChoice(s);
  if (lang === "off") return "off";
  const allowCtx = s.scriptContext !== false;
  let soft = scriptHasSoft(lang) && s.scriptSoft ? s.scriptSoft : "";
  if (soft && !scriptAllowsJaSoft(lang) && scriptSoftJaOnly(soft)) soft = "";
  if (soft === scriptDefaultSoft(lang)) soft = "";
  if (allowCtx && !soft) return lang;
  const out = {lang};
  if (!allowCtx) out.allow_context = false;
  if (soft) out.soft_bias = soft;
  return out;
}
function samplingUntouched(s) {
  const t = +s.temperature;
  return (t === DEFAULTS.temperature || t === OLD_DEFAULT_TEMPERATURE) && +s.top_p === DEFAULTS.top_p && +s.top_k === DEFAULTS.top_k;
}
function resolveSamplingMode(s) {
  if (s.samplingMode === "auto" || s.samplingMode === "greedy" || s.samplingMode === "custom") return s.samplingMode;
  if (!(+s.temperature > 0)) return "greedy";
  const noMinP = s.min_p === "" || s.min_p == null;
  const noThinkT = s.thinking_temperature === "" || s.thinking_temperature == null;
  return samplingUntouched(s) && noMinP && noThinkT ? "auto" : "custom";
}
function applySamplingFields(target, s) {
  const mode = resolveSamplingMode(s);
  if (mode === "greedy") {
    target.temperature = 0;
  } else if (mode === "custom") {
    if (!(+s.temperature > 0)) {
      target.temperature = 0;
    } else {
      Object.assign(target, {temperature: +s.temperature, top_p: +s.top_p, top_k: +s.top_k});
      if (s.min_p !== "" && s.min_p != null) target.min_p = +s.min_p;
      if (s.thinking_temperature !== "" && s.thinking_temperature != null) target.thinking_temperature = +s.thinking_temperature;
    }
  }
}
let settings = {...DEFAULTS, ...store.get("sampling", {})};
// before the model's own levels (thinking_v 2) "high" was every model's default and saved as it: the default again
if (settings.thinking_v !== 2 && settings.thinking === "high") settings.thinking = "";
// the math switch was off by default before defaults_v 2, and saved as it was: on once
if (samplingUntouched(settings)) settings.temperature = DEFAULTS.temperature;
if (!settings.samplingMode) settings.samplingMode = resolveSamplingMode(settings);

// ------------------------------------------------------------------ the settings drawer
function openDrawer(open) {
  $("drawer").dataset.open = String(open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("scrim").hidden = !open;
  if (open) { loadDrawer(); loadShared(); loadMcp(); loadSkills(); }
}
const checked = (id) => $(id).getAttribute("aria-checked") === "true";
const segValue = (id) => { const b = [...$(id).children].find((x) => x.getAttribute("aria-checked") === "true"); return b ? b.dataset.v : null; };
function syncScriptSoft(lang, desired) {
  const allowJa = scriptAllowsJaSoft(lang), def = scriptDefaultSoft(lang);
  let val = desired || def;
  if (!allowJa && scriptSoftJaOnly(val)) val = def;
  for (const b of $("s-scriptsoft").children) {
    b.hidden = !allowJa && b.dataset.jaOnly === "1";
    b.setAttribute("aria-checked", String(b.dataset.v === val));
  }
  $("script-soft-row").hidden = !scriptHasSoft(lang);
}
function loadDrawer(s = settings) {
  const level = thinkingChosen(s);
  for (const b of $("s-thinking").children) b.setAttribute("aria-checked", String(b.dataset.v === level));
  const sMode = resolveSamplingMode(s);
  for (const b of $("s-sampling").children) b.setAttribute("aria-checked", String(b.dataset.v === sMode));
  $("s-temp").value = s.temperature; $("s-topp").value = s.top_p; $("s-topk").value = s.top_k;
  $("s-thinktemp").value = s.thinking_temperature ?? "";
  $("s-max").value = s.max; $("s-seed").value = s.seed; $("s-minp").value = s.min_p ?? "";
  const script = scriptChoice(s);
  for (const b of $("s-script").children) b.setAttribute("aria-checked", String(b.dataset.v === script));
  $("s-scriptctx").setAttribute("aria-checked", String(s.scriptContext !== false));
  $("script-ctx-row").hidden = script === "off";
  syncScriptSoft(script, s.scriptSoft);
  const compress = s.compress || "off";
  for (const b of $("s-compress").children) b.setAttribute("aria-checked", String(b.dataset.v === compress));
  $("s-show").setAttribute("aria-checked", String(!!s.show));
  $("s-esp").setAttribute("aria-checked", String(s.esp !== false));
  $("esp-row").hidden = !projectionLoaded();
  $("s-mcp").setAttribute("aria-checked", String(s.mcp !== false));
  $("s-skills").setAttribute("aria-checked", String(s.skills !== false));
  $("s-textgpu").value = s.textGpu || "";
  $("textgpu-row").hidden = !health.image_text_gpu;
  gpuOptions($("s-imagegpu"), s.imageGpu || "");
  $("imagegpu-row").hidden = !gpuMany();
  $("s-share").setAttribute("aria-checked", String(sharedOn));
  outputs();
}
// "Use for other apps too": the server keeps these settings as every client's defaults (GET/POST /settings)
let sharedOn = false;
async function loadShared() {
  try {
    const r = await fetch("settings", {headers: headers()});
    if (r.ok) sharedOn = !!(await r.json()).shared;
  } catch (e) { /* an older server: the switch just stays off */ }
  $("s-share").setAttribute("aria-checked", String(sharedOn));
}
function sharedDefaults(s) {
  const d = {};
  const effort = thinkingEffort(s);
  if (effort) d.reasoning_effort = effort;
  applySamplingFields(d, s);
  if (s.seed) d.seed = +s.seed;
  if (s.max) d.max_tokens = +s.max;
  if (projectionLoaded()) d.refusal_removal = s.esp !== false;
  if (s.script || s.scriptSoft) d.script_guard = scriptGuard(s);      // only a choice of the user's, as the values above
  if (s.compress) d.context_compress = s.compress;
  return d;
}
async function saveShared(on, s) {
  const r = await fetch("settings", {method: "POST", headers: headers(true),
                                      body: JSON.stringify({defaults: on ? sharedDefaults(s) : null})});
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try { msg = (await r.json()).error.message || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  sharedOn = !!(await r.json()).shared;
}
// the engine was started with the experimental-speed-projection control vector (INFO cvec=...)
function projectionLoaded() {
  const c = lastMetrics && lastMetrics.engine ? lastMetrics.engine.cvec : 0;
  return !!c && c !== "0";
}
// the thinking levels: the model's own (/health's "thinking": GLM-5.3-Flash's low, high and max, a model that only
// turns its thinking on and off its on), an older server's the four of before.  The model's default is sent as no
// reasoning_effort at all, so the model's own default applies (llm-jp-4.1's medium, GLM-5.3-Flash's max)
function thinkingInfo() {
  return health.thinking || {levels: ["none", "low", "medium", "high"], default: "high"};
}
function thinkingChosen(s) {
  const t = thinkingInfo();
  return t.levels.includes(s.thinking) ? s.thinking : t.default;
}
function thinkingEffort(s) {
  const v = thinkingChosen(s);
  return v && v !== thinkingInfo().default && v !== "on" ? v : undefined;
}
function thinkingButtons() {
  const t = thinkingInfo();
  const names = {none: tr("drawer.off", "Off"), low: tr("drawer.low", "Low"), medium: tr("drawer.medium", "Medium"),
                 high: tr("drawer.high", "High"), max: tr("drawer.max", "Max"), on: tr("drawer.on", "On")};
  $("s-thinking").replaceChildren(...t.levels.map((v) => {
    const b = document.createElement("button");
    Object.assign(b, {type: "button", textContent: names[v] || v});
    b.setAttribute("role", "radio");
    b.dataset.v = v;
    b.onclick = () => { for (const x of $("s-thinking").children) x.setAttribute("aria-checked", String(x === b)); outputs(); };
    return b;
  }));
  $("s-thinking").closest(".st-field").hidden = !t.levels.length;
  loadDrawer();
}
const SAMPLING_SLIDERS = [["s-temp", "temperature"], ["s-topp", "top_p"], ["s-topk", "top_k"]];
function outputs() {
  const sMode = segValue("s-sampling") || "auto";
  $("sampling-custom").hidden = sMode !== "custom";
  $("o-sampling").textContent = {
    auto: tr("drawer.samplingAutoNote", "Adjusts temperature automatically by phase (thinking, answer, tool call) and token uncertainty."),
    greedy: tr("drawer.samplingGreedyNote", "Always picks the most likely token (temperature 0, repeatable)."),
    custom: tr("drawer.samplingCustomNote", "Sends your custom sampling values below."),
  }[sMode] || "";
  const t = +$("s-temp").value;
  $("o-temp").textContent = t === 0 ? tr("drawer.greedy", "0 · greedy") : t.toFixed(2);
  $("o-topp").textContent = (+$("s-topp").value).toFixed(2);
  $("o-topk").textContent = $("s-topk").value;
  const sel = segValue("s-thinking");
  const what = {none: tr("drawer.thinkNone", "answers right away"), low: tr("drawer.thinkLow", "short"),
                medium: tr("drawer.thinkMedium", "medium"), high: tr("drawer.thinkHigh", "thorough"),
                max: tr("drawer.thinkMax", "the most thorough"), on: tr("drawer.thinkOn", "thinks first")};
  $("o-thinking").textContent = sel ? what[sel] + (sel === thinkingInfo().default ? ` ${tr("drawer.thinkDefault", "(default)")}` : "") : "";
  for (const id of ["s-thinktemp", "s-topp", "s-topk", "s-minp"]) $(id).disabled = t === 0;
  for (const [id, key] of SAMPLING_SLIDERS) {   // a default button where the slider is off its default
    const b = $(id)._reset;
    if (b) b.disabled = $(id).disabled || +$(id).value === +DEFAULTS[key];
  }
}
for (const b of $("s-sampling").children) b.onclick = () => {
  for (const x of $("s-sampling").children) x.setAttribute("aria-checked", String(x === b));
  if (b.dataset.v === "custom" && !(+($("s-temp").value) > 0)) $("s-temp").value = DEFAULTS.temperature;
  outputs();
};
for (const b of $("s-script").children) b.onclick = () => {
  const prevLang = segValue("s-script"), prevSoft = segValue("s-scriptsoft");
  for (const x of $("s-script").children) x.setAttribute("aria-checked", String(x === b));
  $("script-ctx-row").hidden = b.dataset.v === "off";        // the switch under it is kept as it was while hidden
  const nextSoft = prevSoft === scriptDefaultSoft(prevLang) ? scriptDefaultSoft(b.dataset.v) : prevSoft;
  syncScriptSoft(b.dataset.v, nextSoft);
};
for (const b of $("s-scriptsoft").children) b.onclick = () => {
  for (const x of $("s-scriptsoft").children) x.setAttribute("aria-checked", String(x === b));
};
for (const b of $("s-compress").children) b.onclick = () => {
  for (const x of $("s-compress").children) x.setAttribute("aria-checked", String(x === b));
};
for (const id of ["s-temp", "s-topp", "s-topk"]) $(id).oninput = outputs;
// the sampling sliders' default buttons (beside their values): DEFAULTS', applied with the drawer's Apply as a move is
for (const [id, key] of SAMPLING_SLIDERS) {
  const el = $(id), b = sliderResetButton(() => { el.value = DEFAULTS[key]; outputs(); });
  el._reset = b;
  el.closest(".st-field").querySelector(".st-label").append(b);
}
for (const id of ["s-show", "s-esp", "s-mcp", "s-skills", "s-share", "s-scriptctx"]) {
  $(id).onclick = () => $(id).setAttribute("aria-checked", String($(id).getAttribute("aria-checked") !== "true"));
}
$("s-reset").onclick = () => loadDrawer(DEFAULTS);
$("s-apply").onclick = async () => {
  const prev = settings;
  const sel = segValue("s-thinking");
  const sampSel = segValue("s-sampling") || "auto";
  const compSel = segValue("s-compress") || "off";
  const chosenScript = segValue("s-script"), chosenSoft = segValue("s-scriptsoft") || "";
  settings = {thinking: sel && sel !== thinkingInfo().default ? sel : "", thinking_v: 2, defaults_v: 2,
              samplingMode: sampSel, temperature: +$("s-temp").value,
              thinking_temperature: $("s-thinktemp").value.trim(), top_p: +$("s-topp").value,
              top_k: +$("s-topk").value, min_p: $("s-minp").value.trim(), max: $("s-max").value.trim(),
              seed: $("s-seed").value.trim(),
              show: checked("s-show"), esp: checked("s-esp"), mcp: checked("s-mcp"),
              skills: checked("s-skills"), textGpu: $("s-textgpu").value, imageGpu: $("s-imagegpu").value,
              // keep "" while untouched at default "auto", unless sharing settings with other apps
              script: chosenScript === "auto" && !prev.script && !checked("s-share") ? "" : chosenScript,
              scriptContext: checked("s-scriptctx"),
              scriptSoft: !chosenSoft || chosenSoft === scriptDefaultSoft(chosenScript) ? "" : chosenSoft,
              compress: compSel === "off" && !prev.compress ? "" : compSel};
  store.set("sampling", settings);
  const share = checked("s-share");
  openDrawer(false);
  if (share || sharedOn) {
    try {
      await saveShared(share, settings);
      toast("success", tr("drawer.saved", "Chat settings saved"), share ? tr("drawer.savedShared", "Other apps (omp, API clients) use these settings from their next request.")
                                                                         : tr("drawer.savedOwn", "Other apps use their own settings again."));
    } catch (e) {
      toast("error", tr("drawer.savedHere", "Saved here, but not for other apps"), e.message, 6000);
    }
    return;
  }
  toast("success", tr("drawer.saved", "Chat settings saved"), settings.temperature === 0 ? tr("drawer.savedGreedy", "Greedy: the same question gives the same answer.") : "");
};
$("settings-btn").onclick = () => openDrawer(true);
$("drawer-close").onclick = () => openDrawer(false);
$("scrim").onclick = () => openDrawer(false);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("drawer").dataset.open === "true") openDrawer(false); });

// ------------------------------------------------------------------ language (serve/web/i18n.js)
// The user's own choice, kept in this browser; without one ("Automatic"), the browser's language where the page has it,
// else English. /?lang=de shows one for this visit only.
const urlLang = new URLSearchParams(location.search).get("lang");
function browserLanguage() {
  return StrataI18n.choose(urlLang, store.get("lang", ""), navigator.languages || [navigator.language]);
}
// the choices: Automatic first (in the language of the moment), then each language in its own name
function languageChoices() {
  $("lang").innerHTML = `<option value="auto">${esc(tr("settings.languageAuto", "Automatic (browser language)"))}</option>` +
    StrataI18n.LANGUAGES.map(([code, name]) => `<option value="${esc(code)}">${esc(name)}</option>`).join("");
  const saved = store.get("lang", "");
  $("lang").value = urlLang && urlLang === StrataI18n.lang ? StrataI18n.lang
                  : StrataI18n.LANGUAGES.some((l) => l[0] === saved) ? saved : "auto";
}
// the page's text size (About > Settings): the size tokens' scale (tokens.css --st-text-scale), kept in this browser
// and set before the first paint (index.html)
function textSizeChoices() {
  let saved = "1";
  try { saved = localStorage.getItem("xestrata.textScale") || "1"; } catch (e) { /* the default */ }
  const sizes = [["0.9", tr("settings.textSmall", "Small")], ["1", tr("settings.textNormal", "Standard")],
                 ["1.15", tr("settings.textLarge", "Large")], ["1.3", tr("settings.textLarger", "Larger")]];
  $("text-size").replaceChildren(...sizes.map(([v, name]) => new Option(name, v)));
  $("text-size").value = sizes.some((t) => t[0] === saved) ? saved : "1";
}
$("text-size").onchange = () => {
  const v = $("text-size").value;
  document.documentElement.style.setProperty("--st-text-scale", v);
  try { if (v === "1") localStorage.removeItem("xestrata.textScale"); else localStorage.setItem("xestrata.textScale", v); } catch (e) { /* this visit only */ }
  fitHeader();
};
function showLanguage() {
  languageChoices();
  textSizeChoices();
  thinkingButtons();   // the level buttons are built in the code, in the language of the moment
  imgModels();         // so are the Images tab's texts
  loadUpdate();        // and About's Updates card
  renderConfig(true);  // and its Model settings card
  renderMcp();         // and the Monitor's MCP card
  if (lastMetrics) render(lastMetrics);
}
$("lang").onchange = async () => {
  const v = $("lang").value;
  if (v === "auto") store.del("lang"); else store.set("lang", v);   // Automatic forgets the choice
  await StrataI18n.setLanguage(v === "auto" ? StrataI18n.choose(null, null, navigator.languages || [navigator.language]) : v);
  showLanguage();
};

// ------------------------------------------------------------------ start
async function start() {
  await StrataI18n.setLanguage(browserLanguage());
  languageChoices();
  textSizeChoices();
  thinkingButtons();   // the four of before until /health says the model's own
  loadHealth().then(loadSwitcher).then(loadMcp).then(loadSkills).then(() => loadUpdate());
  showTab(location.hash.slice(1) || "images");
  poll();
  setInterval(() => { if (!switching) loadSwitcher(); }, 15000);   // a switch started elsewhere shows here too
  requestAnimationFrame(fitHeader);
}
start();

// ------------------------------------------------------------------ images (POST /v1/images/generations)
function readAsDataURL(f) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result));
    r.onerror = () => reject(r.error || new Error(`${f.name}: could not be read`));
    r.readAsDataURL(f);
  });
}
// the size: a preset puts its sides into the width and the height, and moving those chooses the preset they match (else
// Custom); "auto" hides them
function imgSizeShow() {
  const v = $("img-size").value;
  if (/^\d+x\d+$/.test(v)) [$("img-w").value, $("img-h").value] = v.split("x");
  $("img-custom").hidden = v === "auto";
  $("img-swap").disabled = v === "auto";
  imgSliders();
}
function imgSizeFromWH() {
  const sel = $("img-size"), v = `${$("img-w").value}x${$("img-h").value}`;
  sel.value = [...sel.options].some(o => o.value === v) ? v : "custom";
}
$("img-size").onchange = imgSizeShow;
for (const id of ["img-w", "img-h"]) $(id).addEventListener("input", imgSizeFromWH);
$("img-swap").onclick = () => {
  [$("img-w").value, $("img-h").value] = [$("img-h").value, $("img-w").value];
  imgSizeFromWH();
  imgCount();
  imgLayoutDraw();
};
// the sliders beside the numbers (data-for): the number, or the count's select, is what a request reads, and the slider
// moves it; an empty number is the model's default (its placeholder), which the slider shows
const imgRanges = [...document.querySelectorAll(".img-page .img-sl__range")];
function imgSliders() {
  for (const r of imgRanges) {
    const f = $(r.dataset.for);
    if (f.tagName === "SELECT") {
      Object.assign(r, {min: "1", max: String(Math.max(1, f.options.length)), step: "1", disabled: f.options.length < 2});
      r.value = f.value;
      continue;
    }
    Object.assign(r, {min: f.min, max: f.max, step: r.dataset.step || f.step || "1"});
    const v = parseFloat(f.value !== "" ? f.value : f.placeholder);
    r.value = String(Number.isFinite(v) ? v : f.min);
  }
  for (const r of imgRanges) {
    const f = $(r.dataset.for), b = f._reset;
    if (b) b.disabled = f.value === sliderDefault(f);
  }
  for (const r of imgRanges) r.style.setProperty("--fill", `${r.max > r.min ? (r.value - r.min) / (r.max - r.min) * 100 : 0}%`);
}
// The fields' explanations: an ⓘ button beside each label marked data-info="<key>" opens its text (info.<key>) under
// the field, by a tap, a click or the keyboard, and the same button, Escape or a click elsewhere closes it - a title
// shows only under a mouse, not on a phone.  The words follow the server's (serve/images.py, image_regions.py) and
// docs/IMAGE.md.
// each a function of the language chosen (tr's literal text: tools/web_i18n.py reads it into locales/en.json)
const INFO = {   // "\n" between lines, "- " before a list's items
  upModel: () => tr("info.upModel", "How the picture is made larger:\n- Auto: SeedVR2 when it is only made larger, RealESRGAN when it is drawn again (and where SeedVR2 does not fit the GPU)\n- Lanczos: a plain resize\n- RealESRGAN: a super-resolution model, sharp and quick\n- SeedVR2 7B: a diffusion model that restores detail in one step (photos, video frames)\n- SeedVR2 7B sharp: for anime and blurred pictures, crisper detail\n- SeedVR2 3B: for a smaller GPU, where the 7B does not fit\nThe weights are downloaded the first time."),
  upScale: () => tr("info.upScale", "How many times larger each side gets (above 1, at most 4). The result is at most 4096 pixels a side, its sides multiples of 16."),
  upColor: () => tr("info.upColor", "The colors after the upscale, moved toward the original's:\n- Wavelet: the upscale's fine detail over the original's coarse colors\n- LAB: Wavelet's, then each Lab channel matched to the original's\n- AdaIN: each RGB channel's mean and spread matched\n- None: as the upscaler made them\n- The upscaler's own: none for RealESRGAN, LAB for SeedVR2"),
  upRedraw: () => tr("info.upRedraw", "After the upscale the image model draws the larger picture again, adding detail. It needs a prompt that describes the picture. Past the model's size it is drawn in tiles."),
  redrawStrength: () => tr("info.redrawStrength", "How much of the upscaled picture the image model changes (0.35 by default): lower keeps it, higher draws more of it anew."),
  fixParts: () => tr("info.fixParts", "Faces, hands or people are found (YOLOv8 detectors, a score of 0.5 or more), each cut out with room around it, drawn again larger and put back, one at a time, the largest first. Parts already large (1024 pixels or more on the short side) or tiny ones are left as they are."),
  fixStrength: () => tr("info.fixStrength", "How much of each part is drawn again (0.5 by default): lower keeps the part as it was, higher draws it more anew."),
  drawModel: () => tr("info.drawModel", "The image model that draws again (the upscale's redraw, the parts' fix), where several are installed."),
  seed: () => tr("info.seed", "The same seed with the same settings gives the same picture. Empty: a new random one each time."),
  segTask: () => tr("info.segTask", "- Masks: the outline of each thing the words name\n- Boxes: only the boxes around them\n- Every thing with its name: Florence-2 finds each phrase of a caption, with a box and its name"),
  segModel: () => tr("info.segModel", "- SAM 3.1: every instance of a concept of a few words (\"hair\", \"red car\"), the highest score first; it needs Meta's SAM License agreed to\n- Florence-2: reads a phrase such as \"the girl on the left\" and answers with outlines, without a score\n- Auto: SAM 3.1 for a concept of up to four words where its license is agreed to, else Florence-2 (large, base where large does not fit the GPU)"),
  segScore: () => tr("info.segScore", "The least score a thing SAM 3.1 finds must have to be kept (0 to 1): lower finds more, with more mistakes. Florence-2 gives no score."),
  segMaskT: () => tr("info.segMaskT", "Where a mask's edge falls: the probability a pixel must pass to be inside (0 to 1). Lower makes the masks larger."),
  bgModel: () => tr("info.bgModel", "BiRefNet's versions:\n- general (the default): reads at 1024x1024\n- lite: smaller and quicker, 1024x1024\n- lite-2k: 2560x1440, for large pictures\n- portrait: people\n- matting: hair, fur, glass, smoke and other soft edges\n- hr: 2048x2048, fine detail in large pictures\n- dynamic: reads at the picture's own size (256 to 2304)\nA version that does not fit the GPU gives way to lite (lite-2k for the large ones)."),
  bgRes: () => tr("info.bgRes", "The size BiRefNet reads the picture at (multiples of 32, 256 to 2304). Empty: the version's own."),
  bgRefine: () => tr("info.bgRefine", "Estimates the subject's own colors at its edge, so that the old background's color does not stay on the edge on another background (on by default)."),
  bgGrow: () => tr("info.bgGrow", "Moves the cut's edge out by this many pixels; below 0, in."),
  bgBlur: () => tr("info.bgBlur", "Softens the cut's edge: the blur's radius in pixels."),
  vecPreset: () => tr("info.vecPreset", "Quick temperature presets for Unlimited-SVG: 0.0 (greedy) for logos, icons and diagrams; 0.2 for balanced graphics; 0.6 for photos and rich illustrations."),
  vecTemp: () => tr("info.vecTemp", "Sampling temperature (0 to 1). 0 is deterministic greedy decoding; 0.5 to 0.8 works better for photographs and complex illustrations."),
  vecMaxTokens: () => tr("info.vecMaxTokens", "Maximum number of SVG tokens generated (64 to 30000). Keep 30000 for intricate illustrations."),
  steps: () => tr("info.steps", "The sampler's steps: more is slower and often finer, up to a point. Empty: the model's own (Turbo models take few)."),
  cfg: () => tr("info.cfg", "How strongly the picture follows the prompt over the negative prompt (classifier-free guidance). Higher follows the words more; too high oversaturates. 1 turns it off and is faster."),
  strength: () => tr("info.strength", "How much of the first image is changed (above 0, at most 1): the lower, the more of it is kept, and the fewer steps run. By default 1 for an edit, 0.87 for drawing from an image (img2img)."),
  extend: () => tr("info.extend", "Draws past the image's edges to the shape chosen. The new area starts as copies of the edges and is drawn with a band of the image; the rest of the image is kept."),
  cropEdit: () => tr("info.cropEdit", "Cuts the painted part out with room around it, draws it at about 1024x1024 and puts it back, so that a small part gets the model's full detail. Off: the whole image is drawn again at its own size."),
  colorMatch: () => tr("info.colorMatch", "The drawn part's colors matched to the image's before it goes back:\n- Auto: by the part kept just outside the paint (only the model's drift is undone; a color change asked for stays)\n- Whole part: the whole cut's colors moved to the image's (a color change asked for fades too)\n- Off: as drawn"),
  refine: () => tr("info.refine", "MOSS-Image with two reference images or more: after the edit, the painted part is cut out and drawn again larger and finer, with the references (about 1.6 times the time)."),
  ctrlType: () => tr("info.ctrlType", "What is taken from the picture for the new image: a person's pose, the depth (the composition), outlines, line art, straight lines and so on. \"Preview the map\" shows what is taken. A model without ControlNet takes the map as one more reference image."),
  ctrlStrength: () => tr("info.ctrlStrength", "How strongly the map steers the drawing: Qwen-Image-2.1's ControlNet 0 to 2 (1 by default); MOSS-Image its adapter's or LoRA's strength (1 by default)."),
  ctrlSpan: () => tr("info.ctrlSpan", "The share of the steps the map is used for (0 to 1). An end of 0.6 to 0.8 keeps the composition and leaves the details free."),
  lora: () => tr("info.lora", "Adapters that add a style or a character to the image model. Each has a strength (-2 to 2); a prompt can name one by its tag too."),
  guide: () => tr("info.guide", "Optional ways to sample (nothing is applied unless chosen):\n- Detail Daemon: the model is given a slightly smaller noise level, for more detail\n- Skip Layer Guidance: the prompt read again with some blocks skipped, and the drawing steered away from that, for firmer structure\n- APG: the guidance's size held back (less oversaturation)"),
};
let infoOpen = null;   // [the button, its text] while one is open
function infoClose() {
  if (!infoOpen) return;
  infoOpen[0].setAttribute("aria-expanded", "false");
  infoOpen[1].remove();
  infoOpen = null;
}
function infoToggle(btn, key) {
  const was = infoOpen && infoOpen[0] === btn;
  infoClose();
  if (was) return;
  const pop = document.createElement("div");
  pop.className = "info-pop";
  pop.setAttribute("role", "note");
  pop.id = `info-${key}`;
  // its lines: those that start with "- " a list, the others paragraphs
  let list = null;
  for (const line of INFO[key]().split("\n")) {
    if (line.startsWith("- ")) {
      if (!list) list = pop.appendChild(document.createElement("ul"));
      list.appendChild(document.createElement("li")).textContent = line.slice(2);
    } else {
      list = null;
      pop.appendChild(document.createElement("p")).textContent = line;
    }
  }
  // under the field: after its label (a click in the text then does not reach the field), a details' summary after
  // the section (shown while it is closed too), a legend after itself
  const label = btn.closest("label"), summary = btn.closest("summary");
  const after = summary ? summary.parentElement : label || btn.parentElement;
  if (btn.closest("legend")) btn.closest("legend").after(pop); else after.after(pop);
  btn.setAttribute("aria-expanded", "true");
  btn.setAttribute("aria-controls", pop.id);
  infoOpen = [btn, pop];
}
for (const el of document.querySelectorAll("[data-info]")) {
  const key = el.dataset.info, b = document.createElement("button");
  b.type = "button";
  b.className = "st-btn st-btn--icon info-btn";
  b.title = tr("ui.about", "What this is");
  b.setAttribute("aria-label", b.title);
  b.setAttribute("aria-expanded", "false");
  b.innerHTML = icon("info");
  b.onclick = (e) => { e.preventDefault(); e.stopPropagation(); infoToggle(b, key); };
  // the label and its button on one line (a field's label above its input would leave the button on a line of its own)
  const row = document.createElement("span");
  row.className = "info-row";
  el.replaceWith(row);
  row.append(el, b);
}
document.addEventListener("click", (e) => {
  if (infoOpen && !infoOpen[1].contains(e.target) && !e.target.closest(".info-btn")) infoClose();
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape") infoClose(); });

// a slider's default: what its field holds when nothing is chosen - empty where the field's placeholder shows the
// model's default (a request leaves it out), else the field's own first value (the page's), a select's first choice
function sliderDefault(f) {
  if (f.tagName === "SELECT") return f.options.length ? f.options[0].value : "";
  return f.placeholder !== "" || f.defaultValue === "" ? "" : f.defaultValue;
}
// the default button beside a slider's number: the field back to its default, told as a change of the field's own
function sliderResetButton(onClick) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "st-btn st-btn--icon sl-reset";
  b.title = tr("ui.default", "Default");
  b.setAttribute("aria-label", b.title);
  b.innerHTML = icon("refresh");
  b.onclick = (e) => { e.preventDefault(); onClick(); };
  return b;
}
for (const r of imgRanges) {
  const f = $(r.dataset.for);
  f._reset = sliderResetButton(() => {
    f.value = sliderDefault(f);
    f.dispatchEvent(new Event("input", {bubbles: true}));
    f.dispatchEvent(new Event("change", {bubbles: true}));
    imgSliders();
  });
  f.parentElement.insertBefore(f._reset, f);
}
for (const r of imgRanges) r.addEventListener("input", () => {
  const f = $(r.dataset.for);
  f.value = r.value;
  f.dispatchEvent(new Event("input", {bubbles: true}));
  if (f.tagName === "SELECT") f.dispatchEvent(new Event("change", {bubbles: true}));
});
for (const f of ["img-form", "tool-form", "vid-form"]) $(f).addEventListener("input", (e) => { if (!imgRanges.includes(e.target)) imgSliders(); });
// Before a form's submit the browser checks its fields' limits (min, max, step) and stops at one that fails, pointing at
// it - but a field it cannot point at stops the job with nothing shown (the console's "An invalid form control ... is
// not focusable").  A field this page hides keeps the value typed while it showed, and its limits can change with the
// model (/health's defaults: Turbo's steps_fixed hides the steps and raises their least to 8), yet a request leaves it
// out; at the submit button's click, before the check, such a field is taken out of it (disabled until the click is
// over, its value kept for when it shows again).  A field in a closed section is the user's to fix: its section opens.
function formCheckShown(form) {
  const off = [];
  for (const c of form.elements) {
    if (!c.willValidate || c.checkValidity()) continue;
    if (c.closest("[hidden]")) { c.disabled = true; off.push(c); continue; }
    for (let d = c.closest("details:not([open])"); d; d = d.parentElement.closest("details:not([open])")) d.open = true;
  }
  if (off.length) setTimeout(() => { for (const c of off) c.disabled = false; });
}
for (const [f, go] of [["img-form", "img-go"], ["tool-form", "tool-go"], ["vid-form", "vid-go"]])
  $(go).addEventListener("click", () => formCheckShown($(f)));
// the image model's defaults (/health's image_defaults, what the API gives a request that leaves a field out): the
// fields' placeholders, the steps hidden where they are fixed (Turbo), the transparent background where it has one,
// the negative prompt hidden where the guidance is one token the model reads (HunyuanImage 3.0: guidance_token), and
// the sizes snapped to the model's own (buckets) for the estimate
// the image models (/health's image_models, the default first): a choice where there are several, its defaults and
// whether it edits; one without edits takes one image to start from (img2img) instead of reference images
function imgModel() {
  const ms = health.image_models || [];
  return ms.find(m => m.id === $("img-model").value) || ms[0] || {defaults: health.image_defaults || {}, edits: true};
}
// The GPU of the Images, Tools and Video tabs' jobs (their requests' gpu) and of the chat's (xestrata_images' gpu):
// automatic, the image GPU or the chat model's (/health image_gpus, two cards or more), the browser's choice alone - the
// server's settings stay as they are
function gpuOptions(sel, keep) {
  const cards = health.image_gpus || [];
  const name = (c) => `${c.index != null ? `GPU ${c.index} · ` : ""}${c.name || c.pci || c.id}`;
  sel.replaceChildren(new Option(tr("img.gpuAuto", "Automatic"), ""),
    ...cards.map((c) => new Option(c.id === "text" ? tr("img.gpuText", "{name} (the chat model's: the chat waits)", {name: name(c)})
                                                   : tr("img.gpuImage", "{name} (the image GPU)", {name: name(c)}), c.id)));
  sel.value = cards.some((c) => c.id === keep) ? keep : "";
}
const gpuMany = () => (health.image_gpus || []).length > 1;
function gpuPicks() {
  for (const id of ["img-gpu", "tool-gpu", "vid-gpu"]) {
    gpuOptions($(id), store.get("image-gpu", ""));
    $(`${id}-f`).hidden = !gpuMany();
  }
}
for (const id of ["img-gpu", "tool-gpu", "vid-gpu"]) $(id).onchange = () => { store.set("image-gpu", $(id).value); gpuPicks(); };
// the tabs' requests' gpu: none for automatic
function gpuBody() {
  const v = gpuMany() ? store.get("image-gpu", "") : "";
  return v ? {gpu: v} : {};
}
// a job the server moved to the chat model's GPU (its answer's xestrata.gpu): said once it is done
function gpuMoved(fig) {
  const g = fig && fig.gpu;
  if (!g || !g.busy) return;
  const vars = {busy: g.busy_name, left: g.left_s, name: g.name, free: fmt(g.free_mib || 0), need: fmt(g.need_mib || 0)};
  toast("info", tr("img.gpuMovedTitle", "Made on {name}", {name: g.name}),
        g.busy === "server" ? tr("img.gpuMovedServer", "Another XeWay server's image job had {busy}, so this was made on {name}, the chat model's GPU; the chat waited meanwhile.", vars)
        : g.busy === "vram" ? tr("img.gpuMovedVram", "{busy} had {free} MiB free for this and it needed {need} MiB, so it was made on {name}, the chat model's GPU; the chat waited meanwhile.", vars)
        : tr("img.gpuMoved", "A video job had {busy} (about {left} s more), so this was made on {name}, the chat model's GPU; the chat waited meanwhile.", vars), 10000);
}
function imgModels() {
  gpuPicks();
  const ms = health.image_models || [], sel = $("img-model"), was = sel.value;
  sel.replaceChildren(...ms.map(m => new Option(m.id, m.id)));
  if (ms.some(m => m.id === was)) sel.value = was;
  $("img-model-f").hidden = ms.length < 2;
  imgDefaults();
  toolsSetup();
  videoSetup();
}
$("img-model").onchange = () => {
  if (!imgModel().edits && ($("img-ref").files || []).length > 1) $("img-ref").value = "";
  imgDefaults();
  imgMaskSetup();
};
// the prompt a model starts with (its quality tags, defaults.prompt_start): put in while the field is empty or still
// holds the previous model's
let imgPromptStart = "";
function imgDefaults() {
  const d = imgModel().defaults || {}, edits = imgModel().edits;
  const p = $("img-prompt"), start = d.prompt_start || "";
  if (!p.value.trim() || p.value.trim() === imgPromptStart) p.value = start;
  imgPromptStart = start;
  // an image: an edit's references, or (a model without edits) the one image img2img starts from; its strength
  // (how much of the schedule runs from it) beside it, the model's default as the placeholder
  $("img-ref-l").textContent = edits ? tr("img.edit", "Edit an image (optional)") : tr("img.img2img", "Start from an image (optional, img2img)");
  $("img-ref").multiple = !!edits;
  const refs = ($("img-ref").files || []).length > 0;
  $("img-strength-f").hidden = !refs;
  const one = ($("img-ref").files || []).length === 1;   // extend takes the one image it grows
  $("img-ext-f").hidden = !one;
  $("img-steps-f").hidden = !!d.steps_fixed;
  $("img-steps").min = d.steps_min || 1;
  $("img-steps").max = d.steps_max || 100;
  $("img-steps").placeholder = String((refs && edits ? d.edit_steps : d.steps) || "");
  const token = !!d.guidance_token;   // one token, not a second pass with a negative prompt
  $("img-neg-f").hidden = token;
  $("img-cfg-l").textContent = token ? tr("img.guidance", "Guidance") : tr("img.guidanceCfg", "Guidance (CFG)");
  $("img-cfg").placeholder = d.guidance > 1 || token ? String(d.guidance) : tr("img.off", "off");
  $("img-bg-f").hidden = !d.transparency;
  // the samplers the model takes (Anima's, Mage-Flow's without edits), its own first
  const samplers = d.samplers || [];
  $("img-sampler-f").hidden = samplers.length < 2;
  $("img-sampler").replaceChildren(...samplers.map(x => new Option(x, x)));
  if (d.sampler) $("img-sampler").value = d.sampler;
  imgCount();
  imgFormat();
  imgNegHint();
  imgMossSetup();
  imgGuideSetup();
  imgCtrlSetup();
  imgLoras();
}
// the adapters this image model applies (/health's image_models[].defaults.loras, serve/loras.py's listing): the ones
// it takes, chosen here, with a strength each (the API's -2 to 2, starting from the listing's recommended one) and,
// where the file names them, its trigger words, which a button puts into the prompt.  The choice is kept in this
// browser for each model (xestrata.img_loras.<model>) and comes back with it.  A model whose listing is empty takes no
// adapter (HunyuanImage 3.0, whose config names none: the DiT is not one of TARGETS): the block is hidden and none is sent.
const IMG_LORA_COUNT = 4, IMG_LORA_SCALE = 2;   // serve/loras.py's MAX_LORA, and its SCALE_MIN..SCALE_MAX
let imgLoraSel = [];   // [{name, scale}]: the adapters the next request applies, in the order they were chosen
function imgLoras() {
  const d = imgModel().defaults || {}, list = d.loras || [];
  $("img-lora").hidden = !(d.loras_take ?? list.length);    // an older server says nothing of loras_take
  imgLoraFiles(list);
  const by = new Map(list.map(e => [e.name, e]));
  const kept = list.length ? store.get(`img_loras.${imgModel().id || "default"}`, []) : [];
  const names = new Set();
  imgLoraSel = (Array.isArray(kept) ? kept : []).filter(u => {
    if (!u || typeof u.name !== "string" || !by.has(u.name) || names.has(u.name)) return false;
    names.add(u.name);
    return true;
  }).slice(0, IMG_LORA_COUNT)
    .map(u => ({name: u.name, scale: imgLoraStrength(u.scale, by.get(u.name).scale)}));
  imgLoraDraw(list);
}
// a strength the API takes: the field's number within -2..2 at two decimals, `fallback` (the listing's recommended
// one) when the field is empty or not a number, else the API's default 1
function imgLoraStrength(value, fallback) {
  const v = value == null || value === "" || typeof value === "boolean" ? NaN : Number(value);
  const want = Number.isFinite(v) ? v : Number(fallback);
  const use = Number.isFinite(want) ? want : 1;
  return Math.max(-IMG_LORA_SCALE, Math.min(IMG_LORA_SCALE, Math.round(use * 100) / 100));
}
// the picker (the adapters not chosen yet) and a chip for each chosen one: its name, its strength, its trigger words
// when it has them, and the button that takes it off
function imgLoraDraw(list) {
  const add = $("img-lora-add"), chosen = new Set(imgLoraSel.map(u => u.name));
  const open = list.filter(e => !chosen.has(e.name));
  add.replaceChildren(new Option(tr("img.loraAdd", "Add a LoRA…"), ""), ...open.map(e => new Option(e.name, e.name)));
  add.value = "";
  add.disabled = !open.length || imgLoraSel.length >= IMG_LORA_COUNT;
  $("img-lora-chips").replaceChildren(...imgLoraSel.map(u => {
    const e = list.find(x => x.name === u.name) || {name: u.name};
    const chip = document.createElement("div"), name = document.createElement("span");
    chip.className = "img-lora-chip";
    chip.dataset.name = u.name;
    name.className = "img-lora-chip__name";
    name.textContent = u.name;
    name.title = imgLoraAbout(e);
    const scale = document.createElement("input");
    scale.className = "st-input";
    scale.type = "number";
    scale.min = String(-IMG_LORA_SCALE);
    scale.max = String(IMG_LORA_SCALE);
    scale.step = "0.05";
    scale.value = String(u.scale);
    scale.setAttribute("aria-label", tr("img.strength", "Strength"));
    scale.onchange = () => { u.scale = imgLoraStrength(scale.value, e.scale); scale.value = String(u.scale); imgLoraSave(); };
    chip.append(name, scale);
    if (e.trigger) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "st-btn st-btn--secondary";
      b.textContent = tr("img.loraTrigger", "Trigger");
      b.title = tr("img.loraTriggerTitle", "Put its trigger words into the prompt");
      b.onclick = () => imgLoraTrigger(e.trigger);
      chip.append(b);
    }
    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "st-btn st-btn--icon";
    rm.textContent = "×";
    rm.title = tr("img.loraRemove", "Remove this LoRA");
    rm.setAttribute("aria-label", rm.title);
    rm.onclick = () => { imgLoraSel = imgLoraSel.filter(x => x !== u); imgLoraSave(); imgLoraDraw(list); };
    chip.append(rm);
    return chip;
  }));
  const most = imgLoraSel.length >= IMG_LORA_COUNT ? tr("img.loraMost", "Up to {n} LoRAs at once (the API's limit)", {n: IMG_LORA_COUNT}) : "";
  $("img-lora-hint").textContent = most;
  $("img-lora-hint").hidden = !most;
}
// this model's files, each with its delete button
function imgLoraFiles(list) {
  $("img-lora-files").hidden = !list.length;
  $("img-lora-files-sum").textContent = tr("img.loraFiles", "LoRA files on the server ({n})", {n: list.length});
  $("img-lora-file-list").replaceChildren(...list.map((e) => {
    const row = document.createElement("div"), name = document.createElement("span"), rm = document.createElement("button");
    row.className = "img-lora-file";
    name.textContent = e.path;
    name.title = imgLoraAbout(e);
    rm.type = "button";
    rm.className = "st-btn st-btn--secondary";
    rm.textContent = tr("img.loraDelete", "Delete");
    rm.onclick = () => imgLoraRemove(e);
    row.append(name, rm);
    return row;
  }));
}
// a chip's tooltip: the rank and the file's size, and the kinds of weight it changes
function imgLoraAbout(e) {
  const parts = [tr("img.loraAbout", "rank {rank}, {size} MiB", {rank: e.rank || "–", size: e.size_mib == null ? "–" : e.size_mib})];
  if ((e.targets || []).length) parts.push(e.targets.join(", "));
  return parts.join(" · ");
}
// an adapter's trigger words into the prompt, once: after what is written there, comma-separated (the file's own
// words, not a <lora:...> tag: the page names its adapters in the request's field)
function imgLoraTrigger(words) {
  const p = $("img-prompt"), was = p.value.trim();
  if (!was) p.value = words;
  else if (!was.includes(words)) p.value = `${was.replace(/[\s,]+$/, "")}, ${words}`;
  p.focus();
}
function imgLoraSave() {
  store.set(`img_loras.${imgModel().id || "default"}`, imgLoraSel.map(u => ({name: u.name, scale: u.scale})));
}
// the adapters this request asks for, as the API's field (serve/loras.py's "lora": [{"name", "scale"}]); none for a
// model whose block is hidden, or when none is chosen (the model's own weights)
function imgLorasBody() {
  return $("img-lora").hidden ? [] : imgLoraSel.slice(0, IMG_LORA_COUNT).map(u => ({name: u.name, scale: imgLoraStrength(u.scale)}));
}
$("img-lora-add").onchange = () => {
  const list = (imgModel().defaults || {}).loras || [], e = list.find(x => x.name === $("img-lora-add").value);
  if (e && imgLoraSel.length < IMG_LORA_COUNT && !imgLoraSel.some(u => u.name === e.name)) {
    imgLoraSel.push({name: e.name, scale: imgLoraStrength(null, e.scale)});
    imgLoraSave();
  }
  imgLoraDraw(list);
};
// MOSS-Image's 4-step LoRA needs more steps for larger images (the server chooses the same defaults).
function imgDefaultSteps(d) {
  if (!d.moss_turbo) return d.steps || 1;
  let [w, h] = $("img-size").value === "custom" ? [+$("img-w").value, +$("img-h").value]
    : ($("img-size").value === "auto" ? "1024x1024" : $("img-size").value).split("x").map(Number);
  w = Math.ceil((w || 1024) / 16) * 16;
  h = Math.ceil((h || 1024) / 16) * 16;
  return w * h <= 1024 ** 2 ? 4 : w * h <= 1536 ** 2 ? 6 : 8;
}
// the count: up to max_n, and as many as take budget_s at the speed the server measured (its rates; before it has
// made an image, 4), with the time the images chosen take (the server refuses more, ImageGen.check_n)
function imgEstimate(n) {
  const d = imgModel().defaults || {}, rates = d.rates || {};
  const refs = ($("img-ref").files || []).length > 0, edit = refs && imgModel().edits;
  const pts = rates[edit ? "edit" : "generate"] || rates.generate || rates.edit;
  if (!pts || !pts.length) return null;
  let [w, h] = $("img-size").value === "custom" ? [+$("img-w").value, +$("img-h").value]
    : ($("img-size").value === "auto" ? "1024x1024" : $("img-size").value).split("x").map(Number);
  w = Math.ceil((w || 1024) / 16) * 16;
  h = Math.ceil((h || 1024) / 16) * 16;
  if (d.buckets && d.buckets.length) {   // the model's own sizes: the one whose shape is nearest (the server's choice)
    const r = h / w;
    [w, h] = d.buckets.reduce((a, b) => Math.abs(b[1] / b[0] - r) < Math.abs(a[1] / a[0] - r) ? b : a);
  }
  let steps = d.steps_fixed ? d.steps : (+$("img-steps").value || (edit ? d.edit_steps : imgDefaultSteps(d)) || 1);
  if (refs) {   // a strength runs part of the schedule (the server's strength_run)
    const s = $("img-strength").value !== "" ? Number($("img-strength").value) : imgStrength(d, steps);
    if (s > 0 && s < 1) steps -= Math.floor(Math.max(steps - steps * s, 0));
  }
  const g = $("img-cfg").value !== "" ? Number($("img-cfg").value) : (d.guidance || 1);
  if (g > 1 && !d.guidance_token && (d.negative_prompt != null || $("img-neg").value.trim())) steps *= 2;
  // as the server's ImageGen.estimate_s: the size measured nearest, a step's time scaled (size_exp above it)
  const mp = w * h / 1e6;
  const [near, stepS, restS] = pts.reduce((a, p) => Math.abs(Math.log(mp / p[0])) < Math.abs(Math.log(mp / a[0])) ? p : a);
  const scale = mp / near;
  return n * (steps * stepS * scale ** (scale > 1 ? (d.size_exp || 1.5) : 1) + restS * scale);
}
// The server's LoRA folder from here (serve/loras.py): a file uploaded (the button, or dropped on the block), or one
// the server fetches from Hugging Face, kept where an image model takes it; and each file of this model, to remove.
// After each, /health is read again for the listings.
function imgLoraStatus(text, kind = "") {
  const el = $("img-lora-status");
  el.textContent = text || "";
  el.hidden = !text;
  el.dataset.kind = kind;
}
async function imgLoraRefresh() {
  try { health = await (await fetch("health", {cache: "no-store"})).json(); } catch (e) { return; }
  imgModels();
}
async function imgLoraError(r) {
  try { return (await r.json()).error.message; } catch (e) { return `HTTP ${r.status}`; }
}
function imgLoraUpload(file) {
  if (!file) return;
  if (!/\.(safetensors|gguf)$/i.test(file.name)) {
    imgLoraStatus(tr("img.loraType", "A LoRA is a .safetensors or .gguf file"), "error");
    return;
  }
  const x = new XMLHttpRequest();                 // XHR, not fetch: its upload reports how far it is
  x.open("POST", `v1/images/loras?name=${encodeURIComponent(file.name)}`);
  for (const [k, v] of Object.entries(headers())) x.setRequestHeader(k, v);
  x.setRequestHeader("Content-Type", "application/octet-stream");
  x.upload.onprogress = (e) => {
    if (e.lengthComputable) imgLoraStatus(tr("img.loraUploading", "Uploading {name}: {pct}%", {name: file.name, pct: Math.round(100 * e.loaded / e.total)}));
  };
  x.onerror = () => imgLoraStatus(tr("img.loraFailed", "Not added: {why}", {why: tr("pill.unreachable", "Server not reachable")}), "error");
  x.onload = async () => {
    let j = {};
    try { j = JSON.parse(x.responseText); } catch (e) { /* not json */ }
    if (x.status !== 200) {
      imgLoraStatus(tr("img.loraFailed", "Not added: {why}", {why: (j.error && j.error.message) || `HTTP ${x.status}`}), "error");
      return;
    }
    imgLoraStatus(tr("img.loraAdded", "Added {name}", {name: j.added.name}));
    await imgLoraRefresh();
  };
  imgLoraStatus(tr("img.loraUploading", "Uploading {name}: {pct}%", {name: file.name, pct: 0}));
  x.send(file);
}
async function imgLoraFetch() {
  const url = $("img-lora-url").value.trim();
  if (!url) return;
  let r;
  try {
    r = await fetch("v1/images/loras/fetch", {method: "POST", headers: headers(true), body: JSON.stringify({url})});
  } catch (e) { imgLoraStatus(tr("img.loraFailed", "Not added: {why}", {why: tr("pill.unreachable", "Server not reachable")}), "error"); return; }
  if (r.status !== 202) { imgLoraStatus(tr("img.loraFailed", "Not added: {why}", {why: await imgLoraError(r)}), "error"); return; }
  const job = await r.json();
  $("img-lora-url").value = "";
  let misses = 0;
  for (;;) {                                       // the download, until it ends (the server keeps going without us)
    const mb = (n) => fmt((n || 0) / 1048576, 0);
    imgLoraStatus(job.total ? tr("img.loraFetching", "Fetching {name}: {got} of {total} MB", {name: job.name, got: mb(job.bytes), total: mb(job.total)})
                            : tr("img.loraFetchingSize", "Fetching {name}: {got} MB", {name: job.name, got: mb(job.bytes)}));
    await new Promise((ok) => setTimeout(ok, 1000));
    let poll = null, j = null;
    try { poll = await fetch(`v1/images/loras/fetch/${job.id}`, {headers: headers()}); } catch (e) { /* the server may be down */ }
    if (poll && !poll.ok) {                        // a restart dropped FETCHES: "no such fetch", never a state
      imgLoraStatus(tr("img.loraFailed", "Not added: {why}", {why: await imgLoraError(poll)}), "error");
      return;
    }
    try { if (poll) j = await poll.json(); } catch (e) { /* a partial answer: try again */ }
    if (!j) {
      if (++misses > 5) {                          // a server that stays away is not going to answer either
        imgLoraStatus(tr("img.loraFailed", "Not added: {why}", {why: tr("pill.unreachable", "Server not reachable")}), "error");
        return;
      }
      continue;
    }
    misses = 0;
    Object.assign(job, j);
    if (job.state === "done") { imgLoraStatus(tr("img.loraAdded", "Added {name}", {name: job.added.name})); await imgLoraRefresh(); return; }
    if (job.state === "failed") { imgLoraStatus(tr("img.loraFailed", "Not added: {why}", {why: job.error}), "error"); return; }
  }
}
async function imgLoraRemove(e) {
  if (!confirm(tr("img.loraRemoveConfirm", "Delete {name} from the server's LoRA folder? The file is removed for every image model.", {name: e.path}))) return;
  let r;
  try {
    r = await fetch("v1/images/loras/remove", {method: "POST", headers: headers(true), body: JSON.stringify({path: e.path})});
  } catch (err) { imgLoraStatus(tr("img.loraRemoveFailed", "Not removed: {why}", {why: tr("pill.unreachable", "Server not reachable")}), "error"); return; }
  if (!r.ok) { imgLoraStatus(tr("img.loraRemoveFailed", "Not removed: {why}", {why: await imgLoraError(r)}), "error"); return; }
  imgLoraSel = imgLoraSel.filter((u) => u.name !== e.name);
  imgLoraSave();
  imgLoraStatus(tr("img.loraRemoved", "Removed {name}", {name: e.name}));
  await imgLoraRefresh();
}
$("img-lora-upload").onclick = () => $("img-lora-file").click();
$("img-lora-file").onchange = () => { imgLoraUpload($("img-lora-file").files[0]); $("img-lora-file").value = ""; };
$("img-lora-fetch").onclick = imgLoraFetch;
$("img-lora-url").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); imgLoraFetch(); } };
for (const ev of ["dragenter", "dragover"]) $("img-lora").addEventListener(ev, (e) => {
  if ([...(e.dataTransfer.items || [])].some((i) => i.kind === "file")) { e.preventDefault(); $("img-lora").classList.add("is-drop"); }
});
$("img-lora").addEventListener("dragleave", () => $("img-lora").classList.remove("is-drop"));
$("img-lora").addEventListener("drop", (e) => {
  $("img-lora").classList.remove("is-drop");
  const f = e.dataTransfer.files && e.dataTransfer.files[0];
  if (f) { e.preventDefault(); imgLoraUpload(f); }
});
// the strength a request without one gets: an edit's 1; an img2img's d.strength at most, lowered with few steps so
// that it skips one (the server's img2img_strength)
function imgStrength(d, steps) {
  const s = d.strength != null ? d.strength : 1;
  return !d.img2img || s >= 1 || steps < 2 ? s : Math.min(s, 1 - 1 / steps);
}
function imgStrengthHint() {
  const d = imgModel().defaults || {};
  const steps = d.steps_fixed ? d.steps : (+$("img-steps").value || imgDefaultSteps(d));
  $("img-strength").placeholder = String(+imgStrength(d, steps).toFixed(2));
}
function imgCount() {
  imgStrengthHint();
  const d = imgModel().defaults || {}, n = $("img-n"), was = +n.value || 1;
  if (d.moss_turbo) $("img-steps").placeholder = String(imgDefaultSteps(d));
  const maxN = d.max_n || 16, budget = d.budget_s || 600, one = imgEstimate(1);
  const most = one == null ? Math.min(maxN, 4) : Math.max(1, Math.min(maxN, Math.floor(budget / one)));
  if (n.options.length !== most)
    n.replaceChildren(...Array.from({length: most}, (_, i) => new Option(String(i + 1))));
  n.value = String(Math.min(was, most));
  const est = imgEstimate(+n.value);
  $("img-n-est").textContent = est == null ? "" : est < 90 ? tr("img.aboutS", "about {n} s", {n: Math.max(1, Math.round(est))})
    : tr("img.aboutMin", "about {n} min", {n: (est / 60).toFixed(est < 600 ? 1 : 0)});
  $("img-n-f").title = one == null ? tr("img.countFirst", "Up to 4 until the server has made an image and measured its speed")
    : tr("img.countMost", "Up to {n}: the images one request makes in {min} min at most (budget_s)", {n: most, min: Math.round(budget / 60)});
  imgSliders();
}
for (const id of ["img-size", "img-w", "img-h", "img-steps", "img-cfg", "img-n", "img-strength"])
  $(id).addEventListener("input", imgCount);
$("img-size").addEventListener("change", imgCount);
// whether the negative prompt is used: only with guidance above 1, and some models guide only with one
function imgNegHint() {
  const d = imgModel().defaults || {};
  const g = $("img-cfg").value !== "" ? Number($("img-cfg").value) : (d.guidance || 1);
  const neg = $("img-neg").value.trim() !== "";
  let msg = "";
  if (d.guidance_token) msg = "";   // no negative prompt: the field is hidden
  else if (neg && g <= 1) msg = tr("img.negUnused", "The negative prompt is used only with guidance above 1.");
  else if (!neg && g > 1 && d.negative_prompt == null) msg = tr("img.negNeeded", "This image model guides only with a negative prompt.");
  $("img-neg-hint").textContent = msg;
  $("img-neg-hint").hidden = !msg;
}
// the mask (every model takes one): the first image (an edit's reference, or img2img's) under a canvas of its own
// size, painted where it is to change; sent as OpenAI's mask, a PNG of that size transparent where it was painted
let imgMaskURL = null;
function imgMaskSetup() {
  const d = imgModel().defaults || {};
  const f = ($("img-ref").files || [])[0];
  if (imgMaskURL) URL.revokeObjectURL(imgMaskURL);
  imgMaskURL = null;
  $("img-mask").hidden = !(f && d.mask);
  $("img-crop").checked = d.crop_edit !== false;
  $("img-refine-f").hidden = !(d.refine && ($("img-ref").files || []).length > 1);
  if ($("img-mask").hidden) { imgLayoutDraw(); return; }
  imgMaskURL = URL.createObjectURL(f);
  const img = $("img-mask-img"), c = $("img-mask-paint");
  img.onload = () => { c.width = img.naturalWidth; c.height = img.naturalHeight; imgLayoutDraw(); };
  img.src = imgMaskURL;
}
(() => {
  const c = $("img-mask-paint");
  let last = null;
  const at = (ev) => {
    const r = c.getBoundingClientRect();
    return [(ev.clientX - r.left) * c.width / r.width, (ev.clientY - r.top) * c.height / r.height, c.width / r.width];
  };
  const stroke = (a, b) => {
    const g = c.getContext("2d");
    g.globalCompositeOperation = $("img-erase").checked ? "destination-out" : "source-over";
    g.strokeStyle = "#e11d48";
    g.lineCap = g.lineJoin = "round";
    g.lineWidth = Number($("img-brush").value) * b[2];   // the brush in screen pixels, at the image's size
    g.beginPath();
    g.moveTo(a[0], a[1]);
    g.lineTo(b[0], b[1]);
    g.stroke();
  };
  c.onpointerdown = (ev) => { c.setPointerCapture(ev.pointerId); last = at(ev); stroke(last, last); };
  c.onpointermove = (ev) => { if (!last) return; const p = at(ev); stroke(last, p); last = p; };
  c.onpointerup = c.onpointercancel = () => { last = null; };
})();
$("img-mask-clear").onclick = () => { const c = $("img-mask-paint"); c.getContext("2d").clearRect(0, 0, c.width, c.height); };
// the words' mask (POST /v1/images/segmentations: SAM 3, or Florence-2 where its license is not agreed to) painted
// into the canvas over what is there, the brush free to change it after
async function imgRegionMask() {
  const f = ($("img-ref").files || [])[0], words = $("img-region").value.trim();
  if (!f || !words) return;
  $("img-region-go").disabled = true;
  try {
    const r = await fetch("v1/images/segmentations", {method: "POST", headers: headers(true),
      body: JSON.stringify({image: await readAsDataURL(f), prompt: words})});
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
    const c = $("img-mask-paint"), g = c.getContext("2d");
    const px = g.getImageData(0, 0, c.width, c.height);
    for (const d of j.data) {
      if (!d.mask) continue;
      const im = new Image();
      await new Promise((ok, no) => { im.onload = ok; im.onerror = no; im.src = "data:image/png;base64," + d.mask; });
      const t = document.createElement("canvas");
      t.width = c.width; t.height = c.height;
      t.getContext("2d").drawImage(im, 0, 0, c.width, c.height);
      const m = t.getContext("2d").getImageData(0, 0, c.width, c.height).data;
      for (let i = 0; i < m.length; i += 4)
        if (m[i] > 127) { px.data[i] = 0xe1; px.data[i + 1] = 0x1d; px.data[i + 2] = 0x48; px.data[i + 3] = 255; }
    }
    g.putImageData(px, 0, 0);
    $("img-hint").textContent = j.data.length ? tr("img.regionFound", "{n} found by {model}", {n: j.data.length, model: j.model})
      : tr("img.regionNone", "Not found: try other words");
    $("img-sam-license").hidden = !(j.xestrata && /license/.test(j.xestrata.fallback || ""));
  } catch (e) {
    toast("error", tr("img.regionGo", "Make mask"), String(e.message || e), 8000);
  } finally {
    $("img-region-go").disabled = false;
  }
}
$("img-region-go").onclick = imgRegionMask;
$("img-region").onkeydown = (ev) => { if (ev.key === "Enter") { ev.preventDefault(); imgRegionMask(); } };
// SAM 3's license (Meta's SAM License, fetched to show): agreed here, the server fetches its weights and finds parts
// with it; until then Florence-2 (MIT) does
$("img-sam-license").onclick = async (ev) => {
  ev.preventDefault();
  try {
    const r = await fetch("v1/images/licenses/sam3", {headers: headers()});
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
    if (j.status !== "ready") { toast("info", tr("img.samLicense", "SAM 3's license…"), tr("img.samFetching", "Fetching the license's text: try again in a moment."), 6000); return; }
    const d = document.createElement("dialog");
    d.className = "attach-preview";
    d.innerHTML = `<div class="attach-preview__head"><span class="attach-preview__name"></span></div><div class="attach-preview__body"><pre></pre></div>` +
      `<div class="attach-preview__foot"><button type="button" class="st-btn" data-agree></button> <button type="button" class="st-btn" data-close></button></div>`;
    d.querySelector(".attach-preview__name").textContent = tr("img.samTitle", "SAM 3.1: the SAM License (Meta's)");
    d.querySelector("pre").textContent = j.text;
    d.querySelector("[data-agree]").textContent = j.accepted ? tr("img.samAgreed", "Agreed") : tr("img.samAgree", "I agree");
    d.querySelector("[data-agree]").disabled = !!j.accepted;
    d.querySelector("[data-close]").textContent = tr("close", "Close");
    d.querySelector("[data-close]").onclick = () => d.close();
    d.querySelector("[data-agree]").onclick = async () => {
      const a = await fetch("v1/images/licenses/sam3", {method: "POST", headers: headers(true), body: JSON.stringify({accept: true})});
      if (a.ok) { $("img-sam-license").hidden = true; toast("info", tr("img.samTitle", "SAM 3.1: the SAM License (Meta's)"), tr("img.samDone", "Agreed: the next mask is found by SAM 3 (its weights, 1.7 GB, are fetched first)."), 8000); }
      d.close();
    };
    d.addEventListener("close", () => d.remove());
    document.body.appendChild(d);
    d.showModal();
  } catch (e) {
    toast("error", tr("img.samLicense", "SAM 3's license…"), String(e.message || e), 8000);
  }
};
// the mask as a data: URL, or null where nothing is painted
function imgMask() {
  const c = $("img-mask-paint");
  if ($("img-mask").hidden || !c.width) return null;
  const px = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
  let painted = false;
  for (let i = 3; i < px.length && !painted; i += 4) painted = px[i] > 0;
  if (!painted) return null;
  const m = document.createElement("canvas");
  m.width = c.width;
  m.height = c.height;
  const g = m.getContext("2d");
  g.fillRect(0, 0, m.width, m.height);
  g.globalCompositeOperation = "destination-out";
  g.drawImage(c, 0, 0);
  return m.toDataURL("image/png");
}
// MOSS-Image's own fields, shown where /health's defaults have a layout: the prompt written out by the chat's model
// (enhance), the schedule's shift, the blocks guidance's negative pass skips, skip-layer guidance, and a layout of
// boxes drawn over the image.  A box is kept in shares of the image's sides, so a change of size keeps it in place;
// it goes as the API's layout, [x_min, y_min, x_max, y_max] in the image's pixels from its top-left corner.
const imgLayout = {boxes: [], sel: -1};
const clamp01 = (v) => Math.min(1, Math.max(0, v));
// the size the boxes are counted in: the size chosen; "auto" is 1024 x 1024, or the starting image's shape at about
// as many pixels (sent as that size, so that the boxes and the image agree)
function imgLayoutWH() {
  const v = $("img-size").value;
  if (v === "custom") return [+$("img-w").value || 1024, +$("img-h").value || 1024];
  if (v !== "auto") return v.split("x").map(Number);
  const im = $("img-mask-img");
  if (!imgMaskURL || !im.naturalWidth) return [1024, 1024];
  const s = Math.sqrt(1024 * 1024 / (im.naturalWidth * im.naturalHeight));
  return [Math.max(256, Math.round(im.naturalWidth * s / 16) * 16), Math.max(256, Math.round(im.naturalHeight * s / 16) * 16)];
}
// the sampling guidance the model takes (its defaults' guidance_methods): each method's box and its main parameter
const IMG_GUIDE = {detail_daemon: "detail_amount", skip_layer_guidance: "scale", apg: "eta", cfg_norm: "strength",
                   cfg_zero_star: null};
function imgGuideSetup() {
  const g = (imgModel().defaults || {}).guidance_methods || {};
  $("img-guide").hidden = !Object.keys(g).length;
  for (const [name, param] of Object.entries(IMG_GUIDE)) {
    $(`img-g-${name}-f`).hidden = !g[name];
    if (g[name] && param) $(`img-g-${name}-v`).placeholder = String(g[name].params[param].default);
  }
}
function imgGuideBody(body) {
  if ($("img-guide").hidden) return;
  const out = [];
  for (const [name, param] of Object.entries(IMG_GUIDE)) {
    if ($(`img-g-${name}-f`).hidden || !$(`img-g-${name}`).checked) continue;
    const v = param ? $(`img-g-${name}-v`).value : "";
    out.push(v !== "" ? {name, [param]: Number(v)} : name);
  }
  if (out.length) body.guidance = out;
}
// the composition from a picture (image_controls.py: the model's defaults' control, its mode and types): the kind,
// the picture, ControlNet's strength and its share of the steps (a reference image's model has neither), the map
// looked at before sending (POST /v1/images/controls) and sent as it is
let imgCtrlMap = null;
function imgCtrlSetup() {
  const c = (imgModel().defaults || {}).control;
  $("img-ctrl").hidden = !c;
  if (!c) return;
  for (const o of $("img-ctrl-type").options) o.hidden = !!o.value && o.value !== "none" && !c.types.includes(o.value);
  if ($("img-ctrl-type").selectedOptions[0] && $("img-ctrl-type").selectedOptions[0].hidden) $("img-ctrl-type").value = "";
  imgCtrlKind();
}
// the kind's way into the model (/health's control.modes): ControlNet's strength and span, MOSS-Image's adapter's
// strength and end (no start: not trained), a reference image's neither
function imgCtrlMode() {
  const c = (imgModel().defaults || {}).control || {}, k = $("img-ctrl-type").value;
  return (c.modes || {})[k === "none" ? "canny" : k] || c.mode;
}
function imgCtrlKind() {
  const k = $("img-ctrl-type").value, mode = imgCtrlMode();
  $("img-ctrl-strength-f").hidden = !["controlnet", "moss", "lora"].includes(mode);
  $("img-ctrl-span-f").hidden = mode !== "controlnet" && mode !== "moss";
  $("img-ctrl-start").hidden = mode === "moss";
  $("img-ctrl-hint").hidden = mode !== "reference";
  $("img-ctrl-hint").textContent = mode === "reference" ? tr("img.ctrlRefHint", "This model has no ControlNet: the map goes in as one more reference image, and the prompt asks to follow it.") : "";
  $("img-ctrl-body").hidden = !k;
  $("img-ctrl-canny-f").hidden = k !== "canny";
  $("img-ctrl-pose-f").hidden = k !== "pose";
  $("img-ctrl-drawing-f").hidden = mode !== "controlnet" || !["lineart", "lineart_coarse"].includes(k);
  $("img-ctrl-regions-f").hidden = mode !== "moss" || k !== "color";
  $("img-ctrl-preview").hidden = k === "none";
  imgCtrlReset();
}
function imgCtrlReset() {
  imgCtrlMap = null;
  $("img-ctrl-map").hidden = true;
  $("img-ctrl-use").checked = false;
  $("img-ctrl-use").disabled = true;
}
// the control's fields (the API's), the picture as a data: URL
async function imgCtrlFields() {
  const k = $("img-ctrl-type").value, f = ($("img-ctrl-file").files || [])[0];
  if (!k || !f) return null;
  const c = {type: k, image: await readAsDataURL(f)};
  const num = (id, key) => { if ($(id).value !== "") c[key] = Number($(id).value); };
  num("img-ctrl-res", "resolution");
  if (k === "canny") { num("img-ctrl-low", "low_threshold"); num("img-ctrl-high", "high_threshold"); }
  if (k === "pose") Object.assign(c, {detect_body: $("img-ctrl-body-on").checked, detect_hands: $("img-ctrl-hands").checked, detect_face: $("img-ctrl-face").checked});
  if (!$("img-ctrl-drawing-f").hidden && $("img-ctrl-drawing").checked) c.lineart_input = "drawing";
  if (!$("img-ctrl-regions-f").hidden && $("img-ctrl-color-map").checked) c.preprocess = false;
  return c;
}
async function imgCtrlBody(body) {
  if ($("img-ctrl").hidden || !$("img-ctrl-type").value) return null;
  const c = await imgCtrlFields();
  if (!c) return tr("img.ctrlNoPicture", "Choose the picture to take the composition from (or turn the control off).");
  // the map shown, as it is: MOSS-Image's color and depth keep their kind (preprocess false), the others are "none"
  if (imgCtrlMap && $("img-ctrl-use").checked) {
    delete c.lineart_input;
    Object.assign(c, ["moss", "lora"].includes(imgCtrlMode()) ? {preprocess: false, image: imgCtrlMap} : {type: "none", image: imgCtrlMap});
  }
  if (!$("img-ctrl-regions-f").hidden) {
    const lines = $("img-ctrl-regions").value.split(/\r?\n/).map(x => x.trim()).filter(Boolean);
    if (lines.length) {
      const regions = lines.map(x => x.match(/^(#[0-9a-fA-F]{6})\s*:\s*(\S.*)$/));
      if (regions.some(x => !x)) return tr("img.ctrlRegionsInvalid", "Each region needs a #rrggbb color, a colon, and a description.");
      c.regions = regions.map(x => ({color: x[1], prompt: x[2]}));
    }
  }
  if (!$("img-ctrl-strength-f").hidden && $("img-ctrl-strength").value !== "") c.strength = Number($("img-ctrl-strength").value);
  if (!$("img-ctrl-span-f").hidden) {
    if ($("img-ctrl-start").value !== "" && !$("img-ctrl-start").hidden) c.start = Number($("img-ctrl-start").value);
    if ($("img-ctrl-end").value !== "") c.end = Number($("img-ctrl-end").value);
  }
  body.control = c;
  return null;
}
$("img-ctrl-type").onchange = imgCtrlKind;
$("img-ctrl-file").onchange = imgCtrlReset;
for (const id of ["img-ctrl-res", "img-ctrl-low", "img-ctrl-high", "img-ctrl-body-on", "img-ctrl-hands", "img-ctrl-face", "img-ctrl-drawing"]) $(id).addEventListener("change", imgCtrlReset);
$("img-ctrl-preview").onclick = async () => {
  const c = await imgCtrlFields();
  if (!c) { toast("error", tr("img.ctrlMap", "The control map"), tr("img.ctrlNoPicture", "Choose the picture to take the composition from (or turn the control off)."), 6000); return; }
  const b = $("img-ctrl-preview");
  b.disabled = true;
  try {
    const r = await fetch("v1/images/controls", {method: "POST", headers: headers(true), body: JSON.stringify(c)});
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
    imgCtrlMap = "data:image/png;base64," + j.data[0].b64_json;
    $("img-ctrl-map").src = imgCtrlMap;
    $("img-ctrl-map").hidden = false;
    $("img-ctrl-use").disabled = false;
    $("img-ctrl-use").checked = true;
  } catch (e) {
    toast("error", tr("img.ctrlMap", "The control map"), String(e.message || e), 8000);
  } finally {
    b.disabled = false;
  }
};
function imgMossSetup() {
  const d = imgModel().defaults || {};
  $("img-moss").hidden = !d.layout;
  if (!d.layout) return;
  const boxes = $("img-layout-on").checked;
  $("img-enhance-f").hidden = !d.enhance || boxes;   // the layout is the prompt already: nothing to write out
  $("img-shift").placeholder = String(d.shift);
  $("img-uskip").placeholder = (d.uncond_skip_layers || []).join(", ") || tr("img.noBlocks", "none");
  $("img-slg-scale").placeholder = String(d.slg_scale || 0);
  $("img-slg-start").placeholder = String(d.slg_start || 0);
  $("img-slg-stop").placeholder = String(d.slg_stop == null ? 1 : d.slg_stop);
  $("img-layout").hidden = !boxes;
  imgLayoutDraw();
  imgLayoutFields();
}
function imgBoxName(label) {
  return label === "text" ? tr("img.boxText", "Text") : label === "character" ? tr("img.boxCharacter", "Character") : tr("img.boxObject", "Object");
}
function imgLayoutDraw() {
  if ($("img-layout").hidden) return;
  const st = $("img-layout-stage"), [w, h] = imgLayoutWH();
  st.style.aspectRatio = `${w} / ${h}`;
  st.style.backgroundImage = imgMaskURL ? `url("${imgMaskURL}")` : "none";
  st.replaceChildren(...imgLayout.boxes.map((b, i) => {
    const e = document.createElement("div"), hd = document.createElement("span");
    e.className = "img-box";
    e.dataset.i = String(i);
    e.dataset.label = b.label;
    e.setAttribute("aria-selected", String(i === imgLayout.sel));
    Object.assign(e.style, {left: `${b.x0 * 100}%`, top: `${b.y0 * 100}%`, width: `${(b.x1 - b.x0) * 100}%`, height: `${(b.y1 - b.y0) * 100}%`,
                            zIndex: String(1 + Math.round((1 - (b.x1 - b.x0) * (b.y1 - b.y0)) * 1000))});   // a smaller box over a larger one
    e.textContent = b.label === "text" && b.text ? `"${b.text}"` : b.caption || imgBoxName(b.label);
    hd.className = "img-box__handle";
    e.append(hd);
    return e;
  }));
}
// the selected box's fields (set when the selection changes, not while they are typed in)
function imgLayoutFields() {
  const b = imgLayout.boxes[imgLayout.sel];
  $("img-layout-item").hidden = !b;
  if (!b) return;
  $("img-box-label").value = b.label;
  $("img-box-caption").value = b.caption;
  $("img-box-text").value = b.text;
  $("img-box-text-f").hidden = b.label !== "text";
}
(() => {
  const st = $("img-layout-stage"), least = 0.02;
  let drag = null;   // {i, mode: "new" | "move" | "size", p: where it began, b: the box as it was}
  st.tabIndex = 0;
  const at = (ev) => {
    const r = st.getBoundingClientRect();
    return [clamp01((ev.clientX - r.left) / r.width), clamp01((ev.clientY - r.top) / r.height)];
  };
  st.onpointerdown = (ev) => {
    const p = at(ev), el = ev.target.closest(".img-box");
    st.setPointerCapture(ev.pointerId);
    if (el) {
      const i = +el.dataset.i;
      drag = {i, mode: ev.target.classList.contains("img-box__handle") ? "size" : "move", p, b: {...imgLayout.boxes[i]}};
    } else {
      imgLayout.boxes.push({x0: p[0], y0: p[1], x1: p[0], y1: p[1], label: "object", caption: "", text: ""});
      drag = {i: imgLayout.boxes.length - 1, mode: "new", p, b: null};
    }
    imgLayout.sel = drag.i;
    imgLayoutDraw();
    imgLayoutFields();
  };
  st.onpointermove = (ev) => {
    if (!drag) return;
    const p = at(ev), b = imgLayout.boxes[drag.i];
    if (drag.mode === "new") {
      [b.x0, b.x1] = [Math.min(drag.p[0], p[0]), Math.max(drag.p[0], p[0])];
      [b.y0, b.y1] = [Math.min(drag.p[1], p[1]), Math.max(drag.p[1], p[1])];
    } else if (drag.mode === "move") {   // kept inside the image
      const o = drag.b, dx = Math.min(1 - o.x1, Math.max(-o.x0, p[0] - drag.p[0])), dy = Math.min(1 - o.y1, Math.max(-o.y0, p[1] - drag.p[1]));
      Object.assign(b, {x0: o.x0 + dx, x1: o.x1 + dx, y0: o.y0 + dy, y1: o.y1 + dy});
    } else {
      b.x1 = Math.max(b.x0 + least, p[0]);
      b.y1 = Math.max(b.y0 + least, p[1]);
    }
    imgLayoutDraw();
  };
  st.onpointerup = st.onpointercancel = () => {
    if (!drag) return;
    const b = imgLayout.boxes[drag.i], made = drag.mode === "new";
    if (made && (b.x1 - b.x0 < least || b.y1 - b.y0 < least)) {   // a tap, not a box: nothing selected
      imgLayout.boxes.splice(drag.i, 1);
      imgLayout.sel = -1;
    }
    drag = null;
    imgLayoutDraw();
    imgLayoutFields();
    if (made && imgLayout.sel >= 0) $("img-box-caption").focus();
  };
  st.onkeydown = (ev) => {
    if ((ev.key === "Delete" || ev.key === "Backspace") && imgLayout.sel >= 0) { ev.preventDefault(); $("img-box-delete").click(); }
  };
})();
const imgBox = () => imgLayout.boxes[imgLayout.sel];
$("img-box-label").onchange = () => { const b = imgBox(); if (!b) return; b.label = $("img-box-label").value; imgLayoutFields(); imgLayoutDraw(); };
$("img-box-caption").oninput = () => { const b = imgBox(); if (b) { b.caption = $("img-box-caption").value; imgLayoutDraw(); } };
$("img-box-text").oninput = () => { const b = imgBox(); if (b) { b.text = $("img-box-text").value; imgLayoutDraw(); } };
$("img-box-delete").onclick = () => {
  if (imgLayout.sel < 0) return;
  imgLayout.boxes.splice(imgLayout.sel, 1);
  imgLayout.sel = -1;
  imgLayoutDraw();
  imgLayoutFields();
};
$("img-layout-clear").onclick = () => { imgLayout.boxes = []; imgLayout.sel = -1; imgLayoutDraw(); imgLayoutFields(); };
$("img-layout-on").onchange = imgMossSetup;
for (const id of ["img-size", "img-w", "img-h"]) $(id).addEventListener("input", imgLayoutDraw);
$("img-size").addEventListener("change", imgLayoutDraw);
// a layout made elsewhere (the prompt enhancer's, a chat's generate_image) into the boxes, at the size it was made
// for: that size chosen, and the boxes on, for a change and another image
function imgLayoutLoad(layout, size, prompt) {
  const [w, h] = String(size || "").split("x").map(Number);
  if (!(w > 0 && h > 0) || !layout || !Array.isArray(layout.items)) return;
  const sel = $("img-size");
  if ([...sel.options].some(o => o.value === `${w}x${h}`)) sel.value = `${w}x${h}`;
  else { sel.value = "custom"; $("img-w").value = String(w); $("img-h").value = String(h); }
  imgSizeShow();
  imgLayout.boxes = layout.items.filter(it => Array.isArray(it.bbox) && it.bbox.length === 4).map(it => {
    const [x0, y0, x1, y1] = it.bbox.map(Number);
    return {x0: clamp01(Math.min(x0, x1) / w), y0: clamp01(Math.min(y0, y1) / h), x1: clamp01(Math.max(x0, x1) / w), y1: clamp01(Math.max(y0, y1) / h),
            label: ["object", "character", "text"].includes(it.label) ? it.label : "object", caption: String(it.caption || ""), text: String(it.text || "")};
  });
  imgLayout.sel = -1;
  if (prompt != null) $("img-prompt").value = prompt;
  $("img-layout-on").checked = true;
  $("img-enhance").value = "";
  imgCount();
  imgMossSetup();
  $("img-layout").scrollIntoView({block: "nearest"});
}
// MOSS-Image's fields into a request's body: an error's text when a box cannot go (a text box without its words)
function imgMossBody(body) {
  if ($("img-moss").hidden) return null;
  const num = (id, key) => { if ($(id).value !== "") body[key] = Number($(id).value); };
  num("img-shift", "shift");
  num("img-slg-scale", "slg_scale");
  num("img-slg-start", "slg_start");
  num("img-slg-stop", "slg_stop");
  const blocks = (id, key) => {
    const v = $(id).value.trim();
    if (v) body[key] = /^(none|-)$/i.test(v) ? [] : v.split(/[\s,]+/).filter(Boolean).map(Number);
  };
  blocks("img-uskip", "uncond_skip_layers");
  blocks("img-slg", "slg_layers");
  if ($("img-layout-on").checked && imgLayout.boxes.length) {
    const [w, h] = imgLayoutWH(), items = [];
    for (const b of imgLayout.boxes) {
      const words = b.text.trim(), text = b.label === "text";
      if (text && !words) return tr("img.boxNeedsWords", "A text box needs its words.");
      items.push({label: b.label, caption: b.caption.trim() || (text ? words : imgBoxName(b.label)),
                  ...(text ? {text: words} : {}),
                  bbox: [Math.round(b.x0 * w), Math.round(b.y0 * h), Math.round(b.x1 * w), Math.round(b.y1 * h)]});
    }
    body.layout = {items};
    if (body.size === "auto") body.size = `${w}x${h}`;
  } else if ($("img-enhance").value && !$("img-enhance-f").hidden) {
    body.enhance = $("img-enhance").value;
  }
  return null;
}
// what the prompt enhancer did (the response's xestrata.enhance), under the image: the prompt it wrote, or its layout
// with a button that loads it into the boxes, or why it gave nothing
function imgEnhanced(j, item) {
  const e = j.xestrata && j.xestrata.enhance;
  if (!e) return null;
  const div = document.createElement("div"), p = document.createElement("span");
  div.className = "img-enhanced";
  if (e.error) p.textContent = tr("img.enhanceFailed", "The chat's model gave nothing usable ({error}); the prompt was used as it was.", {error: e.error});
  else if (e.made === "layout") p.textContent = tr("img.enhancedLayout", {one: "The chat's model laid the image out in {n} box.", other: "The chat's model laid the image out in {n} boxes."}, {n: (e.layout.items || []).length});
  else p.textContent = tr("img.enhancedCaption", "The chat's model wrote the prompt: {prompt}", {prompt: (item && item.revised_prompt) || e.prompt || ""});
  div.append(p);
  if (!e.error && e.made === "layout" && e.layout) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "st-btn";
    b.textContent = tr("img.layoutEdit", "Edit this layout");
    b.onclick = () => imgLayoutLoad(e.layout, j.size, null);
    div.append(b);
  }
  return div;
}
// whether this browser shows JPEG XL (a 1 x 1 image, decoded); older browsers do not
const imgJxl = new Promise(ok => {
  const i = new Image();
  i.onload = () => ok(i.naturalWidth === 1);
  i.onerror = () => ok(false);
  i.src = "data:image/jxl;base64,/woAEBAJCAABABgASxiLFYIB";
});
let imgJxlOK = false;
imgJxl.then(ok => { imgJxlOK = ok; imgFormat(); toolFormat(); });
const IMG_FMT_NAMES = {png: "PNG", jpeg: "JPEG", webp: "WebP", jxl: "JPEG XL"};
// the format: the server's (/health's formats) that this browser shows; the one chosen last, else JPEG XL (lossless)
// where it can, else PNG.  JPEG, WebP and JPEG XL take a quality (JPEG XL's 100: lossless), kept per format; a
// transparent background has no JPEG (no alpha channel)
// the formats the server makes (/health's) that this browser shows: the Images tab's choices, the Tools tab's too
function imgFormats() {
  const d = imgModel().defaults || {};
  return (d.formats || ["png", "jpeg", "webp"]).filter(x => x !== "jxl" || imgJxlOK);
}
function imgFormat() {
  const f = $("img-fmt"), bg = $("img-bg").checked && !$("img-bg-f").hidden;
  const fmts = imgFormats();
  const was = store.get("img_fmt", fmts.includes("jxl") ? "jxl" : "png");
  if ([...f.options].map(o => o.value).join() !== fmts.join())
    f.replaceChildren(...fmts.map(x => new Option(IMG_FMT_NAMES[x] || x, x)));
  f.value = fmts.includes(was) ? was : "png";
  for (const o of f.options) o.disabled = bg && o.value === "jpeg";
  if (bg && f.value === "jpeg") f.value = "png";
  $("img-q-f").hidden = f.value === "png";
  $("img-q").value = String(store.get("img_q_" + f.value, f.value === "jxl" ? 100 : 90));
  $("img-q-f").title = f.value === "jxl" ? tr("img.lossless", "100: lossless") : "";
}
$("img-fmt").onchange = () => { store.set("img_fmt", $("img-fmt").value); imgFormat(); toolFormat(); };
$("img-q").onchange = () => store.set("img_q_" + $("img-fmt").value, +$("img-q").value);
// the Tools tab's format: the Images tab's choices (imgFormats), its own choice kept apart (the Images tab's at first),
// the quality per format as the Images tab keeps it; JPEG not where the cut-out keeps a transparent background
function toolFormat() {
  const f = $("tool-fmt"), fmts = imgFormats();
  const clear = toolKind === "rembg" && !$("tool-bg-color-on").checked && !$("tool-bg-mask").checked;
  if ([...f.options].map(o => o.value).join() !== fmts.join())
    f.replaceChildren(...fmts.map(x => new Option(IMG_FMT_NAMES[x] || x, x)));
  const was = store.get("tool_fmt", store.get("img_fmt", fmts.includes("jxl") ? "jxl" : "png"));
  f.value = fmts.includes(was) ? was : "png";
  for (const o of f.options) o.disabled = clear && o.value === "jpeg";
  if (clear && f.value === "jpeg") f.value = "png";
  $("tool-q-f").hidden = f.value === "png";
  $("tool-q").value = String(store.get("img_q_" + f.value, f.value === "jxl" ? 100 : 90));
  $("tool-q-f").title = f.value === "jxl" ? tr("img.lossless", "100: lossless") : "";
}
$("tool-fmt").onchange = () => { store.set("tool_fmt", $("tool-fmt").value); toolFormat(); };
$("tool-q").onchange = () => store.set("img_q_" + $("tool-fmt").value, +$("tool-q").value);
for (const id of ["tool-bg-color-on", "tool-bg-mask"]) $(id).addEventListener("change", toolFormat);
// the picture's format and quality in a tool's request
function toolFormatBody() {
  const output_format = $("tool-fmt").value || "png";
  return {output_format, ...(output_format !== "png" && {output_compression: Math.max(0, Math.min(100, +$("tool-q").value || 0))})};
}
$("img-bg").onchange = imgFormat;
$("img-partial").checked = store.get("img_partial", false);
$("img-partial").onchange = () => store.set("img_partial", $("img-partial").checked);
// a streamed job (the "show partial images" setting): the large picture shows the engine's partial images as they come,
// and the completed events become the body the plain request answers with
async function imgStream(r) {
  const j = {data: []};
  const reader = r.body.getReader(), dec = new TextDecoder();
  let buf = "";
  try {
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;              // event: lines and ": keep-alive" comments
        let e;
        try { e = JSON.parse(line.slice(5).trim()); } catch (err) { continue; }
        if (e.type === "error") throw new Error((e.error && e.error.message) || tr("img.none", "No image"));
        if (e.type.endsWith(".partial_image")) {
          imgPartial(`data:image/${e.output_format || "png"};base64,` + e.b64_json,
                     tr("img.partialCap", "Partial image {n}…", {n: e.partial_image_index + 1}));
        } else if (e.type.endsWith(".completed")) {
          Object.assign(j, {model: e.model, size: e.size, output_format: e.output_format, xestrata: e.xestrata});
          j.data.push({b64_json: e.b64_json, seed: e.seed});
        }
      }
    }
  } finally {
    imgPartial(null);
  }
  if (!j.data.length) throw new Error(tr("img.none", "No image"));
  return j;
}
// the pictures made on this page, newest first: the one chosen large with its save, its generation info (the request in
// the API's names) and the buttons that use it; the others as a row of thumbnails below it
const imgShots = [];   // [{url, name, seed, info, note}]
let imgSel = -1;
function imgShow(i) {
  imgSel = i;
  const s = imgShots[i], main = $("img-main");
  main.hidden = !s;
  $("img-empty").hidden = !!s;
  $("img-actions").hidden = $("img-send").hidden = $("img-info-box").hidden = !s;
  $("img-results").hidden = imgShots.length < 2;
  for (const [k, t] of [...$("img-results").children].entries()) t.setAttribute("aria-current", String(k === i));
  if (!s) { main.removeAttribute("src"); return; }
  main.src = s.url;
  main.alt = s.prompt;
  Object.assign($("img-save"), {href: s.url, download: s.name});
  $("img-use-seed").disabled = s.seed == null;
  $("img-info").replaceChildren(s.info, ...(s.note ? [s.note] : []));
}
// a partial image in the large picture while the job runs; null puts back the one chosen
function imgPartial(url, caption) {
  const cap = $("img-view-cap");
  cap.hidden = !url;
  if (!url) { imgShow(imgSel); return; }
  cap.textContent = caption;
  $("img-main").src = url;
  $("img-main").hidden = false;
  $("img-empty").hidden = true;
}
function imgAdd(shot) {
  imgShots.unshift(shot);
  const b = document.createElement("button"), im = document.createElement("img");
  b.type = "button";
  b.className = "img-thumb";
  b.setAttribute("role", "listitem");
  im.className = "img-thumb__img";
  im.src = shot.url;
  im.alt = shot.prompt;
  b.append(im);
  b.onclick = () => imgShow([...$("img-results").children].indexOf(b));
  $("img-results").prepend(b);
}
// an image's info in the API's names: the request that made it (its seed the image's, n one: sent again, it makes this
// image again) and what the answer says of it; the copy button copies that request as JSON
function imgInfo(url, body, j, d, seconds) {
  const req = {...body, seed: d.seed};
  for (const k of ["n", "stream", "partial_images"]) delete req[k];
  const made = j.xestrata && j.xestrata.crop && !j.xestrata.crop.whole && j.xestrata.made_size ? tr("img.madeCrop", "(drawn at {size} around the painted part)", {size: j.xestrata.made_size})
    : j.xestrata && j.xestrata.crop ? ""
    : j.xestrata && j.xestrata.made_size ? tr("img.madeCut", "(made at {size}, middle cut out)", {size: j.xestrata.made_size})
    : j.xestrata && j.xestrata.requested_size ? tr("img.madeNearest", "({size} asked: the model's nearest size)", {size: j.xestrata.requested_size}) : "";
  return {req, info: imgInfoText(url, req, [`model: ${j.model}`, `size: ${j.size} ${made}`.trim(), `seconds: ${seconds}`])};
}
// "POST <endpoint>", the request's fields as key: value (an image as its kind, not its data), then the answer's lines
function imgInfoText(url, req, answer) {
  const val = (k, v) => typeof v === "string" && v.startsWith("data:") ? `(${v.slice(5, v.indexOf(";"))})`
    : k === "images" ? `(${v.length})` : k === "mask" ? "(image/png)" : typeof v === "string" ? v : JSON.stringify(v);
  return [`POST /${url}`, ...Object.entries(req).filter(([k]) => k !== "response_format").map(([k, v]) => `${k}: ${val(k, v)}`),
          "", ...answer].join("\n");
}
$("img-main").onclick = () => {
  if (!$("img-view-cap").hidden) return;   // a partial image
  $("img-full-img").src = $("img-main").src;
  $("img-full").showModal();
};
$("img-full-close").onclick = () => $("img-full").close();
$("img-full").addEventListener("click", (e) => { if (e.target !== $("img-full-close")) $("img-full").close(); });
$("img-copy").onclick = () => copyText(JSON.stringify(imgShots[imgSel].req, null, 2), $("img-copy"));
let imgLastSeed = null;
$("img-use-seed").onclick = () => { $("img-seed").value = String(imgShots[imgSel].seed); imgSliders(); };
$("img-seed-reuse").onclick = () => { if (imgLastSeed != null) $("img-seed").value = String(imgLastSeed); };
$("img-seed-random").onclick = () => { $("img-seed").value = ""; };
// the picture chosen as the next job's image to start from (an edit's reference, or img2img's)
async function imgUseAsRef(url, name) {
  const blob = await (await fetch(url)).blob();
  const dt = new DataTransfer();
  dt.items.add(new File([blob], name, {type: blob.type}));
  $("img-ref").files = dt.files;
  $("img-ref").dispatchEvent(new Event("change"));
  $("img-sec-ref").open = true;
  showTab("images");
  $("img-sec-ref").scrollIntoView({block: "nearest", behavior: "smooth"});
}
$("img-to-ref").onclick = () => imgUseAsRef(imgShots[imgSel].url, imgShots[imgSel].name);
// the picture into the Tools tab, with the tool chosen there
for (const b of document.querySelectorAll("[data-send-tool]"))
  b.onclick = () => { const s = imgShots[imgSel]; toolOpen(b.dataset.sendTool, s.url, s.name, s.req && s.req.prompt); };
// the sections' open or closed, kept here; on a phone the negative prompt (while empty) and the info start closed
const imgPhone = matchMedia("(max-width: 640px)");
for (const id of ["img-neg-f", "img-sec-ref", "img-lora", "img-guide", "img-sec-out", "img-moss", "img-info-box"]) {
  const d = $(id), was = store.get("img_open_" + id, null);
  d.open = was != null ? was : !(imgPhone.matches && id === "img-info-box") && !(imgPhone.matches && id === "img-neg-f");
  d.addEventListener("toggle", () => store.set("img_open_" + id, d.open));
}
// a phone's software keyboard over a text field of this tab: Generate, held at the bottom, steps out of its way
if (window.visualViewport) {
  const typing = () => {
    const a = document.activeElement;
    const field = a && $("img-form").contains(a) && (a.tagName === "TEXTAREA" || (a.tagName === "INPUT" && !["range", "checkbox", "file"].includes(a.type)));
    $("img-form").classList.toggle("is-typing", !!field && visualViewport.height < window.innerHeight * 0.8);
  };
  visualViewport.addEventListener("resize", typing);
  $("img-form").addEventListener("focusout", () => setTimeout(typing, 100));
}
$("img-neg").oninput = () => { imgNegHint(); imgCount(); };
$("img-cfg").addEventListener("input", imgNegHint);
$("img-ref").onchange = () => { imgDefaults(); imgMaskSetup(); };
$("img-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const prompt = $("img-prompt").value.trim();
  if (!prompt) return;
  const size = $("img-size").value === "custom" ? `${$("img-w").value}x${$("img-h").value}` : $("img-size").value;
  const refs = Array.from($("img-ref").files || []);
  // "auto" goes as it is: the server makes it 1024 x 1024, a reference's shape, or the model's own choice
  const body = {prompt, size, response_format: "b64_json", ...gpuBody()};
  if (!$("img-model-f").hidden) body.model = $("img-model").value;
  const loras = imgLorasBody();
  if (loras.length) body.lora = loras;
  if ($("img-seed").value !== "") body.seed = Number($("img-seed").value);
  const neg = $("img-neg").value.trim();
  if (neg) body.negative_prompt = neg;
  if ($("img-steps").value !== "" && !$("img-steps-f").hidden) body.steps = Number($("img-steps").value);
  if ($("img-cfg").value !== "") body.true_cfg_scale = Number($("img-cfg").value);
  if ($("img-bg").checked && !$("img-bg-f").hidden) body.background = "transparent";
  if (!$("img-sampler-f").hidden && $("img-sampler").value) body.sampler = $("img-sampler").value;
  if (refs.length && $("img-strength").value !== "") body.strength = Number($("img-strength").value);
  if (+$("img-n").value > 1) body.n = +$("img-n").value;
  body.output_format = $("img-fmt").value;
  if (body.output_format !== "png") body.output_compression = Math.max(0, Math.min(100, +$("img-q").value || 0));
  imgGuideBody(body);
  const bad = imgMossBody(body) || await imgCtrlBody(body);
  if (bad) { toast("error", tr("img.none", "No image"), bad, 8000); return; }
  const partial = $("img-partial").checked;
  if (partial) Object.assign(body, {stream: true, partial_images: 2});
  imageBusy = true;
  imgAbort = new AbortController();
  let t0 = performance.now();
  imgGoBusy(t0);
  paintLive();
  $("img-hint").textContent = tr("img.generatingHint", "Generating… (a minute or more on a small GPU)");
  try {
    // with an image: an edit (or a model without edits, img2img), in JSON with data: URLs (without an API key the
    // server takes only JSON from a browser page, so that another site's form cannot use it)
    if (refs.length) body.images = await Promise.all(refs.map(async f => ({image_url: await readAsDataURL(f)})));
    const mask = refs.length ? imgMask() : null;
    if (mask) {
      body.mask = {image_url: mask};
      body.crop_edit = $("img-crop").checked;
      if ($("img-color").value !== "off") body.color_match = $("img-color").value;
      if (!$("img-refine-f").hidden && $("img-refine").checked) body.refine = true;
    }
    if (!mask && refs.length === 1 && $("img-ext").value) {
      body.extend = {aspect: $("img-ext").value};
      delete body.size;   // the size is the grown image's
    }
    const url = refs.length ? "v1/images/edits" : "v1/images/generations";
    // Interrupt aborts the request; the server cancels a job whose client left, after the step it is on
    let r, j;
    for (;;) {
      r = await fetch(url, {method: "POST", headers: headers(true), body: JSON.stringify(body), signal: imgAbort.signal});
      j = partial && r.ok ? await imgStream(r) : await r.json();
      if (r.ok || !j.error || j.error.code !== "weights_downloading") break;
      await auxWait(j.error, imgAbort.signal, (p, words) => { $("img-hint").textContent = words; });
      $("img-hint").textContent = tr("img.generatingHint", "Generating… (a minute or more on a small GPU)");
      t0 = performance.now();
      imgGoBusy(t0);
    }
    if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
    const seconds = Math.round((performance.now() - t0) / 1000);
    for (const d of [...j.data].reverse()) {
      const fmt = j.output_format || "png";
      imgAdd({url: `data:image/${fmt};base64,` + d.b64_json, name: `xestrata-${d.seed}.${fmt === "jpeg" ? "jpg" : fmt}`, seed: d.seed,
              prompt, ...imgInfo(url, body, j, d, seconds), note: imgEnhanced(j, d)});
    }
    imgLastSeed = j.data[0].seed;
    $("img-seed-reuse").disabled = false;
    imgShow(0);
    $("img-hint").textContent = tr("img.doneIn", "Done in {n} s.", {n: seconds});
    gpuMoved(j.xestrata);
    if (imgPhone.matches) $("img-view").scrollIntoView({block: "start", behavior: "smooth"});
    if (j.xestrata && j.xestrata.made_size && !j.xestrata.crop)
      toast("info", tr("img.madeAt", "Made at {size}", {size: j.xestrata.made_size}), tr("img.madeCutText", "The image model needs sides that are multiples of 16: the middle {size} was cut out.", {size: j.size}), 8000);
    else if (j.xestrata && j.xestrata.requested_size)
      toast("info", tr("img.madeAt", "Made at {size}", {size: j.size}), tr("img.madeNearestText", "This image model makes a fixed set of sizes: {size} is the one whose shape is nearest the {asked} asked for.", {size: j.size, asked: j.xestrata.requested_size}), 8000);
  } catch (e) {
    if (imgAbort.signal.aborted) $("img-hint").textContent = tr("img.interrupted", "Interrupted.");
    else {
      $("img-hint").textContent = "";
      toast("error", tr("img.none", "No image"), String(e.message || e), 8000);
    }
  } finally {
    imageBusy = false;
    imgAbort = null;
    imgGoBusy(null);
    $("img-ref").value = "";   // the reference images go with this job only: the next Generate is a new image
    paintLive();
    await loadHealth();        // the speed the job measured (the count's limit and estimate)
    imgMaskSetup();
  }
};
// Generate, and while a job of this page runs, Interrupt in its place with the seconds so far
let imgAbort = null, imgTimer = 0;
function imgGoBusy(t0) {
  clearInterval(imgTimer);
  $("img-go").classList.toggle("is-busy", t0 != null);
  $("img-go-time").textContent = "";
  if (t0 != null)
    imgTimer = setInterval(() => { $("img-go-time").textContent = tr("img.elapsed", "{n} s", {n: Math.round((performance.now() - t0) / 1000)}); }, 1000);
}
// Enter in a field while a job runs (the form's implicit submission, a click of no pointer on the button) does not stop it
$("img-go").onclick = (ev) => {
  if (!imgAbort) return;
  ev.preventDefault();
  if (ev.detail > 0 || document.activeElement === $("img-go")) imgAbort.abort();
};

// A tool's weights downloading on the server (503 weights_downloading: serve/image_aux.py): wait for them through the
// metrics' image_aux (polled every second), show(share, words) the progress, and return once they are done for the
// caller to ask again; a download that fails, or one the server does not run (a license to agree to), throws.
async function auxWait(err, signal, show) {
  const downloads = err.downloads || [], names = new Set(downloads.map(d => d.name)), before = lastMetrics;
  if (!downloads.length || downloads.some(d => d.status !== "downloading")) throw new Error(err.message || "weights_downloading");
  for (;;) {
    const m = lastMetrics, rows = m && m !== before ? (m.image_aux || []).filter(d => names.has(d.name)) : null;
    const bad = rows && rows.find(d => d.status === "failed");
    if (bad) throw new Error(tr("tool.downloadFailed", "Downloading {name} failed: {why}", {name: bad.name, why: bad.error || ""}));
    if (rows && !rows.length) return;
    const now = rows || downloads, got = now.reduce((a, d) => a + (d.bytes || 0), 0), all = now.reduce((a, d) => a + (d.total || 0), 0);
    show(all ? got / all : 0, tr("tool.fetching", "Downloading the tool's weights ({name}): {got} of {total} MiB. It runs once they are here.",
                                 {name: now.map(d => d.name).join(", "), got: Math.round(got / 1048576), total: Math.round(all / 1048576)}));
    await new Promise((ok, no) => {
      const stop = () => { clearTimeout(t); no(new DOMException("aborted", "AbortError")); };
      const t = setTimeout(() => { signal.removeEventListener("abort", stop); ok(); }, 1000);
      signal.addEventListener("abort", stop, {once: true});
    });
  }
}

// ------------------------------------------------------------------ the Tools tab: the image tools on their own
// Each tool is its API's request: the upscale /v1/images/upscale (model, scale, extra_params: color_correction_method,
// redraw, redraw_strength, redraw_model), the parts' fix the edits' fix ({parts, strength}), the parts found
// /v1/images/segmentations (prompt, task, model, score_threshold, mask_threshold), the background removed
// /v1/images/remove-background (model, operating_resolution, refine_foreground, mask_only, background_color, mask_grow,
// mask_blur, output_format).  The image is one of this browser's files or one the Images tab sends (toolOpen).
const TOOL_NAMES = {upscale: "upscale_image", fix: "fix_image", segment: "find_region", rembg: "remove_background", vectorize: "vectorize_image"};
let toolKind = store.get("tool_kind", "upscale"), toolSrc = null, toolAbort = null, toolTimer = 0, toolLast = null, toolSvgUrl = null;
// the tools some image model offers (/health's defaults.tools): the tab, and each tool's button
function toolsSetup() {
  const ms = health.image_models || [];
  const has = (k) => ms.some(m => ((m.defaults || {}).tools || []).includes(TOOL_NAMES[k]));
  const any = Object.keys(TOOL_NAMES).filter(has);
  $("tab-btn-tools").hidden = !health.image_generation || !any.length;
  for (const b of $("tool-kind").children) b.hidden = !has(b.dataset.tool);
  for (const b of document.querySelectorAll("[data-send-tool]")) b.hidden = !has(b.dataset.sendTool);
  if (any.length && !any.includes(toolKind)) toolKind = any[0];
  toolSave();   // the fields' values the tool shown so far was given, before its model's choices go
  // the image model that draws (an upscale's redraw, the parts' fix): one that offers the tool, a choice of several
  const sel = $("tool-model"), was = sel.value;
  const draw = ms.filter(m => ((m.defaults || {}).tools || []).includes(TOOL_NAMES[toolKind === "fix" ? "fix" : "upscale"]));
  sel.replaceChildren(...draw.map(m => new Option(m.id, m.id)));
  if (draw.some(m => m.id === was)) sel.value = was;
  toolShow();
}
// the tool's name (its button) and what it does
const toolRunText = (k) => k === "fix" ? tr("tool.fix", "Fix parts") : k === "segment" ? tr("tool.segment", "Find parts")
  : k === "rembg" ? tr("tool.rembg", "Remove background") : k === "vectorize" ? tr("tool.vectorize", "Vectorize (SVG)")
  : tr("tool.upscale", "Upscale");
const toolAboutText = (k) => k === "fix" ? tr("tool.aboutFix", "Finds faces, hands or people and draws each again, finer. The image keeps its size.")
  : k === "segment" ? tr("tool.aboutSegment", "Finds the parts the words name. A mask found here can be the mask of an edit in the Images tab.")
  : k === "rembg" ? tr("tool.aboutRembg", "Cuts the subject out (BiRefNet): a PNG with a transparent background, or its mask.")
  : k === "vectorize" ? tr("tool.aboutVectorize", "Converts a raster image into an editable SVG vector (Unlimited-SVG). Transparent images are composited onto white.")
  : tr("tool.aboutUpscale", "Makes the image larger on the GPU; with the redraw, the image model draws the larger picture again for detail.");
// The fields several tools show (the prompt, the image model, the seed) hold the chosen tool's values; the others'
// are kept aside and come back with their tool, so that nothing one tool was given goes with another's request
const TOOL_SHARED = ["tool-prompt", "tool-model", "tool-seed"];
const toolValues = {};
let toolValuesKind = toolKind, toolValuesSaved = false;
// the tool the fields held: its values kept, before the image model's choices are made again for the next one
function toolSave() {
  if (toolValuesKind === toolKind || toolValuesSaved) return;
  toolValues[toolValuesKind] = Object.fromEntries(TOOL_SHARED.map(id => [id, $(id).value]));
  toolValuesSaved = true;
}
function toolSwap(k) {
  if (toolValuesKind === k) return;
  toolSave();
  const mine = toolValues[k] || {};
  for (const id of TOOL_SHARED) {
    const el = $(id);
    if (el.tagName === "SELECT") {   // its own choice where it is still offered, else the first
      el.value = [...el.options].some(o => o.value === mine[id]) ? mine[id] : el.options.length ? el.options[0].value : "";
    } else {
      el.value = mine[id] ?? "";
    }
  }
  toolValuesKind = k;
  toolValuesSaved = false;
}
// the fields of the tool chosen, the prompt's label (or none), and the button's words
function toolShow() {
  const k = toolKind;
  toolSwap(k);
  for (const b of $("tool-kind").children) b.setAttribute("aria-checked", String(b.dataset.tool === k));
  for (const f of document.querySelectorAll("#tool-form .tool-fields")) f.hidden = !f.dataset.tool.split(" ").includes(k);
  $("tool-go-l").textContent = toolRunText(k);
  $("tool-about").textContent = toolAboutText(k);
  const redraw = $("tool-up-redraw").checked;
  $("tool-up-strength-f").hidden = !redraw;
  $("tool-prompt-f").hidden = k === "rembg" || k === "vectorize" || (k === "upscale" && !redraw);
  $("tool-prompt-l").textContent = k === "segment" ? tr("tool.promptParts", "The parts to find (a few words: hair, the sky)")
    : k === "fix" ? tr("tool.promptFix", "Prompt (optional: each part's own words otherwise)")
    : tr("tool.promptRedraw", "What the picture shows (the redraw's prompt)");
  $("tool-model-f").hidden = k === "vectorize" || $("tool-model").options.length < 2 || (k === "upscale" && !redraw);
  $("tool-seed-f").hidden = k === "upscale" && !redraw;
  toolFormat();
  toolUpSize();
}
for (const b of $("tool-kind").children)
  b.onclick = () => { toolKind = b.dataset.tool; store.set("tool_kind", toolKind); toolResult(null); toolsSetup(); };
$("tool-up-redraw").onchange = toolShow;
// the upscale's size: the sides times the scale, multiples of 16, at most 4096 (the server's UPSCALE_MAX_SIDE)
function toolUpSize() {
  const el = $("tool-up-size");
  if (!toolSrc || toolKind !== "upscale") { el.textContent = ""; return; }
  const sc = +$("tool-up-scale").value || 2, [w, h] = [toolSrc.w, toolSrc.h].map(x => Math.max(16, Math.round(x * sc / 16) * 16));
  el.textContent = tr("tool.upSize", "{w} × {h} → {W} × {H}", {w: toolSrc.w, h: toolSrc.h, W: w, H: h}) +
    (Math.max(w, h) > 4096 ? " " + tr("tool.upTooLarge", "(past 4096 a side: a smaller scale)") : "");
}
$("tool-up-scale").addEventListener("input", toolUpSize);
// the image the tool reads: a file of this browser's, one dropped on the tab, or one the Images tab sends
async function toolSetSource(url, name) {
  const im = new Image();
  await new Promise((ok, no) => { im.onload = ok; im.onerror = () => no(new Error(tr("tool.unreadable", "The browser cannot read this image"))); im.src = url; });
  toolSrc = {url, name: name || "image.png", w: im.naturalWidth, h: im.naturalHeight};
  toolLast = null;
  $("tool-before").src = url;
  $("tool-stage").hidden = false;
  $("tool-empty").hidden = true;
  toolResult(null);
  toolUpSize();
}
async function toolFile(f) {
  if (!f) return;
  try { await toolSetSource(await readAsDataURL(f), f.name); } catch (e) { toast("error", tr("tab.tools", "Tools"), String(e.message || e), 6000); }
}
$("tool-file").onchange = () => toolFile($("tool-file").files[0]);
for (const ev of ["dragenter", "dragover"]) $("tool-form").addEventListener(ev, (e) => {
  if ([...(e.dataTransfer.items || [])].some((i) => i.kind === "file")) e.preventDefault();
});
$("tool-form").addEventListener("drop", (e) => {
  const f = e.dataTransfer.files && e.dataTransfer.files[0];
  if (f && f.type.startsWith("image/")) { e.preventDefault(); toolFile(f); }
});
async function toolOpen(kind, url, name, prompt) {
  toolKind = kind;
  store.set("tool_kind", kind);
  $("tool-file").value = "";
  showTab("tools");
  toolsSetup();
  if (prompt && kind !== "segment") $("tool-prompt").value = prompt;   // the tool's own field, now it is shown
  await toolSetSource(url, name);
}
// the request of the tool chosen, on the image: [the endpoint, the body]
function toolRequest() {
  const k = toolKind, num = (id) => $(id).value === "" ? undefined : Number($(id).value);
  const prompt = $("tool-prompt").value.trim(), seed = num("tool-seed"), model = $("tool-model-f").hidden ? undefined : $("tool-model").value;
  const body = {image: toolSrc.url, ...gpuBody()};
  if (k === "upscale") {
    Object.assign(body, {model: $("tool-up-model").value, scale: num("tool-up-scale") ?? 2});
    const extra = {};
    if ($("tool-up-color").value) extra.color_correction_method = $("tool-up-color").value;
    if ($("tool-up-redraw").checked) {
      Object.assign(extra, {redraw: true, ...(num("tool-up-strength") != null && {redraw_strength: num("tool-up-strength")}), ...(model && {redraw_model: model})});
      Object.assign(body, {prompt, ...(seed != null && {seed})});
    }
    if (Object.keys(extra).length) body.extra_params = extra;
    return ["v1/images/upscale", {...body, ...toolFormatBody(), response_format: "b64_json"}];
  }
  if (k === "fix") {
    const parts = [...document.querySelectorAll("[name=tool-part]:checked")].map(x => x.value);
    const req = {images: [{image_url: toolSrc.url}], fix: {parts, ...(num("tool-fix-strength") != null && {strength: num("tool-fix-strength")})}, ...gpuBody()};
    return ["v1/images/edits", {...req, ...(prompt && {prompt}), ...(model && {model}), ...(seed != null && {seed}), ...toolFormatBody(),
            response_format: "b64_json"}];
  }
  if (k === "segment") {
    const m = $("tool-seg-model").value;
    return ["v1/images/segmentations", {...body, prompt, task: $("tool-seg-task").value, ...(m && {model: m}),
            ...(num("tool-seg-score") != null && {score_threshold: num("tool-seg-score")}),
            ...(num("tool-seg-mask") != null && {mask_threshold: num("tool-seg-mask")})}];
  }
  if (k === "vectorize") {
    return ["v1/images/vectorize", {...body,
            ...(num("tool-vec-temp") != null && {temperature: num("tool-vec-temp")}),
            ...(num("tool-vec-max") != null && {max_tokens: num("tool-vec-max")}),
            ...(seed != null && {seed}), response_format: "json"}];
  }
  return ["v1/images/remove-background", {...body, model: $("tool-bg-model").value,
          ...($("tool-bg-res").value.trim() && {operating_resolution: $("tool-bg-res").value.trim()}),
          refine_foreground: $("tool-bg-refine").checked, mask_only: $("tool-bg-mask").checked,
          ...($("tool-bg-color-on").checked && {background_color: $("tool-bg-color").value}),
          ...(num("tool-bg-grow") != null && {mask_grow: num("tool-bg-grow")}), ...(num("tool-bg-blur") != null && {mask_blur: num("tool-bg-blur")}),
          ...toolFormatBody(), response_format: "b64_json"}];
}
// the result: the new picture over the image (a divider to compare them), or the parts found drawn over it
function toolResult(r) {
  toolLast = r;
  if (toolSvgUrl) { URL.revokeObjectURL(toolSvgUrl); toolSvgUrl = null; }
  const after = $("tool-after"), ov = $("tool-overlay");
  after.hidden = ov.hidden = $("tool-split").hidden = $("tool-divider").hidden = true;
  $("tool-found").hidden = $("tool-to-mask").hidden = $("tool-copy-svg").hidden = $("tool-svg-box").hidden = true;
  $("tool-actions").hidden = $("tool-info-box").hidden = !r;
  if (!r) return;
  $("tool-info").textContent = r.info;
  if (r.svg) {
    toolSvgUrl = URL.createObjectURL(new Blob([r.svg], {type: "image/svg+xml"}));
    after.src = toolSvgUrl;
    after.hidden = $("tool-split").hidden = $("tool-divider").hidden = false;
    toolSplit();
    Object.assign($("tool-save"), {href: toolSvgUrl, download: r.name});
    $("tool-save").hidden = $("tool-copy-svg").hidden = $("tool-svg-box").hidden = false;
    $("tool-to-ref").hidden = true;
    $("tool-svg-code").textContent = r.svg;
    return;
  }
  if (r.url) {
    after.src = r.url;
    after.hidden = $("tool-split").hidden = $("tool-divider").hidden = false;
    toolSplit();
    Object.assign($("tool-save"), {href: r.url, download: r.name});
    $("tool-save").hidden = $("tool-to-ref").hidden = false;
    return;
  }
  $("tool-save").hidden = $("tool-to-ref").hidden = true;
  toolFound(r.found);
}
function toolSplit() {
  $("tool-stage").style.setProperty("--split", `${$("tool-split").value}%`);
  $("tool-split").style.setProperty("--fill", `${$("tool-split").value}%`);
}
$("tool-split").addEventListener("input", toolSplit);
// the parts found: each drawn in its color over the image (its mask, or its box), and listed with its score; the ones
// ticked make the mask "Edit these parts" sends to the Images tab
const TOOL_COLORS = ["#e11d48", "#2563eb", "#16a34a", "#d97706", "#9333ea", "#0891b2"];
async function toolFound(found) {
  const list = $("tool-found");
  list.hidden = false;
  list.replaceChildren(...(found.items.length ? found.items.map((it, i) => {
    const row = document.createElement("label"), cb = document.createElement("input"), sw = document.createElement("span"), t = document.createElement("span");
    row.className = "tool-found__row img-check";
    cb.type = "checkbox"; cb.checked = true; cb.onchange = () => toolDrawFound(found);
    sw.className = "tool-found__swatch"; sw.style.background = TOOL_COLORS[i % TOOL_COLORS.length];
    t.textContent = `${it.label || found.prompt} · ${it.score.toFixed(2)}`;
    row.append(cb, sw, t);
    it.check = cb;
    return row;
  }) : [Object.assign(document.createElement("span"), {className: "composer-hint", textContent: tr("img.regionNone", "Not found: try other words")})]));
  for (const it of found.items) {
    if (!it.mask) continue;
    it.img = new Image();
    await new Promise((ok, no) => { it.img.onload = ok; it.img.onerror = no; it.img.src = "data:image/png;base64," + it.mask; });
  }
  $("tool-to-mask").hidden = !found.items.length || !toolMaskable();
  toolDrawFound(found);
}
const toolMaskable = () => !!(imgModel().defaults || {}).mask;
// the ticked parts as one mask at the image's size: white where they are (their masks, or their boxes)
function toolMaskCanvas(found, color) {
  const c = document.createElement("canvas");
  c.width = found.width; c.height = found.height;
  const g = c.getContext("2d");
  found.items.forEach((it, i) => {
    if (!it.check.checked) return;
    const col = color || TOOL_COLORS[i % TOOL_COLORS.length];
    if (it.img) {
      const t = document.createElement("canvas");
      t.width = c.width; t.height = c.height;
      const tg = t.getContext("2d");
      tg.drawImage(it.img, 0, 0, c.width, c.height);
      tg.globalCompositeOperation = "source-in";   // the mask PNG is white on black: keep its white as the color
      const d = tg.getImageData(0, 0, c.width, c.height);
      for (let p = 0; p < d.data.length; p += 4) d.data[p + 3] = d.data[p] > 127 ? 255 : 0;
      tg.putImageData(d, 0, 0);
      tg.fillStyle = col;
      tg.fillRect(0, 0, c.width, c.height);
      g.drawImage(t, 0, 0);
    } else if (it.box) {
      g.fillStyle = col;
      g.fillRect(it.box[0], it.box[1], it.box[2] - it.box[0], it.box[3] - it.box[1]);
    }
  });
  return c;
}
function toolDrawFound(found) {
  const ov = $("tool-overlay");
  ov.width = found.width; ov.height = found.height;
  const g = ov.getContext("2d");
  g.clearRect(0, 0, ov.width, ov.height);
  g.globalAlpha = 0.45;
  g.drawImage(toolMaskCanvas(found), 0, 0);
  g.globalAlpha = 1;
  g.lineWidth = Math.max(2, ov.width / 300);
  found.items.forEach((it, i) => {
    if (!it.check.checked || !it.box) return;
    g.strokeStyle = TOOL_COLORS[i % TOOL_COLORS.length];
    g.strokeRect(it.box[0], it.box[1], it.box[2] - it.box[0], it.box[3] - it.box[1]);
  });
  ov.hidden = false;
}
// "Edit these parts": the image to the Images tab as its reference, the parts ticked painted into its mask
$("tool-to-mask").onclick = async () => {
  const found = toolLast && toolLast.found, src = toolSrc;
  if (!found) return;
  const m = toolMaskCanvas(found, "#e11d48");
  await imgUseAsRef(src.url, src.name);
  const c = $("img-mask-paint"), img = $("img-mask-img");
  const paint = () => { c.getContext("2d").drawImage(m, 0, 0, c.width, c.height); };
  if (img.complete && img.naturalWidth && c.width) paint(); else img.addEventListener("load", () => setTimeout(paint, 0), {once: true});
};
$("tool-to-ref").onclick = () => toolLast && imgUseAsRef(toolLast.url, toolLast.name);
$("tool-copy-svg").onclick = () => toolLast && toolLast.svg && copyText(toolLast.svg, $("tool-copy-svg"));
$("tool-copy").onclick = () => toolLast && copyText(JSON.stringify(toolLast.req, null, 2), $("tool-copy"));
$("tool-vec-preset").onchange = () => {
  const v = $("tool-vec-preset").value;
  if (v !== "custom") { $("tool-vec-temp").value = v; $("tool-vec-temp").dispatchEvent(new Event("input", {bubbles: true})); }
};
$("tool-vec-temp").addEventListener("input", () => {
  const v = String(Number($("tool-vec-temp").value));
  $("tool-vec-preset").value = ["0", "0.2", "0.6"].includes(v) ? v : "custom";
});
$("tool-sam-license").onclick = (ev) => $("img-sam-license").onclick(ev);
// The seconds left from how fast the bar has moved lately (its last 20 s), not since the button was pressed: the time
// before the job moves it (the upload, the queue, a weights' download, the model's start) and a bar that starts again
// (a drawing after its upscale) would make the start's rate wrong.  null until it has moved for a few seconds.
function leftEstimator() {
  let pts = [];
  return (p) => {
    const t = performance.now() / 1000;
    if (pts.length && p < pts[pts.length - 1][1]) pts = [];
    pts.push([t, p]);
    while (pts.length > 2 && t - pts[0][0] > 20) pts.shift();
    const [ta, pa] = pts[0];
    if (t - ta < 3 || p - pa < 0.005) return null;
    return Math.round((1 - p) * (t - ta) / (p - pa));
  };
}
// A request's mark (the X-XeStrata-Job header): the server keeps it with the job it starts (live.image's and
// live.video's client), so that a tab's bar shows its own job, not another page's or the API's
function jobMark() {
  return Math.random().toString(36).slice(2, 12) + Date.now().toString(36);
}
let toolMark = null;
// running: the button is Interrupt with the seconds so far; this page's image job's progress (the metrics' live.image
// whose client is toolMark) beside
function toolBusy(t0) {
  clearInterval(toolTimer);
  $("tool-go").classList.toggle("is-busy", t0 != null);
  $("tool-go-time").textContent = "";
  $("tool-progress").hidden = true;
  $("tool-cap").hidden = true;
  if (t0 == null) return;
  const left = leftEstimator();
  toolTimer = setInterval(() => {
    const s = (performance.now() - t0) / 1000, live = lastMetrics && lastMetrics.live && lastMetrics.live.image;
    $("tool-go-time").textContent = tr("img.elapsed", "{n} s", {n: Math.round(s)});
    if (!live || live.client !== toolMark) return;
    const p = live.progress || 0;
    $("tool-progress").hidden = false;
    $("tool-bar").style.width = `${Math.round(100 * p)}%`;
    $("tool-cap").hidden = false;
    const n = left(p);
    $("tool-cap").textContent = imageState(live)[0] + (n != null ? " · " + tr("tool.left", "about {n} s left", {n}) : "");
  }, 500);
}
$("tool-go").onclick = (ev) => {
  if (!toolAbort) return;
  ev.preventDefault();
  if (ev.detail > 0 || document.activeElement === $("tool-go")) toolAbort.abort();
};
$("tool-form").onsubmit = async (ev) => {
  ev.preventDefault();
  if (toolAbort) return;
  if (!toolSrc) { toast("warn", tr("tab.tools", "Tools"), tr("tool.noImage", "Choose an image first."), 5000); return; }
  const [url, body] = toolRequest();
  if (!$("tool-prompt-f").hidden && toolKind !== "fix" && !body.prompt) { $("tool-prompt").focus(); return; }
  if (toolKind === "fix" && !body.fix.parts.length) { toast("warn", tr("tool.fix", "Fix parts"), tr("tool.noParts", "Tick a part to find."), 5000); return; }
  toolAbort = new AbortController();
  toolMark = jobMark();
  imageBusy = true;
  paintLive();
  let t0 = performance.now();
  toolBusy(t0);
  $("tool-hint").textContent = "";
  try {
    let r, j;
    for (;;) {
      r = await fetch(url, {method: "POST", headers: {...headers(true), "X-XeStrata-Job": toolMark}, body: JSON.stringify(body),
                            signal: toolAbort.signal});
      j = await r.json();
      if (r.ok || !j.error || j.error.code !== "weights_downloading") break;
      await auxWait(j.error, toolAbort.signal, (p, words) => {
        $("tool-progress").hidden = false;
        $("tool-bar").style.width = `${Math.round(100 * p)}%`;
        $("tool-cap").hidden = false;
        $("tool-cap").textContent = words;
      });
      t0 = performance.now();
      toolBusy(t0);
    }
    if (!r.ok) throw new Error((j.error || {}).message || r.statusText);
    const seconds = Math.round((performance.now() - t0) / 1000);
    if (url.endsWith("segmentations")) {
      const items = j.data.map(d => ({score: d.score, box: d.box, mask: d.mask, label: d.label}));
      toolResult({req: body, info: imgInfoText(url, body, [`model: ${j.model}`, `task: ${j.task}`, `found: ${items.length}`, `seconds: ${seconds}`]),
                  found: {items, width: j.width, height: j.height, prompt: body.prompt}});
      $("tool-sam-license").hidden = !(j.xestrata && /license/.test(j.xestrata.fallback || ""));
    } else if (url.endsWith("vectorize")) {
      const xs = j.xestrata || {};
      const answer = [`model: ${j.model}`, j.width ? `size: ${j.width}x${j.height}` : "",
                      xs.tokens != null ? `tokens: ${xs.tokens}` : "", `seconds: ${seconds}`].filter(Boolean);
      toolResult({svg: j.svg, name: "xestrata-vectorize.svg", req: body, info: imgInfoText(url, body, answer)});
    } else {
      const fmt = j.output_format || "png", d = j.data[0];
      const fix = j.xestrata && j.xestrata.fix;   // the parts' fix's regions found and drawn again
      const answer = [`model: ${j.model}`, j.size ? `size: ${j.size}` : j.width ? `size: ${j.width}x${j.height}` : "", d.seed != null ? `seed: ${d.seed}` : "",
                      fix ? `regions: ${(fix.regions || []).map(x => `${x.part} ${x.score.toFixed(2)}`).join(", ") || 0}` : "", `seconds: ${seconds}`].filter(Boolean);
      const req = d.seed != null && body.seed == null && (body.prompt || body.fix) ? {...body, seed: d.seed} : body;
      toolResult({url: `data:image/${fmt};base64,` + d.b64_json, name: `xestrata-${toolKind}.${fmt === "jpeg" ? "jpg" : fmt}`, req, info: imgInfoText(url, req, answer)});
    }
    $("tool-hint").textContent = tr("img.doneIn", "Done in {n} s.", {n: seconds});
    gpuMoved(j.xestrata);
  } catch (e) {
    if (toolAbort.signal.aborted) $("tool-hint").textContent = tr("img.interrupted", "Interrupted.");
    else toast("error", toolRunText(toolKind), String(e.message || e), 10000);
  } finally {
    toolAbort = null;
    imageBusy = false;
    toolBusy(null);
    paintLive();
  }
};

// ------------------------------------------------------------------ Video
// The video tools on a video of this browser's.  The upscale is /v1/videos/sync for a short video (the file in the
// answer) and a /v1/videos job for a longer one: it runs on the server, the page may close, and the jobs list (GET
// /v1/videos: this page's and the API's) shows it.  The source plays from the browser's file, a result from the server
// (its job's id is the access, as an image file's link).  A job's progress is its record's; the frames of the one
// running are the metrics' live.video.
const VID_SYNC_S = 20;   // seconds: a video this short is upscaled in the answer, a longer one as a job
let vidSrc = null, vidAbort = null, vidTimer = 0, vidLast = null, vidJobsTimer = 0, vidJob = null;
// the segmentation: the tool chosen, the answer shown ({answer, fps, mine, hidden, gone, urls}), the clicks given (each
// {time, target: "new<n>" or an object's id, x, y, label} or {time, target, box}), the click mode, the new objects
let vidKind = store.get("vid_kind", "upscale"), vidSeg = null, vidClicks = [], vidMode = "", vidNewN = 1, vidDrag = null;
function videoSetup() {
  const has = (t) => (health.image_models || []).some(m => ((m.defaults || {}).tools || []).includes(t));
  const ups = has("upscale_image"), seg = has("segment_video");
  $("tab-btn-video").hidden = !health.image_generation || !health.video || !(ups || seg);
  for (const b of $("vid-kind").children) b.hidden = !(b.dataset.vid === "upscale" ? ups : seg);
  if (!(vidKind === "segment" ? seg : ups)) vidKind = ups ? "upscale" : "segment";
  vidKindSet(vidKind);
  const off = health.video && !health.video.available;
  $("vid-go").disabled = !!off;
  if (off) $("vid-hint").textContent = tr("vid.noFfmpeg", "The video tools need ffmpeg on the server: xestrata --setup says how to install it.");
}
// a duration as m:ss (or h:mm:ss)
function vidClock(s) {
  s = Math.max(0, Math.round(s || 0));
  const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, ss = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}
// the size it will be: the sides times the scale, even, at most 4096 a side
function vidUpSize() {
  const el = $("vid-up-size");
  if (!vidSrc || !vidSrc.w) { el.textContent = ""; return; }
  const sc = +$("vid-up-scale").value || 2, [w, h] = [vidSrc.w, vidSrc.h].map(x => Math.round(x * sc / 2) * 2);
  el.textContent = tr("tool.upSize", "{w} × {h} → {W} × {H}", {w: vidSrc.w, h: vidSrc.h, W: w, H: h}) +
    (Math.max(w, h) > 4096 ? " " + tr("tool.upTooLarge", "(past 4096 a side: a smaller scale)") : "");
}
$("vid-up-scale").addEventListener("input", vidUpSize);
// what is known of the source: the browser's (size, length, file size), then the server's (frame rate, frames, VFR)
function vidSrcInfo(server) {
  if (!vidSrc) { $("vid-src-info").textContent = ""; return; }
  const parts = [];
  if (vidSrc.w) parts.push(`${vidSrc.w} × ${vidSrc.h}`);
  if (vidSrc.duration) parts.push(vidClock(vidSrc.duration));
  parts.push(`${fmt(vidSrc.file.size / 1048576, 1)} MiB`);
  if (server) {
    parts.push(tr("vid.fps", "{n} fps", {n: fmt(server.fps, 2)}), tr("vid.frames", "{n} frames", {n: server.frames}));
    if (server.vfr) parts.push(tr("vid.vfr", "a varying frame rate, read at its average"));
  }
  if (vidSrc.unplayable) parts.push(tr("vid.unplayable", "this browser cannot play it; the server still reads it"));
  $("vid-src-info").textContent = parts.join(" · ");
}
function vidSetSource(f) {
  if (!f) return;
  vidClicks = [];
  vidSegShow(null);
  if (vidSrc) URL.revokeObjectURL(vidSrc.url);
  vidSrc = {file: f, url: URL.createObjectURL(f), w: 0, h: 0, duration: 0, unplayable: false};
  const v = $("vid-src");
  v.onloadedmetadata = () => { vidSrc.w = v.videoWidth; vidSrc.h = v.videoHeight; vidSrc.duration = v.duration; vidSrcInfo(); vidUpSize(); };
  v.onerror = () => { vidSrc.unplayable = true; vidSrcInfo(); };
  v.src = vidSrc.url;
  vidResult(null);
  vidShow("source");
  vidSrcInfo();
  vidUpSize();
}
$("vid-file").onchange = () => vidSetSource($("vid-file").files[0]);
for (const ev of ["dragenter", "dragover"]) $("vid-form").addEventListener(ev, (e) => {
  if ([...(e.dataTransfer.items || [])].some((i) => i.kind === "file")) e.preventDefault();
});
$("vid-form").addEventListener("drop", (e) => {
  const f = e.dataTransfer.files && e.dataTransfer.files[0];
  if (f) { e.preventDefault(); vidSetSource(f); }
});
// the player: the source, the result, or both side by side; with both, the result follows the source
function vidShow(which) {
  const have = {source: !!vidSrc, result: !!(vidLast && vidLast.url)};
  if (which === "both" && !(have.source && have.result)) which = have.result ? "result" : "source";
  if (!have[which] && which !== "both") which = have.source ? "source" : "result";
  $("vid-view").dataset.show = which;
  for (const b of $("vid-show").children) {
    b.setAttribute("aria-checked", String(b.dataset.show === which));
    b.hidden = b.dataset.show === "both" ? !(have.source && have.result) : !have[b.dataset.show];
  }
  $("vid-src").hidden = !have.source || which === "result";
  $("vid-out").hidden = !have.result || which === "source";
  $("vid-empty").hidden = have.source || have.result;
  $("vid-bar").hidden = !(have.source || have.result);
  if (which !== "both") $("vid-out").muted = false;
  vidSegDraw();
}
for (const b of $("vid-show").children) b.onclick = () => vidShow(b.dataset.show);
const vidBoth = () => $("vid-view").dataset.show === "both";
$("vid-src").addEventListener("play", () => { if (vidBoth()) { $("vid-out").muted = true; $("vid-out").currentTime = $("vid-src").currentTime; $("vid-out").play(); } });
$("vid-src").addEventListener("pause", () => { if (vidBoth()) $("vid-out").pause(); });
$("vid-src").addEventListener("seeked", () => { if (vidBoth()) $("vid-out").currentTime = $("vid-src").currentTime; });
// a frame back or on (the result's rate where there is one, else the source's as the server read it, else 30)
function vidStep(n) {
  const fps = (vidLast && vidLast.fps) || (vidSeg && vidSeg.fps) || 30;
  for (const v of [$("vid-src"), $("vid-out")]) {
    if (v.hidden || !v.src) continue;
    v.pause();
    v.currentTime = Math.max(0, v.currentTime + n / fps);
  }
}
$("vid-prev").onclick = () => vidStep(-1);
$("vid-next").onclick = () => vidStep(1);
// the result: its file to play and save, the request and the server's figures
function vidResult(r) {
  if (vidLast && vidLast.blob) URL.revokeObjectURL(vidLast.url);
  vidLast = r;
  $("vid-save").hidden = $("vid-copy").hidden = $("vid-info-box").hidden = !r;
  if (!r) { $("vid-out").removeAttribute("src"); $("vid-out").load(); vidShow("source"); return; }
  $("vid-out").src = r.url;
  Object.assign($("vid-save"), {href: r.url, download: r.name});
  $("vid-info").textContent = r.info;
  vidShow(vidSrc && r.mine ? "both" : "result");
}
$("vid-copy").onclick = () => vidLast && copyText(JSON.stringify(vidLast.req, null, 2), $("vid-copy"));
// the request's fields (/v1/videos' form): the model, the scale, the seed, extra_params
function vidRequest() {
  const num = (id) => $(id).value === "" ? undefined : Number($(id).value);
  const req = {model: $("vid-up-model").value, scale: num("vid-up-scale") ?? 2}, extra = {};
  if (num("vid-seed") != null) req.seed = num("vid-seed");
  if ($("vid-up-color").value) extra.color_correction_method = $("vid-up-color").value;
  if (num("vid-chunk") != null) extra.chunk_frames = num("vid-chunk");
  if (num("vid-overlap") != null) extra.temporal_overlap = num("vid-overlap");
  if (Object.keys(extra).length) req.extra_params = extra;
  return req;
}
function vidForm(req, field = "input_references") {
  const fd = new FormData();
  for (const [k, v] of Object.entries(req)) fd.append(k, typeof v === "object" ? JSON.stringify(v) : String(v));
  fd.append(field, vidSrc.file, vidSrc.file.name);
  return fd;
}
// a POST of the form with its upload's progress (fetch tells none): {status, headers(name), body: a Blob}
function vidPost(url, fd, signal, uploaded, mark = null) {
  return new Promise((ok, no) => {
    const x = new XMLHttpRequest();
    x.open("POST", url);
    for (const [k, v] of Object.entries(headers(false))) x.setRequestHeader(k, v);
    x.setRequestHeader("X-XeStrata-Upload", "1");   // the server's mark of its own page's form (_foreign_page)
    if (mark) x.setRequestHeader("X-XeStrata-Job", mark);   // the job's (jobMark): the bar shows this page's
    x.responseType = "blob";
    x.upload.onprogress = (e) => { if (e.lengthComputable) uploaded(e.loaded / e.total); };
    x.onload = () => ok({status: x.status, header: (n) => x.getResponseHeader(n), body: x.response});
    x.onerror = () => no(new Error(tr("vid.netError", "The connection to the server failed")));
    x.onabort = () => no(new DOMException("aborted", "AbortError"));
    signal.addEventListener("abort", () => x.abort());
    x.send(fd);
  });
}
async function vidErrorBody(r) {
  try { return JSON.parse(await r.body.text()).error || {}; } catch { return {}; /* not JSON */ }
}
async function vidError(r, e) {
  e = e || await vidErrorBody(r);
  const ra = r.header("Retry-After");
  return (e.message || `HTTP ${r.status}`) + (r.status === 503 && ra ? " " + tr("vid.retry", "(try again in about {n} s)", {n: ra}) : "");
}
// running: the button is Interrupt with the seconds so far; the upload's share, then the frames done
function vidBusy(t0) {
  clearInterval(vidTimer);
  $("vid-go").classList.toggle("is-busy", t0 != null);
  $("vid-go-time").textContent = "";
  $("vid-progress").hidden = true;
  $("vid-cap").textContent = "";
  if (t0 == null) return;
  vidTimer = setInterval(() => {
    const s = (performance.now() - t0) / 1000, run = vidAbort;
    $("vid-go-time").textContent = tr("img.elapsed", "{n} s", {n: Math.round(s)});
    let p = null, cap = "";
    if (run && run.aux) {
      [p, cap] = run.aux;
    } else if (run && run.upload < 1) {
      p = run.upload;
      cap = tr("vid.uploading", "Sending the video · {pct}%", {pct: Math.round(100 * p)});
    } else {
      // this page's: the running video job its request started (live.video's client), or its job's record
      const lv = lastMetrics && lastMetrics.live && lastMetrics.live.video;
      const v = (lv && run && lv.client === run.mark ? lv : null) ||
                (vidJob && vidJob.rec && {done: vidJob.rec.frames_done || 0, total: (vidJob.rec.source || {}).frames || 0});
      if (v && v.total) {
        p = Math.min(1, v.done / v.total);
        cap = tr("vid.frameOf", "Frame {i} of {n}", {i: v.done, n: v.total}) + (v.left_s ? " · " + tr("tool.left", "about {n} s left", {n: v.left_s}) : "");
      }
    }
    $("vid-progress").hidden = p == null;
    if (p != null) $("vid-bar-fill").style.width = `${Math.round(100 * p)}%`;
    $("vid-cap").textContent = cap;
  }, 500);
}
$("vid-go").onclick = (ev) => {
  if (!vidAbort) return;
  ev.preventDefault();
  if (ev.detail > 0 || document.activeElement === $("vid-go")) vidAbort.ctl.abort();
};
const vidInfo = (req, path, answer) => [`POST /${path}`, ...Object.entries(req).map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`),
                                        `${path.includes("segment") ? "video" : "input_references"}: (${vidSrc ? vidSrc.file.name : "?"})`, "", ...answer].join("\n");
$("vid-form").onsubmit = async (ev) => {
  ev.preventDefault();
  if (vidAbort) return;
  if (!vidSrc) { toast("warn", tr("tab.video", "Video"), tr("vid.noVideo", "Choose a video first."), 5000); return; }
  const seg = vidKind === "segment", req = {...(seg ? vidSegRequest() : vidRequest()), ...gpuBody()}, v = health.video || {};
  if (seg && !req.prompt && !(req.clicks || []).length) {
    toast("warn", tr("vid.segment", "Find objects"), tr("vid.segNothing", "Give the words of what to find, or click on the video."), 6000);
    return;
  }
  const sync = vidSrc.duration > 0 && vidSrc.duration <= VID_SYNC_S && vidSrc.file.size <= (v.sync_max_mib || 512) * 1048576;
  const path = seg ? "v1/videos/segmentations" : sync ? "v1/videos/sync" : "v1/videos";
  if (seg && !sync) req.job = true;
  if (!sync && v.max_upload_mib && vidSrc.file.size > v.max_upload_mib * 1048576) {
    toast("error", tr("tool.upscale", "Upscale"), tr("vid.tooLarge", "The video is larger than the server takes ({n} MiB: video.max_upload_mib).", {n: v.max_upload_mib}), 10000);
    return;
  }
  vidAbort = {ctl: new AbortController(), upload: 0, mark: jobMark()};
  imageBusy = true;
  paintLive();
  let t0 = performance.now();
  vidBusy(t0);
  $("vid-hint").textContent = "";
  vidResult(null);
  try {
    let r;
    for (;;) {
      r = await vidPost(path, vidForm(req, seg ? "video" : "input_references"), vidAbort.ctl.signal, (p) => { vidAbort.upload = p; },
                        vidAbort.mark);
      vidAbort.upload = 1;
      if (r.status === 200) break;
      const e = await vidErrorBody(r);
      if (e.code !== "weights_downloading") throw new Error(await vidError(r, e));
      await auxWait(e, vidAbort.ctl.signal, (p, words) => { vidAbort.aux = [p, words]; });
      Object.assign(vidAbort, {aux: null, upload: 0});
      t0 = performance.now();
      vidBusy(t0);
    }
    if (seg && sync) {
      const seconds = Math.round((performance.now() - t0) / 1000);
      vidSegAnswer(JSON.parse(await r.body.text()), req, path, seconds);
      $("vid-hint").textContent = tr("img.doneIn", "Done in {n} s.", {n: seconds});
    } else if (sync) {
      const seconds = Math.round((performance.now() - t0) / 1000), fps = Number(r.header("X-Video-Fps")) || 0;
      const answer = [`model: ${r.header("X-Model")}`, `frames: ${r.header("X-Video-Frames")}`, `fps: ${fmt(fps, 3)}`,
                      r.header("X-Video-Vfr") ? `vfr: ${r.header("X-Video-Vfr")}` : "", `seconds: ${seconds}`].filter(Boolean);
      const ext = (r.body.type || "video/mp4").includes("webm") ? "webm" : (r.body.type || "").includes("matroska") ? "mkv" : "mp4";
      vidResult({url: URL.createObjectURL(r.body), blob: true, name: `xestrata-upscale.${ext}`, fps, req, mine: true, info: vidInfo(req, path, answer)});
      $("vid-hint").textContent = tr("img.doneIn", "Done in {n} s.", {n: seconds});
    } else {
      const rec = JSON.parse(await r.body.text());
      vidSrcInfo(rec.source);
      vidJob = {id: rec.id, rec, req};
      vidJobs();
      await vidFollow(t0);
    }
  } catch (e) {
    if (vidAbort.ctl.signal.aborted) $("vid-hint").textContent = tr("img.interrupted", "Interrupted.");
    else toast("error", seg ? tr("vid.segment", "Find objects") : tr("tool.upscale", "Upscale"), String(e.message || e), 12000);
  } finally {
    vidAbort = null;
    vidJob = null;
    imageBusy = false;
    vidBusy(null);
    paintLive();
    vidJobs();
  }
};
// this page's job, followed to its end: its record every 2 s; Interrupt deletes it on the server
async function vidFollow(t0) {
  const id = vidJob.id;
  for (;;) {
    if (vidAbort.ctl.signal.aborted) {
      await fetch(`v1/videos/${id}`, {method: "DELETE", headers: headers()}).catch(() => {});
      return;
    }
    await new Promise((ok) => setTimeout(ok, 2000));
    const r = await fetch(`v1/videos/${id}`, {headers: headers()});
    if (!r.ok) throw new Error(tr("vid.lost", "The job is gone from the server."));
    const rec = vidJob.rec = await r.json();
    if (rec.status === "completed") {
      vidOpenJob(rec, vidJob.req, Math.round((performance.now() - t0) / 1000));
      return;
    }
    if (rec.status === "failed") throw new Error((rec.error && rec.error.message) || rec.status);
  }
}
// a completed job's result in the player: its file from the server (a segmentation's: its answer, and its overlay video)
async function vidOpenJob(rec, req, seconds) {
  const res = rec.result || {}, up = res.upscale || {};
  if (rec.kind === "segmentation") {
    const r = await fetch(`v1/videos/${rec.id}/content`, {headers: headers()});
    if (!r.ok) { toast("error", tr("vid.segment", "Find objects"), `HTTP ${r.status}`, 8000); return; }
    vidSegAnswer(await r.json(), req, "v1/videos/segmentations", seconds != null ? seconds : res.seconds, rec);
    if (seconds != null) $("vid-hint").textContent = tr("img.doneIn", "Done in {n} s.", {n: seconds});
    return;
  }
  const answer = [`id: ${rec.id}`, `model: ${rec.model}`, `size: ${rec.size}`, res.frames != null ? `frames: ${res.frames}` : "",
                  res.fps ? `fps: ${fmt(res.fps, 3)}` : "", res.vfr ? "vfr: read at its average frame rate" : "",
                  up.method ? `upscaler: ${up.method}${up.variant ? " " + up.variant : ""}` : "", up.chunk ? `chunk: ${up.chunk}` : "",
                  res.seed != null ? `seed: ${res.seed}` : "", `seconds: ${seconds != null ? seconds : res.seconds}`].filter(Boolean);
  vidResult({url: `v1/videos/${rec.id}/content`, name: rec.file_name || `${rec.id}.mp4`, fps: res.fps, req: req || {model: rec.model, size: rec.size},
             mine: !!req, info: (req ? vidInfo(req, "v1/videos", answer) : answer.join("\n"))});
  if (seconds != null) $("vid-hint").textContent = tr("img.doneIn", "Done in {n} s.", {n: seconds});
}
// the jobs on the server, newest first: each one's state, progress and time left, and its result to open, save or
// delete; asked again every 3 s while one runs and the tab is open
async function vidJobs() {
  clearTimeout(vidJobsTimer);
  if (tab !== "video" || $("tab-btn-video").hidden) return;
  let list;
  try {
    const r = await fetch("v1/videos?limit=20", {headers: headers()});
    if (!r.ok) return;
    list = (await r.json()).data || [];
  } catch { return; }
  const now = Date.now() / 1000;
  const rows = list.map((rec) => {
    const row = document.createElement("div"), what = document.createElement("span"), acts = document.createElement("span");
    row.className = "vid-job";
    acts.className = "vid-job__acts";
    const state = {queued: tr("vid.queued", "Waiting"), in_progress: tr("vid.running", "Running"), completed: tr("vid.done", "Done"),
                   failed: tr("vid.failed", "Failed")}[rec.status] || rec.status;
    let detail = `${state} · ${rec.model} · ${rec.size}`;
    if (rec.status === "in_progress" && rec.progress > 0 && rec.started_at)
      detail += ` · ${rec.progress}% · ` + tr("tool.left", "about {n} s left", {n: Math.round((now - rec.started_at) * (100 - rec.progress) / rec.progress)});
    if (rec.status === "failed" && rec.error) detail += ` · ${rec.error.message}`;
    what.textContent = `${new Date(rec.created_at * 1000).toLocaleString()} · ${detail}`;
    const btn = (label, run) => { const b = document.createElement("button"); b.type = "button"; b.className = "st-btn st-btn--secondary"; b.textContent = label; b.onclick = run; return b; };
    if (rec.status === "completed") {
      acts.append(btn(tr("vid.open", "Open"), () => vidOpenJob(rec, null, null)));
      const a = Object.assign(document.createElement("a"), {className: "st-btn st-btn--secondary", href: `v1/videos/${rec.id}/content`,
                                                             download: rec.file_name || "", textContent: tr("img.save", "Save")});
      acts.append(a);
    }
    const live = rec.status === "queued" || rec.status === "in_progress";
    acts.append(btn(live ? tr("vid.cancel", "Cancel") : tr("vid.delete", "Delete"), async () => {
      await fetch(`v1/videos/${rec.id}`, {method: "DELETE", headers: headers()}).catch(() => {});
      vidJobs();
    }));
    row.append(what, acts);
    return row;
  });
  $("vid-jobs").replaceChildren(...(rows.length ? rows : [Object.assign(document.createElement("span"), {className: "composer-hint", textContent: tr("vid.noJobs", "No jobs yet.")})]));
  if (list.some((r) => r.status === "queued" || r.status === "in_progress")) vidJobsTimer = setTimeout(vidJobs, 3000);
}

// ------------------------------------------------------------------ Video: finding objects
// The segmentation (/v1/videos/segmentations, SAM 3.1): words, and points and boxes clicked on the paused source (at
// its time; the server takes the frame there), each making a new object or fixing one found before.  Its answer's masks
// (vLLM-Omni's COCO RLE) are drawn over the source as it plays, each object shown or hidden; its videos (the overlay,
// the masks) come as files.  A frame and its objects' mask go to the Images tab's edit.
const VID_COLORS = [[31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40], [148, 103, 189], [140, 86, 75],
                    [227, 119, 194], [127, 127, 127], [188, 189, 34], [23, 190, 207]];   // the engine's overlay's, by id
const vidColor = (id) => VID_COLORS[id % VID_COLORS.length];
function vidKindSet(k) {
  vidKind = k;
  store.set("vid_kind", k);
  for (const b of $("vid-kind").children) b.setAttribute("aria-checked", String(b.dataset.vid === k));
  for (const el of $("vid-form").querySelectorAll("[data-vid]")) if (el.parentElement !== $("vid-kind")) el.hidden = el.dataset.vid !== k;
  const key = k === "segment" ? "vid.segment" : "tool.upscale";
  $("vid-go-label").dataset.i18n = key;
  $("vid-go-label").textContent = k === "segment" ? tr("vid.segment", "Find objects") : tr("tool.upscale", "Upscale");
  vidModeSet(k === "segment" ? vidMode : "");
  vidSegDraw();
}
for (const b of $("vid-kind").children) b.onclick = () => vidKindSet(b.dataset.vid);
function vidModeSet(m) {
  vidMode = m;
  for (const b of $("vid-seg-mode").children) b.setAttribute("aria-checked", String(b.dataset.mode === m));
  $("vid-canvas").classList.toggle("is-clicking", vidKind === "segment" && m !== "");
  vidSegDraw();
}
for (const b of $("vid-seg-mode").children) b.onclick = () => vidModeSet(b.dataset.mode);
// the clicks' targets: the new objects so far, then the objects of the answer shown
function vidTargets() {
  const sel = $("vid-seg-target"), keep = sel.value;
  const opts = [];
  for (let n = 1; n <= vidNewN; n++) opts.push([`new${n}`, tr("vid.segNewN", "New object {n}", {n})]);
  for (const o of (vidSeg && vidSeg.answer.objects) || []) opts.push([String(o.id), tr("vid.segObj", "Object {id}", {id: o.id}) + (o.prompt ? ` (${o.prompt})` : "")]);
  sel.replaceChildren(...opts.map(([v, t]) => Object.assign(document.createElement("option"), {value: v, textContent: t})));
  sel.value = opts.some(([v]) => v === keep) ? keep : opts[0][0];
}
$("vid-seg-new").onclick = () => { vidNewN += 1; vidTargets(); $("vid-seg-target").value = `new${vidNewN}`; };
vidTargets();
function vidClickList() {
  const chips = vidClicks.map((c, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "st-btn st-btn--secondary";
    const what = c.box ? tr("vid.segBox", "Box") : c.label ? tr("vid.segIn", "Point: in") : tr("vid.segOut", "Point: out");
    const to = c.target.startsWith("new") ? tr("vid.segNewN", "New object {n}", {n: c.target.slice(3)}) : tr("vid.segObj", "Object {id}", {id: c.target});
    b.textContent = `${fmt(c.time, 2)} s · ${what} → ${to} ×`;
    b.title = tr("vid.segRemove", "Remove");
    b.onclick = () => { vidClicks.splice(i, 1); vidClickList(); vidSegDraw(); };
    return b;
  });
  $("vid-seg-clicks").replaceChildren(...chips);
}
// the request's fields: the words (the first as prompt, the rest as prompts), the clicks grouped by their time and
// target (one object each), the videos asked for
function vidSegRequest() {
  const words = $("vid-seg-words").value.split(",").map(w => w.trim()).filter(Boolean);
  const req = {model: "sam3.1"};
  if (words.length) req.prompt = words[0];
  if (words.length > 1) req.prompts = words.slice(1);
  // the server reads int(time * fps + 1e-3): three decimals turn one frame in three of a 30 fps source into the frame
  // before (k/fps = 0.0333... sent as 0.033). Six keep the frame the page shows, and group clicks on the same frame.
  const clickTime = (t) => Number(t.toFixed(6));
  const groups = new Map();
  for (const c of vidClicks) {
    const key = `${clickTime(c.time)}|${c.target}`;
    if (!groups.has(key)) groups.set(key, {time: clickTime(c.time), object: c.target.startsWith("new") ? null : Number(c.target), points: []});
    const g = groups.get(key);
    if (c.box) g.box = c.box.map(Math.round);
    else g.points.push([Math.round(c.x), Math.round(c.y), c.label]);
  }
  if (groups.size) req.clicks = [...groups.values()].map((g) => { if (!g.points.length) delete g.points; return g; });
  const outs = [];
  if ($("vid-seg-overlay").checked) outs.push("overlay");
  if ($("vid-seg-mask").checked) outs.push("mask");
  if (outs.length) req.outputs = outs;
  if ($("vid-seg-masks").checked) req.mask_video = true;
  return req;
}
// the canvas over the source: placed on the picture the video shows (its letterbox left out), at its pixels
function vidCanvasPlace() {
  const v = $("vid-src"), c = $("vid-canvas");
  if (!v.videoWidth || v.hidden) { c.hidden = true; return false; }
  const ew = v.clientWidth, eh = v.clientHeight, k = Math.min(ew / v.videoWidth, eh / v.videoHeight);
  const w = v.videoWidth * k, h = v.videoHeight * k;
  if (c.width !== v.videoWidth || c.height !== v.videoHeight) { c.width = v.videoWidth; c.height = v.videoHeight; }
  Object.assign(c.style, {left: `${v.offsetLeft + (ew - w) / 2}px`, top: `${v.offsetTop + (eh - h) / 2}px`, width: `${w}px`, height: `${h}px`});
  c.hidden = false;
  return true;
}
// the frame the source shows: its time at the answer's rate (the server's frame of a click at that time)
const vidFrameAt = (t, fps) => Math.floor(t * fps + 1e-3);
// an object's mask on a frame from its RLE (the runs down the columns, the first the background's) into `img`'s pixels
function vidPaintRle(img, counts, W, H, rgb, a) {
  let p = 0;
  for (let i = 0; i < counts.length; i++) {
    const n = counts[i];
    if (i % 2) {
      for (let q = p; q < p + n; q++) {
        const o = ((q % H) * W + Math.floor(q / H)) * 4;
        img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2]; img.data[o + 3] = a;
      }
    }
    p += n;
  }
}
// the objects shown on the source's frame, then the clicks of this time
function vidSegDraw() {
  const c = $("vid-canvas"), v = $("vid-src");
  const want = vidKind === "segment" && ((vidSeg && vidSeg.mine) || vidClicks.length || vidMode !== "");
  if (!want || !vidCanvasPlace()) { c.hidden = true; return; }
  const g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  if (vidSeg && vidSeg.mine) {
    const A = vidSeg.answer, f = A.frames[Math.min(A.frames.length - 1, vidFrameAt(v.currentTime, vidSeg.fps))];
    if (f && f.instances.length) {
      const img = g.createImageData(A.width, A.height);
      for (const it of f.instances)
        if (!vidSeg.hidden.has(it.id) && !vidSeg.gone.has(it.id)) vidPaintRle(img, it.mask.counts, A.width, A.height, vidColor(it.id), 120);
      g.putImageData(img, 0, 0);
    }
  }
  const r = Math.max(4, c.width / 120);
  g.lineWidth = Math.max(2, c.width / 400);
  for (const k of [...vidClicks, ...(vidDrag ? [vidDrag] : [])]) {
    if (Math.abs(k.time - v.currentTime) > 1e-3) continue;
    g.strokeStyle = g.fillStyle = k.box ? "#facc15" : k.label ? "#22c55e" : "#ef4444";
    if (k.box) { g.strokeRect(k.box[0], k.box[1], k.box[2] - k.box[0], k.box[3] - k.box[1]); continue; }
    g.beginPath(); g.arc(k.x, k.y, r, 0, 2 * Math.PI); g.fill();
  }
}
for (const ev of ["timeupdate", "seeked", "loadedmetadata", "pause"]) $("vid-src").addEventListener(ev, vidSegDraw);
window.addEventListener("resize", vidSegDraw);
// while it plays, each frame shown
$("vid-src").addEventListener("play", () => {
  const v = $("vid-src");
  const tick = () => { if (v.paused || v.ended) return; vidSegDraw(); v.requestVideoFrameCallback ? v.requestVideoFrameCallback(tick) : requestAnimationFrame(tick); };
  tick();
});
// a click (a point) or a drag (a box) on the paused source, at the video's pixels
function vidCanvasXY(e) {
  const c = $("vid-canvas"), b = c.getBoundingClientRect();
  return [(e.clientX - b.left) * c.width / b.width, (e.clientY - b.top) * c.height / b.height];
}
$("vid-canvas").addEventListener("pointerdown", (e) => {
  if (vidKind !== "segment" || !vidMode) return;
  const v = $("vid-src");
  if (!v.paused) { v.pause(); toast("info", tr("vid.segment", "Find objects"), tr("vid.segPaused", "Paused: click on this frame."), 3000); return; }
  e.preventDefault();
  const [x, y] = vidCanvasXY(e), target = $("vid-seg-target").value || "new1", time = v.currentTime;
  if (vidMode !== "box") {
    vidClicks.push({time, target, x, y, label: Number(vidMode)});
    vidClickList(); vidSegDraw();
    return;
  }
  vidDrag = {time, target, box: [x, y, x, y], x0: x, y0: y};
  $("vid-canvas").setPointerCapture(e.pointerId);
});
$("vid-canvas").addEventListener("pointermove", (e) => {
  if (!vidDrag) return;
  const [x, y] = vidCanvasXY(e);
  vidDrag.box = [Math.min(vidDrag.x0, x), Math.min(vidDrag.y0, y), Math.max(vidDrag.x0, x), Math.max(vidDrag.y0, y)];
  vidSegDraw();
});
$("vid-canvas").addEventListener("pointerup", () => {
  if (!vidDrag) return;
  const {time, target, box} = vidDrag;
  vidDrag = null;
  if (box[2] - box[0] >= 4 && box[3] - box[1] >= 4) {
    for (let i = vidClicks.length - 1; i >= 0; i--)   // one box an object on a frame: a new one takes its place
      if (vidClicks[i].box && vidClicks[i].target === target && Math.abs(vidClicks[i].time - time) < 1e-3) vidClicks.splice(i, 1);
    vidClicks.push({time, target, box});
  }
  vidClickList(); vidSegDraw();
});
// an answer shown: its objects listed, its masks over the source (when it is this page's video), its videos as files
function vidSegShow(seg) {
  if (vidSeg) for (const u of vidSeg.urls) URL.revokeObjectURL(u);
  vidSeg = seg;
  $("vid-objects").hidden = $("vid-seg-bar").hidden = !seg;
  vidTargets();
  if (!seg) { $("vid-objects").replaceChildren(); $("vid-seg-files").replaceChildren(); vidSegDraw(); return; }
  const rows = seg.answer.objects.map((o) => {
    const row = document.createElement("label"), sw = document.createElement("span"), box = document.createElement("input"), del = document.createElement("button");
    row.className = "vid-obj";
    sw.className = "vid-obj__swatch";
    sw.style.background = `rgb(${vidColor(o.id).join(",")})`;
    box.type = "checkbox";
    box.checked = true;
    box.title = tr("vid.segShowObj", "Show");
    box.onchange = () => { if (box.checked) seg.hidden.delete(o.id); else seg.hidden.add(o.id); vidSegDraw(); };
    del.type = "button";
    del.className = "st-btn st-btn--icon";
    del.textContent = "×";
    del.title = tr("vid.segRemove", "Remove");
    del.onclick = (ev) => {
      ev.preventDefault();
      if (seg.gone.has(o.id)) seg.gone.delete(o.id); else seg.gone.add(o.id);
      row.classList.toggle("is-gone", seg.gone.has(o.id));
      vidSegDraw();
    };
    const what = o.prompt || tr("vid.segClicked", "clicked");
    row.append(box, sw, document.createTextNode(`#${o.id} ${what}`), del);
    row.ondblclick = () => { $("vid-seg-target").value = String(o.id); };
    return row;
  });
  $("vid-objects").replaceChildren(...(rows.length ? rows : [Object.assign(document.createElement("span"), {className: "composer-hint", textContent: tr("vid.segNone", "Nothing found: try other words, or click on it.")})]));
  $("vid-seg-files").replaceChildren(...seg.files.map(([label, href, name]) => Object.assign(document.createElement("a"),
    {className: "st-btn st-btn--secondary", href, download: name, textContent: label})));
  const editable = toolMaskable() && seg.mine;
  $("vid-seg-edit").hidden = $("vid-seg-edit-bg").hidden = !editable;
  vidSegDraw();
}
// a segmentation's answer (the synchronous one, or a job's content with its record) shown
function vidSegAnswer(answer, req, path, seconds, rec) {
  const urls = [], files = [];
  const blobOf = (b64, type) => { const u = URL.createObjectURL(new Blob([Uint8Array.from(atob(b64), ch => ch.charCodeAt(0))], {type})); urls.push(u); return u; };
  let overlay = null;
  if (rec) {
    files.push([tr("vid.segFileJson", "Masks (JSON)"), `v1/videos/${rec.id}/content`, `${rec.id}.json`]);
    const fl = rec.files || {};
    if (fl.overlay) overlay = `v1/videos/${rec.id}/content?variant=overlay`;
    if (fl.mask) files.push([tr("vid.segFileMask", "Mask video"), `v1/videos/${rec.id}/content?variant=mask`, fl.mask]);
    for (const o of answer.objects) if (fl[`object_${o.id}`]) files.push([tr("vid.segFileObj", "Object {id}'s mask", {id: o.id}), `v1/videos/${rec.id}/content?variant=object_${o.id}`, fl[`object_${o.id}`]]);
  } else {
    if (answer.overlay_video) overlay = blobOf(answer.overlay_video, "video/mp4");
    if (answer.mask_union_video) files.push([tr("vid.segFileMask", "Mask video"), blobOf(answer.mask_union_video, "video/mp4"), "xestrata-masks.mp4"]);
    for (const o of answer.objects) if (o.mask_video) files.push([tr("vid.segFileObj", "Object {id}'s mask", {id: o.id}), blobOf(o.mask_video, "video/mp4"), `xestrata-object-${o.id}.mp4`]);
    delete answer.overlay_video; delete answer.mask_union_video;
    for (const o of answer.objects) delete o.mask_video;
    files.unshift([tr("vid.segFileJson", "Masks (JSON)"), (() => { const u = URL.createObjectURL(new Blob([JSON.stringify(answer)], {type: "application/json"})); urls.push(u); return u; })(), "xestrata-segmentation.json"]);
  }
  const mine = !!req && !!vidSrc;
  const info = [`objects: ${answer.objects.map(o => `#${o.id} ${o.prompt || "click " + o.click}`).join(", ") || "none"}`,
                `frames: ${answer.num_frames}`, `fps: ${fmt(answer.fps, 3)}`, answer.vfr ? `vfr: ${answer.vfr}` : "",
                seconds != null ? `seconds: ${seconds}` : ""].filter(Boolean);
  if (overlay) vidResult({url: overlay, name: rec ? `${rec.id}-overlay.mp4` : "xestrata-overlay.mp4", fps: answer.fps, req: req || {model: "sam3.1"}, mine,
                          info: req ? vidInfo(req, path, info) : info.join("\n")});
  else { vidResult(null); $("vid-info-box").hidden = false; $("vid-info").textContent = req ? vidInfo(req, path, info) : info.join("\n"); }
  vidSegShow({answer, fps: answer.fps, mine, hidden: new Set(), gone: new Set(), urls, files});
  if (mine) vidShow("source");
}
// the source's frame shown, with the objects kept (or all but them) as the mask, to the Images tab's edit
async function vidSegEdit(background) {
  const v = $("vid-src"), A = vidSeg && vidSeg.answer;
  if (!A || !v.videoWidth) return;
  v.pause();
  const pic = document.createElement("canvas");
  pic.width = v.videoWidth; pic.height = v.videoHeight;
  pic.getContext("2d").drawImage(v, 0, 0);
  const m = document.createElement("canvas");
  m.width = A.width; m.height = A.height;
  const g = m.getContext("2d"), img = g.createImageData(A.width, A.height);
  const f = A.frames[Math.min(A.frames.length - 1, vidFrameAt(v.currentTime, vidSeg.fps))];
  for (const it of (f && f.instances) || []) if (!vidSeg.gone.has(it.id) && !vidSeg.hidden.has(it.id)) vidPaintRle(img, it.mask.counts, A.width, A.height, [225, 29, 72], 255);
  if (background) for (let p = 3; p < img.data.length; p += 4) { const on = img.data[p] === 0; img.data[p - 3] = 225; img.data[p - 2] = 29; img.data[p - 1] = 72; img.data[p] = on ? 255 : 0; }
  g.putImageData(img, 0, 0);
  await imgUseAsRef(pic.toDataURL("image/png"), `frame-${vidFrameAt(v.currentTime, vidSeg.fps)}.png`);
  const c = $("img-mask-paint"), el = $("img-mask-img");
  const paint = () => { c.getContext("2d").drawImage(m, 0, 0, c.width, c.height); };
  if (el.complete && el.naturalWidth && c.width) paint(); else el.addEventListener("load", () => setTimeout(paint, 0), {once: true});
}
$("vid-seg-edit").onclick = () => vidSegEdit(false);
$("vid-seg-edit-bg").onclick = () => vidSegEdit(true);


// ------------------------------------------------------------------ the translation page
// The translation model's (health.translation): the text translated through /v1/chat/completions, its settings in
// chat_template_kwargs, the translation streamed into the right pane.  The languages are the model's (/v1/models),
// named in the page's language by the browser (Intl.DisplayNames).
let trnModel = null, trnAbort = null, trnStarted = null, trnSetup = null;
const trnTag = (code) => ({"zh-hans": "zh-Hans", "zh-hant": "zh-Hant"})[code] || code;
function trnName(code) {
  try { return new Intl.DisplayNames([StrataI18n.lang], {type: "language"}).of(trnTag(code)) || code; } catch (e) { return code; }
}
async function trnLoad() {
  if (trnModel || !health.translation) return;
  let m = null;
  try {
    const j = await (await fetch("v1/models", {headers: headers()})).json();
    m = (j.data || []).find((x) => x.translation);
  } catch (e) { /* tried again when the tab is opened again */ }
  if (!m) return;
  trnModel = m.id;
  const codes = m.translation.languages || [];
  const opts = codes.map((c) => [c, trnName(c)]).sort((a, b) => a[1].localeCompare(b[1], StrataI18n.lang));
  const html = opts.map(([c, n]) => `<option value="${esc(c)}">${esc(n)}</option>`).join("");
  $("trn-source").insertAdjacentHTML("beforeend", html);
  $("trn-target").innerHTML = html;
  // the target: the one chosen last, else the page's language (English where the page is Japanese: text in Japanese
  // most often goes out)
  const page = StrataI18n.lang === "zh" ? "zh-hans" : StrataI18n.lang;
  const fallback = page === "ja" ? "en" : codes.includes(page) ? page : "ja";
  const last = store.get("trn_target", "");
  $("trn-target").value = codes.includes(last) ? last : fallback;
  const src = store.get("trn_source", "");
  $("trn-source").value = codes.includes(src) ? src : "";
  $("trn-form").value = store.get("trn_form", "");
  trnFormShown();
}
// The model and the place it runs on (GET / POST /v1/xestrata/translate): the server switches between requests
// (a running translation finishes first) and writes the choice back to the run config.  The models offered are the
// ones downloaded beside the current GGUF; the places are auto / same / cpu and this machine's GPUs.
function trnPlaceLabel(gpu) {
  if (gpu === "auto") return tr("trn.placeAuto", "Auto (the image jobs' GPU, else the text model's)");
  if (gpu === "same") return tr("trn.placeSame", "The text model's GPU");
  if (gpu === "cpu") return tr("trn.placeCpu", "CPU");
  const g = ((trnSetup && trnSetup.gpus) || []).find((x) => x.pci === gpu);
  return g ? `${g.name} (${g.pci})` : gpu;
}
function trnSetupStatus() {
  if (!trnSetup) return;
  const m = (trnSetup.models || []).find((x) => x.id === trnSetup.model);
  const state = trnSetup.loaded ? tr("trn.loaded", "loaded") : tr("trn.notLoaded", "not loaded");
  $("trn-setup-status").textContent = `${m ? m.name : trnSetup.model} · ${trnPlaceLabel(trnSetup.gpu)} · ${state}`
    + (trnSetup.error ? ` · ${trnSetup.error}` : "");
}
function trnSetupPaint() {
  if (!trnSetup) return;
  $("trn-model").replaceChildren(...(trnSetup.models || []).map((m) => {
    const o = document.createElement("option");
    o.value = m.id;
    o.textContent = m.present ? m.name : `${m.name} (${tr("trn.notDownloaded", "not downloaded")})`;
    o.disabled = !m.present;
    o.selected = m.id === trnSetup.model;
    return o;
  }));
  const places = [["auto", tr("trn.placeAuto", "Auto (the image jobs' GPU, else the text model's)")],
                  ["same", tr("trn.placeSame", "The text model's GPU")],
                  ["cpu", tr("trn.placeCpu", "CPU")],
                  ...((trnSetup.gpus || []).map((g) => [g.pci, `${g.name} (${g.pci})`]))];
  $("trn-place").replaceChildren(...places.map(([v, n]) => {
    const o = document.createElement("option");
    o.value = v; o.textContent = n; o.selected = v === trnSetup.gpu;
    return o;
  }));
  trnSetupStatus();
}
async function trnSetupLoad() {
  if (!health.translation) return;
  try {
    const r = await fetch("v1/xestrata/translate", {headers: headers()});
    if (!r.ok) return;
    trnSetup = await r.json();
    trnModel = trnSetup.model;             // the panel's requests name the model now served
    trnSetupPaint();
  } catch (e) { /* tried again when the tab is opened again */ }
}
// After a translation: the loaded state only (the selects keep an edit not applied yet; an Apply in flight wins)
let trnApplying = false;
function trnSetupRefresh() {
  if (trnApplying) return;
  fetch("v1/xestrata/translate", {headers: headers()}).then((r) => (r.ok ? r.json() : null)).then((j) => {
    if (j && !trnApplying) { trnSetup = j; trnModel = j.model; trnSetupStatus(); }
  }).catch(() => {});
}
$("trn-apply").onclick = async () => {
  const model = $("trn-model").value, gpu = $("trn-place").value;
  trnApplying = true;
  $("trn-apply").disabled = true;
  $("trn-setup-status").textContent = tr("trn.switching", "Switching… (a running translation finishes first)");
  try {
    const r = await fetch("v1/xestrata/translate", {method: "POST", headers: headers(true),
      body: JSON.stringify({model, gpu})});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((j.error && (j.error.message || j.error)) || `HTTP ${r.status}`);
    trnSetup = j;
    trnModel = j.model;
    trnSetupPaint();
    const m = (j.models || []).find((x) => x.id === j.model);
    toast("success", tr("trn.switched", "Translation model switched"),
          `${m ? m.name : j.model} · ${trnPlaceLabel(j.gpu)}`);
  } catch (e) {
    toast("error", tr("trn.switchFailed", "Could not switch the translation model"), String(e.message || e));
    trnSetupLoad();
  } finally { trnApplying = false; $("trn-apply").disabled = false; }
};
function trnFormShown() { $("trn-form-field").hidden = $("trn-target").value !== "ja"; }
$("trn-target").onchange = () => { store.set("trn_target", $("trn-target").value); trnFormShown(); };
$("trn-source").onchange = () => store.set("trn_source", $("trn-source").value);
$("trn-form").onchange = () => store.set("trn_form", $("trn-form").value);
$("trn-swap").onclick = () => {
  const s = $("trn-source").value, t = $("trn-target").value, out = $("trn-output").textContent;
  if (s) { $("trn-target").value = s; $("trn-source").value = t; }
  else $("trn-source").value = t;                      // a detected source: the target becomes the source
  if (out) { $("trn-input").value = out; $("trn-output").textContent = ""; $("trn-copy").disabled = true; }
  store.set("trn_target", $("trn-target").value);
  store.set("trn_source", $("trn-source").value);
  trnFormShown();
};
$("trn-copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("trn-output").textContent);
    toast("success", tr("trn.copied", "Translation copied"));
  } catch (e) { toast("warn", tr("trn.copyFailed", "Could not copy"), String(e.message || e)); }
};
// the glossary's lines, "source => translation" each
function trnGlossary() {
  const out = [];
  for (const line of $("trn-glossary").value.split("\n")) {
    const i = line.indexOf("=>");
    if (i < 0) continue;
    const a = line.slice(0, i).trim(), b = line.slice(i + 2).trim();
    if (a && b) out.push({source: a, target: b});
  }
  return out;
}
function trnBusy(on) {
  $("trn-go").classList.toggle("is-busy", on);
  trnStarted = on ? performance.now() : null;
  if (!on) return;
  const tick = () => {
    if (trnStarted == null) return;
    $("trn-status").textContent = tr("img.elapsed", "{n} s", {n: Math.round((performance.now() - trnStarted) / 1000)});
    setTimeout(tick, 500);
  };
  tick();
}
async function trnRun() {
  const text = $("trn-input").value;
  if (!text.trim() || !trnModel) return;
  const kw = {target_lang: $("trn-target").value};
  if ($("trn-source").value) kw.source_lang = $("trn-source").value;
  if (kw.target_lang === "ja" && $("trn-form").value) kw.form = $("trn-form").value;
  if ($("trn-context").value.trim()) kw.context = $("trn-context").value;
  const gl = trnGlossary();
  if (gl.length) kw.glossary = gl;
  trnAbort = new AbortController();
  trnBusy(true);
  $("trn-output").textContent = "";
  $("trn-copy").disabled = true;
  let got = "";
  try {
    const r = await fetch("v1/chat/completions", {method: "POST", headers: headers(true), signal: trnAbort.signal,
      body: JSON.stringify({model: trnModel, stream: true, messages: [{role: "user", content: text}],
                            chat_template_kwargs: kw})});
    if (!r.ok) {
      let msg = `HTTP ${r.status}`;
      try { const j = await r.json(); msg = (j.error && (j.error.message || j.error)) || j.message || msg; } catch (e) { /* the status */ }
      throw new Error(msg);
    }
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:") || line === "data: [DONE]") continue;
        let e;
        try { e = JSON.parse(line.slice(5).trim()); } catch (err) { continue; }
        const c = e.choices && e.choices[0];
        if (c && c.delta && c.delta.content) { got += c.delta.content; $("trn-output").textContent = got; }
        if (c && c.finish_reason === "error") throw new Error(tr("trn.failed", "The translation stopped"));
      }
    }
    $("trn-status").textContent = got ? tr("trn.done", "Done in {n} s", {n: ((performance.now() - trnStarted) / 1000).toFixed(1)}) : "";
  } catch (e) {
    if (e.name !== "AbortError") toast("error", tr("trn.error", "Translation failed"), String(e.message || e));
    $("trn-status").textContent = "";
  } finally {
    trnBusy(false);
    trnAbort = null;
    $("trn-copy").disabled = !got;
    trnSetupRefresh();
  }
}
$("tr-form").onsubmit = (ev) => {
  ev.preventDefault();
  if (trnAbort) trnAbort.abort(); else trnRun();
};
$("trn-input").onkeydown = (ev) => {
  if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); if (!trnAbort) trnRun(); }
};

// ------------------------------------------------------------------ LoRA training (serve/lora_train.py)
// The Images view's "Train a LoRA" button opens this panel (data-ltw in the dialog).  One job a panel: the setup (images, kind, name, trigger, model,
// captions, settings), the run (stage, step, loss, the GPU's give-and-take, cancel), and the versions (a sample
// picture each, pick one, register it as a LoRA; the unselected ones can go).
const ltwMounted = new WeakSet();
const LTW_ACTIVE = ["queued", "preprocessing", "training", "sampling", "captioning"];
async function ltwFetch(path, opts) {
  const r = await fetch(path.replace(/^\//, ""), opts);
  let j = null;
  try { j = await r.json(); } catch (e) { /* not JSON */ }
  if (!r.ok) throw new Error((j && j.error && (j.error.message || j.error)) || `HTTP ${r.status}`);
  return j;
}
function ltwTrigger() {
  const letters = "bcdfghjklmnpqrstvwxyz";
  return [...crypto.getRandomValues(new Uint8Array(8))].map((n) => letters[n % letters.length]).join("");
}
function ltwPanel(el) {
  const st = {models: [], job: null, timer: null, view: "", picked: null, regName: "", styleWords: null, trigger: ltwTrigger()};
  let edits = Promise.resolve();
  const base = () => st.job ? `v1/lora/jobs/${st.job.id}` : "";
  const stop = () => { if (st.timer) { clearInterval(st.timer); st.timer = null; } };
  const err = (e) => toast("error", tr("ltw.title", "LoRA training"), String(e.message || e), 6000);
  async function loadModels() {
    try { st.models = (await ltwFetch("v1/lora/models", {headers: headers()})).models || []; }
    catch (e) { st.models = []; }
  }
  async function refresh() {
    if (!st.job) return;
    try {
      st.job = await ltwFetch(base(), {headers: headers()});
      render();
      if (!LTW_ACTIVE.includes(st.job.status)) stop();
    } catch (e) { stop(); err(e); }
  }
  function poll() { stop(); st.timer = setInterval(refresh, 2000); }
  function fields() {
    return {model: el.querySelector("[data-ltw-model]").value, kind: el.querySelector("[data-ltw-kind]").value,
            name: el.querySelector("[data-ltw-name]").value.trim(), trigger: el.querySelector("[data-ltw-trigger]").value.trim()};
  }
  async function addFiles(files) {
    const pics = [...files].filter((f) => /^image\/(png|jpeg|webp|bmp)/.test(f.type));
    if (!pics.length) return;
    try {
      if (!st.job) {
        const f = fields();
        if (!f.name || !f.trigger) { err(new Error(tr("ltw.needFields", "Give the LoRA a name and a trigger word first."))); return; }
        const fd = new FormData();
        for (const [k, v] of Object.entries(f)) fd.append(k, v);
        pics.forEach((p) => fd.append("images", p, p.name));
        st.job = await ltwFetch("v1/lora/jobs", {method: "POST", headers: {...headers(), "X-XeStrata-Upload": "1"}, body: fd});
      } else {
        const fd = new FormData();
        pics.forEach((p) => fd.append("images", p, p.name));
        st.job = await ltwFetch(`${base()}/images`, {method: "POST", headers: {...headers(), "X-XeStrata-Upload": "1"}, body: fd});
      }
      render();
    } catch (e) { err(e); }
  }
  async function autoCaption() {
    try {
      const words = el.querySelector("[data-ltw-style-words]");
      const styleWords = words ? words.value.trim() : "";
      await saveCaptions();
      st.job = await ltwFetch(`${base()}/caption`, {method: "POST", headers: headers(true), body: JSON.stringify({style_words: styleWords})});
      render(); poll();
    }
    catch (e) { err(e); }
  }
  async function saveCaptions() {
    const caps = {};
    el.querySelectorAll("[data-ltw-cap]").forEach((t) => {
      const note = el.querySelector(`[data-ltw-note="${CSS.escape(t.dataset.ltwCap)}"]`);
      caps[t.dataset.ltwCap] = {caption: t.value, note: note.value};
    });
    edits = edits.catch(() => {}).then(async () => {
      st.job = await ltwFetch(`${base()}/captions`, {method: "PUT", headers: headers(true), body: JSON.stringify(caps)});
    });
    await edits;
    el.querySelectorAll("[data-ltw-cap], [data-ltw-note]").forEach((t) => {
      const file = t.dataset.ltwCap || t.dataset.ltwNote;
      const saved = caps[file] && caps[file][t.dataset.ltwCap ? "caption" : "note"];
      if (t.value === saved) t.defaultValue = saved;
    });
  }
  function settings() {
    const g = (k) => { const i = el.querySelector(`[data-ltw-set="${k}"]`); return i ? i.value : ""; };
    const out = {};
    for (const k of ["steps", "save_every", "max_size", "rank", "lr", "seed", "dropout", "accum", "base", "method",
                     "train_blocks", "only_if_contains", "ignore_if_contains", "sample_seed"]) {
      const v = g(k);
      if (v !== "" || k === "train_blocks") out[k] = v;
    }
    const sp = g("sample_prompts");
    if (sp.trim()) out.sample_prompts = sp.split("\n").map((s) => s.trim()).filter(Boolean);
    return out;
  }
  async function start() {
    try { await saveCaptions(); st.job = await ltwFetch(`${base()}/start`, {method: "POST", headers: headers(true), body: JSON.stringify(settings())}); render(); poll(); }
    catch (e) { err(e); }
  }
  async function act(action, body) {
    try { st.job = await ltwFetch(`${base()}/${action}`, {method: "POST", headers: headers(true), body: JSON.stringify(body || {})}); render(); if (LTW_ACTIVE.includes(st.job.status)) poll(); }
    catch (e) { err(e); }
  }
  async function register() {
    const step = st.picked != null ? st.picked : (st.job.versions.at(-1) || {}).step;
    const name = (el.querySelector("[data-ltw-regname]") || {}).value || st.job.name;
    try { st.job = await ltwFetch(`${base()}/register`, {method: "POST", headers: headers(true), body: JSON.stringify({step, name})}); render(); toast("ok", tr("ltw.title", "LoRA training"), tr("ltw.registeredToast", "The LoRA is in the model's list; the chat's images can use it now.")); }
    catch (e) { err(e); }
  }
  async function deleteUnselected() {
    const keep = st.picked != null ? st.picked : (st.job.versions.at(-1) || {}).step;
    try {
      for (const v of st.job.versions) {
        if (v.step !== keep && !v.registered) await ltwFetch(`${base()}/versions/${v.step}`, {method: "DELETE", headers: headers()});
      }
      await refresh();
    } catch (e) { err(e); }
  }
  function setupHtml() {
    const j = st.job;
    const models = st.models.filter((m) => m.can_train);
    const requested = el.dataset.ltwRequested || "";
    const selected = j ? j.model : ((models.find((m) => m.model === requested || (m.requested_models || []).includes(requested)) || models[0] || {}).model || "");
    const modelOpts = (st.models.length ? st.models : [{model: "", name: tr("ltw.noModels", "no trainable model here"), can_train: false, why: ""}])
      .map((m) => `<option value="${esc(m.model)}"${selected === m.model ? " selected" : ""}${m.can_train ? "" : " disabled"}>${esc(m.name || m.model)}${m.can_train ? "" : " — " + esc(m.why || "")}</option>`).join("");
    const kind = j ? j.kind : "character";
    const preset = ((models.find((m) => m.model === selected) || models[0] || {}).presets || {})[kind] || {};
    const imgs = j ? j.images.map((im) =>
      `<div class="ltw-img"><img src="${base()}/images/${esc(im.file)}" alt="${esc(im.file)}">` +
      `<div><textarea class="st-input" rows="2" data-ltw-cap="${esc(im.file)}" placeholder="${esc(tr("ltw.captionPh", "trigger, description"))}">${esc(im.caption || "")}</textarea>` +
      `<textarea class="st-input" rows="2" data-ltw-note="${esc(im.file)}" placeholder="${esc(tr("ltw.notePh", "Image note for captioning (optional)"))}">${esc(im.note || "")}</textarea></div>` +
      `<button type="button" class="st-btn st-btn--icon" data-ltw-delimg="${esc(im.file)}" title="${esc(tr("ltw.remove", "Remove"))}">×</button></div>`).join("") : "";
    return `<div class="ltw-head">${esc(tr("ltw.title", "LoRA training"))}</div>
      <div class="ltw-grid">
        <label class="st-field"><span>${esc(tr("ltw.model", "Model"))}</span><select class="st-input" data-ltw-model${j ? " disabled" : ""}>${modelOpts}</select></label>
        <label class="st-field"><span>${esc(tr("ltw.kind", "Kind"))}</span><select class="st-input" data-ltw-kind${j ? " disabled" : ""}>
          <option value="character"${kind === "character" ? " selected" : ""}>${esc(tr("ltw.character", "Character"))}</option>
          <option value="style"${kind === "style" ? " selected" : ""}>${esc(tr("ltw.style", "Style"))}</option>
          <option value="other"${kind === "other" ? " selected" : ""}>${esc(tr("ltw.other", "Other"))}</option></select></label>
        <label class="st-field"><span>${esc(tr("ltw.name", "Name"))}</span><input class="st-input" data-ltw-name value="${esc(j ? j.name : "")}"${j ? " disabled" : ""}></label>
        <label class="st-field"><span>${esc(tr("ltw.trigger", "Trigger word"))}</span><input class="st-input" data-ltw-trigger value="${esc(j ? j.trigger : st.trigger)}"${j ? " disabled" : ""}></label>
      </div>
      <div class="muted small">${esc(tr("ltw.triggerHint", "Use a short invented word, not a known name: known words can change the subject. Before training, compare one or two images with and without the word, no LoRA, using the same seed."))}</div>
      <div class="ltw-drop" data-ltw-drop tabindex="0">${esc(tr("ltw.drop", "Drop the training pictures here (several at once)"))}
        <div class="ltw-row">
          <button type="button" class="st-btn st-btn--secondary" data-ltw-choose>${esc(tr("ltw.choose", "Choose files…"))}</button>
          <input type="file" data-ltw-file accept="image/png,image/jpeg,image/webp,image/bmp" multiple hidden>
        </div></div>
      ${j ? `<div class="ltw-imgs">${imgs}</div>
      ${j.kind === "style" ? `<label class="st-field"><span>${esc(tr("ltw.styleWords", "Style names and features to learn (optional, comma-separated)"))}</span><input class="st-input" data-ltw-style-words value="${esc(st.styleWords == null ? (j.style_words || "") : st.styleWords)}"${j.status !== "draft" ? " disabled" : ""}></label>` : ""}
      <div class="ltw-row">
        <button type="button" class="st-btn st-btn--secondary" data-ltw-autocap${j.status !== "draft" ? " disabled" : ""}>${esc(tr("ltw.autoCaption", "Caption automatically"))}</button>
        <span class="muted small">${esc(tr("ltw.captionHint", "One line each: the trigger word, then the description. The lora-caption rules: a character's own look stays with the trigger; a style captions the content only."))}</span>
      </div>
      <details class="st-collapse ltw-settings"><summary>${esc(tr("ltw.settings", "Settings"))} <span class="muted small">${esc(tr("ltw.presetLine", "{n} steps, a version every {k}", {n: preset.steps || 3000, k: preset.save_every || 250}))}</span></summary>
        <div class="st-collapse__body ltw-grid">
          <label class="st-field"><span>${esc(tr("ltw.steps", "Most steps (n)"))}</span><input class="st-input" type="number" min="1" data-ltw-set="steps" placeholder="${preset.steps || 3000}"></label>
          <label class="st-field"><span>${esc(tr("ltw.saveEvery", "Save a version every (k)"))}</span><input class="st-input" type="number" min="1" data-ltw-set="save_every" placeholder="${preset.save_every || 250}"></label>
          <label class="st-field"><span>${esc(tr("ltw.maxSize", "Maximum training image size"))}</span><select class="st-input" data-ltw-set="max_size"><option value="1024">1024</option><option value="768">768</option><option value="512">512</option></select></label>
          <label class="st-field"><span>${esc(tr("ltw.rank", "Rank"))}</span><input class="st-input" type="number" min="1" data-ltw-set="rank" placeholder="${preset.rank || 32}"></label>
          <label class="st-field"><span>${esc(tr("ltw.lr", "Learning rate"))}</span><input class="st-input" data-ltw-set="lr" placeholder="${preset.lr || 1e-4}"></label>
          <label class="st-field"><span>${esc(tr("ltw.seed", "Seed"))}</span><input class="st-input" type="number" data-ltw-set="seed" placeholder="${preset.seed != null ? preset.seed : 42}"></label>
          <label class="st-field"><span>${esc(tr("ltw.dropout", "Caption dropout"))}</span><input class="st-input" data-ltw-set="dropout" placeholder="${preset.dropout != null ? preset.dropout : ""}"></label>
          ${preset.accum != null ? `<label class="st-field"><span>${esc(tr("ltw.accum", "Gradient accumulation"))}</span><input class="st-input" type="number" min="1" data-ltw-set="accum" placeholder="${preset.accum}"></label>` : ""}
          ${preset.base ? `<label class="st-field"><span>${esc(tr("ltw.base", "Base precision"))}</span><select class="st-input" data-ltw-set="base"><option value="">${esc(preset.base)}</option><option value="bf16">bf16</option><option value="int8">int8</option></select></label>` : ""}
          ${preset.method ? `<label class="st-field"><span>${esc(tr("ltw.method", "Method"))}</span><select class="st-input" data-ltw-set="method"><option value="">${esc(preset.method)}</option><option value="lora">lora</option><option value="lokr">lokr</option><option value="dora">dora</option></select></label>` : ""}
          <label class="st-field"><span>${esc(tr("ltw.trainBlocks", "Train blocks (e.g. 0-5,10)"))}</span><input class="st-input" data-ltw-set="train_blocks" value="${esc(preset.train_blocks || "")}"></label>
          <label class="st-field"><span>${esc(tr("ltw.onlyIf", "Only names containing"))}</span><input class="st-input" data-ltw-set="only_if_contains"></label>
          <label class="st-field"><span>${esc(tr("ltw.ignoreIf", "Ignore names containing"))}</span><input class="st-input" data-ltw-set="ignore_if_contains"></label>
          <label class="st-field"><span>${esc(tr("ltw.sampleSeed", "Sample seed"))}</span><input class="st-input" type="number" data-ltw-set="sample_seed" placeholder="7"></label>
          <label class="st-field ltw-wide"><span>${esc(tr("ltw.samplePrompts", "Sample prompts (one a line; {trigger} is the trigger word)"))}</span>
            <textarea class="st-input" rows="2" data-ltw-set="sample_prompts"></textarea></label>
        </div></details>
      <div class="ltw-row">
        <button type="button" class="st-btn" data-ltw-start${j.status !== "draft" || !j.images.length ? " disabled" : ""}>${esc(tr("ltw.start", "Start the training"))}</button>
        <button type="button" class="st-btn st-btn--secondary" data-ltw-deljob>${esc(tr("ltw.deleteJob", "Delete this job"))}</button>
        ${j.status === "captioning" ? `<span class="st-badge st-badge--generating">${esc(tr("ltw.captioning", "Writing captions…"))}</span>` : ""}
      </div>` : ""}`;
  }
  function runHtml() {
    const j = st.job, p = j.progress || {}, pl = j.place || {};
    const pct = p.total ? Math.min(100, Math.round(100 * (p.step || 0) / p.total)) : 0;
    const stage = {queued: tr("ltw.queued", "Waiting"), preprocessing: tr("ltw.preprocess", "Preparing the pictures (VAE and text)"),
                   training: tr("ltw.training", "Training"), sampling: tr("ltw.sampling", "Making the sample pictures")}[j.status] || j.status;
    const mode = {run: ["st-badge--generating", tr("ltw.modeRun", "running full")],
                  shrunk: ["st-badge--reading", tr("ltw.modeShrunk", "slowed (sharing the GPU)")],
                  paused: ["st-badge--queued", tr("ltw.modePaused", "paused")]}[pl.mode] || ["", pl.mode || ""];
    const eta = p.eta_s != null ? tr("ltw.eta", "about {t} left", {t: p.eta_s > 3600 ? `${(p.eta_s / 3600).toFixed(1)} h` : `${Math.ceil(p.eta_s / 60)} min`}) : "";
    return `<div class="ltw-head">${esc(tr("ltw.title", "LoRA training"))} · ${esc(j.name)} <span class="muted small">${esc(j.model)}</span></div>
      <div class="ltw-row"><span class="st-badge ${mode[0]}">${esc(stage)}${pl.mode ? " · " + esc(mode[1]) : ""}</span>
        ${pl.name ? `<span class="muted small">${esc(pl.name)}${pl.budget_mib != null ? ` · ${fmt(pl.budget_mib / 1024, 1)} GiB` : ""}</span>` : ""}</div>
      ${pl.reason ? `<div class="muted small">${esc(pl.reason)}</div>` : ""}
      <div class="ltw-bar"><div class="ltw-bar__fill" style="width:${pct}%"></div></div>
      <div class="ltw-row muted small">
        <span>${esc(tr("ltw.stepLine", "step {i} of {n}", {i: p.step || 0, n: p.total || (j.settings || {}).steps || "?"}))}</span>
        ${p.loss != null ? `<span>${esc(tr("ltw.loss", "loss"))} ${fmt(p.loss, 5)}</span>` : ""}
        ${p.s_per_step ? `<span>${fmt(p.s_per_step, 2)} s/step</span>` : ""}
        ${eta ? `<span>${esc(eta)}</span>` : ""}
      </div>
      <div class="ltw-row"><button type="button" class="st-btn st-btn--secondary" data-ltw-cancel>${esc(tr("ltw.cancel", "Cancel"))}</button>
        <span class="muted small">${esc(tr("ltw.shareHint", "The chat stays usable; image jobs go first. The versions saved so far stay on a cancel."))}</span></div>`;
  }
  function versionsHtml() {
    const j = st.job;
    const note = {awaiting_choice: tr("ltw.awaiting", "Pick a version and register it as a LoRA (the last one by default)."),
                  cancelled: tr("ltw.cancelledNote", "Cancelled. The versions saved so far are here to pick."),
                  interrupted: tr("ltw.interruptedNote", "The server stopped mid-job. Resume it, or pick a version saved so far."),
                  completed: tr("ltw.completedNote", "Registered. The LoRA is in the model's list.")}[j.status] || "";
    const canContinue = ["awaiting_choice", "completed"].includes(j.status) && j.state_bytes && j.settings.steps < 100000;
    const cards = j.versions.map((v) =>
      `<label class="ltw-ver${v.registered ? " ltw-ver--reg" : ""}">
        <input type="radio" name="ltw-ver-${esc(j.id)}" data-ltw-ver="${v.step}"${st.picked === v.step || (st.picked == null && v === j.versions.at(-1)) ? " checked" : ""}${v.registered ? " disabled" : ""}>
        <div class="ltw-ver__step">${esc(tr("ltw.stepN", "step {n}", {n: v.step}))}${v.registered ? ` · ${esc(tr("ltw.registered", "registered"))}` : ""}</div>
        <div class="ltw-ver__pics">${(v.samples || []).map((s) => `<img src="${base()}/samples/${esc(s)}" alt="${esc(tr("ltw.sample", "sample"))}" loading="lazy">`).join("") || `<span class="muted small">${esc(tr("ltw.noSample", "no sample yet"))}</span>`}</div>
      </label>`).join("");
    return `<div class="ltw-head">${esc(tr("ltw.title", "LoRA training"))} · ${esc(j.name)}</div>
      ${j.error ? `<div class="msg-error">${esc(j.error.message || "")}</div>` : ""}
      <div class="muted small">${esc(note)}</div>
      <div class="ltw-vers">${cards}</div>
      ${canContinue ? `<div class="ltw-row"><label class="st-field"><span>${esc(tr("ltw.continueTotal", "New total steps"))}</span>
        <input class="st-input" type="number" min="${j.settings.steps + 1}" max="100000" value="${Math.min(100000, j.settings.steps + j.settings.save_every)}" data-ltw-continue-total></label>
        <button type="button" class="st-btn st-btn--secondary" data-ltw-continue>${esc(tr("ltw.continue", "Continue training"))}</button>
        <span class="muted small">${esc(tr("ltw.continueState", "The latest continuation state uses {size} MiB; earlier versions do not have a separate state.", {size: fmt(j.state_bytes / 1048576, 1)}))}</span></div>` : ""}
      <div class="ltw-row">
        <input class="st-input" data-ltw-regname placeholder="${esc(j.name)}" aria-label="${esc(tr("ltw.name", "Name"))}">
        <button type="button" class="st-btn" data-ltw-register${j.registered || !j.versions.length ? " disabled" : ""}>${esc(tr("ltw.register", "Register the picked version"))}</button>
        ${["interrupted", "cancelled", "failed"].includes(j.status) && j.settings ? `<button type="button" class="st-btn st-btn--secondary" data-ltw-resume>${esc(tr("ltw.resume", "Resume"))}</button>` : ""}
        <button type="button" class="st-btn st-btn--secondary" data-ltw-delunsel${j.registered ? " disabled" : ""}>${esc(tr("ltw.deleteUnselected", "Delete the unselected versions"))}</button>
        <button type="button" class="st-btn st-btn--secondary" data-ltw-deljob>${esc(tr("ltw.deleteJob", "Delete this job"))}</button>
      </div>`;
  }
  function render() {
    const j = st.job;
    const view = !j || j.status === "draft" || j.status === "captioning" ? "setup"
      : LTW_ACTIVE.includes(j.status) ? "run" : "versions";
    const keep = [];
    if (view === "setup" && st.view === "setup" && st.renderedJob === (j && j.id)) {
      el.querySelectorAll("[data-ltw-set], [data-ltw-cap], [data-ltw-note]").forEach((input) => {
        const key = input.dataset.ltwSet != null ? "ltwSet" : input.dataset.ltwCap != null ? "ltwCap" : "ltwNote";
        if (key !== "ltwSet" && input.value === input.defaultValue) return;
        keep.push({key, name: input.dataset[key], value: input.value, focus: input === document.activeElement,
                   start: input.selectionStart, end: input.selectionEnd});
      });
    }
    st.view = view;
    st.renderedJob = j && j.id;
    el.innerHTML = view === "setup" ? setupHtml() : view === "run" ? runHtml() : versionsHtml();
    for (const saved of keep) {
      const input = [...el.querySelectorAll("[data-ltw-set], [data-ltw-cap], [data-ltw-note]")]
        .find((n) => n.dataset[saved.key] === saved.name);
      if (!input) continue;
      input.value = saved.value;
      if (saved.focus) {
        input.focus();
        if (saved.start != null) input.setSelectionRange(saved.start, saved.end);
      }
    }
    const q = (s) => el.querySelector(s);
    const on = (s, ev, fn) => { const n = q(s); if (n) n[ev] = fn; };
    if (view === "setup") {
      const drop = q("[data-ltw-drop]"), file = q("[data-ltw-file]");
      drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("ltw-drop--over"); };
      drop.ondragleave = () => drop.classList.remove("ltw-drop--over");
      drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("ltw-drop--over"); addFiles(e.dataTransfer.files); };
      on("[data-ltw-choose]", "onclick", () => file.click());
      file.onchange = () => { addFiles(file.files); file.value = ""; };
      on("[data-ltw-trigger]", "oninput", (e) => { st.trigger = e.target.value; });
      on("[data-ltw-style-words]", "oninput", (e) => { st.styleWords = e.target.value; });
      on("[data-ltw-autocap]", "onclick", autoCaption);
      on("[data-ltw-start]", "onclick", start);
      el.querySelectorAll("[data-ltw-delimg]").forEach((b) => {
        b.onclick = async () => {
          try { st.job = await ltwFetch(`${base()}/images/${b.dataset.ltwDelimg}`, {method: "DELETE", headers: headers()}); render(); }
          catch (e) { err(e); }
        };
      });
      el.querySelectorAll("[data-ltw-cap], [data-ltw-note]").forEach((t) => { t.onchange = () => saveCaptions().catch(err); });
    } else if (view === "run") {
      on("[data-ltw-cancel]", "onclick", () => act("cancel"));
    } else {
      el.querySelectorAll("[data-ltw-ver]").forEach((r) => { r.onchange = () => { st.picked = +r.dataset.ltwVer; }; });
      on("[data-ltw-register]", "onclick", register);
      on("[data-ltw-resume]", "onclick", () => act("resume"));
      on("[data-ltw-continue]", "onclick", () => {
        st.picked = null;
        act("resume", {steps: Number(q("[data-ltw-continue-total]").value)});
      });
      on("[data-ltw-delunsel]", "onclick", deleteUnselected);
    }
    on("[data-ltw-deljob]", "onclick", async () => {
      try { stop(); await ltwFetch(base(), {method: "DELETE", headers: headers()}); st.job = null; st.picked = null; st.styleWords = null; st.trigger = ltwTrigger(); render(); }
      catch (e) { err(e); }
    });
  }
  loadModels().then(render);
  return {stop};
}
// The Images view's button: the same panel in a dialog
(function () {
  const btn = $("img-lora-train");
  if (!btn) return;
  btn.onclick = () => {
    const d = $("ltw-dialog");
    const box = d.querySelector("[data-ltw-dialog]");
    if (!ltwMounted.has(box)) { ltwMounted.add(box); ltwPanel(box); }
    d.showModal();
  };
  $("ltw-dialog-close").onclick = () => $("ltw-dialog").close();
})();
