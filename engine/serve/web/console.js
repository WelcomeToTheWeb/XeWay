// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// serve/web/console.js - the web console: what the model is doing, what it did and what it runs on.  It only reads:
// GET /health, /metrics, /api/requests, /api/xpu, /api/experts, /api/log, /api/xeway and the router's /api/router.
// Nothing on the page changes the server; settings and benchmarks are in the terminal UI (xeway) and the xeway command.
// Text from the server goes in as text nodes (el()), never as HTML.
"use strict";
/* global tr, StrataI18n */

const $ = (id) => document.getElementById(id);
const TABS = ["overview", "requests", "chats", "hardware", "totals", "log", "about"];
const OLD = {monitor: "overview", "monitor/requests": "requests", "monitor/xpus": "hardware", "monitor/overview": "overview", dashboard: "hardware"};
const POINTS = 120;                // the speed charts: two minutes, a point a second
const LOG_KEEP = 2000;
const READ_MIN = 256;              // a prompt speed from fewer newly read tokens says little
const S = {tab: "overview", metrics: null, requests: null, xpu: null, experts: null, expertFlashes: new Map(), expertActivity: new Map(), about: null, health: null, names: [],
           dec: [], pre: [], logAt: null, logLines: 0, logBad: 0, logTail: [], shown: null};

// ---------------------------------------------------------------- small helpers
// (the pages before 1.2 kept the key and the language as JSON strings under the same names, the theme plain)
const store = {
  kept: {},
  get(k) {
    let v = null;
    try { v = localStorage.getItem("xestrata." + k); } catch (e) { /* blocked: this visit's */ }
    if (v == null) return this.kept[k] || null;
    if (k === "theme") return v;
    try { return JSON.parse(v); } catch (e) { return v; }
  },
  set(k, v) { this.kept[k] = v; try { localStorage.setItem("xestrata." + k, k === "theme" ? v : JSON.stringify(v)); } catch (e) { /* this visit only */ } },
};
function el(tag, props, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "style") for (const [p, value] of Object.entries(v)) {
      if (p.startsWith("--")) n.style.setProperty(p, value); else n.style[p] = value;
    }
    else if (k === "tip") n.dataset.tip = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) n.append(c);
  return n;
}
const svg = (tag, attrs) => { const n = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k in attrs) n.setAttribute(k, attrs[k]); return n; };
const num = (v) => typeof v === "number" && isFinite(v);
const fmt = (v, d = 0) => (num(v) ? v.toLocaleString(StrataI18n.lang, {minimumFractionDigits: d, maximumFractionDigits: d}) : "–");
const short = (v) => (!num(v) ? "–" : v >= 1e6 ? fmt(v / 1e6, 1) + "M" : v >= 1e4 ? fmt(v / 1e3, 1) + "k" : fmt(v));
const speed = (v) => fmt(v, v < 1000 ? 1 : 0);
const pct = (v, d = 0) => (num(v) ? fmt(100 * v, d) + "%" : "–");
const gib = (b) => fmt(b / 1073741824, 1);
const secs = (s) => (!num(s) ? "–" : s < 60 ? fmt(s, 1) + "\u00a0s" : s < 3600 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`);
const clock = (t) => (num(t) ? new Date(t * 1000).toLocaleTimeString(StrataI18n.lang, {hour12: false}) : "–");
const text = (id, v) => { const n = $(id); if (n.textContent !== String(v)) n.textContent = v; };
const mean = (tokens, ms) => (tokens > 0 && ms > 0 ? tokens / (ms / 1000) : null);
const cardName = (i) => "xe" + i;

// ---------------------------------------------------------------- asking the server
async function get(path) {
  const key = store.get("apikey"), headers = {};
  if (key) headers.Authorization = "Bearer " + key;
  const r = await fetch(path, {headers, cache: "no-store"});
  if (r.status === 401) { $("lock").hidden = false; throw new Error("locked"); }
  if (!r.ok) throw new Error(String(r.status));
  return r.json();
}
// run `fn` now and then every `ms` while the page is in view; one at a time
const jobs = [];
function every(ms, fn) {
  const j = {at: 0, busy: false, async run(force) {
    if (j.busy || (!force && (document.hidden || Date.now() - j.at < ms - 50))) return;
    j.busy = true; j.at = Date.now();
    try { await fn(); } catch (e) { /* the status line tells */ } finally { j.busy = false; }
  }};
  jobs.push(j);
  return j;
}

// ---------------------------------------------------------------- the figures
function lastRequest(good) { return (S.metrics?.requests || []).find(good); }
const readTokens = (r) => (r.prompt_tokens || 0) - (r.reused || 0);

function drawChart(id, points) {
  const box = $(id), w = 600, h = 100, top = Math.max(...points, 0);
  const x = (i) => (w * (i + POINTS - points.length)) / (POINTS - 1), y = (v) => h - (top ? (v / (top * 1.05)) * h : 0);
  const line = points.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join("");
  const s = svg("svg", {viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: "none", "aria-hidden": "true"});
  s.append(svg("line", {class: "base", x1: 0, x2: w, y1: h, y2: h}));
  if (top > 0) {
    s.append(svg("path", {class: "area", d: `${line}L${w} ${h}L${x(0).toFixed(1)} ${h}Z`}), svg("path", {class: "line", d: line}));
  }
  box.replaceChildren(s, el("span", {class: "top-label"}, top > 0 ? tr("c.peak", "peak {n}", {n: speed(top)}) : ""));
  box.onmousemove = (e) => {
    const r = box.getBoundingClientRect(), i = Math.round(((e.clientX - r.left) / r.width) * (POINTS - 1)) - (POINTS - points.length);
    if (i >= 0 && i < points.length && top > 0) tip(e, `${speed(points[i])} tok/s\n${tr("c.ago", "{n} s ago", {n: points.length - 1 - i})}`); else tip(null);
  };
  box.onmouseleave = () => tip(null);
}

function renderHero() {
  const m = S.metrics, live = m.live, busy = live.state === "generating" || live.state === "reading" || live.running > 0;
  const decoding = num(live.tok_s) && live.tok_s > 0, reading = live.state === "reading";
  const last = lastRequest((r) => r.decode_tok_s), read = lastRequest((r) => r.prompt_ms && readTokens(r) >= READ_MIN) || lastRequest((r) => r.prompt_ms && readTokens(r) > 0);
  const now = tr("c.now", "now"), was = tr("c.lastRequest", "last request");
  text("dec", speed(decoding ? live.tok_s : last?.decode_tok_s));
  text("dec-when", decoding ? now : last ? was : "");
  $("dec").parentNode.classList.toggle("live", decoding);
  const par = live.parallel || 1;
  text("dec-sub", [tr("c.running", "{n} of {of} slots busy", {n: live.running || (busy ? 1 : 0), of: par}),
                   live.queued || live.waiting ? tr("c.waiting", "{n} waiting", {n: (live.queued || 0) + (live.waiting || 0)}) : null].filter(Boolean).join(" · "));
  const liveRead = reading && live.prefill_tok_s_mean > 0;
  text("pre", speed(liveRead ? live.prefill_tok_s_mean : read ? mean(readTokens(read), read.prompt_ms) : null));
  text("pre-when", liveRead ? now : read ? was : "");
  $("pre").parentNode.classList.toggle("live", liveRead);
  text("pre-sub", reading && live.prompt_total ? tr("c.readSoFar", "{n} of {of} tokens read", {n: fmt(live.prompt_read), of: fmt(live.prompt_total)})
    : reading ? tr("c.reading", "Reading a prompt") : read ? tr("c.readLast", "{n} tokens in {s}, {p} from the cache", {n: fmt(readTokens(read)), s: secs(read.prompt_ms / 1000), p: pct((read.reused || 0) / read.prompt_tokens)}) : tr("c.noRequest", "No request yet"));
  const push = (a, v) => { a.push(v || 0); if (a.length > POINTS) a.shift(); };
  if (!S.dec.length) { S.dec = (m.history?.tok_s || []).map((v) => v || 0); S.pre = (m.history?.prefill_tok_s_mean || []).map((v) => v || 0); }
  push(S.dec, decoding ? live.tok_s : 0); push(S.pre, liveRead ? live.prefill_tok_s_mean : 0);
  drawChart("dec-chart", S.dec); drawChart("pre-chart", S.pre);
  S.flow = liveRead || reading ? "reading" : busy || decoding ? "writing" : "";

  const st = {reading: tr("c.reading", "Reading a prompt"), generating: tr("c.writing", "Writing"), idle: tr("c.ready", "Ready"), unloaded: tr("c.unloaded", "Not loaded")};
  text("state", live.loading ? tr("c.loading", "Loading") : busy && live.state === "idle" ? st.generating : st[live.state] || live.state);
  $("dot").dataset.state = m.engine_failure ? "bad" : busy || live.loading ? "busy" : live.state === "idle" ? "idle" : "off";
  problem(m.engine_failure ? tr("c.failed", "The engine stopped: {why}", {why: m.engine_failure.message}) : "");
  const t = m.totals || {};
  text("sum", tr("c.sum", "{r} requests · {p} prompt · {o} written", {r: fmt(t.requests), p: short(t.prompt_tokens), o: short(t.output_tokens)}));
}

// ---------------------------------------------------------------- the board: the cards a request goes through
// the cards this model runs on, in the order a request takes them
function wayCards() {
  const all = S.xpu?.cards || [], own = all.filter((c) => c.layers), many = S.experts?.cards?.length || 1;
  return own.length ? own : all.slice(0, many);
}
// cards beside each other (each runs every layer, or half of each) instead of one after the other
const sideBySide = (cards) => cards.length > 1 && (S.experts?.tensor || cards.every((c) => !/^\d/.test(c.layers || "") && c.layers !== "auto"));
const layersOf = (c, i) => (S.experts?.tensor || c.layers === "half" ? tr("c.halfLayers", "half of each layer") : !c.layers ? "" : c.layers === "all" ? tr("c.allLayers", "all layers")
  : c.layers === "auto" && S.experts?.cards?.[i] ? tr("c.layers", "layers {r}", {r: `${S.experts.cards[i].first}–${S.experts.cards[i].last}`})
  : tr("c.layers", "layers {r}", {r: c.layers.replace("end", S.experts?.cards?.[i]?.last ?? "").replace("-", "–")}));
const unitsOnCard = (x, i) => {
  const own = (x.units || []).filter((u) => x.tensor ? (i < x.cards.length && (u[2] === null || u[2] === i)) : u[2] === i);
  return x.usage === "counts" ? own.sort((a, b) => a[0] - b[0] || a[1] - b[1]) : own;
};
const heldExperts = (x) => !x?.known || x.whole ? 0 : x.tensor ? Math.max(0, ...x.cards.map((c) => c.held)) : x.cards.reduce((a, c) => a + c.held, 0);
const expertsOf = (c, i) => {
  const x = S.experts;
  if (!x?.known || (x.by_layer && !x.units)) return layersOf(c, i);
  if (x.usage === "counts" || x.usage === "rank") {
    const heat = tr("c.expertHeat", "{n} experts · usage heat", {n: fmt(unitsOnCard(x, i).length)});
    if (x.whole) {
      const cc = x.cards?.[i] || x.cards?.[0];
      const n = cc ? (cc.last ?? x.layers - 1) - (cc.first ?? 0) + 1 : x.layers;
      return `${tr("c.layerHeat", "{n} layers · whole in VRAM", {n: fmt(n)})} · ${heat}`;
    }
    return x.tensor ? `${layersOf(c, i)} · ${heat}` : heat;
  }
  if (x.whole) {
    const cc = x.cards?.[i] || x.cards?.[0];
    const n = cc ? (cc.last ?? x.layers - 1) - (cc.first ?? 0) + 1 : x.layers;
    return tr("c.layerHeat", "{n} layers · whole in VRAM", {n: fmt(n)});
  }
  const totals = tr("c.expertTotals", "expert totals · no usage ranking");
  return x.tensor ? `${layersOf(c, i)} · ${totals}` : totals;
};
// high-contrast power curve: 0.04 dark slate when cold, stays deep for low/average use, brightens sharply toward 1.0 VRAM blue at peak
const expertHeat = (uses, peak, rank, ranked) => uses == null
  ? Math.max(0.04, 1 - 0.96 * rank / Math.max(1, ranked - 1))
  : uses > 0 && peak > 0 ? 0.04 + 0.96 * Math.pow(Math.min(1, uses / peak), 2.2) : 0.04;
// resting cumulative baseline stays dark and subtle (0.04..0.28) so idle cells fade out and live bursts pop clearly
const restingHeat = (rate, minRate, peak) => {
  if (!(peak > 0)) return 0.04;
  const rel = peak > minRate ? Math.max(0, (rate - minRate) / (peak - minRate)) : 0;
  return 0.04 + 0.24 * Math.pow(rel, 2.2);
};
// live moment-to-moment burst (0..1), subtracting the card's current-tick floor so only the hottest active experts flare bright
const liveBurst = (use, minUse, hot) => {
  if (!(hot > 0) || !(use > 0)) return 0;
  if (hot > minUse) return Math.pow(Math.max(0, use - minUse) / (hot - minUse), 1.8);
  return 1;
};
const ACTIVITY_DECAY = 0.55;
// 160 cells fill an exact 32 x 5 rectangle with zero trailing holes for any n >= 160; smaller counts align to whole 5-row columns.
const groupUnits = (units, target = 160) => { const n = units.length; if (!n) return []; const count = n >= target ? target : (n > 5 ? Math.floor(n / 5) * 5 : n); return Array.from({length: count}, (_, k) => units.slice(Math.floor(k * n / count), Math.floor((k + 1) * n / count))); };
// every grid is five rows: more cells become columns, fewer leave the grid's last rows out
const groupRows = () => 5;
const expertKey = (u) => `${u[0]}:${u[1]}`;
// Only new use flashes, and only a group's busiest cells: the counter rise since the last sample, a group's own
// share of it.  The first sample, an idle group and a counter reset leave the cumulative heat alone.
const expertUsageDeltas = (before, after) => {
  const deltas = new Map(), previous = new Map();
  if (!before || before.usage !== "counts" || after?.usage !== "counts") return deltas;
  for (const u of before.units || []) if (Number.isFinite(u[4])) previous.set(expertKey(u), u[4]);
  for (const u of after.units || []) {
    const key = expertKey(u), was = previous.get(key);
    if (Number.isFinite(u[4]) && was != null && u[4] > was) deltas.set(key, u[4] - was);
  }
  return deltas;
};
const groupUse = (group, deltas) => group.reduce((sum, u) => sum + (deltas.get(expertKey(u)) || 0), 0);
// a card's busiest fifth of active groups flashes, staying responsive even on short low-token responses
const flashCut = (values, hot) => {
  if (!(hot > 0)) return Infinity;
  const min = hot >= 4 ? Math.max(2, Math.ceil(hot / 10)) : 1;
  const used = values.filter((v) => v >= min).sort((a, b) => b - a);
  const k = Math.max(1, Math.ceil(values.length / 5));
  return used.length ? used[Math.min(used.length, k) - 1] : Infinity;
};
const groupFlash = (use, hot, cut) => hot > 0 && use >= cut ? Math.min(1, use / hot) : 0;
const linkOf = (c) => (c.link_gen ? `Gen${c.link_gen} x${c.link_width}` : null);
const bar = (v) => el("div", {class: "bar"}, el("i", {style: {width: Math.max(0, Math.min(100, (v || 0) * 100)) + "%"}}));
const gauge = (name, v, words) => el("div", {class: "gauge"}, el("span", null, name), bar(v), el("span", null, words));

function advanceExpertActivity(x) {
  for (const [k, v] of S.expertActivity) {
    const next = v * ACTIVITY_DECAY;
    if (next < 0.015) S.expertActivity.delete(k);
    else S.expertActivity.set(k, next);
  }
  if (!x?.known || x.usage !== "counts" || !x.units?.length || !S.expertFlashes.size) return;
  const nCards = Math.max(1, x.cards?.length || 1);
  for (let i = 0; i < nCards; i++) {
    const units = unitsOnCard(x, i);
    if (!units.length) continue;
    const groups = groupUnits(units);
    const newUse = groups.map((group) => groupUse(group, S.expertFlashes));
    const hot = Math.max(0, ...newUse);
    if (!(hot > 0)) continue;
    const minUse = Math.min(...newUse);
    for (let k = 0; k < groups.length; k++) {
      const burst = liveBurst(newUse[k], minUse, hot);
      if (burst > 0) {
        const key = `${i}:${k}`;
        S.expertActivity.set(key, Math.max(S.expertActivity.get(key) || 0, burst));
      }
    }
  }
}

function dieGroupData(x, units, cardIdx = 0) {
  const name = (la) => tr("c.layer", "Layer {n}", {n: la});
  const counts = x.usage === "counts", groups = groupUnits(units), rows = groupRows(groups);
  const totals = groups.map((group) => group.reduce((sum, u) => sum + (u[4] || 0), 0));
  const rates = totals.map((uses, k) => uses / groups[k].length);
  const peak = Math.max(0, ...rates);
  const minRate = rates.length ? Math.min(...rates) : 0;
  const newUse = counts ? groups.map((group) => groupUse(group, S.expertFlashes)) : null;
  const hot = counts ? Math.max(0, ...newUse) : 0;
  const cut = counts ? flashCut(newUse, hot) : Infinity;
  return {
    rows,
    items: groups.map((group, k) => {
      const first = group[0], last = group[group.length - 1], uses = totals[k];
      const delta = counts ? newUse[k] : 0;
      const use = counts ? tr("c.expertUses", "{n} uses", {n: fmt(uses)}) + (delta > 0 ? ` (+${fmt(delta)})` : "")
        : group.length === 1 ? tr("c.expertRank", "usage rank {n}", {n: fmt(first[3] + 1)})
        : `${tr("c.expertRank", "usage rank {n}", {n: fmt(first[3] + 1)})}–${fmt(last[3] + 1)}`;
      const span = first[0] === last[0] ? name(first[0]) : tr("c.layers", "layers {r}", {r: `${first[0]}–${last[0]}`});
      const label = group.length === 1
        ? `${name(first[0])} · ${tr("c.expertN", "Expert {n}", {n: first[1]})}\n${use}\nVRAM`
        : `${span} · ${tr("c.expertsOf", "{n} of {of} experts", {n: fmt(group.length), of: fmt(x.total)})}\n${use}\nVRAM`;
      let opacity;
      if (counts) {
        const base = restingHeat(rates[k], minRate, peak);
        const act = S.expertActivity.get(`${cardIdx}:${k}`) || 0;
        opacity = Math.min(1, base + act * (1 - base));
      } else {
        opacity = group.length === 1 ? expertHeat(null, 1, first[3], x.units.length) : expertHeat(null, 1, k, groups.length);
      }
      const flash = counts ? groupFlash(delta, hot, cut) : 0;
      return {label, opacity, flash};
    }),
  };
}

// a chip's core: resident experts as a heat grid, muted grey when cold and VRAM blue with real use (or with rank when
// counts are unavailable)
function die(i) {
  const x = S.experts, c = x?.cards?.[i] || x?.cards?.[0], vram = x?.cards?.length || 0;
  if (!x?.known) return el("span", {class: "none"}, x ? tr("c.noExperts", "This engine reports no expert placement.") : "");
  const name = (la) => tr("c.layer", "Layer {n}", {n: la});
  // a routed whole-layer model's experts, once its live sidecar exists (the same heat grid a tiered model gets)
  const units = x.units?.length ? unitsOnCard(x, i) : null;
  if (x.whole && !units) {
    // Every layer is whole on a card (NemoChonk): a full-height cell per layer, shaded across the card's range.
    const first = c.first ?? 0, last = c.last ?? x.layers - 1, n = last - first + 1;
    const gib = c.gib ? ` · ${c.gib.toFixed(1)} GiB` : "";
    return el("div", {class: "expert-grid layer-grid", role: "list", tabindex: "0",
        "aria-label": tr("c.layerGridAria", "{n} layers whole in VRAM on this card.", {n: n})},
      Array.from({length: n}, (_, k) => {
        const la = first + k;
        const label = `${name(la)}\n${tr("c.whole", "whole in VRAM")}${gib}`;
        return el("i", {class: "expert layer", role: "listitem", "aria-label": label, tip: label,
          style: {opacity: String(0.35 + 0.65 * (k + 1) / n)}});
      }));
  }
  if (!x.by_layer && !units) {
    const parts = [["v", c.held], ["r", x.ram], ["d", x.disk]].filter((p) => p[1]);
    return el("div", {class: "one", tip: tr("c.noRanking", "The engine keeps no ranking for this model, so this is the sum over all layers.")}, parts.map(([k, n]) => el("i", {class: k, style: {flex: String(n)}})));
  }
  if (!units) {   // an older server: keep its layer placement until the page and API are updated together
    const last = x.tensor || c.last == null ? x.layers - 1 : c.last;
    return x.by_layer.slice(c.first, last + 1).map((row, k) => {
      const held = row.slice(0, vram).reduce((a, b) => a + b, 0), parts = [["v", "VRAM", held], ["r", tr("c.ram", "RAM"), row[vram]], ["d", tr("c.disk", "Disk"), row[vram + 1]]].filter((p) => p[2]);
      return el("div", {class: "col", tip: [name(c.first + k), ...parts.map((p) => `${p[1]}: ${tr("c.expertsOf", "{n} of {of} experts", {n: fmt(p[2]), of: fmt(x.experts)})}`)].join("\n")},
        parts.map((p) => el("i", {class: p[0], style: {flex: String(p[2])}})));
    });
  }
  if (!units.length) return el("span", {class: "none"}, tr("c.noResidentExperts", "No resident experts are reported for this card."));
  const {rows, items} = dieGroupData(x, units, i);
  return el("div", {class: "expert-grid expert-groups", role: "list", tabindex: "0",
      style: {gridTemplateRows: `repeat(${rows}, 14px)`},
      "aria-label": tr("c.expertHeatAria", "{n} experts in VRAM. Brighter cells are used more.", {n: fmt(units.length)})},
    items.map(({label, opacity, flash}) => el("i", {
      class: "expert expert-group" + (flash > 0 ? " in-use" : ""), role: "listitem", "aria-label": label, tip: label,
      style: {"--heat": String(opacity), "--flash": String(flash)}})));
}

function updateDieHeat(cards, withFlashes = false) {
  const x = S.experts;
  if (!x?.known || !x.units?.length) return;
  cards.forEach((c, i) => {
    const grid = document.querySelector(`[data-die="${i}"] .expert-groups`);
    if (!grid) return;
    const units = unitsOnCard(x, i);
    const {items} = dieGroupData(x, units, i);
    const cells = grid.children;
    if (cells.length !== items.length) return;
    for (let k = 0; k < items.length; k++) {
      const node = cells[k], {label, opacity, flash} = items[k];
      node.style.setProperty("--heat", String(opacity));
      node.setAttribute("aria-label", label);
      node.dataset.tip = label;
      if (withFlashes) {
        node.style.setProperty("--flash", String(flash));
        if (flash > 0) {
          node.classList.remove("in-use");
          void node.offsetWidth;
          node.classList.add("in-use");
        } else {
          node.classList.remove("in-use");
        }
      }
    }
    const meta = document.querySelector(`[data-meta="${i}"]`);
    if (meta) meta.textContent = [c.name, expertsOf(c, i)].filter(Boolean).join(" · ");
  });
}

function renderBoard(withFlashes = false) {
  const cards = wayCards(), x = S.experts, beside = sideBySide(cards);
  if (!cards.length) return;
  // rebuild the chips only when topology/placement structure or language changes; live expert counts update in place
  const key = JSON.stringify([
    cards.map((c) => [c.pci, c.layers, linkOf(c)]), beside, StrataI18n.lang,
    x ? [x.known, x.whole, x.tensor, x.layers, x.experts, x.usage,
         x.cards?.map((c) => [c.first, c.last, c.held]),
         x.units?.length ? cards.map((_, i) => groupUnits(unitsOnCard(x, i)).length) : x.by_layer] : null,
  ]);
  const rebuilt = key !== S.boardKey;
  if (rebuilt) {
    S.boardKey = key;
    const trace = () => el("div", {class: "trace", "aria-hidden": "true"}, el("i"), el("i"), el("i"));
    const chip = (c, i) => el("div", {class: "card"},
      el("article", {class: "chip"}, el("header", null, el("h3", null, cardName(c.index ?? i)), el("span", {"data-meta": i}, [c.name, expertsOf(c, i)].filter(Boolean).join(" · ")), el("span", {"data-env": i})),
        el("div", {class: "die", "data-die": i}, die(i)), el("div", {"data-gauges": i, class: "gauges"})),
      // the card's own PCIe link: a line for every four lanes
      beside ? null : el("div", {class: "link", "data-link": i}, Array.from({length: Math.max(1, Math.round((c.link_width || 4) / 4))}, () => el("i")), linkOf(c) && el("span", null, linkOf(c))));
    $("way").replaceChildren(...(beside ? cards.map((c, i) => el("div", {class: "lane"}, trace(), chip(c, i), trace()))
      : [el("div", {class: "lane"}, trace(), cards.flatMap((c, i) => (i ? [trace(), chip(c, i)] : [chip(c, i)])), trace())]));
    $("board").classList.toggle("beside", beside);
  } else {
    updateDieHeat(cards, withFlashes);
  }
  cards.forEach((c, i) => {
    document.querySelector(`[data-env="${i}"]`).textContent = [num(c.temp) ? fmt(c.temp) + " °C" : null, num(c.power) ? fmt(c.power) + " W" : null, beside ? linkOf(c) : null].filter(Boolean).join(" · ");
    document.querySelector(`[data-gauges="${i}"]`).replaceChildren(gauge(tr("c.load", "Load"), (c.busy || 0) / 100, num(c.busy) ? fmt(c.busy) + "%" : "–"),
      gauge("VRAM", c.mem_total > 0 ? c.mem_used / c.mem_total : 0, `${gib(c.mem_used)} / ${gib(c.mem_total)} GiB`));
    document.querySelector(`[data-link="${i}"]`)?.classList.toggle("on", (c.pcie_rx || 0) + (c.pcie_tx || 0) > 5e7);
  });
  renderFlow(); renderHost();
}
// the traces a request is on now: while its prompt is read nothing leaves the last card yet
function renderFlow() {
  for (const lane of document.querySelectorAll(".lane")) {
    const t = [...lane.querySelectorAll(".trace")];
    t.forEach((n, i) => n.classList.toggle("on", S.flow === "writing" || (S.flow === "reading" && i < t.length - 1)));
  }
}
function renderHost() {
  const x = S.experts, h = S.metrics?.hardware || {}, hit = lastRequest((r) => num(r.hit_rate));
  const part = (cls, name, n) => (n ? el("span", {tip: x.total ? tr("c.expertsOf", "{n} of {of} experts", {n: fmt(n), of: fmt(x.total)}) : null}, el("i", {class: cls}), el("span", {class: "soft"}, name), el("b", null, x.total ? pct(n / x.total, 1) : fmt(n))) : null);
  const held = heldExperts(x);
  $("host").replaceChildren(...[el("strong", null, tr("c.computer", "Computer")),
    num(h.ram_used) ? el("span", null, el("span", {class: "soft"}, tr("c.ram", "RAM")), `${gib(h.ram_used)} / ${gib(h.ram_total)} GiB`) : null,
    num(h.cpu) ? el("span", null, el("span", {class: "soft"}, tr("c.cpu", "Processor")), fmt(h.cpu) + "%") : null,
    held ? el("span", {class: "soft"}, tr("c.experts", "Where the experts live")) : null,
    held ? part("v", "VRAM", held) : null, held ? part("r", tr("c.ram", "RAM"), x.ram) : null, held ? part("d", tr("c.disk", "Disk"), x.disk) : null,
    el("span", {class: "note"}, x?.whole ? tr("c.allVram", "All {l} layers are whole in VRAM", {l: x.layers})
      : hit ? tr("c.hits", "{p} found in VRAM, last request", {p: pct(hit.hit_rate, 1)}) : "")].filter(Boolean));
}

// ---------------------------------------------------------------- the panes
const cell = (v, cls) => el("td", {class: cls}, v);
function table(heads, rows) {
  return el("table", null, el("thead", null, el("tr", null, heads.map(([h, l]) => el("th", {class: l && "l", scope: "col"}, h)))), el("tbody", null, rows));
}
const facts = (list) => el("dl", {class: "facts"}, list.filter((f) => f && f[1] != null && f[1] !== "").map(([k, v]) => el("div", null, el("dt", null, k), el("dd", null, v))));

// one row per request: the server's request records where it keeps them, with the engine's figures of /metrics beside
function requestRows() {
  const done = S.metrics?.requests || [];
  if (!S.requests) return done.map((r) => ({time: r.time, state: r.finish, took: r.duration_s, prompt: r.prompt_tokens, reused: r.reused, promptMs: r.prompt_ms, out: r.output_tokens, rate: r.decode_tok_s, offered: r.drafts_offered, accepted: r.drafts_accepted}));
  return S.requests.map((q) => {
    const u = q.usage || {}, t = q.timings || {};
    // a request the engine never saw (refused, or still running) has no figures there; its neighbour's are not its own
    const e = (!q.error || u.completion_tokens != null) && done.find((r) => q.finished_at && Math.abs(r.time + (r.time < q.finished_at - 1 ? r.duration_s || 0 : 0) - q.finished_at) < 1.5) || {};
    return {id: q.id, time: q.started_at, path: q.path, state: q.state, error: q.error, took: q.wallclock_s, first: q.first_token_s,
            prompt: u.prompt_tokens ?? u.input_tokens ?? e.prompt_tokens, reused: t.cache_n ?? e.reused, promptMs: t.prompt_ms ?? e.prompt_ms,
            out: u.completion_tokens ?? u.output_tokens ?? e.output_tokens, rate: t.predicted_per_second ?? e.decode_tok_s,
            offered: t.draft_n ?? e.drafts_offered, accepted: t.draft_n_accepted ?? e.drafts_accepted};
  });
}
const endpoint = (p) => (p ? p.replace(/^\/v1\//, "") : "–");
// an error as words: the API's errors are objects
const why = (e) => (e && typeof e === "object" ? e.message || e.code || e.type || "error" : String(e || ""));
const cutTo = (t, n) => (t.length > n ? t.slice(0, n - 1).trimEnd() + "…" : t);
const isBad = (r) => Boolean(r.error) || r.state === "failed" || r.state === "error";

// a request's time as a bar: reading, writing and the rest, to the scale of the longest of `rows`
function splitOf(rows) {
  const longest = Math.max(0.001, ...rows.map((r) => r.took || 0));
  const write = (r) => (r.out && r.rate ? r.out / r.rate : 0), read = (r) => (r.promptMs || 0) / 1000, part = (k, v) => (v > longest / 200 ? el("i", {class: k, style: {width: (100 * v) / longest + "%"}}) : null);
  return (r) => el("div", {class: "split", tip: `${tr("c.read", "Read")}: ${secs(read(r))}\n${tr("c.written", "Written")}: ${secs(write(r))}`}, part("read", Math.min(read(r), r.took)), part("write", Math.min(write(r), r.took - read(r))), part("wait", r.took - read(r) - write(r)));
}
const tokenBars = (rows, top) => el("div", {class: "bars"}, rows.map((r) => el("div", {tip: `${clock(r.time)}\n${tr("c.read", "Read")}: ${fmt(readTokens(r))}\n${tr("c.written", "Written")}: ${fmt(r.output_tokens)}`},
  el("i", {class: "out", style: {height: (100 * (r.output_tokens || 0)) / top + "%"}}), el("i", {style: {height: (100 * readTokens(r)) / top + "%"}}))));
const mostTokens = (rows) => Math.max(1, ...rows.map((r) => readTokens(r) + (r.output_tokens || 0)));

// ---------------------------------------------------------------- the overview: each section in a tile, less of it
function renderOverview() {
  if (S.tab !== "overview" || !S.metrics) return;
  const m = S.metrics, live = m.live || {}, t = m.totals || {}, c = m.conversation_cache || {}, a = S.about || {}, e = m.engine || {};
  const put = (id, ...kids) => $("ob-" + id).replaceChildren(...kids.filter(Boolean));
  const figure = (v, words) => el("div", {class: "num"}, v, el("small", null, words));

  const rows = requestRows().slice(0, 4), split = splitOf(rows);
  put("requests", rows.length ? el("table", null, el("tbody", null, rows.map((r) => el("tr", null, cell(clock(r.time), "l"), el("td", {class: isBad(r) ? "l bad-text" : "l"}, r.error ? cutTo(why(r.error), 26) : r.state || "–"),
    el("td", {class: "took"}, el("div", null, secs(r.took), split(r))), cell(num(r.rate) ? speed(r.rate) + " tok/s" : "–"))))) : el("p", {class: "soft"}, tr("c.noRequest", "No request yet")));

  const of = live.parallel || 1, kinds = (live.slots || []).map((s) => (s.state === "reading" ? "reading" : s.state === "idle" ? "" : "busy"));
  const pips = kinds.length ? kinds : [S.flow === "reading" ? "reading" : S.flow ? "busy" : ""];
  put("chats", figure(fmt(live.running || (S.flow ? 1 : 0)), tr("c.slotsBusy", "of {of} slots busy", {of: fmt(of)})), el("div", {class: "pips"}, pips.slice(0, 32).map((k) => el("i", {class: k || null}))),
    facts([[tr("c.convCache", "Conversation cache"), c.enabled ? tr("c.ofN", "{n} of {of}", {n: fmt(c.parked), of: fmt(c.slots)}) : tr("c.off", "Off")], [tr("c.restores", "Picked up again"), c.enabled ? fmt(c.restores) : null]]));

  const kept = (m.requests || []).slice(0, 24).reverse();
  put("totals", figure(short(t.output_tokens), tr("c.tokensWritten", "tokens written")),
    facts([[tr("c.promptTotal", "Prompt tokens"), short(t.prompt_tokens)], [tr("c.cached", "Cached"), t.prompt_tokens ? pct(t.reused / t.prompt_tokens) : "–"]]), tokenBars(kept, mostTokens(kept)));

  // the board has each card's figures of now, so the tile has their last two minutes
  const cards = wayCards(), hist = S.xpu?.history || {}, power = cards.map((k) => (hist[k.pci]?.power || []).map((v) => v || 0)), top = Math.max(150, ...power.flat());
  put("hardware", el("p", {class: "soft"}, tr("c.powerLast", "Power, the last two minutes")), ...cards.map((k, i) => el("div", {class: "spark"}, el("span", null, cardName(k.index ?? i)), spark(power[i], top), el("span", null, num(k.power) ? fmt(k.power) + " W" : "–"))));

  put("log", ...(S.logTail.length ? S.logTail.map((x) => el("code", {class: x.level === "info" ? null : x.level}, x.text)) : [el("p", {class: "soft"}, "–")]),
    S.logBad ? el("p", {class: "bad-text"}, tr("c.nErrors", {one: "{n} error", other: "{n} errors"}, {n: S.logBad})) : null);

  put("about", facts([["XeWay", a.version], [tr("c.engine", "Engine"), a.engine || e.version], [tr("c.context", "Context"), fmt(e.max_context)], [tr("c.kv", "K/V cache"), e.kv], [tr("c.pictures", "Reads pictures"), e.images ? tr("c.yes", "Yes") : tr("c.no", "No")]]));
}
function spark(points, top) {
  const n = Math.max(2, points.length), s = svg("svg", {viewBox: "0 0 200 34", preserveAspectRatio: "none", "aria-hidden": "true"});
  s.append(svg("line", {x1: 0, x2: 200, y1: 34, y2: 34}), svg("path", {d: points.map((v, i) => `${i ? "L" : "M"}${((200 * i) / (n - 1)).toFixed(1)} ${(34 - (31 * v) / top).toFixed(1)}`).join("")}));
  return s;
}

function renderRequests() {
  const rows = requestRows(), live = S.metrics?.live || {};
  text("n-requests", S.metrics?.totals ? fmt(S.metrics.totals.requests) : "");
  if (S.tab !== "requests") return;
  if (!rows.length) return $("p-requests").replaceChildren(el("p", {class: "soft"}, tr("c.noRequests", "No request since the server started. Programs reach it at {url}.", {url: location.origin + "/v1"})));
  const focused = document.activeElement?.closest?.("tr")?.dataset.id, seen = rows.slice(0, 40), split = splitOf(seen);
  $("p-requests").replaceChildren(
    live.queued ? el("p", {class: "soft"}, tr("c.waiting", "{n} waiting", {n: live.queued})) : "",
    el("div", {class: "key"}, el("span", null, el("i", {class: "read"}), tr("c.timeReading", "Time reading")), el("span", null, el("i", {class: "write"}), tr("c.timeWriting", "Time writing")), el("span", null, el("i", {class: "wait"}), tr("c.timeOther", "Waiting and the rest"))),
    table([[tr("c.time", "Time"), 1], [tr("c.endpoint", "Endpoint"), 1], [tr("c.status", "Status"), 1], [tr("c.took", "Took")], [tr("c.promptTokens", "Prompt")], [tr("c.cached", "Cached")],
           [tr("c.promptSpeed", "Read tok/s")], [tr("c.firstToken", "First token")], [tr("c.written", "Written")], [tr("c.decodeSpeed", "Decode tok/s")], [tr("c.drafts", "Drafts kept")]],
      seen.map((r) => el("tr", {"data-id": r.id, onclick: r.id && (() => openRequest(r.id))},
        cell(r.id ? el("button", {type: "button", title: tr("c.open", "Show this request")}, clock(r.time)) : clock(r.time), "l"), cell(endpoint(r.path), "l"),
        el("td", {class: isBad(r) ? "l bad-text" : "l", tip: r.error && why(r.error)}, r.error ? cutTo(why(r.error), 26) : r.state || "–"), el("td", {class: "took"}, el("div", null, secs(r.took), split(r))), cell(short(r.prompt)),
        cell(r.prompt ? pct((r.reused || 0) / r.prompt) : "–"), cell(speed(r.prompt - (r.reused || 0) >= READ_MIN ? mean(r.prompt - (r.reused || 0), r.promptMs) : null)),
        cell(secs(r.first)), cell(short(r.out)), cell(speed(r.rate)), cell(r.offered ? pct(r.accepted / r.offered) : "–")))));
  if (focused) document.querySelector(`tr[data-id="${CSS.escape(focused)}"] button`)?.focus();
}

async function openRequest(id) {
  let r;
  try { r = await get("api/requests?id=" + encodeURIComponent(id)); } catch (e) { return; }
  text("rq-title", `${endpoint(r.path)} · ${clock(r.started_at)}`);
  const block = (name, v, cut) => (v ? el("section", null, el("h3", null, name + (cut ? " " + tr("c.cut", "(shortened)") : "")), el("pre", {tabindex: "0"}, v)) : null);
  const u = r.usage || {};
  $("rq-body").replaceChildren(...[facts([[tr("c.model", "Model"), r.model], [tr("c.status", "Status"), r.error ? why(r.error) : r.state], [tr("c.took", "Took"), secs(r.wallclock_s)],
      [tr("c.firstToken", "First token"), num(r.first_token_s) ? secs(r.first_token_s) : null], [tr("c.promptTokens", "Prompt"), num(u.prompt_tokens) ? fmt(u.prompt_tokens) : null],
      [tr("c.written", "Written"), num(u.completion_tokens) ? fmt(u.completion_tokens) : null]]),
    block(tr("c.thinking", "Thinking"), r.reasoning, r.reasoning_truncated), block(tr("c.answer", "Answer"), r.output, r.output_truncated),
    block(tr("c.asked", "Request"), r.input, r.input_truncated), r.output ? null : block(tr("c.response", "Response"), r.response, r.response_truncated)].filter(Boolean));
  $("request").showModal();
}

function renderChats() {
  const live = S.metrics?.live || {}, slots = live.slots || [];
  text("n-chats", live.parallel ? tr("c.ofN", "{n} of {of}", {n: live.running || 0, of: live.parallel}) : "");
  if (S.tab !== "chats") return;
  const names = {idle: tr("c.idle", "Idle"), reading: tr("c.reading", "Reading a prompt"), decoding: tr("c.writing", "Writing"), generating: tr("c.writing", "Writing")};
  const c = S.metrics?.conversation_cache || {};
  $("p-chats").replaceChildren(el("div", {class: "cards", style: {gridTemplateColumns: "minmax(0,2fr) minmax(240px,1fr)"}},
    slots.length ? table([[tr("c.slot", "Slot"), 1], [tr("c.status", "Status"), 1], [tr("c.promptTokens", "Prompt")], [tr("c.written", "Written")], [tr("c.took", "Took")], [tr("c.decodeSpeed", "Decode tok/s")], [tr("c.held", "Kept for the next turn")]],
      slots.map((s) => el("tr", null, cell(String(s.slot + 1), "l"), cell(names[s.state] || s.state, "l"), cell(fmt(s.prompt_tokens)), cell(fmt(s.generated)), cell(secs(s.elapsed_s)), cell(speed(s.tok_s)), cell(s.held_tokens ? fmt(s.held_tokens) : "–"))))
      : el("p", {class: "soft"}, tr("c.oneSlot", "This server answers one request at a time.")),
    el("div", null, el("h3", null, tr("c.convCache", "Conversation cache")), c.enabled ? facts([[tr("c.parked", "Conversations kept"), tr("c.ofN", "{n} of {of}", {n: fmt(c.parked), of: fmt(c.slots)})],
      [tr("c.size", "Size"), `${gib(c.bytes || 0)} / ${fmt((c.budget_mib || 0) / 1024, 1)} GiB`], [tr("c.restores", "Picked up again"), fmt(c.restores)], [tr("c.evictions", "Dropped for room"), fmt(c.evictions)]])
      : el("p", {class: "soft"}, tr("c.off", "Off")))));
}

function renderHardware() {
  const cards = S.xpu?.cards || [], h = S.metrics?.hardware || {}, st = S.metrics?.hardware_static || {};
  if (cards.length) text("n-hardware", tr("c.nCards", {one: "{n} card", other: "{n} cards"}, {n: cards.length}));
  if (S.tab !== "hardware") return;
  const deg = (v) => (num(v) ? fmt(v) + " °C" : null);
  $("p-hardware").replaceChildren(el("div", {class: "cards"}, cards.map((c, i) => el("section", null,
    el("h3", null, cardName(c.index ?? i), el("small", null, [c.name, expertsOf(c, i)].filter(Boolean).join(" · "))),
    el("div", {class: "row"}, el("span", {class: "soft"}, tr("c.load", "Load")), el("span", null, num(c.busy) ? fmt(c.busy) + "%" : "–")), bar((c.busy || 0) / 100),
    el("div", {class: "row"}, el("span", {class: "soft"}, "VRAM"), el("span", null, `${gib(c.mem_used)} / ${gib(c.mem_total)} GiB`)), bar(c.mem_total > 0 ? c.mem_used / c.mem_total : 0),
    facts([[tr("c.temp", "Temperature"), deg(c.temp)], [tr("c.memTemp", "Memory temperature"), deg(c.mem_temp)], [tr("c.power", "Power"), num(c.power) ? fmt(c.power) + " W" : null],
      [tr("c.clock", "Clock"), num(c.freq) ? `${fmt(c.freq)} / ${fmt(c.freq_max)} MHz` : null], [tr("c.link", "PCIe link"), linkOf(c)],
      [tr("c.traffic", "PCIe in / out"), num(c.pcie_rx) ? `${fmt(c.pcie_rx / 1e6)} / ${fmt(c.pcie_tx / 1e6)} MB/s` : null]]))),
    el("section", null, el("h3", null, tr("c.computer", "Computer"), el("small", null, st.cpu_name || "")),
      el("div", {class: "row"}, el("span", {class: "soft"}, tr("c.cpu", "Processor")), el("span", null, num(h.cpu) ? fmt(h.cpu) + "%" : "–")), bar((h.cpu || 0) / 100),
      el("div", {class: "row"}, el("span", {class: "soft"}, tr("c.ram", "RAM")), el("span", null, `${gib(h.ram_used)} / ${gib(h.ram_total)} GiB`)), bar(h.ram_used / h.ram_total),
      facts([[tr("c.threads", "Cores / threads"), st.cores ? `${st.cores} / ${st.threads}` : null], [tr("c.diskRead", "Disk read"), num(h.disk_read_mb) ? fmt(h.disk_read_mb, 1) + " MB/s" : null]]))));
}

function renderTotals() {
  if (S.tab !== "totals" || !S.metrics) return;
  const t = S.metrics.totals || {}, rows = (S.metrics.requests || []).slice().reverse(), top = mostTokens(rows);
  $("p-totals").replaceChildren(el("div", {class: "cards"},
    el("section", null, el("h3", null, tr("c.perRequest", "Tokens per request"), el("small", null, tr("c.lastN", "last {n}, up to {m}", {n: rows.length, m: short(top)}))),
      tokenBars(rows, top),
      el("div", {class: "key"}, el("span", null, el("i", {class: "read"}), tr("c.read", "Read")), el("span", null, el("i", {class: "write"}), tr("c.written", "Written")))),
    el("section", null, el("h3", null, tr("c.sinceStart", "Since {t}", {t: num(t.since) ? new Date(t.since * 1000).toLocaleString(StrataI18n.lang, {dateStyle: "medium", timeStyle: "short"}) : "–"})),
      facts([[tr("c.requests", "Requests"), fmt(t.requests)], [tr("c.promptTotal", "Prompt tokens"), fmt(t.prompt_tokens)], [tr("c.fromCache", "Of those from the cache"), t.prompt_tokens ? `${fmt(t.reused)} (${pct(t.reused / t.prompt_tokens)})` : "–"],
        [tr("c.writtenTotal", "Written tokens"), fmt(t.output_tokens)], [tr("c.timeReading", "Time reading"), secs(t.prompt_ms / 1000)], [tr("c.timeWriting", "Time writing"), secs(t.decode_ms / 1000)]])),
    el("section", null, el("h3", null, tr("c.averages", "Averages")),
      facts([[tr("c.decode", "Decode"), speed(mean(t.output_tokens, t.decode_ms)) + " tok/s"], [tr("c.prompt", "Prompt reading"), speed(mean(t.prompt_tokens - t.reused, t.prompt_ms)) + " tok/s"],
        [tr("c.drafts", "Drafts kept"), t.drafts_offered ? pct(t.drafts_accepted / t.drafts_offered) : "–"]]))));
}

function renderAbout() {
  if (S.tab !== "about") return;
  const a = S.about || {}, e = S.metrics?.engine || {}, n = S.notices;
  $("p-about").replaceChildren(el("div", {class: "cards"},
    el("section", null, el("h3", null, "XeWay"), facts([[tr("c.version", "Version"), a.version], [tr("c.release", "Release"), a.release], [tr("c.engine", "Engine"), a.engine ? "XeStrata " + a.engine : e.version],
      [tr("c.built", "Built"), a.built ? new Date(a.built).toLocaleString(StrataI18n.lang, {dateStyle: "medium", timeStyle: "short"}) : null]])),
    el("section", null, el("h3", null, tr("c.model", "Model")), facts([[tr("c.name", "Name"), S.health?.model_label || e.model], [tr("c.api", "Name in the API"), e.model], [tr("c.context", "Context"), fmt(e.max_context)], [tr("c.kv", "K/V cache"), e.kv],
      [tr("c.slots", "Slots"), fmt(S.metrics?.live?.parallel || 1)], [tr("c.pictures", "Reads pictures"), e.images ? tr("c.yes", "Yes") : tr("c.no", "No")], [tr("c.address", "API address"), location.origin + "/v1"]])),
    el("section", null, el("h3", null, tr("c.change", "Change something")), el("p", {class: "soft"}, tr("c.changeText", "This page only shows. Models, settings and benchmarks are in the terminal UI: run xeway on this computer.")))),
    n && n.length ? el("section", {style: {marginTop: "28px"}}, el("h3", null, tr("c.licenses", "Software in this release")),
      el("div", {style: {marginTop: "10px"}}, table([[tr("c.name", "Name"), 1], [tr("c.license", "License"), 1]], n.map((x) => el("tr", null, cell(x.name, "l"), cell(x.license || "–", "l")))))) : "");
}

// ---------------------------------------------------------------- the log
async function pollLog() {
  const r = await get("api/log" + (S.logAt == null ? "" : "?after=" + S.logAt)), box = $("log");
  const fresh = S.logAt != null && r.next < S.logAt;       // a new start: the engine's log begins again
  if (S.logAt == null || fresh || r.skipped) { box.replaceChildren(); S.logBad = 0; S.logTail = []; }
  S.logAt = r.next;
  if (!r.lines.length) return;
  const end = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  box.append(...r.lines.map((x) => el("div", {class: x.level === "info" ? null : x.level}, x.text)));
  while (box.childElementCount > LOG_KEEP) box.firstChild.remove();
  if (end) box.scrollTop = box.scrollHeight;
  S.logBad += r.lines.filter((x) => x.level === "error").length;
  text("n-log", S.logBad ? tr("c.nErrors", {one: "{n} error", other: "{n} errors"}, {n: S.logBad}) : "");
  $("n-log").className = S.logBad ? "bad" : "";
  S.logTail = [...S.logTail, ...r.lines].slice(-6);
  text("tail", r.lines[r.lines.length - 1].text);
}

// ---------------------------------------------------------------- the page
function problem(msg) { $("problem").hidden = !msg; text("problem", msg); }
function tip(e, msg) {
  const t = $("tip");
  t.hidden = !e;
  if (!e) return;
  t.textContent = msg;
  const r = t.getBoundingClientRect();
  t.style.left = Math.max(8, Math.min(innerWidth - r.width - 8, e.clientX + 14)) + "px";
  t.style.top = (e.clientY + r.height + 24 > innerHeight ? e.clientY - r.height - 12 : e.clientY + 16) + "px";
}
document.addEventListener("mouseover", (e) => {
  const n = e.target.closest?.("[data-tip]");
  if (n) tip(e, n.dataset.tip); else if (!e.target.closest?.(".chart")) tip(null);
});

function renderAll() {
  if (S.metrics) { renderHero(); renderPanes(); }
  renderBoard();
}
function renderPanes() { renderOverview(); renderRequests(); renderChats(); renderHardware(); renderTotals(); renderAbout(); }
function show(tab, keep) {
  S.tab = TABS.includes(tab) ? tab : "overview";
  for (const t of TABS) {
    const on = t === S.tab, b = $("t-" + t);
    b.setAttribute("aria-selected", String(on)); b.tabIndex = on ? 0 : -1; $("p-" + t).hidden = !on;
  }
  if (!keep) history.replaceState(null, "", "#" + S.tab);
  if (S.tab === "log") $("log").scrollTop = $("log").scrollHeight;
  if (S.tab === "about" && !S.notices) get("v1/licenses/software").then((n) => { S.notices = notices(n); renderAbout(); }).catch(() => {});
  renderPanes();
  for (const j of [requestsJob, xpuJob]) j.run();
}
// the software list, whatever the server groups it in: every entry with a name
function notices(n) {
  const out = [];
  (function walk(v) { if (Array.isArray(v)) v.forEach(walk); else if (v && typeof v === "object") { if (typeof v.name === "string") out.push({name: v.name, license: v.license || v.spdx || ""}); else Object.values(v).forEach(walk); } })(n);
  return out;
}
const fromHash = () => { const h = location.hash.slice(1); return OLD[h] || h; };

const metricsJob = every(1000, async () => {
  try {
    S.metrics = await get("metrics");
    $("lock").hidden = true;
  } catch (e) {
    if (e.message !== "locked") { problem(tr("c.gone", "The server does not answer. This page tries again every second.")); $("dot").dataset.state = "bad"; text("state", ""); }
    throw e;
  }
  renderHero(); renderFlow(); renderPanes();
});
const requestsJob = every(2000, async () => {
  if (S.tab !== "requests" && S.tab !== "overview") return;
  try { S.requests = (await get("api/requests")).requests.filter((r) => r.kind !== "image"); } catch (e) { S.requests = null; }
  renderOverview(); renderRequests();
});
const xpuJob = every(2000, async () => { S.xpu = await get("api/xpu"); renderBoard(); renderHardware(); });
every(2000, pollLog);
every(1000, async () => {
  const before = S.experts;
  document.querySelectorAll(".expert-group.in-use").forEach((n) => n.classList.remove("in-use"));
  S.experts = await get("api/experts");
  S.expertFlashes = expertUsageDeltas(before, S.experts);
  advanceExpertActivity(S.experts);
  try { renderBoard(true); } finally { S.expertFlashes = new Map(); }
});
every(30000, async () => {
  S.health = await get("health"); S.about = await get("api/xeway");
  text("model", S.health.model_label || S.health.model);
  document.title = `${S.health.model_label || S.health.model} · XeWay`;
});
// behind the router: the running models, and which one this page looks at (a cookie; the API goes by a request's model)
every(10000, async () => {
  let models = [];
  try { const r = await fetch("api/router", {cache: "no-store"}); if (r.ok) models = (await r.json()).models || []; } catch (e) { /* no router */ }
  const pick = $("models");
  pick.hidden = models.length < 2; $("model").hidden = !pick.hidden;
  const key = JSON.stringify(models);
  if (key === pick.dataset.key) return;
  pick.dataset.key = key;
  pick.replaceChildren(...models.map((m) => { const o = el("option", {value: m.id}, m.label || m.id); o.selected = m.current; return o; }));
});
$("models").addEventListener("change", (e) => {
  document.cookie = `xeway_model=${encodeURIComponent(e.target.value)}; path=/; max-age=31536000; samesite=lax`;
  location.reload();
});

$("theme").addEventListener("click", () => {
  const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = t; store.set("theme", t);
});
document.documentElement.dataset.theme = store.get("theme") || "dark";
$("lock").addEventListener("submit", (e) => { e.preventDefault(); store.set("apikey", $("key").value.trim()); jobs.forEach((j) => j.run(true)); });
$("rq-close").addEventListener("click", () => $("request").close());
document.querySelector(".tabs").addEventListener("click", (e) => { const b = e.target.closest("[role=tab]"); if (b) show(b.id.slice(2)); });
document.querySelector(".tabs").addEventListener("keydown", (e) => {
  const step = {ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1}[e.key];
  if (!step) return;
  e.preventDefault();
  show(TABS[(TABS.indexOf(S.tab) + step + TABS.length) % TABS.length]); $("t-" + S.tab).focus();
});
// a tile opens its section
$("p-overview").addEventListener("click", (e) => { const b = e.target.closest("[data-tab]"); if (b) { show(b.dataset.tab); $("t-" + S.tab).focus({preventScroll: true}); } });
// 1 to 7: a number opens a section, as in the terminal UI
document.addEventListener("keydown", (e) => {
  const t = TABS[Number(e.key) - 1];
  if (t && !e.ctrlKey && !e.metaKey && !e.altKey && !$("request").open && !e.target.closest?.("input, select, textarea")) show(t);
});
addEventListener("hashchange", () => show(fromHash(), true));
document.addEventListener("visibilitychange", () => { if (!document.hidden) jobs.forEach((j) => j.run(true)); });

const lang = $("lang");
lang.append(...StrataI18n.LANGUAGES.map(([code, name]) => el("option", {value: code}, name)));
lang.addEventListener("change", async () => { store.set("lang", lang.value); await StrataI18n.setLanguage(lang.value); renderAll(); });
(async () => {
  const want = StrataI18n.choose(new URLSearchParams(location.search).get("lang"), store.get("lang"), navigator.languages);
  lang.value = await StrataI18n.setLanguage(want);
  show(fromHash(), !location.hash);
  setInterval(() => jobs.forEach((j) => j.run()), 250);
})();
