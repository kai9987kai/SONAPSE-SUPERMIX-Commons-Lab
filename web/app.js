"use strict";
const $ = (id) => document.getElementById(id);
const esc = (x) =>
  String(x).replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const { assert, enc, sha } = Runtime,
  D = ["oer", "pep", "pdr"],
  names = ["OER Commons", "Python PEPs", "Public Domain Review"];
const arms = {
  A: "Proportional",
  B: "Equal",
  C: "Adaptive",
  D: "Equal + uniform",
  E: "Equal + priority",
  F: "Adaptive + uniform",
  G: "Adaptive + priority",
  H: "Shifted feedback",
};
const labels = { smoke: "Fixture", pilot: "Pilot", confirm: "Confirmation" };
const tabs = [
  "Compare",
  "Lesson replay",
  "Branch diagnostic",
  "Model bench",
  "Library",
  "Evidence",
  "Live training",
];
const assets = JSON.parse($("assets").textContent);
const finite = Number.isFinite,
  int = Number.isInteger,
  hash = (s) => typeof s === "string" && /^[0-9a-f]{64}$/.test(s);
const num = (x, n = 4) => (finite(x) ? x.toFixed(n) : "—");
const signed = (x, n = 4) => (finite(x) ? (x > 0 ? "+" : "") + num(x, n) : "—");
const count = (x) => (finite(x) ? x.toLocaleString("en-US") : "—");
const pct = (x) => num(100 * x, 1) + "%";
const tone = (x) => (x > 0 ? "good" : x < 0 ? "bad" : "neutral");
const choice = (value, title, active) =>
  `<option value="${esc(value)}" ${String(value) === String(active) ? "selected" : ""}>${esc(title)}</option>`;
const line = (s, t) => `<div class="stat"><strong>${esc(s)}</strong><small>${esc(t)}</small></div>`;
const group = (items) => `<div class="kpis">${items.map((pair) => line(...pair)).join("")}</div>`;
const intro = (label, title, body) =>
  `<div class="intro"><div class="eyebrow">${esc(label)}</div><h1>${esc(title)}</h1><p>${esc(body)}</p></div>`;
const table = (headers, rows) =>
  `<div class="scroll" tabindex="0" role="region" aria-label="${esc(headers[0])} table"><table class="${headers.length >= 4 ? "wide" : "compact"}"><thead><tr>${headers.map((s) => `<th scope="col">${esc(s)}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((c, i) => `<td data-col="${esc(headers[i])}">${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const armPicker = (id, current) =>
  `<select id="${id}">${Object.entries(arms)
    .map(([a, label]) => choice(a, a + " · " + label, current))
    .join("")}</select>`;
const seedPicker = (all = false) =>
  `<select id="seed">${all ? choice(0, "All seeds", seed) : ""}${data.seeds.map((s) => choice(s, s, seed)).join("")}</select>`;
function announce(message = "", ok = false) {
  $("notice").textContent = message;
  $("notice").hidden = !message;
  $("notice").className = ok ? "ok" : "";
}
function guard(fn) {
  return async (event) => {
    try {
      await fn(event);
    } catch (e) {
      announce(e.message || "Cannot open this file.");
    }
  };
}
function bind(id, fn, event = "click") {
  if ($(id)) $(id).addEventListener(event, guard(fn));
}
function download(name, content, mime = "application/json") {
  const url = URL.createObjectURL(new Blob([content], { type: mime })),
    a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
function csvCell(value) {
  let s = String(value ?? "");
  if (typeof value === "string" && /^[\s\u0000]*[=+@\-\t\r]/.test(s)) s = "'" + s;
  return '"' + s.replaceAll('"', '""') + '"';
}
function csv(rows) {
  return rows.map((r) => r.map(csvCell).join(",")).join("\r\n") + "\r\n";
}
function bounded(file, mb) {
  assert(
    file && file.size > 0 && file.size <= mb * 1048576,
    "File must be non-empty and at most " + mb + " MiB.",
  );
  return file;
}
function vector(x) {
  return Array.isArray(x) && x.length === 3 && x.every(finite);
}
const close = (x, y) =>
  finite(x) && finite(y) && Math.abs(x - y) <= 1e-9 * Math.max(1, Math.abs(y));
const same3 = (x, y) => vector(x) && vector(y) && x.every((v, i) => close(v, y[i]));
function validateScore(s, n) {
  const valid = (m, total) =>
    m &&
    m.bytes === total &&
    int(m.correct) &&
    m.correct >= 0 &&
    m.correct <= total &&
    m.nll >= 0 &&
    close(m.accuracy, m.correct / total) &&
    close(m.bpb, m.nll / Math.LN2 / total) &&
    close(m.perplexity, 2 ** m.bpb);
  assert(
    s &&
      D.every((d) => valid(s.domains?.[d], n)) &&
      valid(s.pooled, 3 * n) &&
      close(
        s.pooled.nll,
        D.reduce((sum, d) => sum + s.domains[d].nll, 0),
      ) &&
      s.pooled.correct === D.reduce((sum, d) => sum + s.domains[d].correct, 0) &&
      close(s.macro, mean(D.map((d) => s.domains[d].bpb))) &&
      close(s.macro_perplexity, 2 ** s.macro),
    "Inconsistent score counters.",
  );
}

function checkLessons(r, sizes) {
  const M = D.map(() => [0, 0, 0]),
    counts = [0, 0, 0],
    fresh = [0, 0, 0],
    draws = [0, 0, 0];
  const mix = () => {
    const u = M.map((row) => mean(row) + Math.min(0, ...row) / 2);
    const weights = u.map((x) => Math.exp((x - Math.max(...u)) / 0.02));
    return weights.map((x) => 1 / 15 + (0.8 * x) / weights.reduce((a, b) => a + b, 0));
  };
  let prev = r.trace[0].before;
  for (const [j, e] of r.trace.entries()) {
    const i = e.source,
      row = (i + Number(r.arm === "H")) % 3;
    const p =
      j < 3
        ? D.map((_, k) => Number(i === k))
        : r.arm === "A"
          ? sizes.map((x) => x / sizes.reduce((a, b) => a + b, 0))
          : "BDE".includes(r.arm)
            ? [1 / 3, 1 / 3, 1 / 3]
            : mix();
    const raw = prev.map((v, k) => v - e.probe[k]);
    const clipped = raw.map((x) => Math.min(0.1, Math.max(-0.1, x)));
    counts[row]++;
    draws[i]++;
    fresh[i] += 64 - e.replayed.length;
    M[row] = M[row].map((x, k) => x * 0.75 + clipped[k] * 0.25);
    assert(
      e.row === row &&
        e.forced === j < 3 &&
        (j >= 3 || draws[i] === 1) &&
        same3(e.p, p) &&
        same3(e.before, prev) &&
        same3(e.raw, raw) &&
        same3(e.clipped, clipped) &&
        same3(e.counts, counts) &&
        same3(e.adaptive_p, mix()) &&
        M.every((v, k) => same3(v, e.matrix[k])) &&
        e.queue.cursor === 1 + ((fresh[i] - 1) % sizes[i]) &&
        e.queue.epoch === Math.floor((fresh[i] - 1) / sizes[i]) &&
        e.replayed.every(
          (q) =>
            q.id >= 0 &&
            q.id < sizes[i] &&
            q.rank >= 1 &&
            q.rank <= 256 &&
            q.age > 0 &&
            q.loss >= 0,
        ) &&
        e.train >= 0 &&
        e.probe.every((x) => x >= 0),
      "Lesson disagrees with feedback, probabilities or queue counts.",
    );
    prev = e.probe;
  }
  const unique = 128 * fresh.reduce((n, x, i) => n + Math.min(x, sizes[i]), 0);
  const c = r.coverage;
  assert(
    c.unique === unique &&
      c.replay === r.bytes - 128 * fresh.reduce((a, b) => a + b, 0) &&
      c.queue_repeats === c.repeated - c.replay &&
      same3(
        c.shares,
        draws.map((x) => x / r.trace.length),
      ) &&
      same3(
        c.source_bytes,
        draws.map((x) => x * 8192),
      ) &&
      same3(
        c.cycles,
        fresh.map((x, i) => Math.floor(x / sizes[i])),
      ),
    "Mismatched training exposure.",
  );
}

function checkPrimary(b) {
  const runs = b.seeds.map((s) =>
    ["B", "C"].map((a) => b.runs.find((r) => r.arm === a && r.seed === s)),
  );
  const gains = runs.map(([u, v]) => u.score.macro - v.score.macro);
  const harms = D.map((d) =>
    mean(runs.map(([u, v]) => v.score.domains[d].bpb - u.score.domains[d].bpb)),
  );
  const ratios = runs.map(([u, v]) => v.wall / u.wall).sort((x, y) => x - y);
  const ratio = ratios[Math.floor(ratios.length / 2)];
  const pos = gains.filter((x) => x > 0).length,
    neg = gains.filter((x) => x < 0).length;
  let tail = 0;
  for (let v = 0; v < 1 << (pos + neg); v++) {
    const k = v.toString(2).split("1").length - 1;
    if (Math.abs(2 * k - pos - neg) >= Math.abs(pos - neg)) tail++;
  }
  const study = b.analysis,
    stats = study.primary;
  assert(
    study.status === (b.sealed ? "sealed" : "development") &&
      Array.isArray(stats?.gains) &&
      stats.gains.length === gains.length &&
      gains.every((v, i) => close(stats.gains[i], v)) &&
      close(stats.mean, mean(gains)) &&
      close(study.time_ratio, ratio) &&
      stats.wins === pos &&
      stats.losses === neg &&
      stats.ties === gains.length - pos - neg &&
      close(stats.sign_p, tail / (1 << (pos + neg))) &&
      harms.every((x, i) => close(study.domain_harm[D[i]], x)),
    "Summary disagrees with paired measurements.",
  );
  if (!b.sealed) return;
  const criteria = {
    min_gain: mean(gains) >= 0.02,
    min_wins: pos >= 4,
    max_harm: Math.max(...harms) <= 0.03,
    max_time: ratio <= 1.15,
  };
  const missed = Object.keys(criteria).filter((k) => !criteria[k]);
  assert(
    Object.entries(criteria).every(([k, v]) => study.criteria?.[k] === v) &&
      JSON.stringify(missed) === JSON.stringify(study.failed) &&
      study.verdict ===
        (!missed.length
          ? "promising on this budget"
          : mean(gains) < 0
            ? "adverse mean effect"
            : "inconclusive"),
    "Verdict disagrees with paired measurements.",
  );
}
async function validate(receipt) {
  assert(
    receipt.schema === "commons.receipt/1" &&
      typeof receipt.payload === "string" &&
      (await sha(enc.encode(receipt.payload))) === receipt.sha256,
    "Invalid run receipt or checksum.",
  );
  const b = JSON.parse(receipt.payload),
    p = b.profile;
  const seeds = { smoke: [7], pilot: [19], confirm: [101, 211, 307, 401, 503] }[p];
  const blocks = { smoke: 4, pilot: 64, confirm: 128 }[p];
  assert(
    b.schema === "commons.run/1" &&
      Array.isArray(seeds) &&
      JSON.stringify(b.seeds) === JSON.stringify(seeds) &&
      b.namespace === (p === "smoke" ? "fixture" : "real") &&
      [b.identity, b.split, b.panels, b.code, b.data_id, ...D.map((d) => b.hashes[d])].every(
        hash,
      ) &&
      typeof b.complete === "boolean" &&
      typeof b.sealed === "boolean" &&
      b.plan.runs === seeds.length * 8 &&
      b.plan.bytes_per_run === blocks * 8192 &&
      b.settings.primary === "B-C" &&
      b.settings.rule.min_gain === 0.02 &&
      b.settings.rule.min_wins === 4 &&
      b.settings.rule.max_harm === 0.03 &&
      b.settings.rule.max_time === 1.15 &&
      (!b.sealed || (p === "confirm" && b.complete)),
    "Unrecognized study or decision rule.",
  );
  assert(
    Array.isArray(b.runs) &&
      b.runs.length <= b.plan.runs &&
      (!b.complete || b.runs.length === b.plan.runs) &&
      Array.isArray(b.commands) &&
      Array.isArray(b.errors) &&
      Array.isArray(b.models) &&
      b.models.length <= 16,
    "Incomplete receipt.",
  );
  if (b.limits)
    assert(
      finite(b.limits.minutes) &&
        b.limits.minutes > 0 &&
        b.limits.minutes <= 1440 &&
        finite(b.limits.working_mib) &&
        b.limits.working_mib > 0,
      "Invalid resource limits.",
    );
  const sizes = D.map((d) => b.counts?.train?.[d]?.valid / 128);
  const seedStarts = new Map();
  assert(
    sizes.every((n) => int(n) && n >= 64) &&
      b.plan.updates_per_run === blocks * 8 &&
      b.plan.predicted_bytes === blocks * 8192 * b.plan.runs &&
      b.plan.probe_bytes === (blocks + 1) * 3072 * b.plan.runs &&
      (!b.complete || b.failed === null) &&
      typeof b.warning === "string" &&
      b.commands.every((c) => typeof c === "string") &&
      D.every((d) => b.exclusions?.[d] && typeof b.exclusions[d] === "object"),
    "Invalid study plan or training pools.",
  );
  const seen = new Set();
  for (const r of b.runs) {
    const k = r.arm + r.seed;
    assert(
      Object.keys(arms).includes(r.arm) &&
        seeds.includes(r.seed) &&
        !seen.has(k) &&
        r.bytes === blocks * 8192 &&
        r.blocks === blocks &&
        r.updates === blocks * 8 &&
        r.probe_bytes === (blocks + 1) * 3072 &&
        finite(r.cpu) &&
        r.cpu >= 0 &&
        finite(r.peak) &&
        r.peak > 0 &&
        close(r.throughput, r.bytes / r.wall) &&
        hash(r.initial_optimizer) &&
        Array.isArray(r.trace) &&
        r.trace.length === blocks &&
        r.wall > 0 &&
        finite(r.wall) &&
        hash(r.tensor) &&
        hash(r.checkpoint) &&
        hash(r.initial) &&
        hash(r.events) &&
        r.coverage.unique + r.coverage.repeated === r.bytes &&
        vector(r.coverage.shares) &&
        r.coverage.fallbacks === 0,
      "Invalid or duplicate arm.",
    );
    seen.add(k);
    const init = JSON.stringify([
      r.initial,
      r.initial_optimizer,
      r.trace[0].before,
      r.trace.slice(0, 3).map((e) => e.source),
    ]);
    assert(
      !seedStarts.has(r.seed) || seedStarts.get(r.seed) === init,
      "Unmatched initialization or warm-up.",
    );
    seedStarts.set(r.seed, init);
    if (p !== "confirm" || b.sealed)
      validateScore(r.score, { smoke: 2048, pilot: 32768, confirm: 65536 }[p]);
    else assert(!r.score, "Sealed result without evaluation.");
    for (const [j, e] of r.trace.entries()) {
      assert(
        e.block === j + 1 &&
          e.bytes === 8192 * (j + 1) &&
          int(e.position) &&
          e.position === Math.max(0, j - 3) &&
          int(e.row) &&
          e.row >= 0 &&
          e.row < 3 &&
          int(e.source) &&
          e.source >= 0 &&
          e.source <= 2 &&
          [e.p, e.probe, e.before, e.raw, e.clipped, e.counts].every(vector) &&
          e.p.every((v) => v >= 0 && v <= 1) &&
          Math.abs(e.p.reduce((x, y) => x + y) - 1) < 1e-8 &&
          e.matrix.length === 3 &&
          e.matrix.every(vector) &&
          Array.isArray(e.replayed) &&
          e.replayed.length === (j >= 3 && "DEFG".includes(r.arm) ? 8 : 0) &&
          e.replayed.every((z) => int(z.id) && int(z.rank) && finite(z.loss) && int(z.age)) &&
          int(e.queue.cursor) &&
          int(e.queue.epoch) &&
          finite(e.train),
        "Invalid recorded lesson.",
      );
    }
    checkLessons(r, sizes);
  }
  assert(!b.analysis.verdict || b.sealed, "Only sealed confirmation can carry a verdict.");
  if (b.complete && (p !== "confirm" || b.sealed)) checkPrimary(b);
  else
    assert(
      !b.analysis.primary && b.analysis.status === "Awaiting evaluation",
      "Scoring is pending.",
    );
  const keys = new Set();
  for (const model of b.models) {
    const tag = model.model + "/" + model.format;
    assert(
      hash(model.origin) &&
        hash(model.sha256) &&
        Runtime.formats.includes(model.format) &&
        int(model.bytes) &&
        model.bytes > 0 &&
        model.bytes <= 8388608 &&
        finite(model.ms) &&
        finite(model.delta) &&
        !keys.has(tag) &&
        b.runs.some((r) => r.arm + "-" + r.seed === model.model && r.tensor === model.origin),
      "Model is not bound to the reported final state.",
    );
    keys.add(tag);
  }
  if (b.branch) {
    const g = b.branch;
    assert(
      p === "pilot" &&
        D.includes(g.best) &&
        D.includes(g.chosen) &&
        vector(g.p) &&
        finite(g.excess) &&
        finite(g.branch_cost.wall),
      "Bad branch diagnostic.",
    );
    [g.before, ...D.map((d) => g.outcomes[d])].forEach((s) => validateScore(s, 32768));
    const e = b.runs.find((r) => r.arm === "C" && r.seed === 19)?.trace[32];
    assert(
      g.arm === "C" &&
        g.seed === 19 &&
        g.after_block === 32 &&
        e &&
        g.chosen === D[e.source] &&
        same3(g.p, e.p) &&
        g.outcomes[g.best].macro === Math.min(...D.map((d) => g.outcomes[d].macro)) &&
        close(g.excess, g.outcomes[g.chosen].macro - g.outcomes[g.best].macro) &&
        D.every((d) => finite(g.per_branch?.[d]?.wall)) &&
        typeof g.isolation?.exact === "boolean",
      "Branches disagree with the saved decision.",
    );
  }
  return b;
}
let data,
  selected = 0,
  view = 0,
  seed = 0,
  arm = "C",
  base = "B",
  metric = "macro",
  block = 1,
  interval = null;
let library = null,
  models = {},
  active = "int8",
  gen = 0,
  comparison = "",
  brief = null,
  prompt = "Fold the paper and";
let importToken = 0;
const runs = [],
  receipts = [];
function mean(values) {
  return values.length ? values.reduce((t, x) => t + x, 0) / values.length : null;
}
const get = (a, s) => data.runs.find((r) => r.arm === a && r.seed === s);
function halt() {
  clearInterval(interval);
  interval = null;
  gen++;
}
function navigation() {
  $("nav").innerHTML = [0, 6, 1, 2, 3, 4, 5]
    .map((i) =>
      i === 2 && !data.branch
        ? ""
        : `<button data-i="${i}" ${view === i ? 'aria-current="page"' : ""}>${tabs[i]}</button>`,
    )
    .join("");
  for (const b of $("nav").children)
    b.onclick = () => {
      view = +b.dataset.i;
      try {
        history.replaceState(null, "", view === 6 ? "#live" : "#" + data.profile);
      } catch {}
      render();
      $("main").focus();
    };
}
function render() {
  halt();
  announce();
  navigation();
  if (view === 1 && !seed) seed = data.seeds[0];
  $("studyToolbar").hidden = view === 6;
  $("liveToolbar").hidden = view !== 6;
  $("modeFooter").textContent =
    view === 6
      ? "Training on this device · controller probes only"
      : "Offline · recorded runs · CPU reference";
  [compare, replay, branch, bench, libraryView, evidence, Live.mount][view]();
  Live.indicate();
}
async function activate(i) {
  const ticket = ++importToken;
  halt();
  let fresh = {},
    lib = null;
  if (i === 0) {
    for (const [fmt, raw] of Object.entries(assets.models))
      fresh[fmt] = await Runtime.parse(Uint8Array.from(atob(raw), (c) => c.charCodeAt(0)));
    lib = await checkLibrary(assets.library, runs[i]);
  }
  if (ticket !== importToken) return;
  selected = i;
  data = runs[i];
  view = 0;
  seed = 0;
  arm = "C";
  base = "B";
  metric = "macro";
  block = 1;
  models = fresh;
  active = "int8";
  library = lib;
  brief = null;
  comparison = "";
  prompt = "Fold the paper and";
  $("dataset").innerHTML = runs
    .map((d, j) =>
      choice(
        j,
        labels[d.profile] +
          " · " +
          (j >= assets.bundles.length
            ? "import " + j
            : d.seeds.length + " seed" + (d.seeds.length > 1 ? "s" : "")),
        i,
      ),
    )
    .join("");
  $("badge").textContent =
    data.profile === "smoke"
      ? "Fixture · software check"
      : data.sealed
        ? "Sealed · recorded"
        : data.profile === "pilot"
          ? "Pilot · development"
          : "Pending · recorded";
  $("badge").className = data.profile === "smoke" ? "badge" : "badge real";
  render();
}
function metricOf(score) {
  return metric === "macro" ? score.macro : score.domains[metric].bpb;
}
function probeOf(values) {
  return metric === "macro" ? mean(values) : values[D.indexOf(metric)];
}
function chart(a, b, gap = false) {
  const n = a.length - 1,
    w = innerWidth <= 560 ? 365 : 658,
    h = innerWidth <= 560 ? 228 : 213;
  const L = gap ? 54 : 44,
    T = 14,
    R = w - 15,
    B = h - 35;
  const gains = a.map((v, i) => b[i] - v);
  const bound = Math.max(0.02, Math.ceil(50 * Math.max(...gains.map(Math.abs))) / 50);
  const low = gap ? -bound : Math.floor(Math.min(...a, ...b) * 2) / 2,
    high = gap ? bound : Math.max(low + 0.5, Math.ceil(Math.max(...a, ...b) * 2) / 2);
  const x = (i) => L + ((R - L) * i) / n,
    y = (v) => B - ((v - low) * (B - T)) / (high - low);
  const points = (z) => z.map((v, i) => x(i) + "," + y(v)).join(" ");
  const grid = [0, 1, 2, 3, 4]
    .map((i) => {
      const v = low + ((high - low) * i) / 4;
      return `<path d="M${L} ${y(v)}H${R}" stroke="${gap && i === 2 ? "#668078" : "#dbe3df"}"/><text x="${L - 8}" y="${y(v) + 5}" text-anchor="end">${num(v, gap ? 2 : 1)}</text>`;
    })
    .join("");
  const marks = [0, 1, 2, 3, 4]
    .map((j) => {
      const k = (j * n) / 4;
      return `<text x="${x(k)}" y="${B + 24}" text-anchor="${j === 4 ? "end" : j === 0 ? "start" : "middle"}">${k * 8}</text>`;
    })
    .join("");
  const lines = gap
    ? `<polyline points="${points(gains)}" fill="none" stroke="#514ab1" stroke-width="2.6" stroke-linejoin="round"/>`
    : `<polyline points="${points(b)}" fill="none" stroke="#106750" stroke-width="3.7" stroke-linejoin="round"/>
     <polyline points="${points(a)}" fill="none" stroke="#6066c1" stroke-width="2.6" stroke-linejoin="round" stroke-dasharray="6 5"/>`;
  const alt = gap
    ? `Probe gain for ${arm} over ${base} from zero to ${signed(gains.at(-1))} BPB`
    : `Probe BPB by training KiB, from ${num(a[0], 2)} to ${num(a.at(-1), 2)} and ${num(b.at(-1), 2)}`;
  return `<figure><svg id="probePlot" role="img" aria-label="${alt}" data-left="${L}" data-right="${R}" data-top="${T}" data-bottom="${B}" data-low="${low}" data-high="${high}" viewBox="0 0 ${w} ${h}">
  <rect x="${L}" y="${T}" width="${x(3) - L}" height="${B - T}" fill="#f1f5ea"/>${grid}${marks}${lines}
  <path id="probeLine" stroke="#687770" stroke-dasharray="2 4" />
  <circle id="probeB" r="5.5" fill="#106750" opacity="${gap ? 0 : 1}"/>
  <circle id="probeA" r="4" fill="#635fda" stroke="white"/>
  </svg><figcaption>Training KiB · First 24 KiB shaded for warm-up. ${gap ? "Above zero favours " + arm + "." : "Lower BPB is better."}</figcaption></figure>`;
}

function probeControls(a, b, firstSeed) {
  const n = a.length - 1;
  let i = n;
  $("probeBox").innerHTML = `
    <div class="flex"><span class="fine">Controller feedback · BPB</span><button id="gapMode" aria-pressed="false">Show gap</button></div>
    <div id="probeFigure"></div>
    <div class="timeline"><input type="range" min="0" max="${n}" value="${i}" id="probeBlock" aria-label="Inspect probe after block">
    <button id="inspectBlock">Replay seed ${firstSeed} ↗</button></div>
    <output id="probeValue" for="probeBlock"></output>`;
  let gap = false;
  function inspect(value) {
    i = Math.max(0, Math.min(n, Math.round(value)));
    const shape = $("probePlot").dataset;
    const x = +shape.left + ((shape.right - shape.left) * i) / n;
    const y = (v) =>
      shape.bottom - ((v - shape.low) * (shape.bottom - shape.top)) / (shape.high - shape.low);
    $("probeLine").setAttribute("d", "M" + x + " " + shape.top + "V" + shape.bottom);
    $("probeA").setAttribute("cx", x);
    $("probeA").setAttribute("cy", y(gap ? b[i] - a[i] : a[i]));
    $("probeB").setAttribute("cx", x);
    $("probeB").setAttribute("cy", gap ? y(0) : y(b[i]));
    $("probeBlock").value = i;
    $("inspectBlock").disabled = !i;
    const label = `${i ? "Block " + i : "Initial"} · ${arm} ${num(a[i])} · ${base} ${num(b[i])} · Probe gain ${signed(b[i] - a[i])} BPB`;
    $("probeValue").textContent = label;
    $("probeBlock").setAttribute("aria-valuetext", label);
  }
  function draw() {
    $("probeFigure").innerHTML = chart(a, b, gap);
    $("gapMode").setAttribute("aria-pressed", String(gap));
    $("gapMode").textContent = gap ? "Show losses" : "Show gap";
    bind("probePlot", (event) => {
      const svg = $("probePlot"),
        point = new DOMPoint(event.clientX, event.clientY).matrixTransform(
          svg.getScreenCTM().inverse(),
        );
      inspect((n * (point.x - svg.dataset.left)) / (svg.dataset.right - svg.dataset.left));
    });
    inspect(i);
  }
  bind("probeBlock", (e) => inspect(+e.target.value), "input");
  bind("gapMode", () => {
    gap = !gap;
    draw();
  });
  bind("inspectBlock", () => {
    block = i;
    seed = firstSeed;
    view = 1;
    render();
    $("scrub")?.focus();
  });
  draw();
}
function compare() {
  const p = data.profile,
    sealed = data.sealed;
  const seeds = seed ? [seed] : data.seeds,
    valid = seeds.filter((s) => get(arm, s) && get(base, s));
  const pairs = valid.map((s) => [get(arm, s), get(base, s)]);
  const ready = valid.length === seeds.length && pairs.every(([a, b]) => a.score && b.score);
  const avg = (f) => mean(pairs.map(f));
  const gap = ready ? avg(([a, b]) => metricOf(b.score) - metricOf(a.score)) : null;
  const scope = metric === "macro" ? "Macro" : names[D.indexOf(metric)];
  const primary = arm === "C" && base === "B" && metric === "macro" && !seed;
  const split =
    p === "smoke"
      ? "Fixture development"
      : p === "pilot"
        ? "Real development"
        : sealed
          ? "Sealed test"
          : "Awaiting evaluation";
  const answer = !ready
    ? "Awaiting evaluation"
    : gap === 0
      ? "Same score at this budget"
      : gap > 0
        ? arm + " had lower loss than " + base
        : arm + " had higher loss than " + base;
  const values = (i) =>
    Array.from({ length: pairs[0][i].trace.length + 1 }, (_, k) =>
      avg((t) => probeOf(k ? t[i].trace[k - 1].probe : t[i].trace[0].before)),
    );
  const a = pairs.length ? values(0) : [],
    b = pairs.length ? values(1) : [];
  const controls = `<div class="row inline"><label>Candidate ${armPicker("arm", arm)}</label><label>Baseline ${armPicker("base", base)}</label>
  <label>Measure <select id="metric">${["macro", ...D].map((k, i) => choice(k, i ? names[i - 1] : "Macro BPB", metric)).join("")}</select></label>
  <label>Seed ${seedPicker(true)}</label></div>`;
  const rows = seeds.map((s) => {
    const u = get(arm, s),
      v = get(base, s);
    if (!u?.score || !v?.score) return [s, "Awaiting evaluation", "—", "—", "—", "—", "—"];
    return [
      s,
      num(metricOf(u.score)),
      num(metricOf(v.score)),
      signed(metricOf(v.score) - metricOf(u.score)),
      pct(u.score.pooled.accuracy),
      num(u.score.pooled.perplexity, 2),
      num(u.wall / v.wall, 2) + "×",
    ];
  });
  $("main").innerHTML =
    intro(
      split + " · " + seeds.length + " paired seed" + (seeds.length === 1 ? "" : "s"),
      arm === "C" && base === "B"
        ? "Did adaptation help at the same budget?"
        : "How did " + arm + " compare with " + base + "?",
      count(data.plan.bytes_per_run) + " predicted bytes per arm and seed. " + data.warning,
    ) +
    `<div class="grid compare">
  <section class="hero"><div class="flex"><span class="label">${esc(scope)} gain</span><span class="tag">${base} − ${arm}</span></div>
    <div class="stack"><div class="number ${ready && gap < 0 ? "negative" : ""}">${ready ? signed(gap) : "—"} <small>BPB</small></div><h2>${primary && sealed && gap < 0 ? "Equal sampling did better" : esc(answer)}</h2>
    <p>${primary && sealed ? "Adaptive C won " + data.analysis.primary.wins + " of 5 pairs against equal sampling B. " + esc(data.analysis.verdict[0].toUpperCase() + data.analysis.verdict.slice(1)) + "." : ready && gap === 0 ? (p === "smoke" ? "Both arms followed the same four lessons at this seed." : "The mean final scores are equal.") : "Positive means fewer bits per byte for " + arm + "."}</p></div>
    <div class="rule flex"><div><span class="label">${arm} · Candidate</span><strong>${ready ? num(avg((t) => metricOf(t[0].score))) : "—"}</strong></div><div><span class="label">${base} · Baseline</span><strong>${ready ? num(avg((t) => metricOf(t[1].score))) : "—"}</strong></div></div>
  </section>
  <section class="panel"><div class="flex"><h2>${esc(scope)} probes</h2><div class="legend"><span><i class="swatch other"></i>${arm} ${num(a.at(-1), 3)}</span><span><i class="swatch"></i>${base} ${num(b.at(-1), 3)}</span></div></div>
  <div id="probeBox"><p>Awaiting paired traces</p></div></section>
  </div>
  <section class="panel stack section"><div class="flex"><h2>Paired results</h2><button id="csv">Export CSV ↓</button></div>${controls}
  ${table(["Seed", arm + " · BPB", base + " · BPB", "Gain · BPB", arm + " · top 1", arm + " · byte PPL", "Time " + arm + "/" + base], rows)}
  <p class="fine">${split} · ${esc(scope)} loss at the final update. Accuracy and byte perplexity are pooled across domains. ${primary ? "" : "Exploratory view."}</p></section>
  ${sealed ? criteria() : ""}
  <section class="panel stack section"><h2>Coverage & cost</h2>${table(
    [
      "Run",
      "Unique bytes",
      "Queue repeats",
      "Replay bytes",
      "OER / PEP / PDR",
      "Probe bytes",
      "Elapsed",
      "CPU",
      "Peak RAM",
      "Bytes/s",
    ],
    pairs
      .flat()
      .map((r) => [
        r.arm + " · " + r.seed,
        count(r.coverage.unique),
        count(r.coverage.queue_repeats),
        count(r.coverage.replay),
        r.coverage.shares.map(pct).join(" / "),
        count(r.probe_bytes),
        num(r.wall, 1) + " s",
        num(r.cpu, 1) + " s",
        num(r.peak / 1048576, 0) + " MiB",
        count(Math.round(r.throughput)),
      ]),
  )}</section>`;
  if (a.length) probeControls(a, b, valid[0]);
  bind(
    "arm",
    (e) => {
      arm = e.target.value;
      if (arm === base) base = arm === "B" ? "C" : "B";
      compare();
    },
    "change",
  );
  bind(
    "base",
    (e) => {
      base = e.target.value;
      if (arm === base) arm = base === "C" ? "B" : "C";
      compare();
    },
    "change",
  );
  bind(
    "metric",
    (e) => {
      metric = e.target.value;
      compare();
    },
    "change",
  );
  bind(
    "seed",
    (e) => {
      seed = +e.target.value;
      compare();
    },
    "change",
  );
  bind("csv", () =>
    download(
      "paired.csv",
      csv([
        [
          "Seed",
          arm + " BPB",
          base + " BPB",
          "Gain BPB",
          arm + " pooled top-1",
          arm + " pooled PPL",
          "Time ratio",
        ],
        ...rows,
      ]),
      "text/csv",
    ),
  );
}
function criteria() {
  const a = data.analysis;
  const items = [
    ["Mean gain", signed(a.primary.mean) + " BPB", "≥ 0.020", "min_gain"],
    ["C wins", a.primary.wins + " / 5", "≥ 4", "min_wins"],
    [
      "Largest domain worsening",
      signed(Math.max(...D.map((d) => a.domain_harm[d]))) + " BPB",
      "≤ 0.030",
      "max_harm",
    ],
    ["Median C/B elapsed", num(a.time_ratio, 3) + "×", "≤ 1.15", "max_time"],
  ];
  const detail = D.map((d, i) => {
    const scores = (arm) => data.seeds.map((s) => get(arm, s).score.domains[d].bpb);
    const c = scores("C"),
      b = scores("B");
    return [
      names[i],
      num(mean(c)),
      num(mean(b)),
      signed(mean(b) - mean(c)),
      c.filter((v, j) => v < b[j]).length + " / 5",
    ];
  });
  return `<div class="grid section criteria"><section class="panel stack"><div class="flex"><h2>Frozen verdict · C vs B</h2><strong>${esc(a.verdict)}</strong></div>
  ${table(
    ["All five seeds", "Measured", "Threshold", "Check"],
    items.map(([title, x, t, k]) => [title, x, t, a.criteria[k] ? "Met" : "Missed"]),
  )}
  <p>Two-sided paired sign test p = ${num(a.primary.sign_p)}. Five pairs share one data split.</p></section>
  <section class="panel stack"><h2>Sealed results by domain</h2>
  ${table(["All five seeds", "C BPB", "B BPB", "B − C", "C wins"], detail)}
  <p>Positive B − C means fewer bits for the adaptive model. The domain limit checks the largest increase in C’s loss.</p></section></div>`;
}
function replay() {
  const r = get(arm, seed),
    other = get(base, seed);
  const n = r?.trace.length || 1;
  block = Math.min(block, n);
  const mixed = r?.trace.find((e) => Math.max(...e.raw) > 0 && Math.min(...e.raw) < 0);
  $("main").innerHTML =
    intro(
      "Recorded playback · no live training",
      "Lesson replay",
      "A block contains eight updates. Probability is shown before the draw. Positive changes mean improved predictions.",
    ) +
    `<section class="panel stack"><div class="flex inline"><div class="row"><label>Arm ${armPicker("arm", arm)}</label><label>Baseline ${armPicker("base", base)}</label><label>Seed ${seedPicker()}</label></div>
    ${mixed ? `<button id="mixed">Mixed changes · block ${mixed.block} ↗</button>` : "<small>No mixed changes recorded</small>"}</div>
    ${
      r
        ? `<div class="timeline"><button id="prev" aria-label="Previous block">←</button><button id="play" class="primary">Play</button>
    <button id="next" aria-label="Next block">→</button><input id="scrub" aria-label="Training block" type="range" min="1" max="${n}" value="${block}"><strong id="position"></strong></div>`
        : "Awaiting evaluation"
    }</section><div id="lesson"></div>`;
  bind(
    "arm",
    (e) => {
      halt();
      arm = e.target.value;
      if (arm === base) base = arm === "B" ? "C" : "B";
      replay();
    },
    "change",
  );
  bind(
    "base",
    (e) => {
      halt();
      base = e.target.value;
      if (arm === base) arm = base === "C" ? "B" : "C";
      replay();
    },
    "change",
  );
  bind(
    "seed",
    (e) => {
      halt();
      seed = +e.target.value;
      replay();
    },
    "change",
  );
  if (!r) return;
  const pause = () => {
    clearInterval(interval);
    interval = null;
    $("play").textContent = "Play";
  };
  function show(value) {
    block = Math.max(1, Math.min(n, value));
    $("scrub").value = block;
    $("position").textContent = block + " / " + n;
    const e = r.trace[block - 1],
      f = other?.trace[block - 1];
    $("lesson").innerHTML = `<div class="grid section">
    <section class="panel stack"><div class="flex"><h2>${names[e.source]} selected</h2><span class="tag">${e.forced ? "Forced warm-up" : "Draw " + (e.position + 1)}</span></div>
    ${names.map((s, i) => `<div><div class="flex"><span>${s}${i === e.source ? " · chosen" : ""}</span><b>${pct(e.p[i])}</b></div><div class="progress ${i === e.source ? "active" : ""}"><span style="width:${e.p[i] * 100}%"></span></div></div>`).join("")}
    ${group([
      [count(e.bytes), "Training bytes"],
      [e.queue.epoch + " · " + e.queue.cursor, "Epoch · cursor"],
      [e.replayed.length + " / 64", "Replay windows"],
    ])}</section>
    <section class="panel stack"><h2>Probe changes · BPB</h2>
    ${table(
      ["Probe", "Before", "After", "Gain", base + " gain"],
      names.map((s, i) => [
        s,
        num(e.before[i]),
        num(e.probe[i]),
        signed(e.raw[i]),
        signed(f?.raw[i]),
      ]),
    )}
    <p class="fine">Aligned by predicted bytes. ${f ? base + " studied " + names[f.source] + " in this block." : "Baseline unavailable."} Change combines every window in the block.</p>
    <p class="fine">Mean training loss ${num(e.train)} BPB · feedback credited to ${names[e.row]}.</p></section>
    <section class="panel stack"><h2>Progress matrix after block ${block}</h2>
    ${table(
      ["Studied / probe", "OER", "PEP", "PDR", "Updates"],
      e.matrix.map((row, i) => [names[i], ...row.map((x) => signed(x)), e.counts[i]]),
    )}
    <p class="fine">Smoothed clipped changes describe associations. Rows can reflect the training stage, noise and optimizer history.</p></section>
    <section class="panel stack"><h2>Revisited training windows</h2>
    ${
      e.replayed.length
        ? table(
            ["Source ID", "Loss rank", "Age · steps", "Pre-update BPB"],
            e.replayed.map((u) => [D[e.source] + " #" + u.id, u.rank, u.age, num(u.loss)]),
          )
        : "<p>No intentional replay in this block. Try E or G after block 3.</p>"
    }</section></div>`;
  }
  bind("prev", () => {
    pause();
    show(block - 1);
  });
  bind("next", () => {
    pause();
    show(block + 1);
  });
  bind(
    "scrub",
    (e) => {
      pause();
      show(+e.target.value);
    },
    "input",
  );
  bind("mixed", () => {
    pause();
    show(mixed.block);
  });
  bind("play", () => {
    if (interval) return pause();
    if (block === n) show(1);
    $("play").textContent = "Pause";
    interval = setInterval(() => {
      show(block + 1);
      if (block >= n) pause();
    }, 900);
  });
  show(block);
}
function branch() {
  const g = data.branch;
  if (!g) {
    view = 0;
    render();
    return;
  }
  const list = D.map((d, i) => [
    names[i] + (g.chosen === d ? " · actual" : "") + (g.best === d ? " · best" : ""),
    pct(g.p[i]),
    num(g.before.macro, 5),
    num(g.outcomes[d].macro, 5),
    signed(g.before.macro - g.outcomes[d].macro, 5),
    num(g.per_branch[d].wall, 2) + " s",
  ]);
  $("main").innerHTML =
    intro(
      "Pilot C · seed 19 · after block 32",
      "What if the next lesson had changed?",
      "Each branch starts from the same model, optimizer and queues. The independent development scores were withheld from the controller.",
    ) +
    `<section class="panel stack">${group([
      [names[D.indexOf(g.chosen)], "Actual draw"],
      [names[D.indexOf(g.best)], "Lowest one-block BPB"],
      [num(g.excess, 5), "Excess BPB"],
      [num(g.branch_cost.wall, 2) + " s", "Diagnostic time"],
    ])}
    ${table(["Forced source", "Chance", "Before BPB", "After BPB", "Gain", "Extra time"], list)}
    <p>${count(g.training_bytes)} extra training bytes. The trajectory replay ${g.isolation.exact ? "matched every remaining block" : "was not verified"}. One decision cannot establish a general advantage.</p></section>`;
}
function byteName(b) {
  return b === 32
    ? "space"
    : b === 10
      ? "newline"
      : b >= 33 && b < 127
        ? String.fromCharCode(b)
        : "0x" + b.toString(16).padStart(2, "0");
}
const yieldUI = () => new Promise((resolve) => setTimeout(resolve, 0));
function bench() {
  const model = models[active],
    title =
      model && data.models.find((x) => x.origin === model.h.source && x.format === active)?.model,
    options = Object.keys(models).filter((k) => model && models[k].h.source === model.h.source);
  $("main").innerHTML =
    intro(
      "Local CPU · generated continuation",
      "Model bench",
      "A tiny byte predictor can produce repetitive or invalid text. It has no instruction-following or retrieval step.",
    ) +
    `<section class="panel stack"><div class="flex"><h2>${model ? "Loaded · " + esc(title) + " · " + esc(model.h.format.toUpperCase()) + " · " + count(model.size) + " bytes" : "Choose an exported model"}</h2>
    <button id="loadModel">Open .commons ↗</button><input hidden type="file" id="modelFile" accept=".commons" multiple></div>
    <p class="fine">${model ? "Matched weights · " + esc(model.h.source.slice(0, 16)) + "…" : data.profile === "confirm" ? "Confirmation has no demonstration exports. Select the pilot or fixture to generate." : "Load the B or C packages from this run’s exports folder. Select multiple files for precision comparisons."}</p>
    ${!model ? `<div class="row"><button id="showFixture" class="primary">Use built-in fixture weights</button>${data.profile === "confirm" && runs.some((x) => x.profile === "pilot") ? '<button id="showPilot">Switch to pilot exports</button>' : ""}</div>` : ""}
    ${
      model
        ? `<div class="row inline"><label>Precision <select id="precision">${options.map((k) => choice(k, k.toUpperCase(), active)).join("")}</select></label>
    <label>Compare with <select id="against">${
      choice("", "Off", comparison) +
      options
        .filter((k) => k !== active)
        .map((k) => choice(k, k.toUpperCase(), comparison))
        .join("")
    }</select></label></div>
    <div class="row"><small>Original prompts</small>${names.map((s, i) => `<button id="prompt${i}">${s}</button>`).join("")}</div>
    <label class="field">Prompt<textarea rows="2" id="prompt" maxlength="2048">${esc(prompt)}</textarea></label>
    <div class="controls">${[
      ["Seed", "genSeed", 19, 0, 2147483647, 1],
      ["Temperature", "temp", 0.75, 0, 5, 0.05],
      ["Top k", "topK", 16, 1, 256, 1],
      ["New bytes", "length", 96, 1, 512, 1],
    ]
      .map(
        ([s, id, val, lo, hi, step]) =>
          `<label class="field">${s}<input id="${id}" type="number" min="${lo}" max="${hi}" step="${step}" value="${val}"></label>`,
      )
      .join("")}
    <button class="primary" id="generate">Generate</button><button disabled id="stop">Stop</button><button id="reset">Reset</button></div><p class="fine">Temperature 0 gives greedy decoding. Sampled runs use the browser’s seeded random stream.</p>`
        : ""
    }</section>
    ${
      model
        ? `<div class="grid section"><section class="panel stack"><h2>Generated bytes</h2><output class="output" id="generated"></output><div class="fine" id="genState" role="status">Ready</div><details><summary>Raw hex</summary><code id="raw"></code></details></section>
    <section class="panel stack"><h2>Next byte after prompt</h2><div id="top"></div></section></div>`
        : ""
    }`;
  const moveTo = async (i) => {
    await activate(i);
    view = 3;
    render();
  };
  bind("showFixture", () => moveTo(0));
  bind("showPilot", () => moveTo(runs.findIndex((x) => x.profile === "pilot")));
  bind("loadModel", () => $("modelFile").click());
  bind(
    "modelFile",
    async (e) => {
      const ticket = importToken;
      const files = Array.from(e.target.files);
      assert(files.length >= 1 && files.length <= 4, "Select up to four matching packages.");
      let source = null,
        loaded = {};
      for (const file of files) {
        const bytes = new Uint8Array(await bounded(file, 8).arrayBuffer());
        const m = await Runtime.parse(bytes),
          sum = await sha(bytes);
        assert(
          data.models.some(
            (x) => x.origin === m.h.source && x.format === m.h.format && x.sha256 === sum,
          ),
          "Package is not listed in this experiment. Choose the matching receipt.",
        );
        assert(!source || source === m.h.source, "Compare formats from the same checkpoint.");
        source = m.h.source;
        loaded[m.h.format] = m;
      }
      if (ticket !== importToken || view !== 3) return;
      halt();
      models = { ...(model?.h.source === source ? models : {}), ...loaded };
      active = Object.keys(loaded)[0];
      comparison = "";
      announce("Verified local package.", true);
      bench();
    },
    "change",
  );
  if (!model) return;
  bind(
    "prompt",
    (e) => {
      prompt = e.target.value;
    },
    "input",
  );
  ["Fold the paper and", "When the parser reads", "On the gallery wall"].forEach((s, i) =>
    bind("prompt" + i, () => {
      prompt = s;
      $("prompt").value = s;
    }),
  );
  bind(
    "precision",
    (e) => {
      halt();
      announce();
      active = e.target.value;
      comparison = "";
      bench();
    },
    "change",
  );
  bind(
    "against",
    (e) => {
      halt();
      announce();
      comparison = e.target.value;
      bench();
    },
    "change",
  );
  bind("stop", () => {
    gen++;
    $("genState").textContent = "Stopped";
    $("stop").disabled = true;
    $("generate").disabled = false;
  });
  bind("reset", () => {
    halt();
    prompt = "";
    bench();
  });
  bind("generate", async () => {
    announce();
    const seed = +$("genSeed").value,
      temp = +$("temp").value,
      k = +$("topK").value,
      length = +$("length").value;
    const input = [256, ...enc.encode($("prompt").value)];
    assert(
      input.length <= 2049 &&
        int(seed) &&
        seed >= 0 &&
        seed < 2147483648 &&
        temp >= 0 &&
        temp <= 5 &&
        int(k) &&
        k >= 1 &&
        k <= 256 &&
        int(length) &&
        length > 0 &&
        length <= 512,
      "Check seed, prompt length (2048 bytes), temperature, top k and length.",
    );
    const current = ++gen,
      random = Runtime.rng(seed),
      machine = Runtime.machine(model);
    $("generated").textContent = "";
    $("raw").textContent = "";
    $("top").textContent = "";
    const alt = comparison ? Runtime.machine(models[comparison]) : null;
    $("stop").disabled = false;
    $("generate").disabled = true;
    $("genState").textContent = "Reading prompt…";
    try {
      for (let i = 0; i < input.length; i++) {
        if (i % 16 === 0) await yieldUI();
        if (current !== gen) return;
        machine.step(input[i]);
        if (alt) alt.step(input[i]);
      }
      const z = machine.logits(),
        q = alt?.logits(),
        ids = Runtime.ranked(z);
      const soft = (v) => {
        const max = Math.max(...v);
        const f = v.map((x) => Math.exp(x - max));
        const sum = f.reduce((x, y) => x + y);
        return f.map((x) => x / sum);
      };
      const p = soft(z),
        p2 = q ? soft(q) : null;
      $("top").innerHTML =
        table(
          ["Byte", active.toUpperCase(), ...(alt ? [comparison.toUpperCase()] : [])],
          ids
            .slice(0, 6)
            .map((i) => [byteName(i) + " · " + i, pct(p[i]), ...(q ? [pct(p2[i])] : [])]),
        ) +
        (q
          ? `<p class="fine">Maximum logit difference ${num(Math.max(...q.map((v, i) => Math.abs(z[i] - v))), 6)} · alternate top byte ${esc(byteName(Runtime.ranked(q)[0]))}</p>`
          : "");
      const out = [];
      for (let j = 0; j < length; j++) {
        if (j % 4 === 0) await yieldUI();
        if (current !== gen) return;
        const b = Runtime.choose(machine.logits(), temp, k, random);
        out.push(b);
        machine.step(b);
        const bytes = Uint8Array.from(out);
        $("generated").textContent = new TextDecoder().decode(bytes);
        $("raw").textContent = Runtime.hex(bytes);
        $("genState").textContent = out.length + " bytes · generating";
      }
      const raw = Uint8Array.from(out);
      const invalid = Runtime.invalidBytes(raw);
      $("genState").textContent =
        out.length +
        " bytes · " +
        (invalid
          ? invalid +
            " invalid UTF-8 bytes (" +
            pct(invalid / raw.length) +
            ") · replacements shown"
          : "valid UTF-8");
    } finally {
      if (current === gen) {
        $("stop").disabled = true;
        $("generate").disabled = false;
      }
    }
  });
}
async function checkLibrary(lib, b) {
  const { digest, ...body } = lib;
  assert((await sha(enc.encode(JSON.stringify(body)))) === digest, "Library checksum failed.");
  assert(
    lib.schema === "commons.passages/1" &&
      lib.split === "train" &&
      lib.namespace === b.namespace &&
      lib.data_id === b.data_id &&
      Array.isArray(lib.passages) &&
      lib.passages.length < 10000,
    "Choose the training index from this study.",
  );
  for (const x of lib.passages) {
    assert(
      x.split === "train" &&
        D.includes(x.source_id) &&
        typeof x.text === "string" &&
        x.text.length <= 1120 &&
        Array.isArray(x.authors) &&
        Array.isArray(x.licence_raw) &&
        typeof x.doc === "string" &&
        [
          x.url,
          x.id,
          x.title,
          x.revision,
          x.licence_normalised,
          ...x.authors,
          ...x.licence_raw,
        ].every((v) => typeof v === "string") &&
        int(x.start) &&
        x.start >= 0 &&
        x.end === x.start + Array.from(x.text).length,
      "Invalid training passage.",
    );
  }
  return lib;
}
function safeLink(url) {
  try {
    const u = new URL(url);
    if (!["http:", "https:"].includes(u.protocol) || u.username || u.password) return "";
    return `<a href="${esc(u.href)}" rel="noreferrer noopener" target="_blank">Source ↗</a>`;
  } catch {
    return "";
  }
}
function libraryView() {
  $("main").innerHTML =
    intro(
      "Retrieval · training only",
      "Reference library",
      "These passages come from a local index. Search uses every query term, then ranks by matching term frequency per word.",
    ) +
    `<section class="panel stack"><div class="flex"><h2>${library ? count(library.passages.length) + " indexed passages" : "Load a training-only passage file"}</h2>
    <button id="loadLibrary">Open passages ↗</button><input type="file" hidden id="libFile" accept=".json"></div>
    <p class="fine">The bounded browser subset uses the first passage per included document. SQLite can search later passages with BM25.</p>
    ${library ? `<div class="controls"><label class="field grow">Search terms<input id="query" maxlength="180" value="${data.profile === "smoke" ? "Aspenlens003 seeds" : "Python syntax"}"></label><button class="primary" id="search">Search</button><button id="brief" disabled>Save brief ↓</button></div>` : ""}</section>
    <div class="stack section" id="hits" aria-live="polite"></div>`;
  bind("loadLibrary", () => $("libFile").click());
  bind(
    "libFile",
    async (e) => {
      const t = importToken;
      const lib = await checkLibrary(JSON.parse(await bounded(e.target.files[0], 4).text()), data);
      if (t !== importToken || view !== 4) return;
      library = lib;
      brief = null;
      libraryView();
      announce("Training index verified.", true);
    },
    "change",
  );
  if (!library) {
    $("hits").innerHTML = '<button id="fixtureLibrary">Switch to the fixture library</button>';
    bind("fixtureLibrary", async () => {
      await activate(0);
      view = 4;
      render();
    });
    return;
  }
  function search() {
    const query = $("query").value.trim();
    const tok = (s) => s.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
    const words = Array.from(new Set(tok(query)));
    assert(
      query.length <= 180 && words.length <= 12 && words.every((w) => w.length <= 64),
      "Use up to 12 words.",
    );
    const found = [];
    for (const item of library.passages) {
      const list = tok(item.text),
        counts = words.map((w) => list.filter((t) => t === w).length);
      if (counts.length && counts.every((n) => n))
        found.push({ ...item, score: counts.reduce((a, b) => a + b) / list.length });
    }
    const seen = new Set();
    const hits = found
      .sort((x, y) => y.score - x.score || x.id.localeCompare(y.id))
      .filter((h) => {
        if (seen.has(h.doc)) return false;
        seen.add(h.doc);
        return true;
      })
      .slice(0, 3);
    brief = {
      schema: "commons.references/1",
      kind: "retrieved training passages",
      query,
      evidence: hits,
      abstain: !hits.length,
    };
    $("brief").disabled = false;
    $("hits").innerHTML = hits.length
      ? hits
          .map(
            (x, i) => `<article class="panel stack"><div class="flex">
      <span class="tag">Retrieved · ${names[D.indexOf(x.source_id)]}</span><small>Lexical score ${num(x.score)}</small></div>
      <h2>${esc(x.title || x.upstream_id)}</h2><blockquote>${esc(x.text)}</blockquote>
      <div class="flex"><p>${esc(x.authors.join(", ") || "Author unavailable")} · ${esc(x.licence_normalised)}</p>${safeLink(x.url)}</div>
      <details><summary>Provenance & terms</summary><code>${esc(x.id)}\nDocument ${esc(x.doc)} · characters [${x.start}, ${x.end})\n${esc(x.revision)}\n${esc(x.provenance)}\n${esc(x.licence_raw.join(" · "))}\n${esc(x.changes)} · excerpt by character offset</code></details></article>`,
          )
          .join("")
      : '<p class="panel">No evidence in this local subset.</p>';
  }
  bind("search", search);
  bind(
    "query",
    (e) => {
      if (e.key === "Enter") search();
    },
    "keydown",
  );
  bind("brief", () => download("references.json", JSON.stringify(brief, null, 2)));
  search();
}
function evidence() {
  const b = data;
  const records = b.runs.map((r) => [
    r.arm,
    r.seed,
    r.bytes,
    r.score?.macro ?? "Awaiting evaluation",
    ...D.map((d) => r.score?.domains[d].bpb ?? ""),
    r.wall,
    r.cpu,
    r.peak,
    r.checkpoint,
  ]);
  $("main").innerHTML =
    intro("Audit trail · " + labels[b.profile], "Evidence", b.warning) +
    `<section class="panel stack"><div class="flex"><h2>Run receipt</h2><div class="row"><button id="rawCsv">Counters CSV ↓</button><button class="primary" id="download">Receipt JSON ↓</button></div></div>
   ${group([
     [b.runs.length + " / " + b.plan.runs, "Arms completed"],
     [b.analysis.status, "Score status"],
     [num(b.wall, 1) + " s", "Suite elapsed"],
     [count(b.plan.predicted_bytes), "Planned training bytes"],
   ])}
   <p>Failed arm · ${esc(b.failed || "none")} · ${b.errors.length} recorded errors</p><code>${esc(JSON.stringify(b.errors))}</code>
   <p>Reproduction commands</p><pre>${esc(b.commands.join("\n"))}</pre></section>
   <div class="grid section"><section class="panel stack"><h2>Frozen inputs</h2>
   ${Object.entries({
     study: b.identity,
     engine: b.code,
     groups: b.split,
     panels: b.panels,
     ...b.hashes,
   })
     .map(([k, h]) => `<div><span class="label">${esc(k)}</span><code>${esc(h)}</code></div>`)
     .join("")}</section>
   <section class="panel stack"><h2>Source exclusions</h2>
   ${table(
     ["Source", "Reason", "Rows"],
     D.flatMap((s, i) => Object.entries(b.exclusions[s]).map(([k, n]) => [names[i], k, n])),
   )}
   <details><summary>Partition totals</summary><pre>${esc(JSON.stringify(b.counts, null, 2))}</pre></details></section></div>
   <section class="panel stack section"><h2>Model exports · development</h2>
   ${
     b.models.length
       ? table(
           ["State", "Format", "Bytes", "Δ BPB", "ms / byte"],
           b.models.map((m) => [m.model, m.format, m.bytes, signed(m.delta, 6), num(m.ms, 3)]),
         )
       : "<p>No export in this run.</p>"
   }
   <details><summary>Configuration</summary>
   <p>${b.limits ? "Locked session limit " + count(b.limits.minutes) + " min · " + count(b.limits.working_mib) + " MiB working data." : "Session override unavailable."} The settings below include the defaults.</p>
   <pre>${esc(JSON.stringify(b.settings, null, 2))}</pre></details>
   <details><summary>Paired statistics and controls</summary><pre>${esc(JSON.stringify(b.analysis, null, 2))}</pre></details></section>`;
  bind("download", () =>
    download("commons-" + b.profile + ".json", JSON.stringify(receipts[selected])),
  );
  bind("rawCsv", () =>
    download(
      "commons-" + b.profile + ".csv",
      csv([
        [
          "Arm",
          "Seed",
          "Training bytes",
          "Macro BPB",
          ...D,
          "Wall",
          "CPU",
          "Peak bytes",
          "Checkpoint",
        ],
        ...records,
      ]),
      "text/csv",
    ),
  );
}
bind("openRun", () => $("runFile").click());
bind(
  "runFile",
  async (e) => {
    const f = e.target.files[0];
    e.target.value = "";
    const receipt = JSON.parse(await bounded(f, 16).text()),
      b = await validate(receipt);
    runs.push(b);
    receipts.push(receipt);
    await activate(runs.length - 1);
    announce("Local receipt loaded. Models and library cleared.", true);
  },
  "change",
);
bind("dataset", (e) => activate(+e.target.value), "change");
guard(async () => {
  for (const item of assets.bundles) {
    runs.push(await validate(item));
    receipts.push(item);
  }
  const requested = location.hash.slice(1);
  const start = requested
    ? runs.findIndex((b) => b.profile === requested)
    : runs.findIndex((b) => b.sealed);
  const initialView =
    requested ||
    (document.documentElement.dataset.local ? "live" : document.documentElement.dataset.start);
  const landing = initialView === "live" ? runs.findIndex((b) => b.sealed) : start;
  await activate(Math.max(0, landing));
  if (initialView === "live") {
    view = 6;
    render();
  }
})();
