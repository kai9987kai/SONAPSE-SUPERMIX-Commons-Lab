/* One display contract, two trainers. No recorded bundle can act as a live source. */
"use strict";
const Live = (() => {
  const nativeKey = document.documentElement.dataset.local || "";
  const native = !!nativeKey,
    short = ["OER", "PEP", "PDR"];
  const colors = ["#006b58", "#5354b0", "#b4521c"];
  const phases = {
    loading: "Preparing",
    ready: "Ready",
    running: "Training",
    pausing: "Pausing",
    paused: "Paused",
    complete: "Complete",
    error: "Stopped",
  };
  const rateOptions = [0, 500, 1500, 3000, 6000, 10000];
  const initialPlan = { seed: 19, blocks: 64, arm: "G", paired: false };
  let worker,
    session = null,
    rows = [],
    polling = false,
    pollTimer = null,
    inspected = null,
    measure = -1,
    error = "",
    stamp = "",
    refreshSoon = false;
  const mounted = () => !!document.getElementById("liveRoot");
  window.addEventListener("resize", () => {
    if (mounted()) {
      stamp = "";
      update();
    }
  });
  function indicate() {
    const nav = document.querySelector('#nav button[data-i="6"]');
    if (nav) nav.classList.toggle("isTraining", session?.phase === "running" && !error);
    if (!mounted()) return;
    const phase = error ? "error" : session?.phase || "loading";
    $("liveIndicator").className = "badge " + phase;
    $("liveIndicator").textContent = error && native ? "Disconnected" : phases[phase];
    $("liveKind").textContent = native ? "CPU · PyTorch" : "Browser · Fixture";
    $("liveError").hidden = !error && !session?.error;
    $("liveError").textContent = error || session?.error || "";
  }
  function accept(m) {
    if (m.fatal) throw new Error(m.fatal);
    if (
      m.schema !== "commons.live/1" ||
      m.engine !== (native ? "torch" : "worker") ||
      !Array.isArray(m.rows) ||
      m.after + m.rows.length !== m.count ||
      m.count > 512 ||
      !(m.phase in phases)
    )
      throw new Error("Invalid live response.");
    if (session?.run !== m.run) {
      rows = [];
      inspected = null;
      stamp = "";
    }
    if (rows.length !== m.after && m.after !== 0)
      throw new Error("Missing blocks. Refresh to retrieve the full history.");
    if (!m.after) rows = [];
    rows.push(...m.rows);
    session = m;
    error = "";
    indicate();
    update();
  }
  function fail(e) {
    error = native
      ? "Connection interrupted. The last verified block stays on screen. Retrying the local trainer…"
      : e.message || "Worker stopped. Reload to start a fresh session.";
    indicate();
    update();
  }
  async function poll() {
    if (!native) return;
    if (polling) {
      refreshSoon = true;
      return;
    }
    clearTimeout(pollTimer);
    polling = true;
    try {
      const params = new URLSearchParams({ run: session?.run || "", after: String(rows.length) });
      const res = await fetch("/api/live?" + params, {
        cache: "no-store",
        signal: AbortSignal.timeout(4500),
      });
      if (!res.ok) throw new Error("Live request failed.");
      accept(await res.json());
    } catch (e) {
      fail(e);
    } finally {
      polling = false;
      const delay = refreshSoon
        ? 0
        : error
          ? 1800
          : !mounted() || document.hidden
            ? 1800
            : session?.phase === "running" || session?.phase === "pausing"
              ? 180
              : 800;
      refreshSoon = false;
      pollTimer = setTimeout(poll, delay);
    }
  }
  async function send(action, extra = {}) {
    if (!session) return;
    const payload = { run: session.run, action, ...extra };
    if (!native) {
      worker.postMessage({ ...payload, pace: extra.pace ?? session.pace });
      return;
    }
    try {
      const res = await fetch("/api/control", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Commons-Control": nativeKey },
        body: JSON.stringify(payload),
        signal: AbortSignal.timeout(5000),
      });
      const reply = await res.json();
      if (!res.ok) throw new Error(reply.error || "Control refused.");
    } finally {
      poll();
    }
  }
  function connect() {
    if (native) {
      poll();
      return;
    }
    if (worker) return;
    const url = URL.createObjectURL(
      new Blob([$("live-worker").textContent], { type: "text/javascript" }),
    );
    try {
      worker = new Worker(url);
      worker.onerror = (e) => fail(new Error(e.message));
      worker.onmessage = ({ data }) => {
        try {
          accept(data);
        } catch (e) {
          fail(e);
        }
      };
      worker.postMessage({
        action: "init",
        settings: initialPlan,
        pace: 1500,
        library: assets.library,
      });
    } catch (e) {
      fail(e);
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  function mount() {
    stamp = "";
    $("main").innerHTML = `<div id="liveRoot">
      <div id="liveError" hidden role="alert"></div>
      <div class="liveTop flex">
        <div><div class="eyebrow" id="liveSource">Local experiment</div><h1>Live training</h1>
          <p id="liveSubtitle">Preparing a fresh byte model…</p></div>
        <div class="sessionControls">
          <button class="primary" id="liveToggle" disabled>Start training</button>
          <button id="liveStep" disabled>One block</button>
          <label class="visually" for="livePace">Delay between blocks</label><select id="livePace" disabled></select>
          <button id="liveSettings" aria-expanded="false" aria-controls="liveForm" disabled>New run</button>
        </div>
      </div>
      <form id="liveForm" class="panel" hidden>
        <div class="controls">
          <label class="field grow">Source policy ${armPicker("liveArm", "G")}</label>
          <label class="field">Seed<input id="liveSeed" type="number" required min="0" max="2147483647" step="1"></label>
          <label class="field">Blocks<input id="liveBudget" type="number" required min="4" max="512" step="1"></label>
          <label class="liveCheck"><input id="livePair" type="checkbox"> Train equal B alongside</label>
          <button class="primary" type="submit">Start fresh</button>
          <button id="liveCancel" type="button">Cancel</button>
        </div>
        <p class="fine">Each block trains on 8,192 target bytes per model. Pairing doubles the work. ${
          native
            ? "The previous run stays on disk."
            : "Save the current trace before replacing this in-memory run."
        }</p>
      </form>
      <section class="liveProgress" aria-label="Training progress">
        <div class="flex"><strong id="liveBlock">Initializing</strong><span id="liveCounter"></span></div>
        <progress value="0" max="1" id="liveBar" aria-label="Planned training"></progress>
      </section>
      <div class="grid liveStage">
        <section class="hero" id="livePick" aria-label="Source decision"></section>
        <section class="panel livePlot">
          <div class="flex"><h2>Learning curve</h2>
             <select id="liveMetric" aria-label="Plot measure">${["Macro average", ...names].map((t, i) => choice(i - 1, t, measure)).join("")}</select>
          </div>
          <div id="liveCurve"></div>
        </section>
      </div>
      <section class="panel section" aria-label="Inspect decisions">
        <div class="flex"><h2>Source history</h2><span id="liveCounts" class="legend"></span></div>
        <div class="liveTrack" id="liveTrack" aria-hidden="true"></div>
        <div class="liveInspect"><output id="liveAt" for="liveCursor"></output>
        <input id="liveCursor" type="range" aria-label="Inspect completed block" min="1" max="1" value="1">
        <button id="liveFollow" aria-pressed="true">Following latest</button></div>
        <div id="liveDetails"></div>
      </section>
      <div class="grid section">
        <section class="panel stack">
          <h2>Why these probabilities?</h2>
          <div id="liveMatrix"></div>
          <details><summary>How the sampler works</summary>
            <p>Each row tracks the change on three fixed probes after studying one source. Positive values mean lower loss. The most recent change is clipped to ±0.10 bits per byte (BPB) and gets 25% of the weight.</p>
            <p>For adaptive draws, the score is the row mean less half the worst negative change in magnitude. A softmax with temperature 0.02 converts scores to odds. The sampler mixes in 20% equal probability, giving every source at least 6.67%. Its random draw can select any interval.</p>
            <p>The first three blocks cover each source once. Equal and proportional policies ignore the scores. H deliberately assigns feedback to the following row. These moving averages describe recent training and do not identify causal effects.</p>
          </details>
        </section>
        <section class="panel stack">
          <div class="flex"><h2>From the current model</h2><span id="liveSampleAt" class="tag"></span></div>
          <div id="liveSample"></div>
          <p class="fine">Same prompt and sampling seed at each checkpoint. The model generates 48 bytes at temperature 0.75, top 16. Incomplete UTF-8 may appear as �. Repetition and nonsense are expected.</p>
          <div id="liveReplays"></div>
        </section>
      </div>
      <section class="panel section stack">
         <div class="flex"><h2>Session record</h2><div class="row">
          <button id="liveJson">Save trace</button><button id="liveCsv">Export CSV</button>
          ${native ? '<button id="liveWeights">Save INT8 model</button>' : ""}</div></div>
         <div id="liveRecord" class="fine"></div>
         <p class="fine">Live monitoring uses controller probes, which the policy sees repeatedly. Compare runs on the same corpus and model size. The sealed study stays separate in Compare.</p>
      </section>
    </div>`;
    bind("liveToggle", () => send(session.phase === "running" ? "pause" : "play"));
    bind("liveStep", () => send("step"));
    bind("livePace", () => send("pace", { pace: Number($("livePace").value) }), "change");
    function toggleForm(open) {
      $("liveForm").hidden = !open;
      $("liveSettings").setAttribute("aria-expanded", String(open));
      if (open) {
        const c = session.settings;
        $("liveArm").value = c.arm;
        $("liveSeed").value = c.seed;
        $("liveBudget").value = c.blocks;
        $("livePair").checked = c.paired;
        pair();
        $("liveArm").focus();
      }
    }
    function pair() {
      $("livePair").disabled = $("liveArm").value === "B";
      if ($("livePair").disabled) $("livePair").checked = false;
    }
    bind("liveSettings", () => toggleForm($("liveForm").hidden));
    bind("liveCancel", () => toggleForm(false));
    bind("liveArm", pair, "change");
    bind(
      "liveForm",
      async (e) => {
        e.preventDefault();
        const settings = {
          arm: $("liveArm").value,
          seed: $("liveSeed").valueAsNumber,
          blocks: $("liveBudget").valueAsNumber,
          paired: $("livePair").checked,
        };
        await send("new", { settings });
        if (mounted()) toggleForm(false);
      },
      "submit",
    );
    bind(
      "liveMetric",
      () => {
        measure = +$("liveMetric").value;
        stamp = "";
        update();
      },
      "change",
    );
    function inspect(n) {
      inspected = n;
      stamp = "";
      update();
    }
    bind("liveCursor", () => inspect(+$("liveCursor").value), "input");
    bind("liveFollow", () => inspect(null));
    bind("liveTrack", (e) => {
      const rect = $("liveTrack").getBoundingClientRect();
      if (rows.length)
        inspect(
          Math.max(
            1,
            Math.min(
              rows.length,
              Math.floor((rows.length * (e.clientX - rect.left)) / rect.width) + 1,
            ),
          ),
        );
    });
    bind("liveJson", () => save(false));
    bind("liveCsv", () => save(true));
    bind("liveWeights", async () => {
      const n = rows.length,
        id = session.run;
      const r = await fetch("/api/model?" + new URLSearchParams({ run: id, after: n }));
      assert(r.ok, "The snapshot changed. Pause and save again.");
      const bytes = new Uint8Array(await r.arrayBuffer()),
        m = await Runtime.parse(bytes);
      assert(m.h.source === rows[n - 1].tensor && session.run === id, "Checkpoint hash changed.");
      download("live-" + id + "-" + n + "-int8.commons", bytes, "application/octet-stream");
    });
    indicate();
    update();
    connect();
  }

  function update() {
    if (!mounted() || !session) return;
    const s = session,
      c = s.settings,
      n = s.count,
      limit = c.blocks,
      phase = s.phase;
    const running = phase === "running",
      ready = ["paused", "ready"].includes(phase),
      bad = !!error;
    const steps = c.paired ? 16 : 8;
    $("liveToggle").disabled = bad || !(running || ready);
    $("liveToggle").textContent = running
      ? "Pause"
      : phase === "pausing"
        ? "Finishing block…"
        : phase === "paused"
          ? "Resume"
          : phase === "complete"
            ? "Completed"
            : "Start training";
    $("liveStep").disabled = !ready || bad;
    $("liveSettings").classList.toggle("primary", phase === "complete");
    $("liveToggle").classList.toggle("primary", phase !== "complete");
    $("liveSettings").disabled = bad || !["paused", "complete", "ready", "error"].includes(phase);
    if ($("liveSettings").disabled && !$("liveForm").hidden) {
      $("liveForm").hidden = true;
      $("liveSettings").setAttribute("aria-expanded", "false");
    }
    $("livePace").disabled = bad || phase === "loading";
    if ($("livePace").value !== String(s.pace) && document.activeElement !== $("livePace")) {
      $("livePace").innerHTML = [...new Set([...rateOptions, s.pace])]
        .sort((a, b) => a - b)
        .map((i) => choice(i, i ? i / 1000 + " s delay" : "Full speed", s.pace))
        .join("");
    }
    for (const id of ["liveJson", "liveCsv", "liveCursor", "liveFollow"]) $(id).disabled = !n;
    if (native) $("liveWeights").disabled = bad || !n || !["paused", "complete"].includes(phase);
    $("liveSource").textContent =
      s.namespace === "real"
        ? "Real sources · local CPU"
        : native
          ? "Synthetic fixture · local CPU"
          : "Synthetic fixture · browser CPU";
    $("liveSubtitle").textContent =
      `${c.arm} · ${arms[c.arm]}${c.paired ? " vs equal B" : ""}   /   Seed ${c.seed}   /   ${s.parameters ? count(s.parameters) + " parameters" : "Loading GRU"}`;
    $("liveBar").max = limit * steps;
    $("liveBar").value = n * steps + s.progress;
    $("liveBar").setAttribute(
      "aria-valuetext",
      `${n} of ${limit} blocks complete` +
        (s.pending ? `, ${s.progress} of ${steps} updates in this block` : ""),
    );
    $("liveBlock").textContent = s.pending
      ? `Block ${n + 1} / ${limit} · ${c.paired && s.progress >= 8 ? "B · " : ""}${s.progress} / ${steps} updates`
      : `${n} / ${limit} blocks complete`;
    $("liveCounter").textContent =
      `${count(n * 8)} updates${c.paired ? " per model" : ""} · ${count(n * 8192)} bytes${c.paired ? " each" : ""} · ${num(s.seconds || 0, 1)} s compute`;
    const marker = [s.run, n, s.pending?.block, phase, inspected, measure, bad].join("/");
    if (stamp === marker) return;
    stamp = marker;
    if (!s.initial) {
      $("livePick").innerHTML =
        "<h2>" + (s.error ? "Training unavailable" : "Preparing the model…") + "</h2>";
      for (const id of [
        "liveCurve",
        "liveCounts",
        "liveDetails",
        "liveAt",
        "liveTrack",
        "liveMatrix",
        "liveSample",
        "liveSampleAt",
        "liveReplays",
        "liveRecord",
      ])
        $(id).textContent = "";
      return;
    }
    const focus = inspected || n,
      last = rows[focus - 1],
      decision = (!inspected && s.pending) || last,
      prior = rows[(decision?.block || 1) - 2],
      matrix = prior?.matrix || [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
      ],
      counts = prior?.counts || [0, 0, 0],
      score = matrix.map((r) => mean(r) - s.policy.penalty * Math.max(0, -Math.min(...r)));
    $("livePick").innerHTML = explain(decision, matrix, score, counts);
    $("liveCurve").innerHTML = plot(focus);
    $("liveMatrix").innerHTML = reasonTable(decision, matrix, score, counts);
    $("liveDetails").innerHTML = changes(last);
    $("liveTrack").innerHTML = rows
      .map(
        (r) =>
          `<span style="background:${colors[r.source]}" class="${r.block === focus ? "pointed" : ""}"></span>`,
      )
      .join("");
    $("liveCounts").innerHTML = short
      .map(
        (d, i) =>
          `<span><i style="background:${colors[i]}"></i>${d} ${rows.filter((r) => r.source === i).length}</span>`,
      )
      .join("");
    $("liveAt").textContent = focus ? `Block ${focus} / ${n}` : "No blocks yet";
    $("liveFollow").textContent = inspected ? "Follow latest" : "Following latest";
    $("liveFollow").setAttribute("aria-pressed", String(!inspected));
    $("liveCursor").max = n || 1;
    $("liveCursor").value = focus || 1;
    $("liveSampleAt").textContent = n ? `Latest · ${n}` : "Initial model";
    const rawOpen = !!$("liveSample").querySelector("details[open]");
    const hitsOpen = !!$("liveReplays").querySelector("details[open]");
    const activeSummary = document.activeElement?.closest("#liveSample, #liveReplays")?.id;
    $("liveSample").innerHTML =
      `<div class="generatedLive"><strong>${esc(s.sample.prompt)}</strong><span>${esc(s.sample.text)}</span></div>
        <details><summary>View generated bytes</summary><code>${esc(s.sample.hex)}</code></details>`;
    $("liveReplays").innerHTML = replays(last);
    if (rawOpen) $("liveSample").querySelector("details").open = true;
    if (hitsOpen && $("liveReplays").querySelector("details"))
      $("liveReplays").querySelector("details").open = true;
    if (activeSummary) $(activeSummary).querySelector("summary")?.focus({ preventScroll: true });
    const exportHint =
      n && ["paused", "complete"].includes(phase)
        ? "The INT8 model is ready to save."
        : n && ["running", "pausing"].includes(phase)
          ? "Pause to save the current model in INT8."
          : "An INT8 export is available after a completed block.";
    $("liveRecord").innerHTML = native
      ? `<p>Run <code>${esc(s.run)}</code> · ${n} committed ${n === 1 ? "block" : "blocks"} · ${exportHint}</p>
        <p>Journal SHA-256</p><code>${esc(s.chain)}</code>
        <p>Data SHA-256</p><code>${esc(s.data_id)}</code>`
      : `<p>The browser trains a width-24 GRU from scratch with synthetic lessons, proposals and essays. Eight separate documents per domain provide feedback. The model and trace stay in memory until you close or reload the page.</p>
      <p>For the 80,544-parameter PyTorch model, run <code>python -m commons_lab live --open</code> from the installed project. The server uses a prepared local pack when available.</p>`;
  }
  function explain(d, matrix, scores, counts) {
    const arm = session.settings.arm;
    if (!d)
      return `<div><div class="label">Next lesson</div><h2>Three sources, one choice</h2></div>
    <p>The first three blocks cover each source once in shuffled order. Then ${arm === "A" ? "training volume sets the odds" : "BDE".includes(arm) ? "each source gets an equal chance" : "the controller adjusts the odds using measured progress"}.</p>
    <div class="liveWarm">${names.map((s, i) => `<div><b>0${i + 1}</b>${s}</div>`).join("")}</div>
    <p>Start training to follow each draw or use One block to step through the run.</p>`;
    const i = d.source,
      p = d.p,
      forced = d.forced,
      lo = p.slice(0, i).reduce((a, b) => a + b, 0),
      hi = lo + p[i],
      winner = p.indexOf(Math.max(...p)),
      actual = !!d.probe,
      adaptive = "CFGH".includes(arm),
      penalty = Math.max(0, -Math.min(...matrix[i])) * session.policy.penalty;
    const prefix = inspected ? "Inspecting" : actual ? "Completed" : "Current choice";
    const positive = matrix[i].indexOf(Math.max(...matrix[i])),
      negative = matrix[i].indexOf(Math.min(...matrix[i]));
    const explanation =
      penalty > 0.00005
        ? "Before the draw, " +
          short[i] +
          "’s smoothed gain on " +
          short[negative] +
          " was " +
          signed(matrix[i][negative]) +
          " BPB. That lowered its score by " +
          num(penalty) +
          " BPB."
        : Math.max(...matrix[i]) - Math.min(...matrix[i]) < 0.0001
          ? "The " + short[i] + " row shows similar progress on all three probes."
          : "The strongest smoothed gain for " +
            short[i] +
            " was on " +
            short[positive] +
            " (" +
            signed(matrix[i][positive]) +
            " BPB).";
    const odds =
      p[i] + 1e-9 < p[winner]
        ? short[winner] + " had higher odds, but the draw fell in " + short[i] + "’s interval."
        : Math.max(...p) - Math.min(...p) < 1e-9
          ? "All sources had equal odds."
          : p.filter((x) => Math.abs(x - p[i]) < 1e-9).length > 1
            ? "This source tied for the highest score."
            : short[i] +
              " had the highest score (" +
              signed(scores[i]) +
              "), so it had the widest interval.";
    const why = forced
      ? `Warm-up ${d.block} of 3. The seeded order visits each source once before sampling begins. No random draw was needed.`
      : arm === "A"
        ? "The share of eligible training bytes sets each source’s probability."
        : !adaptive
          ? "Every source has a one-in-three chance. Probe changes have no effect on this draw."
          : `${arm === "H" ? "Feedback is deliberately shifted. " : ""}${explanation} ${odds}`;
    return `<div class="pickHead"><div class="label">${prefix} · Block ${d.block}</div><div class="pickTitle">${names[i]}</div></div>
      <div class="pickOdds">${names
        .map(
          (name, j) => `<div class="${j === i ? "picked" : ""}">
      <span>${short[j]}</span><div class="oddsBack"><i style="width:${p[j] * 100}%"></i></div><b>${pct(p[j])}</b></div>`,
        )
        .join("")}</div>
      <div><p class="pickWhy">${esc(why)}</p>
      ${
        forced
          ? ""
          : `<div class="drawScale" aria-hidden="true">${p.map((x, j) => `<span style="width:${x * 100}%">${short[j]}</span>`).join("")}
        <i style="left:${d.roll * 100}%"></i></div>
      <div class="drawCaption">Draw ${num(d.roll, 4)} · ${short[i]} interval ${num(lo, 4)} – ${num(hi, 4)}</div>`
      }</div>`;
  }

  function plot(focus) {
    const s = session,
      c = s.settings,
      metric = (y) => (measure < 0 ? mean(y) : y[measure]),
      vals = [s.initial, ...rows.map((r) => r.probe)],
      main = vals.map(metric),
      ref = c.paired ? [s.initial, ...rows.map((r) => r.reference.probe)].map(metric) : [],
      v = main[focus],
      gain = main[0] - v,
      n = rows.length;
    const width = innerWidth <= 560 ? 360 : 628,
      height = 195,
      low = Math.max(0, Math.floor(2 * Math.min(...main, ...ref)) / 2 - 0.05),
      high = Math.max(low + 0.6, Math.ceil(2 * Math.max(...main, ...ref)) / 2 + 0.05),
      x = (j) => 40 + ((width - 56) * j) / Math.max(4, n),
      y = (value) => height - 30 - ((height - 49) * (value - low)) / (high - low);
    const line = (a, ink, dash) =>
      `<polyline points="${a.map((p, j) => num(x(j), 2) + "," + num(y(p), 2)).join(" ")}" fill="none" stroke="${ink}" stroke-width="3" stroke-linejoin="round" stroke-dasharray="${dash}"/><circle cx="${x(focus)}" cy="${y(a[focus])}" r="5" fill="${ink}" stroke="white" stroke-width="1.5"/>`;
    const axis = Array.from({ length: 5 }, (_, i) => {
      const b = Math.round((Math.max(4, n) * i) / 4),
        level = low + ((high - low) * i) / 4;
      return `<path d="M40 ${y(level)}H${width - 16}" stroke="#d8e3db"/><text x="33" y="${y(level) + 4}" text-anchor="end">${num(level, 1)}</text>
      <text x="${x(b)}" y="${height - 7}" text-anchor="${i === 0 ? "start" : i === 4 ? "end" : "middle"}">${b}</text>`;
    }).join("");
    return `<div class="reading"><div><strong>${num(v)}</strong> BPB</div>
      <div><b class="${tone(gain)}">${signed(gain)}</b><small>Gain since start</small></div>
      ${c.paired ? `<div><b class="${tone(ref[focus] - v)}">${signed(ref[focus] - v)}</b><small>Gain over B</small></div>` : ""}</div>
      <figure><svg id="liveGraph" viewBox="0 0 ${width} ${height}" role="img" aria-label="Probe loss from ${num(main[0])} at the start to ${num(v)} bits per byte at block ${focus}">
      <rect x="40" y="19" width="${x(3) - 40}" height="${height - 49}" fill="#f1f5ea"/>${axis}
      <path d="M${x(focus)} 19V${height - 30}" stroke="#748982" stroke-dasharray="3 4"/>
      ${c.paired ? line(ref, "#5354b0", "6 5") : ""}${line(main, "#09634f", "none")}</svg>
      <figcaption>Block ${focus} · Probe loss in bits per byte. Lower is better.</figcaption></figure>
      <div class="plotBottom">
        <div class="legend"><span><i class="swatch"></i>${c.arm} · ${arms[c.arm]}</span>
          ${c.paired ? `<span><i class="swatch other"></i>B · Equal ${num(ref[focus])}</span>` : ""}</div>
        <div class="probeTiles">${short
          .map((title, j) => {
            const delta = focus ? vals[focus - 1][j] - vals[focus][j] : 0;
            return `<div><small>${title} · BPB</small><strong>${num(vals[focus][j])}</strong>
          <span class="${tone(delta)}">${focus ? signed(delta) + " gain" : "Initial"}</span></div>`;
          })
          .join("")}</div>
      </div>`;
  }
  function reasonTable(d, matrix, scores, counts) {
    const arm = session.settings.arm;
    return `<p class="fine">${d ? "Before block " + d.block : "Initial state"} · Rows show past lessons. Columns show smoothed gains on each probe in BPB.</p>
      <div class="scroll"><table class="whyTable"><thead><tr><th>Source</th><th>OER</th><th>PEP</th><th>PDR</th><th>Score</th></tr></thead>
      <tbody>${matrix.map((r, i) => `<tr class="${d && d.source === i ? "highlight" : ""}"><th scope="row">${short[i]} <small>×${counts[i]}</small></th>${[...r, scores[i]].map((v) => `<td style="background:${v >= 0 ? "rgba(62,162,101," : "rgba(223,110,50,"}${Math.min(0.28, Math.abs(v) * 3)})">${signed(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
      <p class="fine">${d?.forced ? "Warm-up overrides the matrix." : arm === "H" ? "Shifted control. Each observed change has been credited to the following source." : "ABDE".includes(arm) ? "Diagnostic only. This policy uses fixed odds." : "The sampler rewards broad progress and reduces a score when one domain worsens."}</p>`;
  }
  function changes(r) {
    if (!r)
      return '<p class="fine">Inspect a block with the slider once the first update finishes.</p>';
    const ref = r.reference;
    return `<div class="historyStats">
      <div><small>Completed · ${r.block}</small><b>${short[r.source]} · ${pct(r.p[r.source])}</b></div>
      <div><small>Training loss</small><b>${num(r.train)} BPB</b></div>
      <div><small>Probe gain</small><b class="${tone(mean(r.raw))}">${signed(mean(r.raw))} BPB</b></div>
      <div><small>Fresh / replay</small><b>${64 - r.replayed.length} / ${r.replayed.length}</b></div>
      ${ref ? `<div><small>B chose ${short[ref.source]}</small><b>${num(mean(ref.probe))} BPB</b></div>` : ""}
    </div>${table(
      ["Probe", "Before", "After", "Gain · BPB", "Clipped", "Credited to"],
      names.map((name, j) => [
        name,
        num(r.before[j]),
        num(r.probe[j]),
        signed(r.raw[j]),
        signed(r.clipped[j]),
        short[r.row],
      ]),
    )}
    <p class="fine">Positive gain means lower loss. These changes were measured after the choice. They inform the next matrix update.</p>`;
  }
  function replays(r) {
    if (!r) return "";
    return `<h3>Memory · block ${r.block}</h3>
      <p class="fine">Fresh queue ${r.queue.epoch + 1} · position ${count(r.queue.cursor)}. ${
        !r.replayed.length
          ? r.forced
            ? "Warm-up uses only fresh examples."
            : "Replay is disabled for this arm."
          : "Each update replaced one of eight windows from the selected source. " +
            ("EG".includes(session.settings.arm)
              ? "Higher estimated loss raises a window’s chances. Rank 1 is hardest."
              : "Every eligible window has equal probability.")
      }</p>
      ${
        r.replayed.length
          ? `<details><summary>Inspect ${r.replayed.length} revisited windows</summary>
      ${table(
        ["Window", "Rank", "Age · steps", "Loss · BPB"],
        r.replayed.map((x) => [short[r.source] + " " + x.id, x.rank, x.age, num(x.loss)]),
      )}</details>`
          : ""
      }`;
  }
  async function save(asCSV) {
    const filename = "commons-live-" + session.run + "-" + rows.length;
    if (asCSV) {
      const entries = rows.map((r) => [
        r.block,
        r.bytes,
        short[r.source],
        ...r.p,
        r.roll,
        r.train,
        ...r.probe,
        ...r.raw,
        r.replayed.length,
        r.reference ? mean(r.reference.probe) : null,
      ]);
      download(
        filename + ".csv",
        csv([
          [
            "Block",
            "Bytes",
            "Source",
            "OER p",
            "PEP p",
            "PDR p",
            "Draw",
            "Train BPB",
            "OER BPB",
            "PEP BPB",
            "PDR BPB",
            "OER gain",
            "PEP gain",
            "PDR gain",
            "Replayed",
            "Equal B macro BPB",
          ],
          ...entries,
        ]),
        "text/csv",
      );
    } else {
      const { sample, pending, progress, error, after, ...meta } = session;
      const payload = JSON.stringify({ ...meta, rows });
      download(
        filename + ".json",
        JSON.stringify({
          schema: "commons.live-trace/1",
          payload,
          sha256: await sha(enc.encode(payload)),
        }),
      );
    }
  }
  return { mount, indicate };
})();
