/* Offline teaching network. A fresh tied byte GRU, trained inside a dedicated Worker. */
"use strict";
const W = 24,
  G = W * 3,
  N = 256,
  LEN = 128;
const P = { alpha: 0.25, clip: 0.1, exploration: 0.2, penalty: 0.5, temperature: 0.02 };
const domains = ["oer", "pep", "pdr"];
const avg = (values) => values.reduce((a, b) => a + b, 0) / values.length;
const zeros = (n) => new Float64Array(n);
function check(value, message) {
  if (!value) throw new Error(message);
}
function stream(seed, label) {
  // Separate, seeded Mulberry32 streams for choices, queues, weights, replay and sampling.
  let s = 2166136261;
  for (const c of String(seed) + "/" + label) s = Math.imul(s ^ c.charCodeAt(0), 16777619);
  return () => {
    let v = (s = (s + 0x6d2b79f5) | 0);
    v = Math.imul(v ^ (v >>> 15), v | 1);
    v ^= v + Math.imul(v ^ (v >>> 7), v | 61);
    return ((v ^ (v >>> 14)) >>> 0) / 4294967296;
  };
}
function shuffle(n, rng) {
  const values = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [values[i], values[j]] = [values[j], values[i]];
  }
  return values;
}
function softmax(a) {
  const top = Math.max(...a);
  const v = a.map((x) => Math.exp(x - top)),
    total = v.reduce((s, x) => s + x, 0);
  return v.map((x) => x / total);
}
function category(p, u) {
  for (let i = 0; i < p.length; i++) if ((u -= p[i]) < 0) return i;
  return p.length - 1;
}

class ByteNet {
  constructor(seed) {
    const rnd = stream(seed, "model");
    this.weights = [257 * W, G * W, G * W, G, G].map(zeros);
    this.grad = this.weights.map((x) => zeros(x.length));
    this.m = this.weights.map((x) => zeros(x.length));
    this.v = this.weights.map((x) => zeros(x.length));
    this.t = 0;
    for (const [k, tensor] of this.weights.entries())
      for (let i = 0; i < tensor.length; i++)
        tensor[i] = k
          ? (2 * rnd() - 1) / Math.sqrt(W)
          : 0.1 * Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
    this.h = zeros((LEN + 1) * W);
    this.dh = zeros((LEN + 1) * W);
    this.r = zeros(LEN * W);
    this.z = zeros(LEN * W);
    this.n = zeros(LEN * W);
    this.c = zeros(LEN * W);
    this.x = zeros(G);
    this.a = zeros(G);
    this.logits = zeros(N);
  }
  // Same r,z,n equations as the full trainer. The reset is applied after the recurrent affine.
  forwardStep(t, input) {
    const [e, xi, hh, bi, bh] = this.weights;
    const { h, x, a, r, z, n, c, logits } = this;
    const q = t * W,
      next = q + W,
      start = input * W;
    for (let j = 0; j < G; j++) {
      let f = bi[j],
        b = bh[j];
      for (let k = 0, i = j * W; k < W; k++, i++) {
        f += xi[i] * e[start + k];
        b += hh[i] * h[q + k];
      }
      x[j] = f;
      a[j] = b;
    }
    for (let j = 0; j < W; j++) {
      const i = q + j;
      r[i] = 1 / (1 + Math.exp(-x[j] - a[j]));
      z[i] = 1 / (1 + Math.exp(-x[W + j] - a[W + j]));
      c[i] = a[2 * W + j];
      n[i] = Math.tanh(x[2 * W + j] + r[i] * c[i]);
      h[next + j] = n[i] + z[i] * (h[i] - n[i]);
    }
    let max = -Infinity;
    for (let y = 0; y < N; y++) {
      let value = 0;
      for (let k = 0, i = y * W; k < W; k++, i++) value += e[i] * h[next + k];
      logits[y] = value;
      if (value > max) max = value;
    }
    return max;
  }
  // Each sequence is [context, target_0, ..., target_127]. Reset h for every window.
  sequence(seq, train) {
    const { h, dh, logits } = this;
    const e = this.weights[0],
      de = this.grad[0],
      steps = seq.length - 1;
    check(
      steps >= 1 && steps <= LEN && Number.isInteger(seq[0]) && seq[0] >= 0 && seq[0] <= 256,
      "Invalid context or length.",
    );
    h.fill(0, 0, W);
    if (train) dh.fill(0);
    let nll = 0;
    for (let t = 0; t < steps; t++) {
      const q = (t + 1) * W,
        top = this.forwardStep(t, seq[t]),
        y = seq[t + 1];
      check(Number.isInteger(y) && y >= 0 && y < N, "Expected a byte target.");
      const truth = logits[y];
      let sum = 0;
      for (let i = 0; i < N; i++) sum += logits[i] = Math.exp(logits[i] - top);
      nll += Math.log(sum) + top - truth;
      if (train) {
        for (let i = 0; i < N; i++) {
          const g = logits[i] / sum - Number(i === y);
          for (let k = 0, l = i * W; k < W; k++, l++) {
            de[l] += g * h[q + k];
            dh[q + k] += g * e[l];
          }
        }
      }
    }
    if (train) this.backward(seq);
    check(Number.isFinite(nll), "The model produced non-finite loss.");
    return nll / steps / Math.LN2;
  }
  backward(seq) {
    const { h, dh, r, z, n, c, x, a } = this;
    const [e, xi, hh] = this.weights;
    const [de, dxi, dhh, dbi, dbh] = this.grad;
    for (let t = seq.length - 2; t >= 0; t--) {
      const start = seq[t] * W,
        q = t * W;
      for (let j = 0; j < W; j++) {
        const i = q + j,
          g = dh[i + W],
          gn = g * (1 - z[i]) * (1 - n[i] * n[i]);
        dh[i] += g * z[i];
        x[j] = a[j] = gn * c[i] * r[i] * (1 - r[i]);
        x[W + j] = a[W + j] = g * (h[i] - n[i]) * z[i] * (1 - z[i]);
        x[2 * W + j] = gn;
        a[2 * W + j] = gn * r[i];
      }
      for (let j = 0; j < G; j++) {
        const f = x[j],
          b = a[j];
        dbi[j] += f;
        dbh[j] += b;
        for (let k = 0, l = j * W; k < W; k++, l++) {
          dxi[l] += f * e[start + k];
          dhh[l] += b * h[q + k];
          de[start + k] += f * xi[l];
          dh[q + k] += b * hh[l];
        }
      }
    }
  }
  batch(sequences) {
    for (const a of this.grad) a.fill(0);
    const losses = sequences.map((s) => this.sequence(s, true));
    const targets = sequences.reduce((n, x) => n + x.length - 1, 0);
    let squared = 0;
    for (const a of this.grad)
      for (let i = 0; i < a.length; i++) {
        a[i] /= targets;
        squared += a[i] * a[i];
      }
    const norm = Math.sqrt(squared),
      clip = Math.min(1, 1 / (norm + 1e-6));
    check(Number.isFinite(norm), "The model produced a non-finite gradient.");
    this.t++;
    const b1 = 1 - 0.9 ** this.t,
      b2 = 1 - 0.999 ** this.t;
    for (let k = 0; k < this.weights.length; k++) {
      const w = this.weights[k],
        d = this.grad[k],
        m = this.m[k],
        v = this.v[k];
      for (let i = 0; i < w.length; i++) {
        const g = d[i] * clip;
        m[i] = 0.9 * m[i] + 0.1 * g;
        v[i] = 0.999 * v[i] + 0.001 * g * g;
        w[i] = w[i] * (1 - 0.003 * 0.01) - (0.003 * (m[i] / b1)) / (Math.sqrt(v[i] / b2) + 1e-8);
      }
    }
    return { losses, norm };
  }
  sample(seed, block) {
    const prompt = "A small machine",
      rng = stream(seed, "generation");
    this.h.fill(0, 0, W);
    let t = 0;
    for (const b of [256, ...new TextEncoder().encode(prompt)]) this.forwardStep(t++, b);
    const out = [];
    for (let i = 0; i < 48; i++) {
      const ids = Array.from({ length: N }, (_, i) => i)
        .sort((a, b) => this.logits[b] - this.logits[a])
        .slice(0, 16);
      const byte = ids[category(softmax(ids.map((j) => this.logits[j] / 0.75)), rng())];
      out.push(byte);
      this.forwardStep(t++, byte);
    }
    return {
      prompt,
      block,
      text: new TextDecoder().decode(new Uint8Array(out)),
      hex: out.map((x) => x.toString(16).padStart(2, "0")).join(""),
    };
  }
}

// Only reviewed synthetic training passages from the built-in library are eligible.
// Keep eight whole documents per domain out of training for fresh controller probes.
function corpus(library) {
  check(
    library.namespace === "fixture" && library.split === "train",
    "Expected synthetic training passages.",
  );
  const training = [],
    probes = [],
    seen = new Set(),
    trainDocs = [],
    probeDocs = [];
  for (const source of domains) {
    const pool = [],
      probe = [];
    for (const p of library.passages) {
      check(
        p.split === "train" && p.revision === "original-v1",
        "Only synthetic training data is allowed.",
      );
      if (p.source_id !== source || seen.has(p.doc) || p.start !== 0) continue;
      const bytes = new TextEncoder().encode(p.text);
      if (bytes.length < LEN) continue;
      seen.add(p.doc);
      const held = probe.length < 8;
      (held ? probeDocs : trainDocs).push(p.doc);
      for (let i = 0; i + LEN <= bytes.length; i += LEN) {
        const seq = new Uint16Array(LEN + 1);
        seq[0] = i ? bytes[i - 1] : 256;
        seq.set(bytes.subarray(i, i + LEN), 1);
        (held ? probe : pool).push(seq);
        if (held) break;
      }
    }
    check(pool.length >= 64 && probe.length === 8, "Insufficient training or probe windows.");
    training.push(pool);
    probes.push(probe);
  }
  return { training, probes, trainDocs, probeDocs };
}

function probabilities(matrix) {
  const v = matrix.map((row) => avg(row) - P.penalty * Math.max(0, -Math.min(...row)));
  return softmax(v.map((x) => x / P.temperature)).map(
    (x) => (1 - P.exploration) * x + P.exploration / 3,
  );
}
class Learner {
  constructor(pack, seed, arm) {
    this.pack = pack;
    this.seed = seed;
    this.arm = arm;
    this.model = new ByteNet(seed);
    this.warm = shuffle(3, stream(seed, "warm"));
    this.rng = stream(seed, "selector");
    this.memory = stream(seed, "replay");
    this.matrix = domains.map(() => [0, 0, 0]);
    this.counts = [0, 0, 0];
    this.sizes = pack.training.map((x) => x.length);
    this.queues = domains.map((_, i) => this.makeQ(i, 0));
    this.stores = domains.map(() => new Map());
    this.current = this.probe();
  }
  probe() {
    return this.pack.probes.map((panel) =>
      avg(panel.map((seq) => this.model.sequence(seq, false))),
    );
  }
  makeQ(i, epoch) {
    return {
      cursor: 0,
      epoch,
      order: shuffle(this.sizes[i], stream(this.seed, "queue/" + i + "/" + epoch)),
    };
  }
  draw(block) {
    const forced = block <= 3;
    const p = forced
      ? domains.map((_, i) => Number(this.warm[block - 1] === i))
      : this.arm === "A"
        ? this.sizes.map((v) => v / this.sizes.reduce((a, b) => a + b, 0))
        : "BDE".includes(this.arm)
          ? domains.map(() => 1 / 3)
          : probabilities(this.matrix);
    const roll = forced ? null : this.rng();
    return {
      p,
      source: forced ? this.warm[block - 1] : category(p, roll),
      roll,
      forced,
      block,
      position: Math.max(block - 4, 0),
    };
  }
  update(draw, j) {
    const { source: i, block } = draw,
      step = (block - 1) * 8 + j + 1;
    const active = "DEFG".includes(this.arm),
      repeat = active && block > 3;
    const store = this.stores[i],
      ids = [];
    let q = this.queues[i];
    for (let k = 0; k < (repeat ? 7 : 8); k++) {
      if (q.cursor === q.order.length) q = this.queues[i] = this.makeQ(i, q.epoch + 1);
      ids.push(q.order[q.cursor++]);
    }
    let hit = null;
    if (repeat) {
      const eligible = [...store.keys()]
        .filter((k) => !ids.includes(k))
        .sort((a, b) => store.get(b).loss - store.get(a).loss || a - b);
      check(eligible.length, "No eligible replay window.");
      const n = eligible.length,
        weights = eligible.map((_, k) => 1 / Math.sqrt(k + 1));
      const sum = weights.reduce((a, b) => a + b, 0);
      const probabilities = weights.map((w) =>
        "EG".includes(this.arm) ? (0.8 * w) / sum + 0.2 / n : 1 / n,
      );
      const rank = category(probabilities, this.memory()),
        id = eligible[rank];
      ids.push(id);
      hit = {
        id,
        rank: rank + 1,
        age: step - store.get(id).last,
        eligible: n,
        p: probabilities[rank],
      };
    }
    const { losses } = this.model.batch(ids.map((k) => this.pack.training[i][k]));
    if (hit) hit.loss = losses[7];
    if (active) {
      ids.forEach((k, x) => {
        const old = store.get(k);
        const loss = old ? old.loss + 0.25 * (losses[x] - old.loss) : losses[x];
        store.set(k, { last: step, loss });
      });
      while (store.size > 256) store.delete(store.keys().next().value);
    }
    return { loss: avg(losses), hit };
  }
  observe(draw, updates) {
    const before = this.current,
      probe = (this.current = this.probe());
    const raw = probe.map((x, i) => before[i] - x),
      clipped = raw.map((x) => Math.max(-P.clip, Math.min(P.clip, x)));
    const row = (draw.source + Number(this.arm === "H")) % 3;
    this.matrix[row] = this.matrix[row].map((v, i) => (1 - P.alpha) * v + P.alpha * clipped[i]);
    this.counts[row]++;
    const { cursor, epoch } = this.queues[draw.source];
    return {
      ...draw,
      bytes: draw.block * 8192,
      before,
      probe,
      raw,
      clipped,
      row,
      matrix: this.matrix.map((r) => r.slice()),
      counts: this.counts.slice(),
      adaptive_p: probabilities(this.matrix),
      queue: { cursor, epoch },
      train: avg(updates.map((x) => x.loss)),
      replayed: updates.map((x) => x.hit).filter(Boolean),
    };
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { ByteNet, Learner, corpus, probabilities, category };
} else {
  let pack,
    main,
    ref,
    state,
    timer = null,
    mode = "idle",
    readyAt = 0,
    seq = 0;
  const post = (row) =>
    postMessage({ ...state, rows: row ? [row] : [], after: state.count - Number(!!row) });
  function create(m) {
    const cfg = m.settings;
    check(
      Number.isInteger(cfg.blocks) &&
        cfg.blocks >= 4 &&
        cfg.blocks <= 512 &&
        Number.isInteger(cfg.seed) &&
        cfg.seed >= 0 &&
        cfg.seed <= 2147483647 &&
        /^[A-H]$/.test(cfg.arm) &&
        typeof cfg.paired === "boolean" &&
        !(cfg.paired && cfg.arm === "B"),
      "Invalid session settings.",
    );
    if (m.library) pack = corpus(m.library);
    clearTimeout(timer);
    const key = String(++seq);
    main = new Learner(pack, cfg.seed, cfg.arm);
    ref = cfg.paired ? new Learner(pack, cfg.seed, "B") : null;
    state = {
      schema: "commons.live/1",
      engine: "worker",
      namespace: "fixture",
      settings: cfg,
      run: key,
      phase: "ready",
      pace: m.pace,
      policy: P,
      count: 0,
      initial: main.current,
      parameters: main.model.weights.reduce((n, a) => n + a.length, 0),
      width: W,
      sizes: main.sizes,
      sample: main.model.sample(cfg.seed, 0),
      seconds: 0,
      progress: 0,
      pending: null,
    };
    mode = "idle";
    readyAt = 0;
    post();
  }
  function fail(e) {
    clearTimeout(timer);
    mode = "idle";
    if (state) {
      state.phase = "error";
      state.error = e.message;
      post();
    } else postMessage({ fatal: e.message });
  }
  function schedule() {
    clearTimeout(timer);
    if (mode === "idle" || state.pending) return;
    timer = setTimeout(
      () => train().catch(fail),
      mode === "step" ? 0 : Math.max(0, readyAt + state.pace - performance.now()),
    );
  }
  async function block(learner, draw) {
    let updates = [];
    for (let i = 0; i < 8; i++) {
      updates.push(learner.update(draw, i));
      state.progress++;
      post();
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    return learner.observe(draw, updates);
  }
  async function train() {
    const t = performance.now(),
      n = state.count + 1;
    state.pending = main.draw(n);
    state.progress = 0;
    post();
    const row = await block(main, state.pending);
    if (ref) row.reference = await block(ref, ref.draw(n));
    state.pending = null;
    state.progress = 0;
    state.count = n;
    state.sample = main.model.sample(state.settings.seed, n);
    readyAt = performance.now();
    state.seconds += (readyAt - t) / 1000;
    if (n === state.settings.blocks) {
      state.phase = "complete";
      mode = "idle";
    } else if (mode !== "run") {
      state.phase = "paused";
      mode = "idle";
    }
    post(row);
    schedule();
  }
  self.onmessage = ({ data: m }) => {
    try {
      if (m.action === "init") {
        create(m);
        return;
      }
      if (!state || m.run !== state.run) return;
      if (m.action === "pace") {
        check(Number.isFinite(m.pace) && m.pace >= 0 && m.pace <= 10000, "Invalid pace.");
        state.pace = m.pace;
        post();
        schedule();
        return;
      }
      if (m.action === "pause" && state.phase === "running") {
        clearTimeout(timer);
        mode = "idle";
        state.phase = state.pending ? "pausing" : "paused";
        post();
        return;
      }
      if (m.action === "new" && !state.pending && mode === "idle") create(m);
      if (!["ready", "paused"].includes(state.phase) || !["new", "play", "step"].includes(m.action))
        return;
      mode = m.action === "step" ? "step" : "run";
      state.phase = "running";
      post();
      schedule();
    } catch (e) {
      fail(e);
    }
  };
}
