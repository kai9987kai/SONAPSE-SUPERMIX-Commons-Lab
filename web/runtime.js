/* Dependency-free COMMONS1 reader and one-layer CPU reference. */
"use strict";
const Runtime = (() => {
  const assert = (ok, message) => {
    if (!ok) throw new Error(message);
  };
  const enc = new TextEncoder();
  const text = (data) => new TextDecoder("utf-8", { fatal: true }).decode(data);
  const hex = (bytes) => Array.from(bytes, (x) => x.toString(16).padStart(2, "0")).join("");
  async function sha(bytes) {
    return hex(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)));
  }
  const formats = ["fp32", "int8", "int4", "mixed"];
  async function parse(bytes) {
    assert(
      bytes.length > 44 && bytes.length <= 8388608 && text(bytes.slice(0, 8)) === "COMMONS1",
      "Choose a .commons v1 file up to 8 MiB.",
    );
    assert((await sha(bytes.slice(0, -32))) === hex(bytes.slice(-32)), "Model checksum failed.");
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const n = view.getUint32(8, true);
    assert(n <= 16384 && n + 44 < bytes.length, "Invalid header size.");
    const h = JSON.parse(text(bytes.slice(12, 12 + n)));
    assert(
      h.version === 1 && h.width === 96 && h.layers === 1,
      "This CPU reader supports a one-layer, width-96 v1 GRU only.",
    );
    assert(
      h.endian === "little" &&
        h.start === 256 &&
        h.vocabulary === "UTF-8 bytes 0..255" &&
        h.tie === "embedding.weight[0:256]" &&
        h.gates === "rzn" &&
        h.reset === "after_hidden_affine" &&
        h.scales === "per_row_f32_prefix" &&
        h.nibbles === "low_first" &&
        h.bias === "fp32" &&
        /^[0-9a-f]{64}$/.test(h.source) &&
        formats.includes(h.format),
      "Unsupported model contract.",
    );
    const names = [
      "embedding.weight",
      "gru.weight_ih_l0",
      "gru.weight_hh_l0",
      "gru.bias_ih_l0",
      "gru.bias_hh_l0",
    ];
    const tensors = [];
    let offset = 0;
    assert(Array.isArray(h.tensors) && h.tensors.length === 5, "Wrong tensor count.");
    for (const [j, t] of h.tensors.entries()) {
      const shape = j === 0 ? [257, 96] : j < 3 ? [288, 96] : [288];
      const rows = shape[0],
        count = rows * (shape[1] || 1),
        bits = t.bits;
      const allowed = j >= 3 ? [32] : { fp32: [32], int8: [8], int4: [4], mixed: [4, 8] }[h.format];
      assert(
        t.name === names[j] &&
          JSON.stringify(t.shape) === JSON.stringify(shape) &&
          allowed.includes(bits) &&
          t.offset === offset,
        "Invalid tensor layout.",
      );
      const length = bits === 32 ? 4 * count : rows * 4 + Math.ceil((count * bits) / 8);
      assert(
        t.size === length && offset + length <= bytes.length - 44 - n,
        "Invalid tensor length.",
      );
      const base = 12 + n + offset;
      const a = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        if (bits === 32) a[i] = view.getFloat32(base + i * 4, true);
        else {
          const scale = view.getFloat32(base + 4 * Math.floor(i / 96), true);
          assert(scale > 0 && Number.isFinite(scale), "Invalid scale.");
          let q = view.getInt8(base + rows * 4 + (bits === 4 ? i >> 1 : i));
          if (bits === 4) {
            q = (q >> (4 * (i % 2))) & 15;
            if (q >= 8) q -= 16;
          }
          assert(q > -(1 << (bits - 1)), "Invalid signed code.");
          a[i] = scale * q;
        }
        assert(Number.isFinite(a[i]), "Non-finite weight.");
      }
      tensors.push(a);
      offset += length;
    }
    assert(offset === bytes.length - 44 - n, "Unreferenced bytes.");
    return { h, tensors, size: bytes.length };
  }
  function machine(model) {
    const [e, wi, wh, bi, bh] = model.tensors;
    const hidden = new Float32Array(96),
      x = new Float64Array(288),
      r = new Float64Array(288);
    const sigmoid = (t) => 1 / (1 + Math.exp(-t));
    function step(byte) {
      const start = byte * 96;
      for (let i = 0; i < 288; i++) {
        let u = bi[i],
          v = bh[i];
        for (let j = 0, k = i * 96; j < 96; j++, k++) {
          u += wi[k] * e[start + j];
          v += wh[k] * hidden[j];
        }
        x[i] = u;
        r[i] = v;
      }
      for (let i = 0; i < 96; i++) {
        const reset = sigmoid(x[i] + r[i]);
        const update = sigmoid(x[i + 96] + r[i + 96]);
        const candidate = Math.tanh(x[i + 192] + reset * r[i + 192]);
        hidden[i] = candidate + update * (hidden[i] - candidate);
        assert(Number.isFinite(hidden[i]), "Non-finite hidden state.");
      }
    }
    function logits() {
      const z = new Float64Array(256);
      for (let b = 0; b < 256; b++) {
        let u = 0;
        for (let i = 0; i < 96; i++) u += e[b * 96 + i] * hidden[i];
        z[b] = u;
      }
      return z;
    }
    return { step, logits, hidden };
  }
  const ranked = (z) => Array.from(z.keys()).sort((a, b) => z[b] - z[a] || a - b);
  function trace(model, input) {
    const m = machine(model),
      hidden = [],
      logits = [],
      greedy = [];
    for (const b of input) {
      m.step(b);
      hidden.push(Array.from(m.hidden));
      logits.push(Array.from(m.logits()));
    }
    for (let i = 0; i < 24; i++) {
      const b = ranked(m.logits())[0];
      greedy.push(b);
      m.step(b);
    }
    return { hidden, logits, greedy };
  }
  function rng(seed) {
    let state = (seed ^ 0x7ac591b3) >>> 0;
    return () => {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      return state / 4294967296;
    };
  }
  function choose(z, temp, limit, random) {
    const ids = ranked(z).slice(0, limit);
    if (!temp) return ids[0];
    const p = ids.map((i) => Math.exp((z[i] - z[ids[0]]) / temp));
    let u = random() * p.reduce((a, b) => a + b, 0);
    for (let j = 0; j < ids.length; j++) if ((u -= p[j]) < 0) return ids[j];
    return ids.at(-1);
  }
  // Count bytes outside valid UTF-8 sequences, including truncated final bytes.
  // Counting display replacement characters would miss partial sequences and
  // also miscount a deliberately generated, valid U+FFFD.
  function invalidBytes(raw) {
    let n = 0;
    for (let i = 0; i < raw.length; ) {
      const lead = raw[i];
      if (lead < 128) {
        i++;
        continue;
      }
      const width = lead < 194 || lead > 244 ? 0 : lead < 224 ? 2 : lead < 240 ? 3 : 4;
      let valid = width > 0 && i + width <= raw.length;
      for (let j = 1; valid && j < width; j++) {
        const x = raw[i + j];
        valid = x >= 128 && x <= 191;
        if (j === 1)
          valid =
            valid &&
            !(
              (lead === 224 && x < 160) ||
              (lead === 237 && x > 159) ||
              (lead === 240 && x < 144) ||
              (lead === 244 && x > 143)
            );
      }
      if (valid) i += width;
      else {
        n++;
        i++;
      }
    }
    return n;
  }
  return {
    assert,
    sha,
    parse,
    trace,
    machine,
    rng,
    choose,
    ranked,
    hex,
    enc,
    formats,
    invalidBytes,
  };
})();
if (typeof module !== "undefined") module.exports = Runtime;
