"""Version 1 bounded, little-endian portable package. No pickle or dynamic dispatch."""

import hashlib
import json
from pathlib import Path
import struct
import re
import numpy as np
from .core import canonical, require, MiB

MAGIC = b"COMMONS1"
MAX_SIZE = 8 * MiB
HEADER = 16384
FORMATS = ("fp32", "int8", "int4", "mixed")
CONTRACT = dict(
    version=1,
    endian="little",
    vocabulary="UTF-8 bytes 0..255",
    start=256,
    tie="embedding.weight[0:256]",
    gates="rzn",
    reset="after_hidden_affine",
    scales="per_row_f32_prefix",
    nibbles="low_first",
    bias="fp32",
)


def shapes(width, layers):
    require((width, layers) in ((96, 1), (320, 2)), "unsupported GRU")
    result = {"embedding.weight": [257, width]}
    for layer in range(layers):
        for kind in ("weight", "bias"):
            for side in ("ih", "hh"):
                result[f"gru.{kind}_{side}_l{layer}"] = [3 * width] + (
                    [width] if kind == "weight" else []
                )
    return result


def pack4(q):
    flat = np.asarray(q).reshape(-1)
    require(
        np.issubdtype(flat.dtype, np.integer) and (flat >= -7).all() and (flat <= 7).all(),
        "INT4 range",
    )
    v = flat.astype(np.uint8) & 15
    if len(v) % 2:
        v = np.append(v, np.uint8(0))
    return (v[::2] | (v[1::2] << 4)).tobytes()


def unpack4(data, count):
    require(len(data) == (count + 1) // 2, "INT4 size")
    b = np.frombuffer(data, dtype=np.uint8)
    require(count % 2 == 0 or int(b[-1]) < 16, "odd padding")
    out = np.empty(len(b) * 2, dtype=np.int8)
    out[::2] = b & 15
    out[1::2] = b >> 4
    out[out >= 8] -= 16
    require((out >= -7).all(), "reserved INT4 code")
    return out[:count]


def encode(a, bits):
    a = np.asarray(a, dtype="<f4")
    require(np.isfinite(a).all(), "non-finite tensor")
    if bits == 32:
        return a.tobytes(), a.copy()
    require(bits in (4, 8) and a.ndim == 2, "unsupported precision")
    qmax = (1 << (bits - 1)) - 1
    peak = np.max(np.abs(a), axis=1, keepdims=True)
    scale = np.where(peak == 0, 1, peak / qmax).astype("<f4")
    require((scale > 0).all(), "invalid scales")
    q = np.clip(np.rint(a / scale), -qmax, qmax).astype(np.int8)
    return scale.tobytes() + (pack4(q) if bits == 4 else q.tobytes()), q * scale


def precision(name, shape, fmt, upgrades):
    if len(shape) == 1 or fmt == "fp32":
        return 32
    return 8 if fmt == "int8" or (fmt == "mixed" and name in upgrades) else 4


def package(arrays, fmt, origin, upgrades=()):
    require(fmt in FORMATS, "unknown format")
    w = arrays["embedding.weight"].shape[1]
    layers = (len(arrays) - 1) // 4
    spec = shapes(w, layers)
    require(set(arrays) == set(spec), "unexpected tensors")
    payload = bytearray()
    desc = []
    dequant = {}
    for name, shape in spec.items():
        require(list(arrays[name].shape) == shape, "wrong tensor shape")
        bits = precision(name, shape, fmt, upgrades)
        data, dequant[name] = encode(arrays[name], bits)
        desc.append(dict(name=name, shape=shape, bits=bits, offset=len(payload), size=len(data)))
        payload.extend(data)
    head = canonical(
        dict(**CONTRACT, width=w, layers=layers, format=fmt, tensors=desc, source=origin)
    )
    require(len(head) <= HEADER, "header too long")
    raw = MAGIC + struct.pack("<I", len(head)) + head + payload
    return raw + hashlib.sha256(raw).digest(), dequant


def unpack(raw):
    require(44 < len(raw) <= MAX_SIZE and raw[:8] == MAGIC, "not a bounded COMMONS1 file")
    require(hashlib.sha256(raw[:-32]).digest() == raw[-32:], "package checksum mismatch")
    n = struct.unpack_from("<I", raw, 8)[0]
    require(0 < n <= HEADER and n + 44 < len(raw), "invalid header length")
    h = json.loads(raw[12 : 12 + n].decode("utf8"))
    require(
        isinstance(h, dict) and all(h.get(k) == v for k, v in CONTRACT.items()),
        "unsupported contract",
    )
    require(
        h.get("format") in FORMATS
        and isinstance(h.get("source"), str)
        and re.fullmatch("[0-9a-f]{64}", h["source"]),
        "invalid model identity",
    )
    require(type(h.get("width")) is int and type(h.get("layers")) is int, "invalid dimensions")
    spec = shapes(h["width"], h["layers"])
    data = memoryview(raw)[12 + n : -32]
    require(isinstance(h.get("tensors"), list) and len(h["tensors"]) == len(spec), "tensor count")
    offset = 0
    arrays = {}
    for (name, shape), t in zip(spec.items(), h["tensors"]):
        require(
            isinstance(t, dict)
            and t.get("name") == name
            and t.get("shape") == shape
            and t.get("offset") == offset,
            "invalid tensor name, shape or offset",
        )
        bits = t.get("bits")
        require(
            type(bits) is int
            and bits
            in (
                {4, 8}
                if h["format"] == "mixed" and len(shape) == 2
                else {precision(name, shape, h["format"], ())}
            ),
            "invalid tensor precision",
        )
        count = int(np.prod(shape))
        length = count * 4 if bits == 32 else 4 * shape[0] + (count * bits + 7) // 8
        require(t.get("size") == length and offset + length <= len(data), "invalid tensor extent")
        buf = data[offset : offset + length]
        if bits == 32:
            a = np.frombuffer(buf, "<f4").reshape(shape).copy()
        else:
            scale = np.frombuffer(buf, "<f4", shape[0]).reshape(-1, 1)
            require(np.isfinite(scale).all() and (scale > 0).all(), "invalid scale")
            qbuf = buf[4 * shape[0] :]
            q = np.frombuffer(qbuf, np.int8) if bits == 8 else unpack4(qbuf, count)
            require((q >= -127).all(), "reserved INT8 code")
            a = q.reshape(shape) * scale
        require(np.isfinite(a).all(), "non-finite weights")
        arrays[name] = a
        offset += length
    require(offset == len(data), "unreferenced payload")
    return h, arrays


def load_file(path):
    with Path(path).open("rb") as f:
        return unpack(f.read(MAX_SIZE + 1))


def network(arrays):
    import torch
    from .model import ByteGRU, cpu

    cpu()
    model = ByteGRU(large=len(arrays) > 5)
    model.load_state_dict({k: torch.from_numpy(a) for k, a in arrays.items()}, strict=True)
    return model.eval()


def load_model(path):
    return network(load_file(path)[1])
