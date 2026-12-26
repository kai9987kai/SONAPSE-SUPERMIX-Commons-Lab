"""Separate split readers. Policies receive aggregates, never these objects."""

from bisect import bisect_right
from pathlib import Path
from .core import DOMAINS, filehash, read, rows, require


def _load(root, split):
    root = Path(root)
    hashes = read(root / "audit.json")["files"]
    data, meta = root / f"{split}.bin", root / f"{split}.jsonl"
    for p in (data, meta):
        require(filehash(p) == hashes[p.name], f"changed partition {p.name}")
    return data.read_bytes(), {d["id"]: d for d in rows(meta)}


def training_documents(root):
    data, docs = _load(root, "train")
    for d in docs.values():
        start = d["offset"]
        yield d, data[start : start + d["size"]]


class TrainingPool:
    """Integer window IDs are local to each source, ordered by stable ID and offset."""

    def __init__(self, root):
        self.data, docs = _load(root, "train")
        self.ends = [[] for _ in DOMAINS]
        self.docs = [[] for _ in DOMAINS]
        self.sizes = [0] * 3
        for d in docs.values():
            n = d["size"] // 128
            if n:
                i = DOMAINS.index(d["source_id"])
                self.sizes[i] += n
                self.ends[i].append(self.sizes[i])
                self.docs[i].append(d)

    def locate(self, i, w):
        require(0 <= w < self.sizes[i], "invalid window id")
        j = bisect_right(self.ends[i], w)
        return self.docs[i][j], (w - (self.ends[i][j - 1] if j else 0)) * 128

    def window(self, i, w):
        d, off = self.locate(i, w)
        start = d["offset"] + off
        # Supply just the preceding byte, if it belongs to this document.
        return self.data[start - int(off > 0) : start + 128], int(off > 0), 128


def _panel(root, kind):
    entries = read(Path(root) / "panels.json")[kind]
    data, docs = _load(root, "train" if kind == "calibration" else kind)
    by_source = {}
    for s in DOMAINS:
        windows = []
        for ident, off, n in entries[s]:
            d = docs[ident]
            require(d["source_id"] == s and off + n <= d["size"], "invalid panel entry")
            start = d["offset"] + off
            windows.append((data[start - int(off > 0) : start + n], int(off > 0), n))
        by_source[s] = windows
    return by_source


def development(root):
    return _panel(root, "dev")


def calibration(root):
    return _panel(root, "calibration")
