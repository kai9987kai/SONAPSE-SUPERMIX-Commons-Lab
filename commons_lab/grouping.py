"""Deterministic bottom-k candidates. Union edges use the actual shingle sets."""

from collections import Counter, defaultdict
from heapq import nsmallest
from functools import lru_cache
from hashlib import blake2b
from zlib import crc32
import numpy as np
from .core import CFG, digest
from .rights import tokens, normalized_url


def shingles(text):
    words = tokens(text)
    k = CFG["quality"]["shingle"]
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def split_of(group_id):
    bucket = int(digest([CFG["split"], group_id])[:16], 16) % 100
    for name, pct in zip(("train", "probe", "dev", "test"), CFG["split_percent"]):
        if bucket < pct:
            return name
        bucket -= pct
    raise ValueError("split fractions")


def _rolling(a, w, reduce):
    """Linear-time sliding extrema from block prefixes and suffixes."""
    blocks = np.pad(a, (0, (-len(a)) % w)).reshape(-1, w)
    prefix = reduce.accumulate(blocks, axis=1).ravel()
    suffix = reduce.accumulate(blocks[:, ::-1], axis=1)[:, ::-1].ravel()
    n = len(a) - w + 1
    return reduce(suffix[:n], prefix[w - 1 : w - 1 + n])


def anchors(data):
    """Every shared 512-byte substring has a common anchor among its first 128 positions.

    Find minima of overlapping 8-byte keys. Keep all ties. Use the following
    384 bytes for grouping, allowing conservative grouping of shorter overlaps too.
    """
    width = CFG["quality"]["anchor_window"]
    span = CFG["quality"]["shared_span"] - width
    if len(data) < span + width:
        return
    keys = np.ndarray((len(data) - 7,), dtype="<u8", buffer=data, strides=(1,)) * np.uint64(
        0x9E3779B97F4A7C15
    )
    minima = _rolling(keys, width, np.minimum)
    maxima = _rolling(np.pad(minima, width - 1), width, np.maximum)
    last = len(data) - span + 1
    for pos in np.flatnonzero(keys[:last] == maxima[:last]):
        yield blake2b(data[pos : pos + span], digest_size=16).digest()


def group(docs):
    docs.sort(key=lambda d: (d["id"], d["raw_sha256"], d["line"]))
    parents = list(range(len(docs)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    counts = Counter()

    def join(i, j, reason):
        a, b = root(i), root(j)
        if a != b:
            parents[max(a, b)] = min(a, b)
            counts[reason] += 1

    exact, urls, posts, sizes = {}, {}, defaultdict(list), {}
    retained = []
    rejected = []

    @lru_cache(maxsize=48)
    def previous(index):
        return shingles(docs[index]["text"])

    threshold = CFG["quality"]["jaccard"]
    bound = CFG["quality"]["near_candidates"]
    for i, doc in enumerate(docs):
        url = normalized_url(doc["url"])
        if url:
            join(i, urls.setdefault(url, i), "url")
        prev = exact.setdefault(doc["content_sha256"], i)
        if prev != i:
            join(i, prev, "exact")
            rejected.append(doc)
            continue
        retained.append(doc)
        grams = shingles(doc["text"])
        sizes[i] = len(grams)
        # CRC collisions here can only add candidates. Final comparison uses strings.
        sketch = nsmallest(24, {crc32(g.encode()) for g in grams})
        candidates = Counter()
        for h in sketch:
            for j in posts[h][-bound:]:
                if min(sizes[j], sizes[i]) >= threshold * max(sizes[j], sizes[i]):
                    candidates[j] += 1
            posts[h].append(i)
        for j, _ in candidates.most_common(bound):
            if root(i) == root(j):
                continue
            other = previous(j)
            counts["candidate_checks"] += 1
            if len(grams & other) >= threshold * len(grams | other):
                join(i, j, "near")
    previous.cache_clear()
    posts.clear()
    owner = {}
    for i, d in enumerate(docs):
        for anchor in anchors(d["text"].encode()):
            join(i, owner.setdefault(anchor, i), "shared_passage")
    counts["distinct_anchors"] = len(owner)
    for i, d in enumerate(docs):
        d["group_id"] = docs[root(i)]["id"]
        d["split"] = split_of(d["group_id"])
    return retained, rejected, counts


def shared_spans(docs):
    """Post-group aligned byte-span audit, retaining digests only."""
    w = CFG["quality"]["shared_span"]
    seen = {}
    stats = Counter()
    examples = []
    for d in docs:
        data = d["text"].encode()
        for offset in range(0, len(data) - w + 1, 128):
            key = blake2b(data[offset : offset + w], digest_size=16).digest()
            other = seen.setdefault(key, d)
            if other["group_id"] != d["group_id"]:
                stats["shared_across_groups"] += 1
                if other["split"] != d["split"]:
                    stats["shared_across_splits"] += 1
                    if len(examples) < 10:
                        examples.append([other["id"], d["id"], key.hex()])
    return {"counts": dict(stats), "examples": examples, "stride": 128, "length": w}
