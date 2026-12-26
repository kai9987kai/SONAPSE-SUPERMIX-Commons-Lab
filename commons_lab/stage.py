"""Stream, filter and freeze. This is the only operation that partitions original text."""

from collections import Counter, defaultdict
from pathlib import Path
import random
import gzip
import os
import tempfile
import shutil
import zlib

from . import acquire
from .core import (
    CFG,
    DOMAINS,
    canonical,
    digest,
    derive,
    read,
    filehash,
    require,
    write,
    atomic,
    MiB,
)
from .fixtures import create
from .grouping import group, shared_spans, split_of
from .rights import adapt

SPLITS = ("train", "probe", "dev", "test")


def spans(docs, domain, kind, amount):
    """Round-robin groups, then documents, then circular non-overlapping windows."""
    queues = defaultdict(list)
    part = "train" if kind == "calibration" else kind
    full = kind in ("probe", "calibration")
    for d in docs:
        if d["split"] != part or d["source_id"] != domain:
            continue
        n = (d["size"] + (0 if full else 127)) // 128
        if n:
            queues[d["group_id"]].append([d["id"], d["size"], n, derive(kind, d["id"]) % n, 0])
    rng = random.Random(derive(CFG["split"], domain, kind))
    groups = sorted(queues)
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(queues[g])
    result = []
    while groups and amount:
        next_groups = []
        for g in groups:
            q = queues[g]
            item = q.pop(0)
            ident, size, n, start, used = item
            offset = ((start + used) % n) * 128
            take = min(amount, 128, size - offset)
            result.append([ident, offset, take])
            amount -= take
            if amount == 0:
                break
            item[-1] += 1
            if used + 1 < n:
                q.append(item)
            if q:
                next_groups.append(g)
        groups = next_groups
    return result


def prepare(cache, out, fixture=False, reduced=False):
    cache, out = Path(cache), Path(out)
    require(
        not out.exists() or not any(out.iterdir()), "output exists, use a fresh folder or audit it"
    )
    if fixture:
        require(
            not cache.exists() or not any(cache.iterdir()),
            "fixture archives need an empty namespace",
        )
        inputs = create(cache)
    else:
        inputs = acquire.sources()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="staging-") as tmp:
        root = Path(tmp) / "pack"
        root.mkdir()
        result = build(cache, root, inputs, fixture, reduced)
        if out.exists():
            out.rmdir()
        os.replace(root, out)
    return result


def build(cache, root, inputs, fixture, reduced):
    docs, excluded, verified = [], [], {}
    compressed = 0
    budget = [0]
    for item in inputs:
        path = cache / item["file"]
        if reduced and not path.exists():
            continue
        compressed += path.stat().st_size
        require(compressed <= acquire.PACK_LIMIT, "compressed pack limit exceeded")
        require(filehash(path) == item["sha256"], f"archive checksum mismatch: {path}")
        s = item["id"]
        verified[s] = item
        try:
            for line, h, record, error in acquire.records(path, budget):
                if not error:
                    try:
                        doc = adapt(record, item, line, h)
                        canonical({k: v for k, v in doc.items() if k != "text"})
                        docs.append(doc)
                        continue
                    except UnicodeError:
                        error = "invalid_utf8"
                    except (ValueError, TypeError, RecursionError) as exc:
                        error = str(exc) if str(exc).isidentifier() else "bad_schema"
                excluded.append(dict(source=s, line=line, raw_sha256=h, reason=error))
        except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
            raise ValueError(f"truncated or invalid gzip {item['file']}") from exc
    require(verified and docs, "no eligible input")
    require(shutil.disk_usage(root).free > budget[0] + 64 * MiB, "insufficient free disk")
    docs, removed, edges = group(docs)
    for d in removed:
        excluded.append(
            dict(
                source=d["source_id"],
                line=d["line"],
                raw_sha256=d["raw_sha256"],
                reason="exact_duplicate",
                group_id=d["group_id"],
            )
        )
    shared = shared_spans(docs)
    namespace = "fixture" if fixture else ("real" if len(verified) == 3 else "reduced")
    targets = CFG["panels"]["fixture" if fixture else "real"]
    panel = {kind: {s: spans(docs, s, kind, n) for s in verified} for kind, n in targets.items()}
    stats, short = {}, []
    sample = []
    for split in SPLITS:
        section = [d for d in docs if d["split"] == split]
        with (root / f"{split}.bin").open("wb") as f, (root / f"{split}.jsonl").open("wb") as meta:
            for d in section:
                d["offset"] = f.tell()
                text = d.pop("text")
                f.write(text.encode("utf8"))
                meta.write(canonical(d) + b"\n")
                if split == "train":
                    if d["size"] < 128:
                        short.append(
                            {"id": d["id"], "reason": "too_short_for_training", "size": d["size"]}
                        )
                    if sum(x["source_id"] == d["source_id"] for x in sample) < 3:
                        sample.append(dict(d, excerpt=text[:160]))
        stats[split] = {}
        for s in verified:
            chosen = [d for d in section if d["source_id"] == s]
            total = sum(d["size"] for d in chosen)
            valid = sum(d["size"] // 128 * 128 for d in chosen) if split == "train" else total
            stats[split][s] = {
                "documents": len(chosen),
                "groups": len({d["group_id"] for d in chosen}),
                "bytes": total,
                "valid": valid,
                "dropped": total - valid,
                "licences": dict(Counter(d["licence_normalised"] for d in chosen)),
                "flags": dict(Counter(f for d in chosen for f in d["quality_flags"])),
            }
    atomic(root / "exclusions.jsonl", b"".join(canonical(d) + b"\n" for d in excluded))
    write(root / "short.json", short)
    write(root / "audit_sample.json", sample)
    write(root / "panels.json", panel)
    compact = [
        {
            k: d[k]
            for k in ("id", "group_id", "source_id", "split", "size", "offset", "content_sha256")
        }
        for d in docs
    ]
    write(root / "manifest.json", compact)
    files = {p.name: filehash(p) for p in sorted(root.iterdir())}
    reasons = {
        s: dict(Counter(e["reason"] for e in excluded if e["source"] == s)) for s in verified
    }
    result = dict(
        version=1,
        namespace=namespace,
        inputs=verified,
        compressed=compressed,
        decoded=budget[0],
        counts=stats,
        edges=dict(edges),
        shared=shared,
        exclusions=reasons,
        short=len(short),
        files=files,
        split=digest(compact),
        panels=digest(panel),
        seed=CFG["split"],
        quality=CFG["quality"],
    )
    result["identity"] = digest(result)
    write(root / "audit.json", result)
    return result


def audit(root, comparison=False):
    root = Path(root)
    a = read(root / "audit.json")
    require(
        a["identity"] == digest({k: v for k, v in a.items() if k != "identity"}),
        "altered data receipt",
    )
    for name in ("manifest.json", "panels.json"):
        require(filehash(root / name) == a["files"][name], f"changed {name}")
    docs = read(root / "manifest.json")
    panels = read(root / "panels.json")
    require(a["split"] == digest(docs) and a["panels"] == digest(panels), "changed split/panel")
    index = {d["id"]: d for d in docs}
    require(
        len(index) == len(docs) and sorted(index) == list(index), "unsorted or duplicate documents"
    )
    require(len({d["content_sha256"] for d in docs}) == len(docs), "exact copy retained")
    group_splits = {}
    for d in docs:
        g = d["group_id"]
        require(
            group_splits.setdefault(g, d["split"]) == d["split"] == split_of(g), "split leakage"
        )
    if comparison:
        require(
            not a["shared"]["counts"].get("shared_across_splits"), "unresolved shared 512-byte span"
        )
        require(
            a["namespace"] in ("fixture", "real") and set(a["inputs"]) == set(DOMAINS),
            "three verified inputs required",
        )
        if a["namespace"] == "real":
            require(a["inputs"] == {i["id"]: i for i in acquire.sources()}, "uncertified sources")
        for s in DOMAINS:
            require(a["counts"]["train"][s]["valid"] >= 64 * 128, "warm-up coverage")
            for split in SPLITS:
                require(
                    a["counts"][split][s]["groups"] >= 2, f"insufficient {split} groups for {s}"
                )
    targets = CFG["panels"]["fixture" if a["namespace"] == "fixture" else "real"]
    require(set(panels) == set(targets), "missing panel")
    for kind, by_domain in panels.items():
        require(set(by_domain) == set(a["inputs"]), "missing panel source")
        for s, entries in by_domain.items():
            valid = 0
            seen = set()
            for ident, off, n in entries:
                d = index[ident]
                require(
                    d["source_id"] == s
                    and d["split"] == ("train" if kind == "calibration" else kind),
                    "incorrect panel split",
                )
                require(
                    0 <= off
                    and off % 128 == 0
                    and 0 < n <= 128
                    and off + n <= d["size"]
                    and (ident, off) not in seen,
                    "overlap or invalid span",
                )
                if kind in ("probe", "calibration"):
                    require(n == 128, "partial probe")
                valid += n
                seen.add((ident, off))
            if comparison:
                require(valid == targets[kind], f"insufficient targets on {kind}/{s}")
    return a
