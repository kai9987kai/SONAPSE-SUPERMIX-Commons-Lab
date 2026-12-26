"""Training-only passage library. No model calls, no plug-ins and no remote search."""

from pathlib import Path
from statistics import median
from collections import Counter
from contextlib import closing
import os
import json
import re
import sqlite3
import tempfile
import time
from .core import ROOT, MiB, DOMAINS, canonical, digest, read, require, write, filehash, Timer
from .readers import training_documents
from .stage import audit

WIDTH = 560
STRIDE = 440
MAX_INDEX_JSON = 4 * MiB


def tokens(query):
    return re.findall(r"[^\W_]+", query.lower(), flags=re.UNICODE)


def terms(query):
    require(isinstance(query, str) and 0 < len(query) <= 180, "use up to 12 words, 180 characters")
    words = list(dict.fromkeys(tokens(query)))
    require(
        len(words) <= 12 and all(len(w) <= 64 for w in words),
        "use up to 12 words, 180 characters",
    )
    return words


def passages(meta, data):
    text = data.decode("utf8")
    keep = (
        "source_id",
        "upstream_id",
        "title",
        "url",
        "authors",
        "licence_normalised",
        "licence_raw",
        "provenance",
        "revision",
        "changes",
    )
    require(meta["split"] == "train", "cannot index holdout")
    base = {k: meta[k] for k in keep}
    for start in range(0, len(text), STRIDE):
        snippet = text[start : start + WIDTH]
        end = start + len(snippet)
        yield dict(
            **base,
            doc=meta["id"],
            start=start,
            end=end,
            id=f"{meta['id']}@{start}-{end}",
            split="train",
            text=snippet,
        )
        if end == len(text):
            break


def build_index(data, out, force_lexical=False):
    data, out = Path(data), Path(out)
    a = audit(data)
    destinations = [out, *(out.with_suffix(f".{k}.json") for k in ("review", "passages", "index"))]
    for path in destinations:
        require(
            not path.exists() and not path.is_symlink(),
            f"{path.name} exists, choose another index name",
        )
    out.parent.mkdir(exist_ok=True, parents=True)
    timer = Timer()
    meta = dict(
        schema="commons.passages/1",
        data_id=a["identity"],
        split="train",
        namespace=a["namespace"],
        offset="Unicode code points",
        limit=MAX_INDEX_JSON,
    )
    size = [0] * 3
    subset = []
    review = []
    n = 0
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        target = Path(tmp) / "index.sqlite"
        with closing(sqlite3.connect(target)) as db:
            db.executescript(
                "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;"
                "CREATE TABLE docs(doc TEXT PRIMARY KEY, meta TEXT NOT NULL);"
                "CREATE TABLE chunks(doc TEXT, start INTEGER, end INTEGER, body TEXT);"
                "CREATE TABLE settings(metadata TEXT);"
            )
            engine = "lexical"
            if not force_lexical:
                try:
                    db.execute(
                        "CREATE VIRTUAL TABLE ft USING fts5(body,content='chunks',content_rowid='rowid')"
                    )
                    engine = "fts5"
                except sqlite3.OperationalError as exc:
                    if "no such module" not in str(exc).lower():
                        raise
            for d, b in training_documents(data):
                db.execute("INSERT INTO docs VALUES(?,?)", (d["id"], canonical(d).decode()))
                j = DOMAINS.index(d["source_id"])
                for p in passages(d, b):
                    db.execute(
                        "INSERT INTO chunks VALUES(?,?,?,?)",
                        (p["doc"], p["start"], p["end"], p["text"]),
                    )
                    n += 1
                    if p["start"] == 0 and size[j] < (MAX_INDEX_JSON - 10000) // 3:
                        length = len(canonical(p)) + 1
                        if size[j] + length <= (MAX_INDEX_JSON - 10000) // 3:
                            size[j] += length
                            subset.append(p)
                            if sum(r["source_id"] == d["source_id"] for r in review) < 6:
                                review.append(
                                    dict(
                                        source_id=d["source_id"],
                                        evidence_id=p["id"],
                                        query="",
                                        answer="",
                                        alternative_evidence_reviewed=False,
                                        reviewer="",
                                    )
                                )
            if engine == "fts5":
                db.execute("INSERT INTO ft(ft) VALUES('rebuild')")
            db.execute(
                "INSERT INTO settings VALUES(?)", (canonical(dict(meta, engine=engine)).decode(),)
            )
            db.commit()
        os.replace(target, out)
    bundle = dict(meta, passages=subset)
    bundle["digest"] = digest(bundle)
    require(len(canonical(bundle)) < MAX_INDEX_JSON, "disk index export too large")
    write(out.with_suffix(".passages.json"), bundle)
    write(out.with_suffix(".review.json"), review)
    result = dict(
        **meta,
        engine=engine,
        count=n,
        disk_passages=len(subset),
        sqlite_bytes=out.stat().st_size,
        sha256=filehash(out),
        cost=timer.result(),
    )
    write(out.with_suffix(".index.json"), result)
    return result


def overlap(words, body):
    c = Counter(tokens(body))
    return sum(c[w] for w in words) / max(1, sum(c.values())) if all(w in c for w in words) else 0.0


def search(index, query, lexical=False, withheld=None):
    words = terms(query)
    if not words:
        return []
    with closing(sqlite3.connect(Path(index).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        settings = json.loads(db.execute("SELECT metadata FROM settings").fetchone()[0])
        require(settings["split"] == "train", "wrong index")
        exclusion = withheld or ""
        if settings["engine"] == "fts5" and not lexical:
            match = " AND ".join('"' + w + '"' for w in words)
            data = db.execute(
                "SELECT c.doc,c.start,c.end,c.body,-bm25(ft) FROM ft "
                "JOIN chunks c ON c.rowid=ft.rowid WHERE ft MATCH ? AND c.doc<>? "
                "ORDER BY bm25(ft),c.doc,c.start",
                (match, exclusion),
            )
            method = "fts5"
        else:
            candidates = db.execute(
                "SELECT doc,start,end,body FROM chunks WHERE doc<>?", (exclusion,)
            )
            data = sorted(
                (
                    (doc, start, end, body, value)
                    for doc, start, end, body in candidates
                    if (value := overlap(words, body)) > 0
                ),
                key=lambda row: (-row[-1], row[0], row[1]),
            )
            method = "lexical"
        result = []
        seen = set()
        for doc, start, end, text, value in data:
            if doc in seen:
                continue
            seen.add(doc)
            d = json.loads(db.execute("SELECT meta FROM docs WHERE doc=?", (doc,)).fetchone()[0])
            require(d["split"] == "train", "unexpected indexed holdout")
            result.append(
                dict(
                    doc=doc,
                    id=f"{doc}@{start}-{end}",
                    score=value,
                    method=method,
                    start=start,
                    end=end,
                    text=text,
                    **{
                        k: d[k]
                        for k in (
                            "title",
                            "url",
                            "authors",
                            "source_id",
                            "licence_raw",
                            "licence_normalised",
                            "revision",
                            "provenance",
                            "changes",
                        )
                    },
                )
            )
            if len(result) == 3:
                break
    return result


def brief(query, hits):
    return dict(
        schema="commons.references/1",
        kind="retrieved training passages",
        query=query,
        evidence=hits,
        abstain=not hits,
        terms="Each extract retains its source terms. Review before external use.",
    )


def adapt_example(query, evidence_ids, available):
    """Local paired-question adapter. Never infer an answer from an absent evidence ID."""
    terms(query)
    ids = list(dict.fromkeys(evidence_ids))
    requested = set(ids)
    match = {}
    for p in available:
        if p["id"] in requested:
            require(
                p["split"] == "train" and p["id"] not in match, "ambiguous or non-training evidence"
            )
            match[p["id"]] = p
    require(set(match) == requested, "unavailable evidence")
    return brief(query, [match[k] for k in ids])


def benchmark(data, index):
    require(
        read(Path(data) / "audit.json")["namespace"] == "fixture",
        "no independently judged real queries, use the local review queue",
    )
    gold = read(ROOT / "configs/questions.json")
    docs = {
        (d["source_id"], d["upstream_id"]): (d["id"], b.decode("utf8"))
        for d, b in training_documents(data)
    }
    results = {}
    for lexical in (False, True):
        cases = []
        delays = []
        for domain, number, question, query, answer in gold:
            doc, text = docs[domain, number]
            tag = query.split()[0].casefold()
            require(answer in text and tag in text.casefold(), "bad answer key")
            require(
                not any(tag in other.casefold() for k, other in docs.values() if k != doc),
                "alternative fixture evidence found",
            )
            pair = []
            for missing in (False, True):
                t = time.perf_counter()
                hits = search(index, query, lexical, doc if missing else None)
                delays.append(1000 * (time.perf_counter() - t))
                pair.append(hits)
            cases.append(
                dict(
                    question=question,
                    query=query,
                    answer=answer,
                    doc=doc,
                    found=any(h["doc"] == doc and answer in h["text"] for h in pair[0]),
                    abstained=not pair[1],
                    coverage=int(bool(pair[0])) + int(bool(pair[1])),
                )
            )
        n = len(cases)
        results["overlap" if lexical else "default"] = dict(
            cases=cases,
            pairs=n,
            recall3=sum(c["found"] for c in cases) / n,
            abstention=sum(c["abstained"] for c in cases) / n,
            coverage=sum(c["coverage"] for c in cases) / (2 * n),
            median_ms=median(delays),
        )
    return results
