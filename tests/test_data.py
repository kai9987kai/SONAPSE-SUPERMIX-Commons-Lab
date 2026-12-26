import gzip
import io
import socket
import shutil
import pytest
from commons_lab import acquire
from commons_lab.core import DOMAINS, read, write, sha, canonical
from commons_lab.rights import adapt, licence, quality
from commons_lab.fixtures import record
from commons_lab.grouping import group, shared_spans
from commons_lab.stage import audit, spans
from commons_lab.readers import TrainingPool, calibration
from commons_lab.retrieval import build_index


def src(s="pep"):
    return dict(id=s, file="named.gz", revision="1")


def test_no_network(tmp_path):
    with pytest.raises(PermissionError):
        socket.create_connection(("example.invalid", 443))
    with pytest.raises(ValueError, match="missing from offline"):
        acquire.fetch(tmp_path, offline=True)
    pins = acquire.sources()
    pins[0]["revision"] = "main"
    write(tmp_path / "bad.json", pins)
    with pytest.raises(ValueError, match="pinned"):
        acquire.sources(tmp_path / "bad.json")


def test_quarantine_transfer(tmp_path, monkeypatch):
    out = tmp_path / "pack.gz"
    with pytest.raises(ValueError, match="SHA-256"):
        acquire.transfer(io.BytesIO(b"wrong"), out, sha(b"correct"), [0])
    assert not out.exists() and len(list(tmp_path.glob("*.quarantine"))) == 1
    assert acquire.transfer(io.BytesIO(b"abc"), out, sha(b"abc"), [0]) == 3
    monkeypatch.setattr(acquire, "PACK_LIMIT", 4)
    budget = [2]
    with pytest.raises(ValueError, match="compressed pack"):
        acquire.transfer(io.BytesIO(b"too long"), out, "bad", budget)
    assert budget == [5] and out.read_bytes() == b"abc"


def test_checked_offline_pack(tmp_path, monkeypatch):
    srcdir = tmp_path / "source"
    srcdir.mkdir()
    inputs = []
    for s in DOMAINS:
        data = gzip.compress(canonical(record(s, 0)))
        inputs.append(
            {"file": s + ".gz", "id": s, "sha256": sha(data), "repo": "none", "revision": "frozen"}
        )
        (srcdir / (s + ".gz")).write_bytes(data)
    monkeypatch.setattr(acquire, "sources", lambda *_: inputs)
    out = tmp_path / "cache"
    assert acquire.fetch(out, from_dir=srcdir, offline=True)["status"] == "complete"
    (out / "pep.gz").write_bytes(b"broken")
    result = acquire.fetch(out, offline=True, reduced=True)
    assert result["status"] == "reduced diagnostic only" and len(result["verified"]) == 2
    assert acquire.fetch(out, from_dir=srcdir, offline=True)["status"] == "complete"


def test_record_bounds_and_truncation(tmp_path, monkeypatch):
    f = tmp_path / "archive.gz"
    raw = b"not json\n\xff\n" + b"z" * 72 + b"\n{}\n"
    f.write_bytes(gzip.compress(raw))
    monkeypatch.setattr(acquire, "RECORD_LIMIT", 12)
    budget = [0]
    assert [row[-1] for row in acquire.records(f, budget)] == [
        "invalid_json",
        "invalid_utf8",
        "record_size",
        None,
    ]
    assert budget == [len(raw)]
    f.write_bytes(f.read_bytes()[:-5])
    with pytest.raises(EOFError):
        list(acquire.records(f, [0]))
    monkeypatch.setattr(acquire, "DECODE_LIMIT", 9)
    with pytest.raises(ValueError, match="decoded pack"):
        list(acquire.records(f, [0]))


@pytest.mark.parametrize("s", ["oer", "pep", "pdr"])
def test_schema_and_attribution(s):
    row = record(s, 1)
    row["author"] = "Sky"
    row["metadata"]["authors"] = [{"name": "Kai"}, "Rowan"]
    row["text"] = "  ÀÉ\r\n    return 0001\r"
    row["metadata"].pop("title")
    d = adapt(row, src(s), 2, "h")
    assert d["upstream_id"] == "0001" and d["title"] == ""
    assert d["authors"] == ["Sky", "Kai", "Rowan"] and d["text"] == "  ÀÉ\n    return 0001\n"
    for value in ("Unknown", "CC BY-NC 4.0", ["Public Domain", "CC0"], {"name": "CC0"}):
        with pytest.raises(ValueError):
            adapt(dict(row, licence=value), src(s), 2, "h")
    row["metadata"]["authors"] = []
    del row["author"]
    with pytest.raises(ValueError, match="attribution"):
        adapt(row, src(s), 2, "h")


def test_terms_and_flags():
    assert (
        licence(
            "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/"
        )
        == "CC-BY-SA-4.0"
    )
    assert licence("CC0") == "CC0-1.0" and licence("Public Domain") == "PD"
    with pytest.raises(ValueError, match="conflicting_terms"):
        licence("Creative Commons - Attribution - https://creativecommons.org/licenses/by-sa/4.0/")
    assert "possible_personal" in quality("Name user@example.org")
    assert "commercial_or_link_spam" in quality("Buy now")
    assert "boilerplate" in quality("A\n" * 12)
    assert "navigation" in quality("home / next")
    with pytest.raises(ValueError, match="markup_only"):
        quality("<nav><br></nav>")


def test_cross_source_chain_and_order():
    def build(reverse=False):
        docs = []
        text = " ".join("word" + str(i) for i in range(190))
        for j, (s, t, u) in enumerate(
            [
                ("oer", text, "a"),
                ("pep", text, "b"),
                ("pdr", text.replace("word35 ", "apple "), "c"),
                ("pep", "A short note", "c/?utm_campaign=a"),
            ]
        ):
            row = record(s, j)
            row["text"] = t
            row["metadata"]["url"] = "https://example.org/" + u
            docs.append(adapt(row, src(s), j, str(j)))
        return group(docs[::-1] if reverse else docs)

    retained, dups, counts = build()
    assert len(dups) == 1 and len(retained) == 3
    assert len({d["group_id"] for d in retained + dups}) == 1
    assert counts["near"] and counts["url"]
    assert build(True) == build()
    retained[0].update(text="z" * 600, group_id="x", split="test")
    retained[1].update(text="z" * 600, group_id="y", split="train")
    assert shared_spans(retained)["counts"]["shared_across_splits"] > 0


def test_shifted_long_passage():
    import random
    from commons_lab.grouping import anchors

    rng = random.Random(519)
    shared = rng.randbytes(512)
    keys = set(anchors(shared))
    assert keys
    for shift in range(0, 180, 3):
        assert keys & set(anchors(rng.randbytes(shift) + shared + rng.randbytes(30)))
    rows = []
    for i, s in enumerate(DOMAINS):
        row = record(s, 100 + i)
        row["text"] = (
            ("here " * i)
            + "".join(chr(97 + x % 26) for x in shared)
            + ("other words " * 100 * (i + 1))
        )
        rows.append(adapt(row, src(s), 1, s))
    kept, _, counts = group(rows)
    assert len({d["group_id"] for d in kept}) == 1
    assert counts["shared_passage"] > 0


def test_frozen_group_panels(fixture_data, tmp_path):
    info = audit(fixture_data, True)
    assert info["edges"]["near"] and info["edges"]["exact"]
    panels = read(fixture_data / "panels.json")
    docs = read(fixture_data / "manifest.json")
    for s in DOMAINS:
        assert info["counts"]["train"][s]["valid"] >= 8192
        for k in panels:
            entries = panels[k][s]
            assert spans(docs, s, k, sum(t[-1] for t in entries)) == entries
            assert len({tuple(t[:2]) for t in entries}) == len(entries)
        assert len(panels["probe"][s]) == 8
    dst = tmp_path / "copy"
    shutil.copytree(fixture_data, dst)
    (dst / "manifest.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="changed"):
        audit(dst)


def test_sentinel_isolation(fixture_data, tmp_path, monkeypatch):
    from pathlib import Path
    from commons_lab.evaluation import ProbeScorer
    from commons_lab.model import initialize

    copy = tmp_path / "sentinels"
    shutil.copytree(fixture_data, copy)
    blocked = {"test.bin", "dev.bin", "probe.bin", "test.jsonl", "dev.jsonl", "probe.jsonl"}
    visited = set()
    for p in ("test.bin", "dev.bin"):
        (copy / p).write_bytes(b"SEALED SENTINEL")
    original = Path.open

    def instrument(path, *args, **kwargs):
        if path.parent == copy:
            visited.add(path.name)
            assert path.name not in blocked
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", instrument)
    pool = TrainingPool(copy)
    for i in range(3):
        for j in range(pool.sizes[i]):
            assert b"SEALED SENTINEL" not in pool.window(i, j)[0]
    calibration(copy)
    db = tmp_path / "train.sqlite"
    build_index(copy, db)
    assert "train.bin" in visited and b"SEALED SENTINEL" not in db.read_bytes()
    blocked.difference_update({"probe.bin", "probe.jsonl"})
    model, _ = initialize(7)
    ProbeScorer(copy)(model)
    assert "probe.bin" in visited
