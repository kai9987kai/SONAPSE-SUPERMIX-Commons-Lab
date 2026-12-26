import hashlib
import json
import shutil
import subprocess
import struct
import sys
import pytest
import numpy as np
from commons_lab.core import ROOT, canonical, read
from commons_lab.model import initialize, generate
from commons_lab.portable import (
    pack4,
    unpack4,
    encode,
    package,
    unpack,
    load_file,
    network,
    FORMATS,
)
from commons_lab.exports import trace, select
from commons_lab.readers import calibration
from commons_lab.retrieval import build_index, search, benchmark, brief, adapt_example


@pytest.fixture(scope="module")
def arrays():
    return {k: v.numpy() for k, v in initialize(7)[0].state_dict().items()}


def test_int4_and_zero():
    q = np.array([-7, -1, 0, 1, 7], dtype=np.int8)
    b = pack4(q)
    assert b == bytes([249, 16, 7]) and np.array_equal(unpack4(b, 5), q)
    with pytest.raises(ValueError):
        unpack4(b"\x80", 1)
    with pytest.raises(ValueError):
        unpack4(b"\x88", 2)
    with pytest.raises(ValueError):
        pack4([-8, 7])
    for bits in (4, 8):
        raw, a = encode(np.zeros((2, 5)), bits)
        assert not np.any(a) and np.all(np.frombuffer(raw, "<f4", 2) == 1)


def altered(raw, change):
    n = struct.unpack_from("<I", raw, 8)[0]
    header = json.loads(raw[12 : 12 + n])
    change(header)
    new = canonical(header)
    data = raw[:8] + struct.pack("<I", len(new)) + new + raw[12 + n : -32]
    return data + hashlib.sha256(data).digest()


def test_bounded_reader(arrays):
    raw, _ = package(arrays, "int4", "b" * 64)
    for broken in [
        raw[:20],
        b"x" + raw[1:],
        raw[:-1] + bytes([raw[-1] ^ 1]),
        altered(raw, lambda h: h.update(gates="zrn")),
        altered(raw, lambda h: h["tensors"][1].update(offset=0)),
        altered(raw, lambda h: h["tensors"][0].update(shape=[257, 10**10])),
        altered(raw, lambda h: h["tensors"][3].update(bits=4)),
        altered(raw, lambda h: h.update(layers=5)),
        altered(raw, lambda h: h["tensors"].pop()),
    ]:
        with pytest.raises(ValueError):
            unpack(broken)


@pytest.mark.parametrize("fmt", FORMATS)
def test_formats_and_js(tmp_path, arrays, fmt):
    data, expected = package(arrays, fmt, "a" * 64, ["embedding.weight"])
    head, loaded = unpack(data)
    assert len(head["tensors"]) == 5
    assert all(np.array_equal(expected[k], v) for k, v in loaded.items())
    net = network(loaded)
    expected_trace = trace(net)
    path = tmp_path / f"test {fmt}.commons"
    path.write_bytes(data)
    assert head == load_file(path)[0]
    if shutil.which("node"):
        script = """const fs=require('fs'),rt=require(process.argv[1]);
          rt.parse(new Uint8Array(fs.readFileSync(process.argv[2]))).then(m=>{
          console.log(JSON.stringify(rt.trace(m,JSON.parse(process.argv[3]))))})"""
        output = json.loads(
            subprocess.check_output(
                [
                    "node",
                    "-e",
                    script,
                    str(ROOT / "web/runtime.js"),
                    str(path),
                    json.dumps(expected_trace["input"]),
                ]
            )
        )
        for k in ("hidden", "logits"):
            assert np.max(np.abs(np.asarray(output[k]) - np.asarray(expected_trace[k]))) <= 1e-4
        assert output["greedy"] == expected_trace["greedy"]


def test_clean_reload_and_generation(tmp_path, arrays):
    raw, q = package(arrays, "int8", "a" * 64)
    f = tmp_path / "byte β.commons"
    f.write_bytes(raw)
    result = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-m",
                "commons_lab",
                "generate",
                "--model",
                str(f),
                "--prompt",
                "input",
                "--length",
                "16",
            ]
        )
    )
    net = network(q)
    assert result == generate(net, "input", length=16)
    sample = generate(net, "a", 19, 22, 0.7, 8)
    assert sample == generate(net, "a", 19, 22, 0.7, 8)
    with pytest.raises(ValueError):
        generate(net, "x" * 2050)
    with pytest.raises(ValueError):
        generate(net, "", length=513)


def test_calibration_cap(arrays, fixture_data):
    result = select(arrays, "a" * 64, calibration(fixture_data))
    assert result["feasible"] and result["steps"][-1]["bytes"] <= result["cap"]
    assert result["cap"] == 3 * len(package(arrays, "int8", "a" * 64)[0]) // 4


def test_retrieval_withdrawal_and_independence(tmp_path, fixture_data):
    db = tmp_path / "références.sqlite"
    net, _ = initialize(7)
    before = generate(net, "a", length=10)
    stats = build_index(fixture_data, db)
    assert stats["count"] >= 64 * 3
    for method, results in benchmark(fixture_data, db).items():
        assert results["recall3"] == 1 == results["abstention"]
        assert results["coverage"] == 0.5
    assert not search(db, "zzzabsent") and brief("missing", [])["abstain"]
    assert not search(db, '") OR absent0000123 *')
    assert len({x["doc"] for x in search(db, "paper")}) == 3
    with pytest.raises(ValueError):
        search(db, "x" * 181)
    assert before == generate(net, "a", length=10)
    library = read(db.with_suffix(".passages.json"))["passages"]
    item = adapt_example("test", [library[0]["id"]], library)
    assert item["evidence"][0] == library[0]
    with pytest.raises(ValueError):
        adapt_example("x", ["no"], library)
    with pytest.raises(ValueError, match="ambiguous"):
        adapt_example("x", [library[0]["id"]], [library[0], library[0]])
    with pytest.raises(ValueError, match="non-training"):
        adapt_example("x", [library[0]["id"]], [dict(library[0], split="test")])
    alt = tmp_path / "fallback.sqlite"
    assert build_index(fixture_data, alt, True)["engine"] == "lexical"
    assert search(alt, "Aspenlens003 seeds")[0]["method"] == "lexical"


def test_index_keeps_existing_review(fixture_data, tmp_path):
    existing = tmp_path / "reference.review.json"
    existing.write_text("local reviewer notes")
    with pytest.raises(ValueError, match="choose another"):
        build_index(fixture_data, tmp_path / "reference.sqlite")
    assert (
        existing.read_text() == "local reviewer notes"
        and not (tmp_path / "reference.sqlite").exists()
    )
