"""The public evidence reader must fail closed even for internally rehashed receipts."""

import json
import random
import shutil
import subprocess

import pytest

from commons_lab.core import ROOT, read, write
from commons_lab.model import decode
from commons_lab.report import receipt
from tools.recheck import check


def test_public_policy_reconstruction(tmp_path):
    source = ROOT / "demo/smoke.commons.json"
    result = check(source)
    assert result["score_sets"] == 8
    assert result["policy_blocks"] == 32
    assert result["contrasts"] == 11 and result["verdict"] is None
    envelope = read(source)
    envelope["payload"] += " "
    changed = tmp_path / "rechecked β.json"
    write(changed, envelope)
    with pytest.raises(ValueError, match="digest"):
        check(changed)


@pytest.mark.parametrize(
    "change",
    [
        lambda b: b["runs"].pop(),
        lambda b: b["runs"][0].update(seed=211),
        lambda b: b["runs"][1].update(identity="0" * 64),
        lambda b: b["runs"][2]["trace"][3].update(p=[1, 0, 0]),
        lambda b: b["runs"][7]["trace"][0].update(row=b["runs"][7]["trace"][0]["source"]),
        lambda b: b["runs"][3]["trace"][3]["replayed"][0].update(rank=0),
        lambda b: b["runs"][5]["trace"][3]["queue"].update(cursor=0),
        lambda b: b["runs"][4]["coverage"].update(queue_repeats=42),
        lambda b: b["runs"][6]["trace"][-1]["matrix"][0].__setitem__(1, 1.5),
        lambda b: b["runs"][2]["score"]["pooled"].update(correct=0),
        lambda b: b["analysis"]["primary"].update(wins=1),
        lambda b: b["settings"]["rule"].update(max_harm=100),
        lambda b: b["models"][0].update(origin="0" * 64),
    ],
    ids=[
        "lost-arm",
        "foreign-seed",
        "changed-state",
        "wrong-odds",
        "wrong-credit",
        "bad-rank",
        "queue-offset",
        "ordinary-repeat",
        "matrix",
        "top-one",
        "win-count",
        "threshold",
        "model-source",
    ],
)
def test_rehashed_tampering_fails(change, tmp_path):
    b = json.loads(read(ROOT / "demo/smoke.commons.json")["payload"])
    change(b)
    f = tmp_path / "altered.commons.json"
    write(f, receipt(b))
    with pytest.raises(ValueError):
        check(f)


@pytest.mark.skipif(shutil.which("node") is None, reason="requires Node for JS parity")
def test_utf8_frequency_in_javascript():
    rng = random.Random(1801)
    cases = [
        b"",
        b"valid",
        "\ufffd".encode(),
        "\u03b2\U0001f642".encode(),
        b"\xed\xa0\x80",
        b"\xc1\xbf",
        b"\xf4\x90\x80\x80",
        b"\xe0\x80\xaf",
        b"\xf0\x90\x8d",
        b"\xff\xff",
        *[rng.randbytes(128) for _ in range(256)],
    ]
    js = """const fs=require('fs'), rt=require(process.argv[1]);
      const cases=JSON.parse(fs.readFileSync(0,"utf8"));
      console.log(JSON.stringify(cases.map(x=>rt.invalidBytes(Buffer.from(x,'hex')))))"""
    actual = json.loads(
        subprocess.check_output(
            ["node", "-e", js, str(ROOT / "web/runtime.js")],
            input=json.dumps([x.hex() for x in cases]).encode(),
        )
    )
    assert actual == [decode(x)["invalid_bytes"] for x in cases]
