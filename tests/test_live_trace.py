"""Independent checks must detect changed controls even after a trace is rehashed."""

import hashlib
import json

import pytest

from commons_lab.core import ROOT, read
from tools.recheck import live_trace


def test_browser_training_download():
    raw = read(ROOT / "demo/live-worker.json")
    summary = live_trace(raw)
    assert summary["engine"] == "worker" and summary["policy_blocks"] == 16
    assert set(summary["arms"]) == {"C", "B"} and summary["bytes_per_model"] == 65536
    raw["payload"] += " "
    with pytest.raises(ValueError, match="digest"):
        live_trace(raw)


@pytest.mark.parametrize(
    "alter",
    [
        lambda rec: rec["rows"][4].update(roll=0.8),
        lambda rec: rec["rows"][5]["reference"].update(p=[1, 0, 0]),
        lambda rec: rec["rows"][3].pop("reference"),
        lambda rec: rec["rows"][2]["reference"].update(train=0.1),
        lambda rec: rec["rows"][6]["matrix"][1].__setitem__(0, 0.5),
        lambda rec: rec["settings"].update(seed=17),
        lambda rec: rec["policy"].update(temperature=0.1),
        lambda rec: rec["rows"].pop(),
    ],
    ids=("draw", "comparison", "missing", "start", "feedback", "seed", "policy", "count"),
)
def test_inconsistent_live_traces(alter):
    raw = read(ROOT / "demo/live-worker.json")
    body = json.loads(raw["payload"])
    alter(body)
    raw["payload"] = json.dumps(body)
    raw["sha256"] = hashlib.sha256(raw["payload"].encode()).hexdigest()
    with pytest.raises(ValueError):
        live_trace(raw)
