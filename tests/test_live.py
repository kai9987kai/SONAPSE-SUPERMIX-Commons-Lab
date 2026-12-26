"""Training, persistence, split boundaries and control validation without sockets."""

import json
from email.message import Message
from hashlib import sha256
from pathlib import Path

import pytest

from commons_lab import live
from commons_lab.core import read, rows, filehash
from commons_lab.live_controller import Controller, directory
from commons_lab.live_server import authorize, exclusive
from commons_lab.portable import unpack
from tools.recheck import live_trace

CONFIG = dict(arm="G", seed=19, blocks=5, paired=True)


def test_exact_pair_and_restart(fixture_data, tmp_path, monkeypatch):
    old = Path.open

    def inspect(path, *args, **kwargs):
        if path.parent == fixture_data:
            assert path.name not in (
                "test.bin",
                "test.jsonl",
                "dev.bin",
                "dev.jsonl",
                "sealed-use.json",
            )
        return old(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", inspect)
    folder = tmp_path / "my session β"
    session = live.Session(fixture_data, folder, CONFIG)
    before = session.main.initial
    for j in range(CONFIG["blocks"]):
        if j == 3:
            with session.log.open("ab") as f:
                f.write(b"uncommitted")
            session = live.Session(fixture_data, folder, CONFIG, resume=True)
            assert len(session.trace) == 3
        choice = session.next_draw()
        assert choice == session.next_draw()
        updates = []
        event = session.advance(lambda: updates.append(True))
        assert len(updates) == 16
        assert all(v == event[k] for k, v in choice.items())
        assert event["tensor"] != before and event["bytes"] == 8192 * (j + 1)
        before = event["tensor"]
        if j < 3:
            assert event["forced"] and event["roll"] is None
            assert event["reference"]["tensor"] == event["tensor"]
        else:
            p = event["p"]
            assert sum(p[: event["source"]]) <= event["roll"] < sum(p[: 1 + event["source"]])
            assert len(event["replayed"]) == 8
            assert event["reference"]["p"] == [1 / 3] * 3
            assert event["reference"]["replayed"] == []
    assert unpack(session.package)[0]["source"] == before
    assert read(folder / "complete.json")["events"] == filehash(session.log)
    assert live.Session(fixture_data, folder, CONFIG, resume=True).trace == session.trace
    with pytest.raises(ValueError, match="finished"):
        session.advance()
    with pytest.raises(ValueError, match="Different model"):
        live.Session(fixture_data, folder, dict(CONFIG, seed=20), resume=True)
    comparison = live.Session(fixture_data, tmp_path / "repeat", dict(CONFIG, paired=False))
    for row in session.trace:
        assert comparison.advance() == {k: v for k, v in row.items() if k != "reference"}
    assert comparison.package == session.package
    for record, other in zip(rows(session.log), rows(comparison.log), strict=True):
        assert record.pop("reference")["p"]
        assert record == other
    (folder / "final.pt").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        live.Session(fixture_data, folder, CONFIG, resume=True)


def test_live_control_and_cursor(fixture_data, tmp_path):
    c = Controller(fixture_data, tmp_path, dict(CONFIG, paired=False, arm="H"), pace=0)

    def wait(phase):
        with c.cv:
            assert c.cv.wait_for(lambda: c.phase in (phase, "error"), timeout=60)
            assert c.phase == phase, c.error
        return c.state()

    try:
        state = wait("ready")
        assert state["count"] == 0
        key = state["run"]
        for body in (
            dict(action="play", run="gone"),
            dict(action="pace", pace=-2, run=key),
            dict(action="step", path="test.bin", run=key),
            dict(action="stop", run=key),
        ):
            with pytest.raises(ValueError):
                c.action(body)
        c.action(dict(run=key, action="step"))
        state = wait("paused")
        assert (
            state["count"] == 1 and state["rows"][0]["row"] == (state["rows"][0]["source"] + 1) % 3
        )
        assert c.snapshot(key, 1)
        with pytest.raises(ValueError):
            c.snapshot(key, 0)
        assert c.state(key, 1)["rows"] == []
        c.action(dict(run=key, action="play"))
        wait("complete")
        assert len(c.state(key, 1)["rows"]) == 4
        payload = json.dumps(c.state())
        checked = live_trace(
            dict(
                schema="commons.live-trace/1",
                payload=payload,
                sha256=sha256(payload.encode()).hexdigest(),
            )
        )
        assert checked["arms"]["H"]["final_probe"] == c.state()["rows"][-1]["probe"]
        assert len(c.state("earlier", 1)["rows"]) == 5
        assert "optimizer" not in json.dumps(c.state())
        assert "losses" not in json.dumps(c.state())
        with pytest.raises(ValueError):
            c.action(dict(run=key, action="play"))
    finally:
        c.close()


def test_bounds_and_lock(tmp_path):
    for bad in (
        dict(seed=True),
        dict(seed=-2),
        dict(arm="B"),
        dict(paired=3),
        dict(blocks=0),
        dict(blocks=513),
        dict(blocks=5.6),
        dict(arm="Z"),
        dict(hidden="wrong"),
    ):
        with pytest.raises(ValueError):
            live.validate_settings({**CONFIG, **bad})
    for pace in [False, "1", float("nan"), -1, 10001]:
        with pytest.raises(ValueError):
            live.valid_pace(pace)
    with pytest.raises(ValueError):
        directory(tmp_path, "../bad")
    with exclusive(tmp_path):
        with pytest.raises(ValueError, match="Another live"):
            with exclusive(tmp_path):
                pass
    with exclusive(tmp_path):
        pass


def test_controls_require_local_origin_and_key():
    host = "127.0.0.1:8888"
    origin = "http://" + host

    def headers(**changed):
        h = Message()
        for k, v in {
            "Host": host,
            "Origin": origin,
            "Content-Type": "application/json",
            "X-Commons-Control": "secret",
            "Content-Length": "25",
            **changed,
        }.items():
            if v is not None:
                h[k] = v
        return h

    authorize(origin, host, headers(), "secret", True)
    external = {
        "Origin": None,
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Site": "cross-site",
    }
    authorize(origin, host, headers(**external), "secret", page=True)
    with pytest.raises(ValueError):
        authorize(origin, host, headers(**external), "secret")
    for bad in (
        {"Sec-Fetch-Dest": "iframe"},
        {"Sec-Fetch-Mode": "cors"},
        {"Origin": "https://other.invalid"},
        {"Host": "other.invalid"},
    ):
        with pytest.raises(ValueError):
            authorize(origin, host, headers(**{**external, **bad}), "secret", page=True)
    for bad in (
        {"Origin": None},
        {"Host": "localhost:8888"},
        {"X-Commons-Control": "bad"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Content-Type": "text/plain"},
        {"Transfer-Encoding": "chunked"},
        {"Content-Length": None},
    ):
        with pytest.raises(ValueError):
            authorize(origin, host, headers(**bad), "secret", True)
