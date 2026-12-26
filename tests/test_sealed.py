"""Fault injection around the sealed state machine using only test doubles.

No data files, neural models, actual scores or real evaluation roots are used.
The full unmocked cohort checks are exercised by the local commands in REPRODUCE.
"""

from types import SimpleNamespace

import pytest

from commons_lab import checkpoint, evaluation, model, readers, sealed
from commons_lab.core import DOMAINS, digest, filehash, read, rows, write


@pytest.fixture
def phase(tmp_path, monkeypatch):
    root, data = tmp_path / "cohort", tmp_path / "local"
    data.mkdir()
    freeze = {"identity": digest("test fixture"), "checkpoints": {}}
    for arm in "BC":
        directory = root / (arm + "-99")
        directory.mkdir(parents=True)
        file = directory / "final.pt"
        file.write_bytes(b"sentinel-" + arm.encode())
        freeze["checkpoints"][directory.name] = filehash(file)
    calls = []
    state = SimpleNamespace(root=root, data=data, calls=calls, freeze=freeze, stop=True)

    def verify(path, **kwargs):
        assert path == root
        return freeze

    def open_panel(path, kind):
        assert path == data and kind == "test"
        assert read(root / "sealed/freeze.json") == freeze
        assert read(data / "sealed-use.json")["freeze"] == digest(freeze)
        assert list(rows(root / "sealed/reads.jsonl"))[-1]["action"] == "open"
        calls.append("open")
        return "fixture marker"

    def score(net, panel):
        assert panel == "fixture marker"
        calls.append("score")
        if state.stop and calls.count("score") == 2:
            raise InterruptedError("simulated interruption")
        return evaluation.metrics({s: (1000.0, 65536, 4) for s in DOMAINS})

    monkeypatch.setattr(sealed, "open_run", lambda _: (dict(profile="confirm", **freeze), data))
    monkeypatch.setattr(sealed, "verify", verify)
    monkeypatch.setattr(sealed, "pairs", lambda _: [("B", 99), ("C", 99)])
    monkeypatch.setattr(readers, "_panel", open_panel)
    monkeypatch.setattr(
        model, "initialize", lambda _: (SimpleNamespace(load_state_dict=lambda _: None), None)
    )
    monkeypatch.setattr(checkpoint, "load", lambda *args: {"model": None})
    monkeypatch.setattr(evaluation, "score", score)
    monkeypatch.setattr(evaluation, "bigram", lambda *args: {"fixture": True})
    return state


def test_retry_after_partial_score(phase):
    with pytest.raises(InterruptedError):
        sealed.evaluate(phase.root)
    out = phase.root / "sealed"
    assert not (out / "complete.json").exists()
    first = (out / "B-99.json").read_bytes()
    phase.stop = False
    sealed.evaluate(phase.root)
    assert first == (out / "B-99.json").read_bytes()
    assert phase.calls == ["open", "score", "score", "open", "score"]
    log = [*rows(out / "reads.jsonl")]
    assert [e["key"] for e in log if e["action"] == "score"] == ["B-99", "C-99"]
    assert [e["previously_scored"] for e in log if e["action"] == "open"] == [[], ["B-99"]]
    assert log[-1]["action"] == "complete"
    # Another command must only verify the already completed record.
    sealed.evaluate(phase.root)
    assert len(phase.calls) == 5 and [*rows(out / "reads.jsonl")] == log


def test_foreign_evaluation_marker_never_opens(phase):
    write(phase.data / "sealed-use.json", {"study": "other"})
    with pytest.raises(ValueError, match="already used"):
        sealed.evaluate(phase.root)
    assert not phase.calls


def test_changed_freeze_prevents_retry(phase):
    with pytest.raises(InterruptedError):
        sealed.evaluate(phase.root)
    phase.freeze["checkpoints"]["B-99"] = "0" * 64
    with pytest.raises(ValueError, match="freeze changed"):
        sealed.evaluate(phase.root)
    assert phase.calls.count("open") == 1


def test_previous_score_requires_its_original_checksum(phase):
    with pytest.raises(InterruptedError):
        sealed.evaluate(phase.root)
    path = phase.root / "sealed/B-99.json"
    rec = read(path)
    rec["cost"]["wall"] += 5
    write(path, rec)
    with pytest.raises(ValueError, match="changed previous score"):
        sealed.evaluate(phase.root)
    assert not (phase.root / "sealed/complete.json").exists()
