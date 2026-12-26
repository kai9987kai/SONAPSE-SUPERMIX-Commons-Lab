"""Additional fail-closed checks using fabricated metadata only, never real test text."""

import shutil
import pytest
from commons_lab import stage, protocol
from commons_lab.core import read, write, digest, filehash
from commons_lab.verify import verify, seal_files, check_files
from commons_lab.sealed import evaluate
from commons_lab.analysis import coverage
from commons_lab.cli import parser


def test_incomplete_experiment_cannot_score(tmp_path, fixture_data, monkeypatch):
    root = tmp_path / "not complete"
    path = root / "protocol.lock.json"
    lock = protocol.make_lock(fixture_data, "smoke", path)
    write(
        root / "run.json",
        dict(profile="smoke", identity=lock["identity"], lock_sha256=filehash(path)),
    )
    write(root / "status.json", dict(complete=False, completed=[], failed="B-7"))
    seal_files(root)
    with pytest.raises(ValueError, match="incomplete"):
        verify(root)
    with pytest.raises(ValueError, match="confirmation"):
        evaluate(root)
    assert not (root / "sealed").exists()
    write(root / "status.json", dict(complete=True, completed=lock["order"], failed=None))
    seal_files(root)
    with pytest.raises(ValueError, match="missing or extra arms"):
        verify(root)
    with pytest.raises(ValueError, match="before-test"):
        verify(root, before_test=True)
    monkeypatch.setattr(protocol, "tree", lambda: {"mock": "new-code"})
    with pytest.raises(ValueError, match="engine code"):
        protocol.validate(path)


def test_changed_panel_and_overlap(fixture_data, tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(fixture_data, root)
    a = read(root / "audit.json")
    p = read(root / "panels.json")
    p["probe"]["pep"][0] = p["probe"]["pep"][1]
    write(root / "panels.json", p)
    with pytest.raises(ValueError, match="changed panels"):
        stage.audit(root, True)
    a["panels"] = digest(p)
    a["files"]["panels.json"] = filehash(root / "panels.json")
    del a["identity"]
    a["identity"] = digest(a)
    write(root / "audit.json", a)
    with pytest.raises(ValueError, match="overlap"):
        stage.audit(root, True)


def test_typed_contract():
    from configs.schema import validate
    from commons_lab.core import ROOT

    sources = read(ROOT / "configs/sources.json")
    recipe = read(ROOT / "configs/study.json")
    validate(recipe, sources)
    for field, value in (
        ("exploration", False),
        ("alpha", "0.25"),
        ("temperature", 0),
        ("clip", float("nan")),
    ):
        with pytest.raises(ValueError):
            validate({**recipe, "policy": {**recipe["policy"], field: value}}, sources)
    with pytest.raises(ValueError):
        validate(recipe, sources[::-1])
    with pytest.raises(ValueError):
        validate({**recipe, "model": {**recipe["model"], "params": 0}}, sources)
    with pytest.raises(ValueError):
        validate({**recipe, "split_percent": [80, 5, 6, 9]}, sources)
    sources[0]["revision"] = "main"
    with pytest.raises(ValueError):
        validate(recipe, sources)


def test_bad_commands_and_costs(fixture_data, tmp_path):
    with pytest.raises(ValueError, match="budget"):
        protocol.preflight(fixture_data, "smoke", 1)
    with pytest.raises(ValueError, match="limits"):
        protocol.make_lock(fixture_data, "smoke", tmp_path / "lock", minutes=-1)
    with pytest.raises(SystemExit):
        parser().parse_args(["evaluate", "--run", str(tmp_path)])
    seal_files(tmp_path)
    (tmp_path / "SHA256SUMS").write_text("changed")
    with pytest.raises(ValueError):
        check_files(tmp_path)


def test_cli_report_dispatch(monkeypatch, tmp_path):
    from commons_lab import cli, report

    monkeypatch.setattr(report, "report", lambda path: {"run": path})
    result = cli.dispatch(cli.parser().parse_args(["report", "--run", str(tmp_path)]))
    assert result == {"run": tmp_path}


def test_ordinary_repeats_counted_separately():
    # A source with 10 available windows, seven ordinary draws + one intentional replay.
    events = [
        dict(
            source=0,
            updates=[
                dict(replay=None),
                dict(replay=dict(fallback=False, id=2, rank=1, eligible=5)),
            ],
        )
    ]
    c = coverage(events, [10, 100, 100])
    assert c["unique"] == 10 * 128
    assert c["repeated"] == 6 * 128 and c["queue_repeats"] == 5 * 128 and c["replay"] == 128
    assert c["cycles"] == [1, 0, 0]
