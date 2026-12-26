import copy
import math
import pytest
import torch
from commons_lab import checkpoint
from commons_lab.core import rows, read, write, DOMAINS
from commons_lab.evaluation import metrics, ProbeScorer, score, bigram, loss
from commons_lab.model import initialize, update, batch, decode
from commons_lab.readers import TrainingPool, development
from commons_lab.training import fit, restore, step_block
from commons_lab.policy import Schedule, ProbeScores
from commons_lab.protocol import make_lock, validate
from commons_lab.verify import replay_events, check_score, seal_files, check_files
from commons_lab.windows import arrays, shift


def test_shift_and_masks():
    assert shift(b"ABC") == ([256, 65, 66], [65, 66, 67])
    assert shift(b"ABC", 1) == ([65, 66], [66, 67])
    assert shift(b"") == ([], [])
    assert shift(b"ABC", 3) == ([], [])
    b = b"z" * 127 + "é雪".encode()
    x, y = arrays([(b, 0, 128), (b, 128, len(b) - 128)])
    assert x[1, 0] == 0xC3 and y[1, 0] == 0xA9 and x[0, 0] == 256
    assert bytes(y[y >= 0].tolist()) == b
    assert (y[1, 4:] == -100).all()
    assert decode(b"\xffx")["invalid_fraction"] == 0.5
    with pytest.raises(ValueError):
        arrays([(b, 0, 0)])


def test_uniform_and_metrics():
    logits = torch.zeros((1, 4, 256))
    actual = loss(logits, torch.tensor([[65, -100, 0, -100]]))
    assert actual.sum().item() / (2 * math.log(2)) == pytest.approx(8)
    totals = {
        s: (bpb * n * math.log(2), n, 0) for s, n, bpb in zip(DOMAINS, [100, 10, 10], [2, 4, 6])
    }
    m = metrics(totals)
    assert m["macro"] == 4 and m["pooled"]["bpb"] == pytest.approx(2.5)
    m["macro"] = 1
    with pytest.raises(ValueError):
        check_score(m, 10)
    with pytest.raises(ValueError):
        metrics({})


def test_tied_count_and_overfit():
    net, opt = initialize(7)
    model2, _ = initialize(7)
    assert checkpoint.fingerprint(net.state_dict()) == checkpoint.fingerprint(model2.state_dict())
    assert sum(p.numel() for p in net.parameters()) == 80544
    assert sum(p.numel() for p in initialize(7, True)[0].parameters()) == 1314880
    xy = batch([(b"x" * 128, 0, 128)] * 8)
    h, _ = net.gru(net.embedding(xy[0]))
    assert torch.equal(net(xy[0])[0], h @ net.embedding.weight[:256].T)
    first, _ = update(net, opt, xy)
    last, _ = update(net, opt, xy)
    assert sum(last) < sum(first)
    with pytest.raises(ValueError):
        update(net, opt, batch([(b"z", 0, 1)] * 8))


def test_panel_totals_and_immutability(fixture_data):
    model, opt = initialize(7)
    probe = ProbeScorer(fixture_data)
    initial = checkpoint.fingerprint([model.state_dict(), opt.state_dict(), torch.get_rng_state()])
    scores = probe(model)
    assert scores == probe(model)
    assert initial == checkpoint.fingerprint(
        [model.state_dict(), opt.state_dict(), torch.get_rng_state()]
    )
    panel = development(fixture_data)
    assert score(model, panel)["pooled"]["bytes"] == 3 * 2048
    assert bigram(fixture_data, panel)["bigram"]["macro"] < 8


def test_exact_resume_and_branch_isolation(fixture_data, tmp_path):
    full, paused = tmp_path / "continuous", tmp_path / "paused"
    assert fit(fixture_data, full, "smoke", "G", 7, "one")
    assert not fit(fixture_data, paused, "smoke", "G", 7, "one", stop_after=3)
    state = checkpoint.load(paused, "one")
    with pytest.raises(ValueError, match="identity"):
        checkpoint.load(paused, "other")
    pool = TrainingPool(fixture_data)
    for source in range(3):
        net, opt = initialize(7)
        sc = Schedule(7, "G", pool.sizes, ProbeScores((8.0, 8.0, 8.0)))
        restore(copy.deepcopy(state), net, opt, sc)
        step_block(net, opt, pool, sc, ProbeScorer(fixture_data), 3, force=source)
    with (paused / "events.jsonl").open("ab") as f:
        f.write(b'{"half":')
    assert fit(fixture_data, paused, "smoke", "G", 7, "one")
    uninterrupted = checkpoint.load(full, "one")
    resumed = checkpoint.load(paused, "one")
    assert (paused / "events.jsonl").read_bytes() == (full / "events.jsonl").read_bytes()
    for key in ("model", "optimizer", "schedule", "torch_rng"):
        assert checkpoint.fingerprint(resumed[key]) == checkpoint.fingerprint(uninterrupted[key])
    events = list(rows(paused / "events.jsonl"))
    meta = read(paused / "initial.json")
    replay_events("G", 7, meta["sizes"], meta["probe"], events)
    events[1]["updates"][0]["ids"][0] += 1
    with pytest.raises(ValueError):
        replay_events("G", 7, meta["sizes"], meta["probe"], events)
    with pytest.raises(ValueError):
        fit(fixture_data, paused, "smoke", "G", 7, "one")


def test_corrupt_checkpoint_safe_failure(fixture_data, tmp_path):
    folder = tmp_path / "crash"
    assert not fit(fixture_data, folder, "smoke", "B", 7, "test", stop_after=1)
    f = folder / read(folder / "latest.json")["file"]
    f.write_bytes(f.read_bytes()[:-4])
    with pytest.raises(ValueError, match="checksum"):
        fit(fixture_data, folder, "smoke", "B", 7, "test")
    assert not (folder / "result.json").exists()


def test_lock_and_inventory(fixture_data, tmp_path):
    f = tmp_path / "protocol.lock.json"
    lock = make_lock(fixture_data, "smoke", f)
    assert validate(f)[0] == lock
    with pytest.raises(ValueError):
        make_lock(fixture_data, "smoke", f)
    with pytest.raises(ValueError):
        make_lock(fixture_data, "confirm", tmp_path / "bad.json")
    seal_files(tmp_path)
    check_files(tmp_path)
    lock = read(f)
    lock["rule"]["min_gain"] = -99
    # Work on the on-disk copy so the actual configuration cannot be mutated.
    with pytest.raises(ValueError):
        write(f, lock)
        validate(f)
    with pytest.raises(ValueError):
        check_files(tmp_path)
