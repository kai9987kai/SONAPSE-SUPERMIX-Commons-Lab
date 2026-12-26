import pytest
from commons_lab.policy import Queue, Schedule, Selector, FIFO, ProbeScores
from commons_lab.protocol import pairs, totals
from commons_lab.analysis import sign_p, decision, paired
from commons_lab.core import CFG, ARMS

INIT = ProbeScores((8.0, 8.0, 8.0))


def test_profile_totals_and_order():
    assert totals("confirm")["predicted_bytes"] == 41943040
    assert len(set(pairs("confirm"))) == 40
    assert len({a for a, _ in pairs("confirm")[::8]}) == 5
    assert totals("pilot")["bytes_per_run"] == 524288
    assert totals("smoke")["bytes_per_run"] == 32768


def test_queue_and_state():
    a, b = Queue(19, "pep", 69), Queue(19, "pep", 69)
    x = a.take(160)
    assert len(set(x[:69])) == len(set(x[69:138])) == 69
    assert b.take(17) + b.take(143) == x
    c = Queue(19, "oer", 69)
    assert c.take(160) != x
    with pytest.raises(ValueError):
        c.restore(a.state())
    b.restore(a.state())
    assert b.take(100) == a.take(100)


def test_feedback_and_shift():
    for arm in ARMS:
        policy = Selector(1, arm, [1, 2, 3], INIT)
        out = policy.observe(2, ProbeScores((7.5, 8.1, 8.2)))
        assert out["row"] == (0 if arm == "H" else 2)
        assert out["raw"] == pytest.approx([0.5, -0.1, -0.2])
        assert out["matrix"][out["row"]] == pytest.approx([0.025, -0.025, -0.025])
        assert out["counts"][out["row"]] == 1
        with pytest.raises(ValueError):
            policy.observe(0, (7, 7, 7))
        p = policy.choose(3)["p"]
        if arm == "A":
            assert p == pytest.approx([1 / 6, 2 / 6, 3 / 6])
        if arm in "BDE":
            assert p == pytest.approx([1 / 3] * 3)
    with pytest.raises(ValueError):
        ProbeScores((1, 2, float("nan")))


def test_long_matched_schedule():
    streams = {}
    for a in ARMS:
        sc = Schedule(51, a, [131, 192, 229], INIT)
        streams[a] = []
        for b in range(150):
            rec = sc.selector.choose(b)
            i = rec["source"]
            streams[a].append(i)
            assert sum(rec["p"]) == pytest.approx(1)
            if b < 3:
                assert rec["p"][i] == 1 and rec["position"] == 0
            elif a in "CFGH":
                assert min(rec["p"]) >= 0.2 / 3
            for j in range(8):
                step = b * 8 + j + 1
                ids, draw = sc.draw(i, step)
                assert len(ids) == 8 and bool(draw) == (a in "DEFG" and b >= 3)
                if draw:
                    assert not draw["fallback"] and ids[-1] not in ids[:-1]
                sc.memory.observe(i, ids, [0.01 * n for n in ids], step, bool(draw))
            sc.selector.observe(i, ProbeScores((7 - b * 0.01, 4 + b * 0.01, 8.0)))
        assert sorted(streams[a][:3]) == [0, 1, 2]
        assert all(len(bucket) <= 256 for bucket in sc.memory.stores)
    assert streams["B"] == streams["D"] == streams["E"]
    assert streams["C"] == streams["F"] == streams["G"]
    assert streams["C"] != streams["H"]


def test_priority_admission_and_exclusion():
    b = FIFO(1, "priority")
    assert b.draw(0, [], 1)["fallback"]
    b.observe(0, [3, 1, 2], [5.0, 5.0, 4.0], 1, False)
    assert b.draw(0, [3, 2], 2)["id"] == 1
    draws = [b.draw(0, [], 2) for _ in range(2000)]
    assert all(d["id"] == 1 for d in draws if d["rank"] == 1)
    assert sum(d["id"] == 1 for d in draws) > sum(d["id"] == 2 for d in draws)
    b.observe(0, [3], [1.0], 2, True)
    assert b.stores[0][3] == {"first": 1, "last": 2, "loss": 4.0, "replays": 1}
    b.observe(0, list(range(4, 258)), [3] * 254, 3, False)
    assert 3 not in b.stores[0] and len(b.stores[0]) == 256 and not b.stores[1]


def test_thresholds_and_incomplete():
    assert sign_p(5, 0) == 0.0625 and sign_p(0, 0) == 1 and sign_p(4, 0) == 0.125
    assert not decision({"mean": 0.02, "wins": 4}, {"pep": 0.03}, 1.15)["failed"]
    assert (
        decision({"mean": -0.04, "wins": 1}, {"pep": 0.031}, 1.16)["verdict"]
        == "adverse mean effect"
    )
    assert decision({"mean": 0.019, "wins": 5}, {"pep": 0.0}, 1.0)["verdict"] == "inconclusive"
    full = [
        dict(
            arm=a,
            seed=s,
            wall=1,
            score={"macro": 8.0, "domains": {k: {"bpb": 8.0} for k in CFG["domains"]}},
        )
        for a, s in pairs("confirm")
    ]
    assert paired("confirm", full[:-1], True)["verdict"] is None
    assert paired("confirm", full)["verdict"] is None
    assert paired("confirm", full, True)["primary"]["ties"] == 5
    full[0]["seed"] = 19
    with pytest.raises(ValueError):
        paired("confirm", full, True)
