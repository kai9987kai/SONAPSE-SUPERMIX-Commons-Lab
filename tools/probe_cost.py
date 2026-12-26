"""Operational timing only. No development or sealed panel and no study writes."""

import argparse
import hashlib
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from commons_lab.checkpoint import save
from commons_lab.core import Timer, append, canonical, digest, require, stack, write
from commons_lab.evaluation import ProbeScorer
from commons_lab.model import initialize, batch, update
from commons_lab.policy import Schedule, ProbeScores
from commons_lab.protocol import preflight, tree
from commons_lab.readers import TrainingPool
from commons_lab.stage import audit
from commons_lab.training import step_block, snapshot

SEED = 9001
REPEATS = 8
BLOCKS = 8


def slice_b(pool, scorer, tmp):
    """Reinitialize the same equal-probability, no-replay job each time."""
    model, optimizer = initialize(SEED)
    chain = hashlib.sha256()
    trajectory = hashlib.sha256()
    timer = Timer()
    schedule = Schedule(SEED, "B", pool.sizes, scorer(model))
    for i in range(BLOCKS):
        event = step_block(model, optimizer, pool, schedule, scorer, i)
        trajectory.update(canonical([event["source"], event["updates"], event["tensor"]]))
        offset = append(tmp / "events.jsonl", event)
        chain.update(canonical(event) + b"\n")
        state = snapshot(
            model, optimizer, schedule, event, offset, chain.hexdigest(), "timing", timer.result()
        )
        save(tmp, state, final=i == BLOCKS - 1)
    return dict(**timer.result(), trajectory=trajectory.hexdigest(), tensor=event["tensor"])


def timing(data, target):
    require(not target.exists(), "choose an unused timing receipt")
    a = audit(data, True)
    require(a["namespace"] == "real", "use real training and probe partitions")
    budget = preflight(data, "pilot", 2048)
    study = dict(
        experiment="Operational overhead, alternating order within one process",
        data_id=a["identity"],
        code=digest(tree()),
        environment=stack(),
        seed=SEED,
        repeats=REPEATS,
        blocks=BLOCKS,
        arm="B",
        training_bytes_per_slice=BLOCKS * 8192,
        measured_probe_bytes=(BLOCKS + 1) * 3072,
        training_bytes=2 * REPEATS * BLOCKS * 8192,
        warmup_bytes=1024,
        **budget,
    )
    print(study, flush=True)
    # Exclude common loading, interpreter startup and a disposable kernel warm-up.
    pool, probe = TrainingPool(data), ProbeScorer(data)
    net, opt = initialize(SEED)
    update(net, opt, batch([pool.window(0, i) for i in range(8)]))
    del net, opt
    scorers = {"off": lambda _: ProbeScores((8.0, 8.0, 8.0)), "on": probe}
    rows = []
    reference = None
    for j in range(REPEATS):
        order = ["off", "on"] if j % 2 == 0 else ["on", "off"]
        row = dict(order=order)
        for name in order:
            with TemporaryDirectory(dir=data.parent) as tmp:
                m = slice_b(pool, scorers[name], Path(tmp))
            row[name] = m
            if reference is None:
                reference = m["trajectory"]
            require(m["trajectory"] == reference, "different trajectory, reject timing")
        for name in ("wall", "cpu"):
            row[name + "_overhead"] = row["on"][name] / row["off"][name] - 1
        rows.append(row)
        print(
            "Pair", j + 1, "order", order, "CPU change", f"{row['cpu_overhead']:+.2%}", flush=True
        )
    timing = {}
    for metric in ("cpu", "wall"):
        changes = [r[metric + "_overhead"] for r in rows]
        timing[metric] = dict(
            median=median(changes),
            low=min(changes),
            high=max(changes),
            total_off=sum(r["off"][metric] for r in rows),
            total_on=sum(r["on"][metric] for r in rows),
        )
    write(target, dict(**study, pairs=rows, summary=timing))
    print(timing, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("local/three"))
    p.add_argument("--out", type=Path, default=Path("local/probe-cost.json"))
    args = p.parse_args()
    timing(args.data, args.out)
