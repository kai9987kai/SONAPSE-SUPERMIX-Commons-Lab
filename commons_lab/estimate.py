"""Disposable matched B slices, outside paired measurements."""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
from .core import CFG, Timer, canonical, append, write, digest, require
from .protocol import preflight, totals, tree
from .stage import audit


def estimate(data, profile, large=False, minutes=30, working_mib=2048):
    from .model import initialize, batch, update
    from .readers import TrainingPool
    from .evaluation import ProbeScorer
    from .training import step_block, snapshot
    from .policy import Schedule, ProbeScores
    from .checkpoint import save

    data = Path(data)
    a = audit(data, True)
    require(a["namespace"] == CFG["profiles"][profile]["data"], "wrong preflight namespace")
    size = preflight(data, profile, working_mib)
    budget = totals(profile)
    pool = TrainingPool(data)
    probe = ProbeScorer(data)
    params = CFG["scale" if large else "model"]["params"]
    print(
        {
            **budget,
            **size,
            "model_params": params,
            "optimizer_and_grad_bytes": params * 16,
            "fp32_bytes": 4 * params,
            "max_session_seconds": minutes * 60,
        },
        flush=True,
    )
    results = {}
    # Warm the kernels, then discard the entire disposable model.
    net, opt = initialize(9001, large)
    update(net, opt, batch([pool.window(0, w) for w in range(8)]))
    for measured in (False, True):
        with TemporaryDirectory(dir=data.parent) as tmp:
            net, opt = initialize(9001, large)
            scorer = probe if measured else lambda _: ProbeScores((8.0, 8.0, 8.0))
            timer = Timer()
            schedule = Schedule(9001, "B", pool.sizes, scorer(net))
            chain = hashlib.sha256()
            for b in range(4):
                event = step_block(net, opt, pool, schedule, scorer, b)
                offset = append(Path(tmp) / "events.jsonl", event)
                chain.update(canonical(event) + b"\n")
                state = snapshot(
                    net,
                    opt,
                    schedule,
                    event,
                    offset,
                    chain.hexdigest(),
                    "disposable",
                    timer.result(),
                )
                save(Path(tmp), state, final=b == 3)
            results["probes" if measured else "no_probes"] = dict(
                timer.result(), tensor=event["tensor"]
            )
    ref, obs = results["no_probes"], results["probes"]
    require(ref["tensor"] == obs["tensor"], "probe changed trajectory")
    projected = obs["wall"] / 32 * budget["runs"] * budget["updates_per_run"]
    out = dict(
        profile=profile,
        data_id=a["identity"],
        engine=digest(tree()),
        plan=budget,
        **size,
        projected_training_s=projected,
        estimated_peak_rss=int(obs["peak"] * 1.3),
        cpu_overhead_ratio=obs["cpu"] / ref["cpu"] - 1,
        wall_overhead_ratio=obs["wall"] / ref["wall"] - 1,
        fits_training_only=projected < minutes * 60,
        trial_updates=32,
        trials=results,
        params=params,
        fp32_bytes=params * 4,
        large=large,
    )
    write(data / f"estimate-{profile}{'-large' if large else ''}.json", out)
    return out
