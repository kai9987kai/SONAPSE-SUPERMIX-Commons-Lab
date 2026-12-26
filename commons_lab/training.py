"""One fresh process per arm. Checkpoints are committed after complete policy blocks."""

import hashlib
from pathlib import Path
import signal
import time
import torch

from . import checkpoint
from .core import CFG, DOMAINS, Timer, canonical, require, write, read, append
from .evaluation import ProbeScorer, score
from .model import initialize, update, batch
from .policy import Schedule, ProbeScores
from .readers import TrainingPool, development


def step_block(model, opt, pool, schedule, scorer, b, force=None):
    draw = schedule.selector.choose(b)
    i = draw["source"] if force is None else force
    before = schedule.selector.prev[:]
    updates = []
    for step in range(b * 8 + 1, b * 8 + 9):
        ids, replayed = schedule.draw(i, step)
        losses, norm = update(model, opt, batch([pool.window(i, w) for w in ids]))
        schedule.memory.observe(i, ids, losses, step, bool(replayed and not replayed["fallback"]))
        updates.append(
            dict(
                step=step,
                ids=ids,
                replay=replayed,
                losses=losses,
                bpb=sum(losses) / 8,
                grad=norm,
                finite=True,
            )
        )
    probe = scorer(model)
    feedback = schedule.selector.observe(i, probe)
    q = schedule.queues[i]
    return dict(
        block=b + 1,
        bytes=(b + 1) * 8192,
        **draw,
        before=before,
        **feedback,
        updates=updates,
        queue=dict(epoch=q.epoch, cursor=q.cursor),
        tensor=checkpoint.fingerprint(model.state_dict()),
    )


def restore(state, model, opt, schedule):
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    schedule.restore(state["schedule"])
    torch.set_rng_state(state["torch_rng"])


def snapshot(model, opt, schedule, event, offset, chain, identity, elapsed):
    return dict(
        model=model.state_dict(),
        optimizer=opt.state_dict(),
        schedule=schedule.state(),
        torch_rng=torch.get_rng_state(),
        tensor=event["tensor"],
        block=event["block"],
        next_update=event["block"] * 8 + 1,
        partial_updates=[],
        offset=offset,
        chain=chain,
        identity=identity,
        elapsed=elapsed,
    )


def elapsed(timer, previous):
    now = timer.result()
    return dict(
        wall=previous["wall"] + now["wall"],
        cpu=previous["cpu"] + now["cpu"],
        peak=max(previous["peak"], now["peak"]),
    )


def fit(root, folder, profile, arm, seed, identity, until=float("inf"), stop_after=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    blocks = CFG["profiles"][profile]["updates"] // 8
    pool = TrainingPool(root)
    scorer = ProbeScorer(root)
    model, opt = initialize(seed)
    init = dict(
        arm=arm,
        seed=seed,
        identity=identity,
        model=checkpoint.fingerprint(model.state_dict()),
        optimizer=checkpoint.fingerprint(opt.state_dict()),
        sizes=pool.sizes,
        inventory=model.inventory(),
    )
    latest = folder / "latest.json"
    meta = folder / "initial.json"
    require(not (folder / "result.json").exists(), "completed arm is immutable")
    stopped = []

    def pause(*_):
        stopped.append(True)

    old = signal.signal(signal.SIGINT, pause)
    previous = dict(wall=0.0, cpu=0.0, peak=0)
    start = 0
    log = folder / "events.jsonl"
    chain = hashlib.sha256()
    try:
        if meta.exists():
            recorded = read(meta)
            require(all(recorded[k] == v for k, v in init.items()), "changed initialization")
        if latest.exists():
            state = checkpoint.load(folder, identity, repair=True)
            start = state["block"]
            previous = state["elapsed"]
            last = folder / "elapsed.json"
            if last.exists() and read(last)["block"] == start:
                previous = read(last)["elapsed"]
            chain.update(log.read_bytes())
            initial = ProbeScores(tuple(read(meta)["probe"]))
            schedule = Schedule(seed, arm, pool.sizes, initial)
            restore(state, model, opt, schedule)
            timer = Timer()
        else:
            timer = Timer()
            initial = scorer(model)
            schedule = Schedule(seed, arm, pool.sizes, initial)
            write(meta, dict(init, probe=list(initial.values)))
            # A crash before the first pointer cannot have committed an event.
            log.write_bytes(b"")
        for b in range(start, blocks):
            event = step_block(model, opt, pool, schedule, scorer, b)
            offset = append(log, event)
            chain.update(canonical(event) + b"\n")
            state = snapshot(
                model,
                opt,
                schedule,
                event,
                offset,
                chain.hexdigest(),
                identity,
                elapsed(timer, previous),
            )
            checkpoint.save(
                folder,
                state,
                final=b + 1 == blocks,
                special=profile == "pilot" and arm == "C" and b + 1 == 32,
            )
            write(folder / "elapsed.json", dict(block=b + 1, elapsed=elapsed(timer, previous)))
            if (b + 1) % 16 == 0:
                print(
                    f"{arm}-{seed} block {b + 1}/{blocks}  {elapsed(timer, previous)['wall']:.1f} s",
                    flush=True,
                )
            if b + 1 < blocks and (stopped or time.time() >= until or stop_after == b + 1):
                return False
        measured = elapsed(timer, previous)
        receipt = read(latest)
        result = dict(
            arm=arm,
            seed=seed,
            identity=identity,
            blocks=blocks,
            updates=blocks * 8,
            bytes=blocks * 8192,
            probe_bytes=(blocks + 1) * 3072,
            initial=init["model"],
            initial_optimizer=init["optimizer"],
            checkpoint=receipt["sha256"],
            tensor=receipt["tensor"],
            events=receipt["chain"],
            throughput=blocks * 8192 / measured["wall"],
            **measured,
        )
        if profile != "confirm":
            dev_timer = Timer()
            result["dev"] = score(model, development(root))
            result["dev_cost"] = dev_timer.result()
        write(folder / "result.json", result)
        return True
    finally:
        signal.signal(signal.SIGINT, old)


def diagnostic(root, folder, identity):
    """Read the halfway state four times. The untouched main arm has already finished."""
    from .core import rows, filehash

    before_hash = filehash(folder / "final.pt")
    events = list(rows(folder / "events.jsonl"))
    pool = TrainingPool(root)
    probe = ProbeScorer(root)
    dev = development(root)
    model, opt = initialize(19)
    init = ProbeScores(tuple(read(folder / "initial.json")["probe"]))
    timer = Timer()
    costs = {}
    outcomes = {}

    def clone():
        state = checkpoint.load(folder, identity, special=True)
        require(state["block"] == 32, "wrong branch point")
        schedule = Schedule(19, "C", pool.sizes, init)
        restore(state, model, opt, schedule)
        return schedule

    schedule = clone()
    starting = score(model, dev)
    selection = schedule.selector.choose(32)
    for i, s in enumerate(DOMAINS):
        t = Timer()
        schedule = clone()
        event = step_block(model, opt, pool, schedule, probe, 32, i)
        outcomes[s] = score(model, dev)
        costs[s] = t.result()
        if i == selection["source"]:
            require(event == events[32], "selected branch failed to replay")
    extra = timer.result()
    # Continue in isolation to prove that all remaining updates and weights match.
    replay_timer = Timer()
    schedule = clone()
    for b in range(32, 64):
        require(
            step_block(model, opt, pool, schedule, probe, b) == events[b], "main trajectory changed"
        )
    final = checkpoint.load(folder, identity)
    require(
        checkpoint.fingerprint(opt.state_dict()) == checkpoint.fingerprint(final["optimizer"]),
        "optimizer diverged",
    )
    require(
        checkpoint.fingerprint(schedule.state()) == checkpoint.fingerprint(final["schedule"]),
        "policy state diverged",
    )
    require(filehash(folder / "final.pt") == before_hash, "main checkpoint changed")
    chosen = DOMAINS[selection["source"]]
    best = min(outcomes, key=lambda s: outcomes[s]["macro"])
    return dict(
        seed=19,
        after_block=32,
        arm="C",
        before=starting,
        p=selection["p"],
        chosen=chosen,
        outcomes=outcomes,
        best=best,
        excess=outcomes[chosen]["macro"] - outcomes[best]["macro"],
        branch_cost=extra,
        per_branch=costs,
        training_bytes=3 * 8192,
        isolation=dict(
            **replay_timer.result(),
            blocks=32,
            training_bytes=32 * 8192,
            exact=True,
            final=before_hash,
        ),
    )
