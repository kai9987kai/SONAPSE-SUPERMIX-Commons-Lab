"""A separate, resumable CPU teaching run. The v1 training engine stays frozen."""

import copy
import hashlib
import math
import random
import shutil
from pathlib import Path

from .core import (
    ARMS,
    CFG,
    MiB,
    append,
    canonical,
    digest,
    filehash,
    read,
    require,
    rows,
    stack,
    write,
)
from .policy import P, Schedule
from .protocol import tree
from .report import event_view

SCHEMA = "commons.live/1"
PROMPT = "A small machine"
MAX_BLOCKS = 512


def validate_settings(settings):
    require(
        isinstance(settings, dict) and set(settings) == {"arm", "blocks", "seed", "paired"},
        "Expected arm, blocks, seed and paired.",
    )
    require(settings["arm"] in ARMS and type(settings["arm"]) is str, "Choose an arm A–H.")
    require(
        type(settings["blocks"]) is int and 4 <= settings["blocks"] <= MAX_BLOCKS,
        f"Choose 4–{MAX_BLOCKS} blocks.",
    )
    require(
        type(settings["seed"]) is int and 0 <= settings["seed"] <= 2147483647,
        "Use a whole seed between 0 and 2147483647.",
    )
    require(
        type(settings["paired"]) is bool and not (settings["paired"] and settings["arm"] == "B"),
        "The optional equal baseline requires a different candidate.",
    )
    return dict(settings)


def valid_pace(value):
    require(
        type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 10000,
        "Delay must be 0–10000 milliseconds.",
    )
    return int(value)


def preview(selector, block):
    """Inspect a copy. Neither the real generator nor the real policy advances."""
    clone = copy.deepcopy(selector)
    state = clone.rng.getstate()
    pick = clone.choose(block)
    if pick["forced"]:
        roll = None
    else:
        rng = random.Random(0)
        rng.setstate(state)
        roll = rng.random()
    return dict(block=block + 1, roll=roll, **pick)


def decision_row(event, pick):
    require(
        all(event[k] == pick[k] for k in ("block", "source", "p", "position", "forced")),
        "Source differs from the pre-training decision.",
    )
    require(
        all(not u["replay"] or not u["replay"]["fallback"] for u in event["updates"]),
        "Replay pool exhausted.",
    )
    view = event_view(event)
    view.update(roll=pick["roll"], tensor=event["tensor"])
    return view


def history(events, settings, sizes, probe):
    """Recover source rolls from the original streams and check each pre-draw vector."""
    from .policy import Selector, ProbeScores

    selector = Selector(settings["seed"], settings["arm"], sizes, ProbeScores(tuple(probe)))
    baseline = Selector(settings["seed"], "B", sizes, ProbeScores(tuple(probe)))
    result = []
    for i, event in enumerate(events):
        pick = preview(selector, i)
        selector.choose(i)
        row = decision_row(event, pick)
        require(event["before"] == selector.prev, "Discontinuous probe history.")
        feedback = selector.observe(event["source"], ProbeScores(tuple(event["probe"])))
        require(all(event[k] == v for k, v in feedback.items()), "Changed controller feedback.")
        if settings["paired"]:
            ref = event["reference"]
            row["reference"] = decision_row(ref, preview(baseline, i))
            baseline.choose(i)
            require(ref["before"] == baseline.prev, "Discontinuous baseline.")
            baseline.observe(ref["source"], ProbeScores(tuple(ref["probe"])))
        result.append(row)
    return result


def describe(root, settings):
    from .stage import audit

    a = audit(root, comparison=True)
    return dict(
        schema=SCHEMA,
        settings=validate_settings(settings),
        engine=digest(tree()),
        live_code=filehash(Path(__file__)),
        platform=stack(),
        data_id=a["identity"],
        namespace=a["namespace"],
        domains=list(CFG["domains"]),
        policy=P,
    )


class Learner:
    def __init__(self, seed, arm, pool, scorer):
        from .model import initialize
        from .checkpoint import fingerprint

        self.model, self.optimizer = initialize(seed)
        self.initial = fingerprint(self.model.state_dict())
        initial = scorer(self.model)
        self.first = list(initial.values)
        self.schedule = Schedule(seed, arm, pool.sizes, initial)

    def restore(self, state):
        from .checkpoint import fingerprint

        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.schedule.restore(state["schedule"])
        require(fingerprint(self.model.state_dict()) == state["tensor"], "Inconsistent weights.")

    def train(self, pool, scorer, i, progress=None):
        from .training import step_block

        # An observer of completed optimizer steps never writes to model state.
        hook = None
        if progress is not None:

            def on_step(*_):
                progress()

            hook = self.optimizer.register_step_post_hook(on_step)
        try:
            return step_block(self.model, self.optimizer, pool, self.schedule, scorer, i)
        finally:
            if hook is not None:
                hook.remove()


class Session:
    """A single writer commits journal bytes and both optimizers under one pointer."""

    def __init__(self, root, folder, settings, resume=False):
        import torch
        from . import checkpoint
        from .readers import TrainingPool
        from .evaluation import ProbeScorer

        self.folder = Path(folder)
        self.manifest = describe(root, settings)
        self.settings = self.manifest["settings"]
        self.pool = TrainingPool(root)
        self.scorer = ProbeScorer(root)
        self.main = Learner(settings["seed"], settings["arm"], self.pool, self.scorer)
        self.reference = None
        if settings["paired"]:
            self.reference = Learner(settings["seed"], "B", self.pool, self.scorer)
            require(
                self.reference.initial == self.main.initial
                and self.reference.first == self.main.first,
                "Different baseline initialization.",
            )
        self.manifest.update(
            initial=self.main.initial, probe=self.main.first, sizes=self.pool.sizes
        )
        self.identity = digest(self.manifest)
        self.manifest["identity"] = self.identity
        self.log = self.folder / "events.jsonl"
        self.chain = hashlib.sha256()
        self.elapsed = dict(wall=0.0, cpu=0.0, peak=0)
        self.trace = []
        if resume:
            require(
                read(self.folder / "live.json") == self.manifest,
                "Different model, data, code or plan.",
            )
            if (self.folder / "latest.json").is_file():
                state = checkpoint.load(self.folder, self.identity, repair=True)
                self.main.restore(state)
                if self.reference:
                    self.reference.restore(state["reference"])
                torch.set_rng_state(state["torch_rng"])
                self.elapsed = state["elapsed"]
                self.chain.update(self.log.read_bytes())
                self.trace = history(rows(self.log), settings, self.pool.sizes, self.main.first)
                require(
                    0 < len(self.trace) == state["block"] <= settings["blocks"]
                    and self.trace[-1]["tensor"] == state["tensor"]
                    and self.trace[-1]["probe"] == self.main.schedule.selector.prev,
                    "Journal and checkpoint disagree.",
                )
                if self.reference:
                    require(
                        self.trace[-1]["reference"]["tensor"] == state["reference"]["tensor"],
                        "Mismatched baseline checkpoint.",
                    )
            else:
                require(
                    not any(self.folder.glob("*.pt"))
                    and (not self.log.exists() or not self.log.stat().st_size),
                    "Missing checkpoint pointer.",
                )
                self.log.touch()
        else:
            self.folder.mkdir(parents=True, exist_ok=False)
            write(self.folder / "live.json", self.manifest)
            self.log.touch(exist_ok=False)
        self.sample = self.continuation()
        self.package = self.export()

    def continuation(self):
        from .model import generate

        result = generate(
            self.main.model,
            PROMPT,
            seed=self.settings["seed"],
            length=48,
            temperature=0.75,
            top_k=16,
        )
        return dict(block=len(self.trace), **result)

    def export(self):
        from .portable import package

        origin = self.trace[-1]["tensor"] if self.trace else self.main.initial
        arrays = {k: v.numpy() for k, v in self.main.model.state_dict().items()}
        return package(arrays, "int8", origin)[0]

    def next_draw(self):
        require(len(self.trace) < self.settings["blocks"], "Run has finished.")
        return preview(self.main.schedule.selector, len(self.trace))

    def advance(self, progress=None):
        from . import checkpoint
        from .training import snapshot, elapsed
        from .core import Timer

        require(
            shutil.disk_usage(self.folder).free >= 48 * MiB, "Insufficient space for a checkpoint."
        )
        timer = Timer()
        i = len(self.trace)
        pick = self.next_draw()
        event = self.main.train(self.pool, self.scorer, i, progress)
        display = decision_row(event, pick)
        if self.reference:
            baseline = preview(self.reference.schedule.selector, i)
            other = self.reference.train(self.pool, self.scorer, i, progress)
            event["reference"] = other
            display["reference"] = decision_row(other, baseline)
        offset = append(self.log, event)
        self.chain.update(canonical(event) + b"\n")
        self.elapsed = elapsed(timer, self.elapsed)
        state = snapshot(
            self.main.model,
            self.main.optimizer,
            self.main.schedule,
            event,
            offset,
            self.chain.hexdigest(),
            self.identity,
            self.elapsed,
        )
        if self.reference:
            state["reference"] = dict(
                model=self.reference.model.state_dict(),
                optimizer=self.reference.optimizer.state_dict(),
                schedule=self.reference.schedule.state(),
                tensor=event["reference"]["tensor"],
            )
        final = i + 1 == self.settings["blocks"]
        checkpoint.save(self.folder, state, final=final)
        self.trace.append(display)
        self.sample = self.continuation()
        self.package = self.export()
        if final:
            write(
                self.folder / "complete.json",
                dict(
                    identity=self.identity,
                    blocks=i + 1,
                    bytes_per_arm=event["bytes"],
                    tensor=event["tensor"],
                    events=self.chain.hexdigest(),
                    initial_probe=self.main.first,
                    final_probe=event["probe"],
                    compute=self.elapsed,
                    reference=display.get("reference", {}).get("tensor"),
                ),
            )
        return display
