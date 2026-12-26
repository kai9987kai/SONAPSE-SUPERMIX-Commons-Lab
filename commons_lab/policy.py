"""Policies have no corpus handles. All randomness is private and replayable."""

import math
import random
from dataclasses import dataclass
from typing import Protocol
import numpy as np

from .core import CFG, DOMAINS, derive, require, sha

P = CFG["policy"]
R = CFG["replay"]


@dataclass(frozen=True)
class ProbeScores:
    values: tuple[float, float, float]

    def __post_init__(self):
        require(
            len(self.values) == 3 and all(math.isfinite(x) and x >= 0 for x in self.values),
            "invalid probe feedback",
        )


class SourcePolicy(Protocol):
    def choose(self, block: int) -> dict: ...
    def observe(self, source: int, new: ProbeScores) -> dict: ...


class MemoryPolicy(Protocol):
    def draw(self, source: int, exclude: list, step: int) -> dict: ...
    def observe(self, source: int, ids: list, losses: list, step: int, replay: bool): ...


def categorical(p, rng):
    require(
        all(math.isfinite(x) and x >= 0 for x in p) and abs(sum(p) - 1) < 1e-10,
        "invalid probabilities",
    )
    r = rng.random()
    for i, x in enumerate(p):
        r -= x
        if r < 0:
            return i
    return len(p) - 1


class Selector:
    def __init__(self, seed, arm, sizes, initial):
        require(isinstance(initial, ProbeScores), "feedback requires a probe score")
        self.mode = CFG["arms"][arm][0]
        self.warm = list(range(3))
        random.Random(derive(seed, "warmup")).shuffle(self.warm)
        self.weights = [n / sum(sizes) for n in sizes]
        self.prev = list(initial.values)
        self.matrix = [[0.0] * 3 for _ in DOMAINS]
        self.counts = [0] * 3
        self.position = 0
        self.rng = random.Random(derive(seed, "selector"))

    def adaptive(self):
        u = [sum(row) / 3 - P["penalty"] * max(0, -min(row)) for row in self.matrix]
        exp = [math.exp((v - max(u)) / P["temperature"]) for v in u]
        floor = P["exploration"] / 3
        p = [floor + (1 - P["exploration"]) * v / sum(exp) for v in exp]
        require(min(p) >= floor, "exploration floor")
        return p

    def choose(self, block):
        position = self.position
        if block < 3:
            i = self.warm[block]
            p = [float(i == j) for j in range(3)]
        else:
            p = (
                self.weights
                if self.mode == "proportional"
                else [1 / 3] * 3
                if self.mode == "equal"
                else self.adaptive()
            )
            i = categorical(p, self.rng)
            self.position += 1
        require(abs(sum(p) - 1) < 1e-10, "probability mass")
        return dict(source=i, p=p, position=position, forced=block < 3)

    def observe(self, source, new):
        require(isinstance(new, ProbeScores), "feedback requires a probe score")
        raw = [a - b for a, b in zip(self.prev, new.values)]
        clip = [max(-P["clip"], min(P["clip"], v)) for v in raw]
        row = (source + int(self.mode == "shifted")) % 3
        self.matrix[row] = [
            (1 - P["alpha"]) * x + P["alpha"] * y for x, y in zip(self.matrix[row], clip)
        ]
        self.counts[row] += 1
        self.prev = list(new.values)
        return dict(
            raw=raw,
            clipped=clip,
            row=row,
            matrix=[r[:] for r in self.matrix],
            counts=self.counts[:],
            probe=self.prev[:],
            adaptive_p=self.adaptive(),
        )

    def state(self):
        return dict(
            prev=self.prev,
            matrix=self.matrix,
            counts=self.counts,
            position=self.position,
            rng=self.rng.getstate(),
        )

    def restore(self, state):
        self.rng.setstate(state["rng"])
        for k in ("prev", "matrix", "counts", "position"):
            setattr(self, k, state[k])


class Queue:
    """Persist seed, epoch, cursor and permutation digest instead of a large ID array."""

    def __init__(self, seed, source, size):
        require(size > 0, "empty training queue")
        self.size = size
        self.seed = seed
        self.source = source
        self.cursor = 0
        self.reset(0)

    def reset(self, epoch):
        self.epoch = epoch
        key = derive(self.seed, "queue", self.source, epoch)
        self.order = np.random.default_rng(key).permutation(self.size).astype("<i4")
        self.permutation = sha(self.order.tobytes())

    def take(self, n):
        out = []
        while len(out) < n:
            if self.cursor == self.size:
                self.reset(self.epoch + 1)
                self.cursor = 0
            end = min(self.size, self.cursor + n - len(out))
            out.extend(self.order[self.cursor : end].tolist())
            self.cursor = end
        return out

    def state(self):
        return {k: v for k, v in vars(self).items() if k != "order"}

    def restore(self, state):
        self.reset(state["epoch"])
        self.cursor = state["cursor"]
        require(self.state() == state and 0 <= self.cursor <= self.size, "queue mismatch")


class FIFO:
    def __init__(self, seed, mode):
        self.mode = mode
        self.rng = random.Random(derive(seed, "replay"))
        self.stores = [{} for _ in DOMAINS]
        self.position = 0

    def draw(self, source, exclude, step):
        store = self.stores[source]
        ids = [k for k in store if k not in exclude]
        if not ids:
            return {"fallback": True}
        ids.sort(key=lambda k: (-store[k]["loss"], k))
        n = len(ids)
        if self.mode == "priority":
            ranks = [1 / math.sqrt(i + 1) for i in range(n)]
            total = sum(ranks)
            f = R["uniform_mix"]
            probs = [(1 - f) * r / total + f / n for r in ranks]
        else:
            probs = [1 / n] * n
        pos = self.position
        idx = categorical(probs, self.rng)
        self.position += 1
        k = ids[idx]
        item = store[k]
        return dict(
            id=k,
            rank=idx + 1,
            eligible=n,
            p=probs[idx],
            estimate=item["loss"],
            age=step - item["last"],
            first=item["first"],
            prior_replays=item["replays"],
            position=pos,
            fallback=False,
        )

    def observe(self, source, ids, losses, step, replay):
        if self.mode == "off":
            return
        store = self.stores[source]
        # Refresh all old entries before FIFO eviction for new arrivals.
        old = set(store)
        for j, (k, loss) in enumerate(zip(ids, losses, strict=True)):
            require(math.isfinite(loss) and loss >= 0, "non-finite memory loss")
            if k in old:
                x = store[k]
                x["loss"] += (loss - x["loss"]) * R["ema"]
                x["last"] = step
                x["replays"] += int(replay and j == len(ids) - 1)
            else:
                store[k] = dict(loss=loss, first=step, last=step, replays=0)
                old.add(k)
        while len(store) > R["capacity"]:
            del store[next(iter(store))]

    def state(self):
        return dict(rng=self.rng.getstate(), stores=self.stores, position=self.position)

    def restore(self, state):
        self.rng.setstate(state["rng"])
        self.stores = state["stores"]
        self.position = state["position"]


class Schedule:
    """Training and verification both replay the same decisions against logged measurements."""

    def __init__(self, seed, arm, sizes, initial, selector=Selector, memory=FIFO):
        self.selector = selector(seed, arm, sizes, initial)
        self.mode = CFG["arms"][arm][1]
        self.memory = memory(seed, self.mode)
        self.queues = [Queue(seed, s, n) for s, n in zip(DOMAINS, sizes)]

    def draw(self, i, step):
        replay = self.mode != "off" and step > 24
        q = self.queues[i]
        ids = q.take(7 if replay else 8)
        choice = None
        if replay:
            choice = self.memory.draw(i, ids, step)
            ids.extend(q.take(1) if choice["fallback"] else [choice["id"]])
        return ids, choice

    def state(self):
        return {
            "selector": self.selector.state(),
            "memory": self.memory.state(),
            "queues": [q.state() for q in self.queues],
        }

    def restore(self, state):
        self.selector.restore(state["selector"])
        self.memory.restore(state["memory"])
        for q, d in zip(self.queues, state["queues"], strict=True):
            q.restore(d)
