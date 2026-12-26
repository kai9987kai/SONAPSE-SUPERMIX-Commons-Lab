"""Disposable two-sampler wiring test. Run with python -m tools.first_path."""

import random
import sys
import subprocess
from pathlib import Path
import torch
from commons_lab.core import DOMAINS, Timer, derive, write
from commons_lab.fixtures import record
from commons_lab.model import initialize, batch, update, generate, ByteGRU, cpu


def main():
    base = Path("local/first")
    base.mkdir(parents=True, exist_ok=True)
    cpu()
    if len(sys.argv) > 1:
        net = ByteGRU()
        net.load_state_dict(torch.load(base / "demo.pt", map_location="cpu", weights_only=True))
        sample = generate(net, "A paper", seed=7, length=40)
        write(base / "sample.json", sample)
        print(sample)
        return
    stats = []
    for kind, p in [("equal", [1, 1, 1]), ("weighted", [2, 1, 3])]:
        net, opt = initialize(7)
        rng = random.Random(derive(7, "selector"))
        timer = Timer()
        log = []
        for i in range(16):
            s = rng.choices(DOMAINS, p)[0]
            xy = batch([(record(s, i * 8 + j)["text"].encode(), 0, 128) for j in range(8)])
            losses, _ = update(net, opt, xy)
            log.append([s, sum(losses) / 8])
        stats.append(dict(sampler=kind, observations=log, **timer.result()))
        print(kind, log[0], log[-1], timer.result(), flush=True)
    torch.save(net.state_dict(), base / "demo.pt")
    write(base / "trial.json", stats)
    subprocess.run([sys.executable, "-m", "tools.first_path", "reload"], check=True)


if __name__ == "__main__":
    main()
