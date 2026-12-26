"""Private sub-process entry point. The CLI orchestrator never trains in-process."""

from pathlib import Path
import sys
from .core import require
from .protocol import key, open_run, arm_id, pairs


def main():
    from .training import fit

    run, arm, seed, deadline, stop = sys.argv[1:]
    run = Path(run)
    seed = int(seed)
    lock, data = open_run(run)
    require((arm, seed) in pairs(lock["profile"]), "invalid job")
    ok = fit(
        data,
        run / key(arm, seed),
        lock["profile"],
        arm,
        seed,
        arm_id(lock, arm, seed),
        float(deadline),
        int(stop) or None,
    )
    return 0 if ok else 75


if __name__ == "__main__":
    raise SystemExit(main())
