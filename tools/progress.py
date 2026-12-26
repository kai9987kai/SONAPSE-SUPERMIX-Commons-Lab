"""Read-only, low-overhead progress report. Does not open training checkpoints or panels."""

import argparse
import json
import time
from pathlib import Path
from statistics import median


def read(p):
    return json.loads(p.read_bytes())


def status(run):
    lock = read(run / "protocol.lock.json")
    receipt = read(run / "status.json")
    budget = lock["plan"]["updates_per_run"] // 8
    expected = len(lock["order"]) * budget
    done = 0
    times = []
    current = None
    modified = None
    for k in lock["order"]:
        folder = run / k
        result = folder / "result.json"
        latest = folder / "latest.json"
        if result.exists():
            r = read(result)
            done += r["blocks"]
            times.append(r["wall"] / r["blocks"])
        elif latest.exists():
            current = k
            done += read(latest)["block"]
            modified = latest.stat().st_mtime
        elif (folder / "initial.json").exists():
            current = k
    return dict(
        profile=lock["profile"],
        active_or_paused_at=current,
        committed_blocks=done,
        total_blocks=expected,
        training_bytes=8192 * done,
        completed_arms=len(times),
        planned_arms=len(lock["order"]),
        seconds_since_checkpoint=round(time.time() - modified) if modified else None,
        projected_remaining_training_seconds=round((expected - done) * median(times))
        if times
        else None,
        complete=receipt["complete"],
        failed=receipt["failed"],
        sealed=(run / "sealed/complete.json").is_file(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(status(parser.parse_args().run), indent=2))
