"""Sequential launcher and journal. Runtime measurements come from each child."""

from pathlib import Path
import subprocess
import sys
import time
from .core import Timer, read, write, append, require, machine, filehash, digest
from .protocol import arm_id, make_lock, key, pairs, open_run, preflight, validate, tree
from .verify import seal_files


def history(run, cmd=None):
    append(
        run / "history.jsonl",
        dict(
            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            args=cmd or ["python", "-m", "commons_lab", *sys.argv[1:]],
        ),
    )


def start(out, data=None, profile=None, protocol=None, minutes=None, working_mib=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol.lock.json"
    require(not (out / "run.json").exists(), "this run exists, use resume or a new output folder")
    if protocol:
        require(
            Path(protocol).resolve() == path.resolve(), "place protocol.lock.json in the run folder"
        )
        lock, data = validate(path)
        require(
            lock["profile"] == "confirm" and not (data / "sealed-use.json").exists(),
            "confirmation lock required and split must be untouched",
        )
        require(minutes is None and working_mib is None, "resource limits already locked")
    else:
        require(profile in ("pilot", "smoke") and data, "confirmation needs --protocol")
        if profile == "pilot":
            estimate = Path(data) / "estimate-pilot.json"
            require(
                estimate.exists()
                and read(estimate)["data_id"] == read(Path(data) / "audit.json")["identity"]
                and read(estimate)["engine"] == digest(tree()),
                "run estimate first",
            )
        preflight(data, profile, 2048 if working_mib is None else working_mib)
        lock = make_lock(
            data,
            profile,
            path,
            30 if minutes is None else minutes,
            2048 if working_mib is None else working_mib,
        )
    profile = lock["profile"]
    cost = preflight(data, profile, lock["limits"]["working_mib"])
    estimate = Path(data) / f"estimate-{profile}.json"
    if profile != "smoke":
        require(
            estimate.exists()
            and read(estimate)["data_id"] == lock["data_id"]
            and read(estimate)["engine"] == lock["code"],
            "run estimate on the same data and code first",
        )
        write(out / "estimate.json", read(estimate))
    write(
        out / "run.json",
        dict(
            schema="commons.run/1",
            identity=lock["identity"],
            profile=profile,
            lock_sha256=filehash(path),
            machine=machine(),
            preflight=cost,
        ),
    )
    write(out / "status.json", dict(complete=False, completed=[], elapsed=0.0, failed=None))
    return resume(out, initial=True)


def resume(run, initial=False, stop_after=0):
    run = Path(run)
    lock, data = open_run(run)
    status = read(run / "status.json")
    require(not status["complete"], "run is already complete")
    require(not (run / "sealed").exists(), "test phase already begun")
    profile = lock["profile"]
    cost = preflight(data, profile, lock["limits"]["working_mib"])
    if not initial:
        # A process crash may leave uncommitted events. Validate durable results independently.
        for k in status["completed"]:
            require(
                k in lock["order"] and (run / k / "result.json").is_file(), "lost completed arm"
            )
    if not initial and (run / "bundle.json").exists():
        for name in ("bundle.json", "import.commons.json", "report.md"):
            p = run / name
            if p.exists():
                p.replace(run / f"pending-{time.time_ns()}-{name}")
    history(run)
    print(dict(profile=profile, **lock["plan"], **cost, limits=lock["limits"]), flush=True)
    timer = Timer()
    deadline = time.time() + 60 * lock["limits"]["minutes"]
    t0 = status["elapsed"]
    current = None
    try:
        for arm, seed in pairs(profile):
            current = key(arm, seed)
            path = run / current
            if not (path / "result.json").exists():
                if time.time() >= deadline:
                    break
                print("Starting", current, flush=True)
                args = [
                    sys.executable,
                    "-m",
                    "commons_lab.worker",
                    str(run),
                    arm,
                    str(seed),
                    str(deadline),
                    str(stop_after),
                ]
                with (run / "worker.stderr.log").open("ab") as err:
                    child = subprocess.Popen(args, stderr=err)
                    try:
                        code = child.wait()
                    except KeyboardInterrupt:
                        child.wait()
                        raise
                if code == 75:
                    break
                require(
                    code == 0, f"worker {current} failed ({code}), see {run / 'worker.stderr.log'}"
                )
            r = read(path / "result.json")
            require(
                r["identity"] == arm_id(lock, arm, seed)
                and r["checkpoint"] == filehash(path / "final.pt")
                and r["events"] == filehash(path / "events.jsonl"),
                "corrupt completed arm",
            )
            if current not in status["completed"]:
                print(current, "complete", round(r["wall"], 2), "s", flush=True)
                status["completed"].append(current)
            status.update(failed=None, elapsed=t0 + timer.result()["wall"])
            write(run / "status.json", status)
        if status["completed"] == lock["order"]:
            if profile != "confirm":
                from .model import cpu
                from .evaluation import bigram
                from .readers import development

                cpu()
                ref = bigram(data, development(data))
                require(0 < ref["bigram"]["macro"] < 8, "fixture/reference bigram sanity failed")
                write(run / "references.json", ref)
            status["complete"] = True
    except (Exception, KeyboardInterrupt) as exc:
        status["failed"] = current
        append(run / "errors.jsonl", dict(arm=current, error=type(exc).__name__, message=str(exc)))
        raise
    finally:
        status["elapsed"] = t0 + timer.result()["wall"]
        write(run / "status.json", status)
        seal_files(run)
    if not status["complete"]:
        print(f'Incomplete. Resume with python -m commons_lab resume --run "{run}"')
    return status
