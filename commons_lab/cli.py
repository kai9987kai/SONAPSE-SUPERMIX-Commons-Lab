"""Command routing. Data access and research methods live in separate modules."""

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from .core import ROOT, CFG, read, require, write, machine


def parser():
    p = argparse.ArgumentParser(
        prog="python -m commons_lab", description="Local three-domain byte GRU lab"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(cmd, help, **kwargs):
        group = sub.add_parser(cmd, help=help, description=help)
        for name, default in kwargs.items():
            if isinstance(default, bool):
                group.add_argument("--" + name.replace("_", "-"), action="store_true")
            else:
                group.add_argument(
                    "--" + name.replace("_", "-"),
                    default=default,
                    type=type(default) if default is not None else Path,
                )
        return group

    def limits(g, optional=False):
        g.add_argument(
            "--minutes",
            type=float,
            default=None if optional else 30,
            help="training session wall limit",
        )
        g.add_argument(
            "--working-mib",
            type=int,
            default=None if optional else 2048,
            help="working-data budget",
        )

    add("doctor", "Inspect the CPU stack, disk and FTS5")
    add(
        "fetch",
        "Verify local archives or stream the pinned pack",
        cache=Path(".cache/commons"),
        sources=ROOT / "configs/sources.json",
        from_dir=None,
        offline=False,
        reduced=False,
    )
    add(
        "prepare",
        "Filter, group and freeze partitions",
        cache=Path(".cache/commons"),
        out=Path("local/three"),
        reduced=False,
    )
    add("audit", "Validate the split and report exclusions", data=Path("local/three"))
    limits(
        add(
            "estimate",
            "Time disposable B slices with and without probes",
            data=Path("local/three"),
            profile="pilot",
            large=False,
        )
    )
    limits(
        add(
            "smoke",
            "Create offline fixtures, train A–H and export evidence",
            offline=False,
            out=Path("runs/smoke"),
        )
    )
    limits(
        add(
            "lock",
            "Freeze the confirmation plan",
            profile="confirm",
            data=Path("local/three"),
            out=Path("runs/confirm/protocol.lock.json"),
        )
    )
    g = add("run", "Run a pilot or the frozen comparison", protocol=None, data=None, out=None)
    g.add_argument("--profile", choices=["pilot"])
    limits(g, True)
    for cmd, help in [
        ("resume", "Continue the last committed block"),
        ("report", "Write Markdown and import JSON"),
        ("verify", "Replay policy decisions and check the inventory"),
        ("evaluate", "Score the complete frozen cohort"),
    ]:
        g = add(cmd, help, run=Path("runs/confirm"))
        if cmd == "verify":
            g.add_argument("--before-test", action="store_true")
        if cmd == "evaluate":
            g.add_argument("--sealed", action="store_true", required=True)
    add(
        "branch",
        "Replay C’s pilot midpoint and all three alternatives",
        run=Path("runs/pilot"),
        arm="C",
        seed=19,
        block=32,
    )
    add(
        "export",
        "Calibrate and reload matched packages",
        run=Path("runs/pilot"),
        arm="C",
        seed=19,
        formats="all",
    )
    g = add(
        "generate",
        "Sample new bytes from a local .commons model",
        seed=19,
        prompt="A small machine",
        length=96,
        top_k=16,
        temperature=0.0,
        stop="",
    )
    g.add_argument("--model", required=True, type=Path)
    add(
        "index",
        "Build a local training-only SQLite library and bounded passage export",
        data=Path("local/three"),
        out=Path("local/reference.sqlite"),
        lexical=False,
    )
    g = add(
        "search",
        "Retrieve references with optional local brief",
        index=Path("local/reference.sqlite"),
        lexical=False,
        brief=None,
    )
    g.add_argument("--query", required=True)
    g = add(
        "workbench",
        "Build offline HTML from the smoke receipt",
        run=Path("runs/smoke"),
        out=Path("dist/Commons-Lab.html"),
    )
    g.add_argument(
        "--also", type=Path, action="append", default=[], help="embed another aggregate run receipt"
    )
    g = add(
        "live",
        "Watch a new local training run on 127.0.0.1",
        out=Path("runs/live"),
        port=8797,
        blocks=128,
        seed=19,
        paired=False,
        start=False,
        open=False,
    )
    g.add_argument("--arm", choices=list(CFG["arms"]), default="G")
    g.add_argument(
        "--pace", type=float, default=1.5, help="seconds to read each completed block (0–10)"
    )
    source = g.add_mutually_exclusive_group()
    source.add_argument(
        "--data", type=Path, help="prepared three-domain pack (auto-detected by default)"
    )
    source.add_argument("--fixture", action="store_true", help="use only synthetic local examples")
    g.add_argument("--resume", help="live run ID under --out, restored at its last safe boundary")
    return p


def finish_smoke(run):
    from .retrieval import build_index, benchmark
    from .exports import export
    from .report import report
    from .verify import seal_files
    from .protocol import open_run

    lock, data = open_run(run)
    require(lock["profile"] == "smoke", "expected fixture")
    index = run / "fixture.sqlite"
    if not index.exists():
        build_index(data, index)
    write(run / "retrieval.json", benchmark(data, index))
    seal_files(run)
    if not (run / "exports/C-7.json").exists():
        export(run, "C", 7)
    report(run)
    return {"status": "complete", "profile": "smoke", "receipt": str(run / "import.commons.json")}


def dispatch(a):
    from . import acquire, stage, protocol, suite, report
    from .verify import verify, check_files, seal_files

    c = a.cmd
    if c == "live":
        from .live_server import launch

        return launch(a)
    if c == "doctor":
        import torch
        from .model import initialize
        from configs.schema import validate

        validate(CFG, read(ROOT / "configs/sources.json"))
        model, _ = initialize(7)
        with sqlite3.connect(":memory:") as db:
            has_fts = bool(
                db.execute("SELECT sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[0]
            )
        return dict(
            machine=machine(),
            configuration=CFG["version"],
            torch_build=torch.__version__,
            threads=torch.get_num_threads(),
            fts5=has_fts,
            free=shutil.disk_usage(".").free,
            tensors=model.inventory(),
            parameters=sum(p.numel() for p in model.parameters()),
        )
    if c == "fetch":
        return acquire.fetch(a.cache, a.sources, a.from_dir, a.offline, a.reduced)
    if c == "prepare":
        return stage.prepare(a.cache, a.out, reduced=a.reduced)
    if c == "audit":
        return stage.audit(a.data, read(a.data / "audit.json")["namespace"] != "reduced")
    if c == "estimate":
        from .estimate import estimate

        require(a.profile in CFG["profiles"], "unknown profile")
        return estimate(a.data, a.profile, a.large, a.minutes, a.working_mib)
    if c == "smoke":
        run = a.out
        if (run / "run.json").exists():
            lock, _ = protocol.open_run(run)
            require(lock["profile"] == "smoke", "not a smoke run")
            if read(run / "status.json")["complete"] and (run / "bundle.json").exists():
                return verify(run)
            status = read(run / "status.json")
            if not status["complete"]:
                status = suite.resume(run)
        else:
            require(not run.exists() or not any(run.iterdir()), "use an empty output folder")
            stage.prepare(run / "archives", run / "data", fixture=True)
            status = suite.start(
                run, run / "data", "smoke", minutes=a.minutes, working_mib=a.working_mib
            )
        return finish_smoke(run) if status["complete"] else status
    if c == "lock":
        require(a.profile == "confirm", "only confirm is explicitly locked")
        lock = protocol.make_lock(a.data, a.profile, a.out, a.minutes, a.working_mib)
        return {"identity": lock["identity"], "plan": lock["plan"], "limits": lock["limits"]}
    if c == "run":
        require(not a.protocol or not (a.data or a.profile), "use protocol or profile, not both")
        return suite.start(
            a.out or (a.protocol.parent if a.protocol else Path("runs/pilot")),
            a.data or Path("local/three"),
            a.profile or "pilot",
            a.protocol,
            a.minutes,
            a.working_mib,
        )
    if c == "resume":
        status = suite.resume(a.run)
        if status["complete"] and read(a.run / "run.json")["profile"] == "smoke":
            return finish_smoke(a.run)
        return status
    if c == "verify":
        result = verify(a.run, before_test=a.before_test)
        return {k: v for k, v in result.items() if k != "checkpoints"}
    if c == "branch":
        from .training import diagnostic

        lock, data = protocol.open_run(a.run)
        require(
            (lock["profile"], a.arm, a.seed, a.block) == ("pilot", "C", 19, 32),
            "pilot C/19 block 32 only",
        )
        check_files(a.run)
        result = diagnostic(data, a.run / "C-19", protocol.arm_id(lock, "C", 19))
        write(a.run / "branch.json", result)
        suite.history(a.run)
        seal_files(a.run)
        return result
    if c == "evaluate":
        from .sealed import evaluate

        return evaluate(a.run)["analysis"]
    if c == "export":
        from .exports import export

        return export(a.run, a.arm, a.seed, a.formats)
    if c == "generate":
        from .portable import load_model
        from .model import generate

        return generate(
            load_model(a.model), a.prompt, a.seed, a.length, a.temperature, a.top_k, a.stop
        )
    if c == "index":
        from .retrieval import build_index

        return build_index(a.data, a.out, a.lexical)
    if c == "search":
        from .retrieval import search, brief

        result = brief(a.query, search(a.index, a.query, a.lexical))
        if a.brief:
            require(not a.brief.exists(), "brief file exists")
            write(a.brief, result)
        return result
    if c == "report":
        return report.report(a.run)
    if c == "workbench":
        return report.workbench(a.run, a.out, a.also)
    raise ValueError("unknown command")


def main():
    args = parser().parse_args()
    try:
        result = dispatch(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return 75 if result.get("complete") is False else 0
    except (
        ValueError,
        OSError,
        KeyError,
        RuntimeError,
        TypeError,
        sqlite3.Error,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"Commons Lab • {args.cmd} failed — {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Use resume with the run folder.", file=sys.stderr)
        return 130
