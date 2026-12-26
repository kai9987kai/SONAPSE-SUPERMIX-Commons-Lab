"""Freeze experimental identity separately from run location, timings and presentation."""

import os
import shutil
from pathlib import Path
from .core import ROOT, CFG, ARMS, MiB, digest, filehash, read, require, stack, write
from .stage import audit


# The numerical path, all inputs, decision rule, driver, and verification code are frozen.
ENGINE = (
    "__init__",
    "core",
    "acquire",
    "rights",
    "grouping",
    "fixtures",
    "stage",
    "readers",
    "windows",
    "model",
    "policy",
    "training",
    "evaluation",
    "analysis",
    "checkpoint",
    "protocol",
    "suite",
    "verify",
    "sealed",
    "estimate",
    "worker",
)


def tree():
    files = [ROOT / "commons_lab" / f"{name}.py" for name in ENGINE]
    files.extend(
        [ROOT / "configs/study.json", ROOT / "configs/sources.json", ROOT / "requirements.lock"]
    )
    return {p.relative_to(ROOT).as_posix(): filehash(p) for p in files}


def pairs(profile):
    result = []
    for k, seed in enumerate(CFG["profiles"][profile]["seeds"]):
        # Rotate by three so five successive starting arms are distinct.
        j = 3 * k % 8
        result.extend((a, seed) for a in ARMS[j:] + ARMS[:j])
    return result


def key(arm, seed):
    return f"{arm}-{seed}"


def arm_id(lock, arm, seed):
    return digest([lock["identity"], arm, seed])


def totals(profile):
    p = CFG["profiles"][profile]
    runs = len(pairs(profile))
    return dict(
        runs=runs,
        updates_per_run=p["updates"],
        bytes_per_run=p["updates"] * 1024,
        predicted_bytes=runs * p["updates"] * 1024,
        probe_bytes=runs * (p["updates"] // 8 + 1) * 3072,
    )


def make_lock(data, profile, path, minutes=30, working_mib=2048):
    path = Path(path)
    data = Path(data).resolve()
    require(not path.exists(), "protocol lock already exists")
    require(0 < minutes <= 1440 and working_mib > 0, "invalid limits")
    a = audit(data, True)
    require(a["namespace"] == CFG["profiles"][profile]["data"], "wrong data namespace")
    require(
        profile != "confirm" or not (data / "sealed-use.json").exists(),
        "this evaluation split has already been opened",
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    files = tree()
    lock = dict(
        schema="commons.protocol/1",
        profile=profile,
        settings=CFG,
        plan=totals(profile),
        order=[key(*p) for p in pairs(profile)],
        environment=stack(),
        data_id=a["identity"],
        split=a["split"],
        panels=a["panels"],
        inputs=a["inputs"],
        engine=files,
        code=digest(files),
        limits=dict(minutes=minutes, working_mib=working_mib),
        endpoint=CFG["endpoint"],
        rule=CFG["rule"],
        primary=CFG["primary"],
        pilot_changes="No pilot score tuning. See PROTOCOL.md for engineering history.",
    )
    lock["identity"] = digest(lock)
    lock["data_path"] = os.path.relpath(data, path.parent).replace(os.sep, "/")
    write(path, lock)
    return lock


def validate(path):
    path = Path(path).resolve()
    lock = read(path)
    data = (path.parent / lock["data_path"]).resolve()
    ident = digest({k: v for k, v in lock.items() if k not in ("identity", "data_path")})
    require(ident == lock["identity"] and lock["settings"] == CFG, "protocol or settings changed")
    require(
        tree() == lock["engine"] and digest(lock["engine"]) == lock["code"], "engine code changed"
    )
    profile = lock["profile"]
    require(
        lock["plan"] == totals(profile)
        and lock["order"] == [key(*p) for p in pairs(profile)]
        and lock["rule"] == CFG["rule"]
        and lock["primary"] == CFG["primary"]
        and lock["endpoint"] == CFG["endpoint"],
        "invalid frozen plan",
    )
    require(lock["environment"] == stack(), "different CPU software stack")
    a = audit(data, True)
    require(
        a["identity"] == lock["data_id"]
        and a["panels"] == lock["panels"]
        and a["split"] == lock["split"]
        and a["inputs"] == lock["inputs"]
        and a["namespace"] == CFG["profiles"][profile]["data"],
        "data identity mismatch",
    )
    return lock, data


def open_run(run):
    run = Path(run)
    lock, data = validate(run / "protocol.lock.json")
    m = read(run / "run.json")
    require(
        m["identity"] == lock["identity"]
        and m["lock_sha256"] == filehash(run / "protocol.lock.json")
        and m["profile"] == lock["profile"],
        "run/lock mismatch",
    )
    return lock, data


def projected_bytes(data, profile):
    prepared = sum(p.stat().st_size for p in Path(data).iterdir() if p.is_file())
    # Includes a conservative event and bundle allowance and two rolling slots.
    return (
        prepared
        + read(Path(data) / "audit.json")["compressed"]
        + (32 + 6 * len(pairs(profile))) * MiB
    )


def preflight(data, profile, limit):
    need = projected_bytes(data, profile)
    free = shutil.disk_usage(data).free
    require(
        need <= limit * MiB and free > need + 128 * MiB,
        f"need {need / MiB:.1f} MiB and 128 MiB disk reserve, budget {limit} MiB, free {free / MiB:.1f}",
    )
    return dict(projected_working_bytes=need, free=free)
