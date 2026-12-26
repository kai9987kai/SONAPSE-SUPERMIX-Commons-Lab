"""Fail closed on missing, mixed or unaccounted evidence. Reconstruct the schedule."""

from pathlib import Path
import math
from .core import CFG, DOMAINS, digest, filehash, require, read, rows, write, atomic
from .analysis import coverage, paired
from .protocol import arm_id, key, open_run, pairs
from .policy import Schedule, ProbeScores


def inventory(run):
    return {
        p.relative_to(run).as_posix(): filehash(p)
        for p in sorted(run.rglob("*"))
        if p.is_file()
        and p.relative_to(run).as_posix() not in ("SHA256SUMS", "inventory.json")
        and not p.name.endswith(".partial")
    }


def seal_files(run):
    manifest = inventory(run)
    write(run / "inventory.json", manifest)
    manifest["inventory.json"] = filehash(run / "inventory.json")
    atomic(run / "SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in sorted(manifest.items())).encode())


def check_files(run):
    actual = inventory(run)
    require(read(run / "inventory.json") == actual, "run file inventory changed")
    actual["inventory.json"] = filehash(run / "inventory.json")
    expected = "".join(f"{v}  {k}\n" for k, v in sorted(actual.items()))
    require((run / "SHA256SUMS").read_bytes() == expected.encode(), "run checksums changed")


def check_score(report, per_domain):
    from .evaluation import metrics, counters

    require(report == metrics(counters(report)), "score differs from raw counters")
    require(
        all(d["bytes"] == per_domain for d in report["domains"].values()), "metric target budget"
    )


def replay_events(arm, seed, sizes, initial, events):
    schedule = Schedule(seed, arm, sizes, ProbeScores(tuple(initial)))
    for b, event in enumerate(events):
        draw = schedule.selector.choose(b)
        i = draw["source"]
        require(
            event["block"] == b + 1
            and event["bytes"] == (b + 1) * 8192
            and all(event[k] == v for k, v in draw.items()),
            "wrong source or decision",
        )
        require(
            len(event["updates"]) == 8 and schedule.selector.prev == event["before"], "boundary"
        )
        for j, record in enumerate(event["updates"]):
            step = b * 8 + j + 1
            ids, choice = schedule.draw(i, step)
            require(
                step == record["step"] and record["ids"] == ids and choice == record["replay"],
                "window or replay mismatch",
            )
            require(not choice or not choice["fallback"], "replay fallback")
            losses = record["losses"]
            require(
                len(losses) == 8
                and record["finite"] is True
                and all(math.isfinite(x) and x >= 0 for x in [*losses, record["grad"]])
                and sum(losses) / 8 == record["bpb"],
                "invalid training trace",
            )
            schedule.memory.observe(i, ids, losses, step, bool(choice))
        change = schedule.selector.observe(i, ProbeScores(tuple(event["probe"])))
        require(all(event[k] == v for k, v in change.items()), "feedback mismatch")
        q = schedule.queues[i]
        require(event["queue"] == dict(epoch=q.epoch, cursor=q.cursor), "queue cursor")
    return schedule


def verify_arm(run, lock, arm, seed, initial_hashes, sizes):
    from .checkpoint import load, fingerprint

    folder = run / key(arm, seed)
    result = read(folder / "result.json")
    meta = read(folder / "initial.json")
    ident = arm_id(lock, arm, seed)
    for part in (meta, result):
        require(
            part["arm"] == arm and part["seed"] == seed and part["identity"] == ident,
            "swapped seed/arm",
        )
    expected = lock["plan"]["updates_per_run"]
    require(
        result["updates"] == expected
        and result["blocks"] * 8 == expected
        and result["bytes"] == expected * 1024
        and result["probe_bytes"] == (expected // 8 + 1) * 3072,
        "incorrect training or probe budget",
    )
    require(
        (result["initial"], result["initial_optimizer"])
        == initial_hashes
        == (meta["model"], meta["optimizer"])
        and meta["sizes"] == sizes,
        "initial hash or pool mismatch",
    )
    require(
        result["wall"] > 0
        and result["cpu"] >= 0
        and result["peak"] > 0
        and result["throughput"] == result["bytes"] / result["wall"],
        "invalid costs",
    )
    final = load(folder, ident)
    require(
        final["block"] == result["blocks"]
        and final["next_update"] == expected + 1
        and result["checkpoint"] == filehash(folder / "final.pt")
        and result["events"] == filehash(folder / "events.jsonl") == final["chain"],
        "checkpoint/event mismatch",
    )
    events = list(rows(folder / "events.jsonl"))
    require(
        len(events) == result["blocks"]
        and final["tensor"] == result["tensor"] == events[-1]["tensor"],
        "incorrect block count or weights",
    )
    schedule = replay_events(arm, seed, sizes, meta["probe"], events)
    require(
        fingerprint(schedule.state()) == fingerprint(final["schedule"]), "final policy mismatch"
    )
    c = coverage(events, sizes)
    replay = (expected - 24) * 128 if arm in "DEFG" else 0
    require(c["replay"] == replay and c["fallbacks"] == 0, "mismatched replay")
    if lock["profile"] == "pilot" and arm == "C":
        halfway = load(folder, ident, special=True)
        require(
            halfway["block"] == 32 and halfway["tensor"] == events[31]["tensor"],
            "missing branch point",
        )
    if lock["profile"] != "confirm":
        check_score(result["dev"], CFG["panels"][CFG["profiles"][lock["profile"]]["data"]]["dev"])
    return result


def verify(run, before_test=False, check=True):
    from .model import initialize
    from .checkpoint import fingerprint

    run = Path(run)
    lock, data = open_run(run)
    profile = lock["profile"]
    if check:
        check_files(run)
    status = read(run / "status.json")
    require(
        status["complete"] is True
        and status["completed"] == lock["order"]
        and status["failed"] is None,
        "suite incomplete",
    )
    require(not before_test or profile == "confirm", "before-test requires confirmation")
    a = read(data / "audit.json")
    for split in ("train", "probe") if profile == "confirm" else ("train", "probe", "dev"):
        for suffix in ("bin", "jsonl"):
            f = f"{split}.{suffix}"
            require(filehash(data / f) == a["files"][f], "changed input partition")
    sizes = [a["counts"]["train"][s]["valid"] // 128 for s in DOMAINS]
    expected = {key(*p) for p in pairs(profile)}
    actual = {p.parent.name for p in run.glob("*/result.json") if p.parent.name != "sealed"}
    require(actual == expected, "missing or extra arms")
    init = {}
    starts = {}
    results = []
    for arm, seed in pairs(profile):
        if seed not in init:
            net, opt = initialize(seed)
            init[seed] = (fingerprint(net.state_dict()), fingerprint(opt.state_dict()))
        result = verify_arm(run, lock, arm, seed, init[seed], sizes)
        probe = read(run / key(arm, seed) / "initial.json")["probe"]
        require(starts.setdefault(seed, probe) == probe, "initial probe mismatch")
        results.append(result)
    frozen = {key(r["arm"], r["seed"]): r["checkpoint"] for r in results}
    sealed = run / "sealed"
    scored = (sealed / "complete.json").exists()
    if scored:
        require(profile == "confirm", "unexpected sealed results")
        receipt = read(sealed / "complete.json")
        require(
            receipt["checkpoints"] == frozen and receipt["identity"] == lock["identity"],
            "mismatched freeze",
        )
        for r in results:
            k = key(r["arm"], r["seed"])
            rec = read(sealed / (k + ".json"))
            require(
                rec["checkpoint"] == frozen[k]
                and rec["key"] == k
                and digest(rec) == receipt["scores"][k],
                "invalid sealed result",
            )
            check_score(rec["score"], 65536)
            r["score"] = rec["score"]
    else:
        for r in results:
            r["score"] = r.get("dev")
    metrics = paired(profile, results, scored)
    if (run / "bundle.json").exists() and not before_test:
        from .report import build_bundle, receipt as public_receipt, markdown

        bundle = build_bundle(run)
        require(
            read(run / "bundle.json") == bundle
            and read(run / "import.commons.json") == public_receipt(bundle)
            and (run / "report.md").read_text(encoding="utf8") == markdown(bundle),
            "report does not match raw counters",
        )
    return dict(
        status="verified",
        profile=profile,
        runs=len(results),
        checkpoints=frozen,
        identity=lock["identity"],
        sealed=scored,
        analysis=metrics,
    )
