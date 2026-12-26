"""A public aggregate bundle contains neither text nor file system paths."""

from pathlib import Path
import base64
from .analysis import coverage, difficult, paired
from .core import (
    ROOT,
    CFG,
    DOMAINS,
    MiB,
    atomic,
    read,
    rows,
    require,
    canonical,
    digest,
    write,
    filehash,
)
from .protocol import open_run, pairs, key
from .readers import TrainingPool
from .verify import check_files, seal_files


def event_view(event):
    d = {k: v for k, v in event.items() if k not in ("updates", "tensor")}
    d["train"] = sum(u["bpb"] for u in event["updates"]) / 8
    d["replayed"] = [
        dict(
            id=u["replay"]["id"],
            rank=u["replay"]["rank"],
            age=u["replay"]["age"],
            loss=u["losses"][-1],
        )
        for u in event["updates"]
        if u["replay"] and not u["replay"]["fallback"]
    ]
    return d


def build_bundle(run):
    run = Path(run)
    lock, data = open_run(run)
    profile = lock["profile"]
    status = read(run / "status.json")
    sealed = (run / "sealed/complete.json").is_file()
    results = []
    a = read(data / "audit.json")
    pool = TrainingPool(data)
    for arm, seed in pairs(profile):
        name = key(arm, seed)
        folder = run / name
        if not (folder / "result.json").is_file():
            continue
        r = read(folder / "result.json")
        events = list(rows(folder / "events.jsonl"))
        r["coverage"] = coverage(events, pool.sizes)
        r["difficult"] = difficult(events, pool)
        r["trace"] = [event_view(e) for e in events]
        if sealed:
            rec = read(run / "sealed" / (name + ".json"))
            require(
                rec["checkpoint"] == r["checkpoint"] and rec["key"] == name, "foreign evaluation"
            )
            r["score"] = rec["score"]
        else:
            r["score"] = r.get("dev")
        results.append(r)
    models = []
    for f in sorted((run / "exports").glob("?-*.json")):
        if f.name.count(".") > 1:
            continue
        entry = read(f)
        for fmt, item in entry["formats"].items():
            models.append(
                dict(
                    model=entry["model"],
                    origin=entry["origin"],
                    format=fmt,
                    bytes=item["bytes"],
                    sha256=item["sha256"],
                    delta=item["quantisation_bpb"],
                    ms=item["runtime"]["ms_per_byte"],
                )
            )

    def optional(p):
        return read(run / p) if (run / p).is_file() else None

    warnings = {
        "smoke": "Synthetic fixture. Software check only.",
        "pilot": "Development data. One training seed. No primary verdict.",
        "confirm": "Five paired repetitions on one split. No independent replication.",
    }
    commands = [
        f"python -m commons_lab verify --run runs/{profile}",
        f"python -m commons_lab report --run runs/{profile}",
    ]
    if profile == "smoke":
        commands.insert(0, "python -m commons_lab smoke --offline --out runs/smoke")
    elif profile == "pilot":
        commands.insert(
            0, "python -m commons_lab run --profile pilot --data local/three --out runs/pilot"
        )
    else:
        commands.insert(
            0,
            "python -m commons_lab run --protocol runs/confirm/protocol.lock.json --out runs/confirm",
        )
    errors = (
        [{"arm": d["arm"], "error": d["error"]} for d in rows(run / "errors.jsonl")]
        if (run / "errors.jsonl").exists()
        else []
    )
    analysis = paired(profile, results, sealed)
    if not status["complete"]:
        analysis = dict(status="Awaiting evaluation", verdict=None)
    return dict(
        schema="commons.run/1",
        profile=profile,
        namespace=a["namespace"],
        complete=status["complete"],
        sealed=sealed,
        identity=lock["identity"],
        code=lock["code"],
        settings=lock["settings"],
        limits=lock["limits"],
        data_id=a["identity"],
        seeds=CFG["profiles"][profile]["seeds"],
        plan=lock["plan"],
        warning=warnings[profile],
        split=a["split"],
        panels=a["panels"],
        hashes={s: x["sha256"] for s, x in a["inputs"].items()},
        counts=a["counts"],
        exclusions=a["exclusions"],
        errors=errors,
        failed=status["failed"],
        commands=commands,
        wall=status["elapsed"],
        branch=optional("branch.json"),
        models=models,
        references=optional("sealed/references.json" if sealed else "references.json"),
        analysis=analysis,
        runs=results,
    )


def receipt(bundle):
    return {
        "schema": "commons.receipt/1",
        "payload": canonical(bundle).decode(),
        "sha256": digest(bundle),
    }


def markdown(bundle):
    b = bundle
    a = b["analysis"]
    lines = [
        f"# {b['profile'].title()} · {a['status']}",
        "",
        b["warning"],
        "",
        f"Study digest `{b['identity']}`",
        "",
        "| Seed | Arm | Macro BPB | Pooled BPB | OER | PEP | PDR | Top-1 | Pooled byte PPL | Elapsed s | CPU s | Peak MiB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in b["runs"]:
        m = r["score"]
        vals = (
            [
                m["macro"],
                m["pooled"]["bpb"],
                *[m["domains"][s]["bpb"] for s in DOMAINS],
                m["pooled"]["accuracy"],
                m["pooled"]["perplexity"],
            ]
            if m
            else [None] * 7
        )
        lines.append(
            f"| {r['seed']} | {r['arm']} | "
            + " | ".join("pending" if x is None else f"{x:.5f}" for x in vals)
            + f" | {r['wall']:.2f} | {r['cpu']:.2f} | {r['peak'] / MiB:.1f} |"
        )
    if "primary" in a:
        lines.extend(
            [
                "",
                "## Paired changes",
                "",
                "Positive baseline minus candidate favours the candidate.",
                "",
                "| Difference | Mean BPB | Median | Wins | Ties | Losses | Per-seed BPB |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for k, v in {"B-C (primary)": a["primary"], **a["exploratory"]}.items():
            lines.append(
                f"| {k} | {v['mean']:+.6f} | {v['median']:+.6f} | {v['wins']} | {v['ties']} | {v['losses']} | "
                + ", ".join(f"{x:+.6f}" for x in v["gains"])
                + " |"
            )
        lines.extend(
            ["", "All contrasts except B−C are exploratory. Interaction uses (F−G)−(D−E)."]
        )
        if a["verdict"]:
            v = a["primary"]
            lines.extend(
                [
                    "",
                    f"**{a['verdict']}**. Failed criteria {', '.join(a['failed']) or 'none'}.",
                    f"Exact paired sign p = {v['sign_p']:.5f}. Five wins still give 0.0625.",
                    f"Geometric mean byte perplexity reduction {v['perplexity_reduction']:.3f}%.",
                    f"Median elapsed ratio {a['time_ratio']:.4f}. Domain changes C minus B "
                    + ", ".join(f"{d} {x:+.6f}" for d, x in a["domain_harm"].items())
                    + ".",
                ]
            )
    lines.extend(
        [
            "",
            "## Exposure",
            "",
            "| Run | Unique | Repeated | Replay | Queue cycles | OER / PEP / PDR bytes | Probe | Scored | Bytes/s |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for r in b["runs"]:
        c = r["coverage"]
        lines.append(
            f"| {r['arm']}-{r['seed']} | {c['unique']} | {c['repeated']} | {c['replay']} | {c['cycles']} | {c['source_bytes']} | {r['probe_bytes']} | {r['score']['pooled']['bytes'] if r['score'] else 0} | {r['throughput']:.0f} |"
        )
    return "\n".join(lines) + "\n"


def report(run):
    from .suite import history

    run = Path(run)
    check_files(run)
    b = build_bundle(run)
    write(run / "bundle.json", b)
    write(run / "import.commons.json", receipt(b))
    atomic(run / "report.md", markdown(b).encode())
    history(run)
    seal_files(run)
    return b["analysis"]


def workbench(run, out, also=()):
    run, out = Path(run), Path(out)
    check_files(run)
    fixture = read(run / "bundle.json")
    require(fixture["profile"] == "smoke" and fixture["complete"], "embed only a complete fixture")
    assets = {}
    for m in fixture["models"]:
        f = run / "exports" / f"{m['model']}-{m['format']}.commons"
        require(filehash(f) == m["sha256"], "changed fixture model")
        assets[m["format"]] = base64.b64encode(f.read_bytes()).decode()
    require(len(assets) == 4, "four fixture formats required")
    library = read(run / "fixture.passages.json")
    require(
        library["namespace"] == "fixture" and library["data_id"] == fixture["data_id"],
        "foreign index",
    )
    bundles = [receipt(fixture)]
    for path in also:
        path = Path(path)
        check_files(path)
        b = read(path / "bundle.json")
        require(b["namespace"] == "real", "additional imports need measured data")
        bundles.append(receipt(b))
    source = ROOT / "web"
    page = (source / "index.html").read_text(encoding="utf8")
    for name in ("style.css", "live.css", "runtime.js", "learn.js", "live.js", "app.js"):
        page = page.replace("{{" + name + "}}", (source / name).read_text(encoding="utf8"))
    payload = canonical(dict(bundles=bundles, models=assets, library=library)).decode()
    page = page.replace("{{payload}}", payload.replace("<", "\\u003c").replace(">", "\\u003e"))
    require("{{payload}}" not in page, "unbuilt template")
    atomic(out, page.encode("utf8"))
    return dict(path=str(out), bytes=out.stat().st_size, sha256=filehash(out))
