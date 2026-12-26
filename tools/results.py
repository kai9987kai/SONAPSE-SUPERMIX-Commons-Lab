"""Create the written tables from verified receipts. No training, network or panel access."""

from pathlib import Path
from statistics import median, mean
import json
from recheck import check

ROOT = Path(__file__).resolve().parents[1]
D = ("oer", "pep", "pdr")


def read(p):
    return json.loads(p.read_bytes())


def put(p, s):
    p.write_text(s.rstrip() + "\n", encoding="utf8", newline="\n")


def table(cols, rows):
    return "\n".join(
        "| " + " | ".join(str(x) for x in row) + " |"
        for row in [cols, ["---"] + ["---:"] * (len(cols) - 1), *rows]
    )


def primary(b):
    a = b["analysis"]
    p = a["primary"]
    runs = {(r["seed"], r["arm"]): r for r in b["runs"]}
    values = []
    for s in b["seeds"]:
        x, y = runs[s, "B"], runs[s, "C"]
        values.append(
            [
                s,
                f"{x['score']['macro']:.6f}",
                f"{y['score']['macro']:.6f}",
                f"{x['score']['macro'] - y['score']['macro']:+.6f}",
                f"{y['wall'] / x['wall']:.3f}",
            ]
        )
    out = [
        table(["Seed", "B BPB", "C BPB", "B−C BPB", "Time C/B"], values),
        f"Mean gain {p['mean']:+.6f} BPB, median {p['median']:+.6f}, range [{p['lo']:+.6f}, {p['hi']:+.6f}]. "
        f"C won {p['wins']}, lost {p['losses']} and tied {p['ties']}. "
        f"Geometric-mean byte perplexity {'fell' if p['perplexity_reduction'] >= 0 else 'rose'} by {abs(p['perplexity_reduction']):.3f}%.",
    ]
    if b["sealed"]:
        v = a["criteria"]
        items = [
            ("min_gain", "Mean BPB gain", p["mean"], "≥ 0.020"),
            ("min_wins", "C wins", p["wins"], "≥ 4"),
            ("max_harm", "Largest domain worsening", max(a["domain_harm"].values()), "≤ 0.030"),
            ("max_time", "Median paired time ratio", a["time_ratio"], "≤ 1.15"),
        ]
        out.append(
            table(
                ["Frozen test", "Measured", "Requirement", "Result"],
                [
                    [title, f"{x:.6f}" if k != "min_wins" else x, t, "Met" if v[k] else "Missed"]
                    for k, title, x, t in items
                ],
            )
        )
        out.append(
            f"**{a['verdict'].capitalize()}.** Two-sided exact paired sign test p = {p['sign_p']:.5f}, "
            "excluding exact ties. Even five wins give 0.0625. The seeds repeat training on one "
            "frozen split. No statistical significance or independent replication is claimed."
        )
        out.append(
            "Mean domain changes C minus B, positive is worse. "
            + ", ".join(f"{k.upper()} {a['domain_harm'][k]:+.6f} BPB" for k in D)
            + "."
        )
        e = a["exploratory"]
        rows = [
            [
                k,
                f"{s['mean']:+.6f}",
                f"{s['median']:+.6f}",
                s["wins"],
                s["ties"],
                " · ".join(f"{x:+.5f}" for x in s["gains"]),
            ]
            for k, s in e.items()
        ]
        out.extend(
            [
                "### Exploratory contrasts",
                "For each X−Y pair, a positive difference means Y had lower BPB.",
                table(
                    [
                        "BPB contrast",
                        "Mean",
                        "Median",
                        "Positive",
                        "Ties",
                        "Per seed in the order above",
                    ],
                    rows,
                ),
            ]
        )
        h = e["H-C"]
        out.append(
            f"Compared with deliberately misassigned feedback H, C won {h['wins']} of {len(b['seeds'])} "
            f"pairs. H minus C averaged {h['mean']:+.6f} BPB. "
            + (
                "Evidence that correct source attribution helped is weak."
                if h["mean"] <= 0 or h["wins"] <= 2
                else "This comparison is exploratory and shares the same split."
            )
        )
        if e["A-C"]["mean"] < 0:
            out.append(
                "Proportional sampling A also had lower mean BPB than C."
                if p["mean"] <= 0
                else "C beat B on average but lost to proportional sampling A."
            )
        out.append(
            "D and E compare uniform and priority replay under equal sampling. F and G repeat that comparison under adaptation. The interaction is (F−G)−(D−E). G versus B alone cannot isolate a replay benefit."
        )
    return "\n\n".join(out)


def domains(b):
    paired = {(r["seed"], r["arm"]): r["score"]["domains"] for r in b["runs"]}
    rows = []
    for d in D:
        base = [paired[s, "B"][d]["bpb"] for s in b["seeds"]]
        candidate = [paired[s, "C"][d]["bpb"] for s in b["seeds"]]
        harms = [x - y for x, y in zip(candidate, base, strict=True)]
        rows.append(
            [
                d.upper(),
                f"{mean(base):.6f}",
                f"{mean(candidate):.6f}",
                f"{mean(harms):+.6f}",
                sum(h < 0 for h in harms),
                " · ".join(f"{h:+.5f}" for h in harms),
            ]
        )
    return table(["Domain", "B BPB", "C BPB", "C−B change", "C wins", "Change by seed"], rows)


def probe_diagnostic(b):
    runs = {(r["arm"], r["seed"]): r for r in b["runs"]}
    records = []
    probe_gains = []
    for seed in b["seeds"]:
        baseline, candidate = runs["B", seed], runs["C", seed]
        probe = mean(baseline["trace"][-1]["probe"]) - mean(candidate["trace"][-1]["probe"])
        probe_gains.append(probe)
        test = baseline["score"]["macro"] - candidate["score"]["macro"]
        counts = [
            " / ".join(str(v // 8192) for v in r["coverage"]["source_bytes"])
            for r in (baseline, candidate)
        ]
        records.append([seed, *counts, f"{probe:+.6f}", f"{test:+.6f}"])
    return f"""### Controller feedback versus test loss

{table(["Seed", "B blocks OER / PEP / PDR", "C blocks OER / PEP / PDR", "Final probe B−C", "Test B−C"], records)}

The mean terminal controller-probe gain was {mean(probe_gains):+.6f} BPB. The corresponding sealed gain was {b["analysis"]["primary"]["mean"]:+.6f} BPB. This comparison is descriptive and was added after scoring. Each controller probe uses only eight windows per domain and is revisited throughout training. It is an input to the selector. It cannot substitute for the separate test endpoint."""


def timing_check(b):
    cost = read(ROOT / "local/probe-cost.json")
    assert cost["code"] == b["code"] and cost["data_id"] == b["data_id"]
    rows = []
    for i, pair in enumerate(cost["pairs"], 1):
        assert pair["off"]["trajectory"] == pair["on"]["trajectory"]
        rows.append(
            [
                i,
                " → ".join(pair["order"]),
                f"{pair['off']['cpu']:.3f}",
                f"{pair['on']['cpu']:.3f}",
                f"{pair['cpu_overhead']:+.2%}",
                f"{pair['off']['wall']:.3f}",
                f"{pair['on']['wall']:.3f}",
                f"{pair['wall_overhead']:+.2%}",
            ]
        )
    cpu = cost["summary"]["cpu"]
    wall = cost["summary"]["wall"]
    return f"""### Alternating-order probe timing

The two short projections disagreed about the cost of probes. A separate check after confirmation repeated the same B trajectory {cost["repeats"]} times with and without probes. Each measured slice started from seed {cost["seed"]}, used {cost["training_bytes_per_slice"]:,} training bytes and included full journal and checkpoint writes. The order alternated in one warmed process. The no-probe condition substituted constant scores. The update logs and tensor digests matched in all conditions.

{table(["Pair", "Probe order", "CPU off s", "CPU on s", "CPU change", "Wall off s", "Wall on s", "Wall change"], rows)}

The median CPU change was {cpu["median"]:+.2%} with a range from {cpu["low"]:+.2%} to {cpu["high"]:+.2%}. Median wall time changed by {wall["median"]:+.2%}. The aggregate CPU totals were {cpu["total_off"]:.2f} s without probes and {cpu["total_on"]:.2f} s with probes. Treat the CPU estimate as noisy. These technical repetitions measure cost on this host. No extra model run enters the paired analysis."""


def scale_check():
    estimate = read(ROOT / "local/three/estimate-pilot-large.json")
    scale = read(ROOT / "local/scale-check.json")
    assert estimate["large"] and scale["fixture"] and estimate["params"] == scale["model"]["params"]
    rows = [
        [fmt.upper(), f"{result['bytes']:,}", "Yes" if result["below_5_MiB"] else "No"]
        for fmt, result in scale["formats"].items()
    ]
    return f"""### Width 320 · engineering check only

The optional two-layer model has {estimate["params"]:,} parameters. Before the check the projected pilot training time was {estimate["projected_training_s"]:.1f} s and estimated peak memory was {estimate["estimated_peak_rss"] / 2**20:.1f} MiB. Disposable timing used the real training and probe pools. An isolated eight-update fixture block took {scale["training"]["wall"]:.2f} s with a {scale["training"]["peak"] / 2**20:.1f} MiB process peak. The Python reader reloaded each temporary package.

{table(["Storage", "File bytes", "Below 5 MiB"], rows)}

No paired large-model run was performed. These sizes characterize the file layout only."""


def summary(b):
    rows = []
    for a in "ABCDEFGH":
        rr = [r for r in b["runs"] if r["arm"] == a]

        def avg(f):
            return mean(f(r) for r in rr)

        def num(f):
            return f"{avg(f):.5f}"

        rows.append(
            [
                a,
                num(lambda r: r["score"]["macro"]),
                num(lambda r: r["score"]["pooled"]["bpb"]),
                *[num(lambda r: r["score"]["domains"][s]["bpb"]) for s in D],
                f"{avg(lambda r: r['score']['pooled']['accuracy']) * 100:.2f}%",
                f"{avg(lambda r: r['score']['pooled']['perplexity']):.3f}",
                f"{median(r['wall'] for r in rr):.2f}",
            ]
        )
    return table(
        [
            "Arm",
            "Macro BPB",
            "Pooled BPB",
            "OER",
            "PEP",
            "PDR",
            "Pooled top-1",
            "Mean pooled byte PPL",
            "Median s",
        ],
        rows,
    )


def costs(b):
    rr = b["runs"]
    rows = []
    for a in "ABCDEFGH":
        subset = [r for r in rr if r["arm"] == a]
        c = [r["coverage"] for r in subset]
        rows.append(
            [
                a,
                *[f"{mean(x[k] for x in c):,.0f}" for k in ("unique", "queue_repeats", "replay")],
                " / ".join(f"{mean(x['shares'][j] for x in c) * 100:.1f}%" for j in range(3)),
                f"{median(r['throughput'] for r in subset):,.0f}",
                f"{max(r['peak'] for r in subset) / 2**20:.1f}",
            ]
        )
    t = table(
        [
            "Arm",
            "Unique",
            "Queue repeats",
            "Intentional replay",
            "OER / PEP / PDR",
            "Median B/s",
            "Peak MiB",
        ],
        rows,
    )
    n = rr[0]["score"]["pooled"]["bytes"]
    return f"""{t}

Exposure figures are means per run rounded to the nearest byte. Each arm used {rr[0]["bytes"]:,} training bytes, {rr[0]["probe_bytes"]:,} probe bytes and {n:,} evaluation bytes per seed. There were {sum(r["coverage"]["fallbacks"] for r in rr)} replay fallbacks. Suite wall time including startup was {b["wall"]:,.1f} s. Paired training intervals summed to {sum(r["wall"] for r in rr):,.1f} wall seconds and {sum(r["cpu"] for r in rr):,.1f} process CPU seconds. The largest fresh-process peak was {max(r["peak"] for r in rr) / 2**20:.1f} MiB."""


def branch(b):
    g = b["branch"]
    rows = []
    for i, s in enumerate(D):
        end = g["outcomes"][s]["macro"]
        rows.append(
            [
                s,
                f"{g['p'][i]:.5f}",
                f"{g['before']['macro']:.6f}",
                f"{end:.6f}",
                f"{g['before']['macro'] - end:+.6f}",
            ]
        )
    return f"""### Pilot branch · C after block 32

{table(["Next source", "Probability", "Before BPB", "After BPB", "Gain BPB"], rows)}

The actual draw was **{g["chosen"]}**. The lowest measured one-block BPB came from **{g["best"]}**. Excess loss was {g["excess"]:.6f} BPB. The three alternatives used {g["training_bytes"]:,} extra training bytes and {g["branch_cost"]["wall"]:.2f} s. Replaying the remaining {g["isolation"]["blocks"]} unmodified blocks cost {g["isolation"]["wall"]:.2f} s. The unchanged suffix {"matched exactly" if g["isolation"]["exact"] else "failed to match"}. No branch measurement entered a policy update. This single development decision cannot establish a general advantage."""


def difficulty(b):
    rows = []
    for arm in "DEFG":
        runs = [r for r in b["runs"] if r["arm"] == arm]

        def shares(k):
            counts = []
            for cohort in ("all", "top_decile"):
                docs = [r["difficult"][cohort] for r in runs]
                counts.append(
                    sum(d["document_flags"].get(k, 0) for d in docs)
                    / sum(d["windows"] for d in docs)
                )
            return " → ".join(f"{100 * x:.2f}%" for x in counts)

        rows.append(
            [
                arm,
                f"{mean(r['coverage']['replay_distinct'] for r in runs):.1f}",
                max(r["coverage"]["replay_max"] for r in runs),
                f"{mean(r['coverage']['replay_hhi'] for r in runs):.5f}",
                shares("code"),
                shares("boilerplate"),
                shares("suspect_encoding"),
            ]
        )
    return (
        table(
            [
                "Arm",
                "Mean distinct replays",
                "Max hits",
                "Mean HHI",
                "Code",
                "Boilerplate",
                "Encoding flag",
            ],
            rows,
        )
        + "\n\nFlag columns compare all presentations → highest-loss decile. A whole-document flag may refer to text outside the sampled window. HHI sums squared replay shares by source and ID. These descriptive flags cannot diagnose factuality or validate retention."
    )


def compression():
    rows = []
    for a in ("B", "C"):
        x = read(ROOT / "runs/pilot/exports" / f"{a}-19.json")
        for fmt in ("fp32", "int8", "int4", "mixed"):
            d = x["formats"][fmt]
            r = d["runtime"]
            rows.append(
                [
                    a,
                    fmt,
                    f"{d['bytes']:,}",
                    f"{d['dev']['macro']:.6f}",
                    f"{d['quantisation_bpb']:+.6f}",
                    f"{max(r['errors'].values()):.2e}",
                    f"{r['ms_per_byte']:.3f}",
                    f"{r['resident_peak'] / 2**20:.1f}",
                    sum(p["invalid_bytes"] for p in r["samples"]),
                ]
            )
    return (
        table(
            [
                "State",
                "Format",
                "Bytes",
                "Dev BPB",
                "Δ BPB",
                "Max Py error",
                "ms/byte",
                "Peak MiB",
                "Invalid / 288",
            ],
            rows,
        )
        + """

The INT8 cap calculation for mixed precision includes all metadata and scales. The mixed limit is 64,791 bytes. All formats expand to 322,176 FP32 tensor bytes before PyTorch execution. Runtime errors compare the clean Python reader to corresponding dequantized tensors. Quantization deltas compare to the original fitted state. The three 96-byte samples per state and format are in the local .runtime.json files with their hex buffers. Small storage alone implies no inference speedup."""
    )


def references(s):
    ref = s["references"]
    return f"Reference losses on this panel were {ref['uniform_bpb']:.1f} BPB for uniform and {ref['bigram']['macro']:.5f} macro BPB for the smoothed train-only bigram."


def main():
    bundles = {}
    for name in ("smoke", "pilot", "confirm"):
        run = ROOT / "runs" / name
        check(run / "import.commons.json")
        b = read(run / "bundle.json")
        assert b == json.loads(read(run / "import.commons.json")["payload"])
        bundles[name] = b
        put(
            ROOT / "docs" / f"{name.upper()}_RUNS.md",
            (run / "report.md").read_text(encoding="utf8"),
        )
    smoke, pilot, confirm = bundles.values()
    r = read(ROOT / "runs/smoke/retrieval.json")
    lib = read(ROOT / "local/reference.index.json")
    lookup = table(
        ["Fixture method", "Pairs", "Recall@3", "Abstention", "Overall coverage", "Median ms"],
        [
            [k, v["pairs"], v["recall3"], v["abstention"], v["coverage"], f"{v['median_ms']:.3f}"]
            for k, v in r.items()
        ],
    )
    cost = []
    for p in ("pilot", "confirm"):
        e = read(ROOT / "runs" / p / "estimate.json")
        cost.append(
            [
                p,
                f"{e['projected_training_s']:.1f}",
                f"{e['trials']['no_probes']['wall']:.2f}",
                f"{e['trials']['probes']['wall']:.2f}",
                f"{100 * e['cpu_overhead_ratio']:+.2f}%",
                f"{e['estimated_peak_rss'] / 2**20:.0f}",
            ]
        )
    text = f"""# Results · {confirm["analysis"]["verdict"]}

Generated from the complete run receipts with `python tools/results.py`. The independent arithmetic check in `tools/recheck.py` needs only the standard library and the corresponding import files. This check is local reproducibility. No external replication was performed.

## Sealed comparison

{primary(confirm)}

### Domain trade-offs

Here positive C−B means worse prediction for C. The domain guard compares means across seeds.

{domains(confirm)}

{probe_diagnostic(confirm)}

### Means by arm

{summary(confirm)}

{references(confirm)} Full [per-seed counters, timings and exposure](docs/CONFIRM_RUNS.md).

{costs(confirm)}

The separate read-only scoring phase took {read(ROOT / "runs/confirm/sealed/complete.json")["cost"]["wall"]:.1f} s. All 40 checkpoint hashes were recorded before opening the test text.

### Replay concentration and quality flags

{difficulty(confirm)}

## Pilot · development only

{primary(pilot)}

{summary(pilot)}

{references(pilot)} [All pilot runs](docs/PILOT_RUNS.md).

{costs(pilot)}

{branch(pilot)}

### Matched pilot exports

{compression()}

## Synthetic checks

{summary(smoke)}

{costs(smoke)}

{references(smoke)} [All smoke runs](docs/SMOKE_RUNS.md). Only one post-warm-up block exists in this profile.

### Retrieval

{lookup}

Coverage includes equal numbers of present and withdrawn questions. The easy synthetic identifier queries test wiring and abstention. No judged real retrieval score is available. The local training index contains {lib["count"]:,} passages, occupying {lib["sqlite_bytes"]:,} bytes independently of the model. The browser file contains {lib["disk_passages"]:,} first passages.

## Preflight projections

{table(["Profile", "Projected training s", "B no probes s", "B with probes s", "CPU overhead", "Estimated peak MiB"], cost)}

The trials used 32 updates each and were discarded. Operating system load and short timed samples limit these projections. Paired measurements include probes and checkpointing. Training throughput is predicted bytes divided by the measured training interval. Development scoring, diagnostic branches, compression, retrieval and the sealed scoring pass are outside that interval.

{timing_check(confirm)}

{scale_check()}
"""
    put(ROOT / "RESULTS.md", text.replace("\n \n", "\n\n"))


if __name__ == "__main__":
    main()
