"""Recompute study results and live draws using the standard library without project imports."""

import argparse
import hashlib
import itertools
import json
import math
import random
from collections import Counter
from pathlib import Path
import statistics as st

SEEDS = {"smoke": [7], "pilot": [19], "confirm": [101, 211, 307, 401, 503]}
DOMAIN = ("oer", "pep", "pdr")


def close(x, y):
    if not math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError(f"inconsistent measurement {x!r} versus {y!r}")


def need(ok, label):
    if not ok:
        raise ValueError(label)


def digest(value):
    data = json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(data.encode("utf8")).hexdigest()


def near_list(values, expected):
    for val, ref in zip(values, expected, strict=True):
        close(val, ref)


class WorkerRandom:
    """Independent implementation of the teaching worker's named 32-bit streams."""

    def __init__(self, seed, label):
        s = 2166136261
        for byte in f"{seed}/{label}".encode("ascii"):
            s = ((s ^ byte) * 16777619) & 0xFFFFFFFF
        self.s = s

    def random(self):
        mask = 0xFFFFFFFF
        self.s = v = (self.s + 0x6D2B79F5) & mask
        v = ((v ^ (v >> 15)) * (v | 1)) & mask
        v ^= (v + (v ^ (v >> 7)) * (v | 61)) & mask
        return (v ^ (v >> 14)) / (1 << 32)

    def shuffle(self, values):
        for i in range(len(values) - 1, 0, -1):
            j = int(self.random() * (i + 1))
            values[i], values[j] = values[j], values[i]


def worker_rank(hit, arm, rng):
    n = hit["eligible"]
    need(type(n) is int and 1 <= hit["rank"] <= n <= 256, "invalid FIFO size or rank")
    weights = [1 / math.sqrt(i + 1) for i in range(n)]
    total = math.fsum(weights)
    probs = [0.8 * w / total + 0.2 / n if arm in "EG" else 1 / n for w in weights]
    close(hit["p"], probs[hit["rank"] - 1])
    draw = rng.random()
    need(
        math.fsum(probs[: hit["rank"] - 1]) <= draw < math.fsum(probs[: hit["rank"]]),
        "unexpected worker replay rank",
    )


def replay_selector(r, sizes, *, engine="study"):
    """Reconstruct v1 from public observations using only Python's standard library.

    The public traces intentionally omit raw text, individual fresh window IDs and
    their losses. The private verifier additionally checks every FIFO draw and ID.
    """
    arm, seed = r["arm"], r["seed"]

    def stream(name):
        if engine == "worker":
            return WorkerRandom(seed, "warm" if name == "warmup" else name)
        return random.Random(int(digest([seed, name])[:15], 16))

    def adaptive(matrix):
        # Compute in the log domain. All v1 utilities are bounded by clipping.
        weights = [math.exp(50 * (st.fmean(row) + 0.5 * min(0, *row))) for row in matrix]
        return [1 / 15 + 0.8 * x / math.fsum(weights) for x in weights]

    warm = [0, 1, 2]
    stream("warmup").shuffle(warm)
    rng = stream("selector")
    replay_rng = stream("replay") if engine == "worker" else None
    matrix = [[0.0] * 3 for _ in DOMAIN]
    counts = [0] * 3
    fresh = [0] * 3
    seen = Counter()
    prev = r["trace"][0]["before"]
    for i, e in enumerate(r["trace"]):
        if i < 3:
            source = warm[i]
            p = [int(d == source) for d in range(3)]
        else:
            if arm == "A":
                p = [n / sum(sizes) for n in sizes]
            elif arm in "BDE":
                p = [1 / 3] * 3
            else:
                p = adaptive(matrix)
            draw = rng.random()
            source = next((d for d in range(3) if draw < math.fsum(p[: d + 1])), 2)
        if engine != "study":
            need(e["roll"] == (None if i < 3 else draw), "seeded roll does not match")
            need(math.isfinite(e["train"]) and e["train"] >= 0, "training loss")
        near_list(e["p"], p)
        need(e["block"] == i + 1 and e["bytes"] == 8192 * (i + 1), "block alignment")
        need(e["position"] == max(0, i - 3) and e["forced"] == (i < 3), "draw order")
        need(source == e["source"], "seeded source does not match")
        row = (source + (arm == "H")) % 3
        counts[row] += 1
        need(e["row"] == row and e["counts"] == counts, "feedback row")
        near_list(e["before"], prev)
        need(len(prev) == 3 and all(math.isfinite(x) and x >= 0 for x in e["probe"]), "probe")
        raw = [x - y for x, y in zip(prev, e["probe"], strict=True)]
        clipped = [min(0.1, max(x, -0.1)) for x in raw]
        near_list(e["raw"], raw)
        near_list(e["clipped"], clipped)
        matrix[row] = [x + (y - x) / 4 for x, y in zip(matrix[row], clipped, strict=True)]
        for actual, target in zip(e["matrix"], matrix, strict=True):
            near_list(actual, target)
        near_list(e["adaptive_p"], adaptive(matrix))
        prev = e["probe"]
        replay_n = 8 if arm in "DEFG" and i >= 3 else 0
        need(len(e["replayed"]) == replay_n, "replay window count")
        for hit in e["replayed"]:
            need(
                0 <= hit["id"] < sizes[source]
                and 1 <= hit["rank"] <= 256
                and hit["age"] > 0
                and math.isfinite(hit["loss"])
                and hit["loss"] >= 0,
                "invalid replay record",
            )
            if replay_rng:
                worker_rank(hit, arm, replay_rng)
            seen[source, hit["id"]] += 1
        fresh[source] += 64 - replay_n
        epoch, offset = divmod(fresh[source] - 1, sizes[source])
        need(e["queue"] == {"epoch": epoch, "cursor": offset + 1}, "cursor")
    if engine != "study":
        return
    c = r["coverage"]
    unique = 128 * sum(min(x, y) for x, y in zip(fresh, sizes, strict=True))
    need(c["cycles"] == [x // y for x, y in zip(fresh, sizes, strict=True)], "queue cycle")
    need(
        c["unique"] == unique and c["queue_repeats"] == 128 * sum(fresh) - unique, "unique exposure"
    )
    need(
        c["replay_distinct"] == len(seen) and c["replay_max"] == max(seen.values(), default=0),
        "replay concentration",
    )
    close(c["replay_hhi"], math.fsum((v / seen.total()) ** 2 for v in seen.values()))
    near_list(c["shares"], [x / r["bytes"] for x in c["source_bytes"]])


def live_trace(raw):
    """Check exported controller observations without executing any training code."""
    need(raw["schema"] == "commons.live-trace/1", "live schema")
    need(hashlib.sha256(raw["payload"].encode()).hexdigest() == raw["sha256"], "payload digest")
    b = json.loads(raw["payload"])
    engine = b["engine"]
    need(b["schema"] == "commons.live/1" and engine in ("worker", "torch"), "live engine")
    shape = (b["width"], b["parameters"])
    need(shape == ((24, 9768) if engine == "worker" else (96, 80544)), "wrong model")
    need(b["namespace"] in (("fixture",) if engine == "worker" else ("fixture", "real")), "pack")
    policy = dict(alpha=0.25, clip=0.1, exploration=0.2, penalty=0.5, temperature=0.02)
    if engine == "torch":
        policy["probe_windows"] = 8
    need(b["policy"] == policy, "wrong live policy")
    cfg, rows, sizes = b["settings"], b["rows"], b["sizes"]
    arm, seed, paired, blocks = (cfg[k] for k in ("arm", "seed", "paired", "blocks"))
    need(
        arm in tuple("ABCDEFGH")
        and type(seed) is int
        and 0 <= seed <= 2147483647
        and type(paired) is bool
        and not (paired and arm == "B")
        and type(blocks) is int
        and 4 <= blocks <= 512,
        "invalid plan",
    )
    need(len(sizes) == 3 and all(type(x) is int and x >= 64 for x in sizes), "queue sizes")
    need(0 < len(rows) == b["count"] <= blocks, "invalid block count")
    need((b["phase"] == "complete") == (blocks == len(rows)), "completion mismatch")
    need(all(("reference" in e) == paired for e in rows), "incomplete comparison")
    need(
        len(b["initial"]) == 3 and all(math.isfinite(x) and x >= 0 for x in b["initial"]),
        "initial probe",
    )
    summary = {}
    arms = [(arm, rows)]
    if paired:
        refs = [e["reference"] for e in rows]
        need(
            all(
                ref == {k: v for k, v in e.items() if k != "reference"}
                for e, ref in zip(rows[:3], refs[:3], strict=True)
            ),
            "unequal warm-up",
        )
        arms.append(("B", refs))
    for name, trace in arms:
        near_list(trace[0]["before"], b["initial"])
        replay_selector(dict(arm=name, seed=seed, trace=trace), sizes, engine=engine)
        summary[name] = dict(
            draws=[sum(e["source"] == i for e in trace) for i in range(3)],
            replayed=sum(len(e["replayed"]) for e in trace),
            final_probe=trace[-1]["probe"],
            macro_bpb=st.fmean(trace[-1]["probe"]),
        )
    return dict(
        profile="live",
        engine=engine,
        pack=b["namespace"],
        seed=seed,
        blocks=len(rows),
        bytes_per_model=len(rows) * 8192,
        policy_blocks=len(rows) * len(arms),
        arms=summary,
    )


def check(path):
    raw = json.loads(Path(path).read_bytes())
    if raw["schema"] == "commons.live-trace/1":
        return live_trace(raw)
    need(raw["schema"] == "commons.receipt/1", "wrong public schema")
    need(hashlib.sha256(raw["payload"].encode()).hexdigest() == raw["sha256"], "payload digest")
    b = json.loads(raw["payload"])
    p = b["profile"]
    seeds = SEEDS[p]
    need(
        b["seeds"] == seeds and b["complete"] and b["sealed"] == (p == "confirm"),
        "incomplete protocol",
    )
    need(b["schema"] == "commons.run/1" and not b["failed"], "failed study")
    need(
        b["settings"]["primary"] == "B-C"
        and b["settings"]["rule"]
        == {
            "min_gain": 0.020,
            "min_wins": 4,
            "max_time": 1.15,
            "max_harm": 0.030,
        },
        "incorrect decision rule",
    )
    sizes = [b["counts"]["train"][d]["valid"] // 128 for d in DOMAIN]
    need(min(sizes) >= 64, "short training queues")
    block_count = dict(smoke=4, pilot=64, confirm=128)[p]
    per_domain = dict(smoke=2048, pilot=32768, confirm=65536)[p]
    arms = "ABCDEFGH"
    panel = {(r["seed"], r["arm"]): r for r in b["runs"]}
    need(
        len(panel) == len(b["runs"]) and set(panel) == set(itertools.product(seeds, arms)),
        "pair set",
    )
    macro = {}
    domain_loss = {}
    for (seed, arm), r in panel.items():
        need(
            r["initial"] == panel[seed, "B"]["initial"]
            and r["initial_optimizer"] == panel[seed, "B"]["initial_optimizer"],
            "initial conditions",
        )
        need(r["identity"] == digest([b["identity"], arm, seed]), "arm identity")
        need(r["trace"][0]["before"] == panel[seed, "B"]["trace"][0]["before"], "initial probe")
        need(len(r["trace"]) == block_count and r["bytes"] == 8192 * block_count, "budget")
        need(r["probe_bytes"] == (block_count + 1) * 3072, "probe coverage")
        draws = [t["source"] for t in r["trace"]]
        need(
            sorted(draws[:3]) == [0, 1, 2]
            and draws[:3] == [t["source"] for t in panel[seed, "B"]["trace"][:3]],
            "warm-up",
        )
        c = r["coverage"]
        need(c["source_bytes"] == [8192 * draws.count(i) for i in range(3)], "source shares")
        replay = (block_count - 3) * 1024 if arm in "DEFG" else 0
        need(
            c["replay"] == replay == 128 * sum(len(t["replayed"]) for t in r["trace"])
            and c["fallbacks"] == 0
            and c["unique"] + c["repeated"] == r["bytes"],
            "replay or coverage",
        )
        replay_selector(r, sizes)
        need(r["wall"] > 0 and r["cpu"] >= 0 and r["peak"] > 0, "timing")
        close(r["throughput"], r["bytes"] / r["wall"])
        m = r["score"]
        losses = []
        nll = []
        correct = 0
        for d in DOMAIN:
            rec = m["domains"][d]
            need(
                rec["bytes"] == per_domain
                and 0 <= rec["correct"] <= per_domain
                and rec["nll"] >= 0,
                "incorrect panel",
            )
            v = rec["nll"] * math.log2(math.e) / per_domain
            close(rec["bpb"], v)
            close(rec["perplexity"], math.exp2(v))
            close(rec["accuracy"], rec["correct"] / per_domain)
            nll.append(rec["nll"])
            correct += rec["correct"]
            domain_loss[seed, arm, d] = v
            losses.append(v)
        close(m["pooled"]["nll"], math.fsum(nll))
        close(m["pooled"]["bpb"], math.fsum(nll) * math.log2(math.e) / (3 * per_domain))
        close(m["pooled"]["accuracy"], correct / (3 * per_domain))
        need(
            m["pooled"]["bytes"] == 3 * per_domain and m["pooled"]["correct"] == correct,
            "pooled counts",
        )
        close(m["pooled"]["perplexity"], math.exp2(m["pooled"]["bpb"]))
        close(m["macro_perplexity"], math.exp2(st.fmean(losses)))
        macro[seed, arm] = st.fmean(losses)
        close(m["macro"], macro[seed, arm])
    for item in b["models"]:
        arm, seed = item["model"].split("-")
        need(item["origin"] == panel[int(seed), arm]["tensor"], "unmatched model")
    if b.get("branch"):
        g = b["branch"]
        need(
            p == "pilot" and g["after_block"] == 32 and g["arm"] == "C" and g["seed"] == 19,
            "branch point",
        )
        event = panel[19, "C"]["trace"][32]
        near_list(event["p"], g["p"])
        v = {d: g["outcomes"][d]["macro"] for d in DOMAIN}
        need(
            g["chosen"] == DOMAIN[event["source"]] and v[g["best"]] == min(v.values()),
            "branch draw or best",
        )
        close(g["excess"], v[g["chosen"]] - min(v.values()))
        need(g["isolation"]["exact"] and g["isolation"]["blocks"] == 32, "branch isolation")
    a = b["analysis"]

    def gains(x, y):
        return [macro[s, x] - macro[s, y] for s in seeds]

    effects = {"B-C": a["primary"], **a["exploratory"]}
    need(
        set(effects) == set("B-C A-C H-C B-G B-D B-E C-F C-G D-E F-G (F-G)-(D-E)".split()),
        "contrasts",
    )
    for k, e in effects.items():
        v = (
            gains(k[0], k[2])
            if len(k) == 3
            else [x - y for x, y in zip(gains("F", "G"), gains("D", "E"))]
        )
        for x, y in zip(v, e["gains"], strict=True):
            close(x, y)
        close(e["median"], st.median(v))
        close(e["mean"], st.fmean(v))
        close(e["lo"], min(v))
        close(e["hi"], max(v))
        close(e["perplexity_reduction"], 100 * (-math.expm1(-st.fmean(v) * math.log(2))))
        # Use the reported score arithmetic after checking raw counters, so that a
        # last-bit change from rearranging floating-point sums cannot invent a tie.
        vals = [r for r in e["gains"] if r != 0]
        need(
            e["wins"] == sum(x > 0 for x in vals)
            and e["losses"] == sum(x < 0 for x in vals)
            and e["ties"] == len(seeds) - len(vals),
            "sign counts",
        )
        sign = sum(1 if r > 0 else -1 for r in vals)
        null = [abs(sum(draw)) for draw in itertools.product([-1, 1], repeat=len(vals))]
        close(e["sign_p"], sum(t >= abs(sign) for t in null) / len(null))
    u = gains("B", "C")
    worst = max(
        st.fmean(domain_loss[s, "C", d] - domain_loss[s, "B", d] for s in seeds) for d in DOMAIN
    )
    median_ratio = st.median(panel[s, "C"]["wall"] / panel[s, "B"]["wall"] for s in seeds)
    close(median_ratio, a["time_ratio"])
    for d in DOMAIN:
        close(
            a["domain_harm"][d],
            st.fmean(domain_loss[s, "C", d] - domain_loss[s, "B", d] for s in seeds),
        )
    close(worst, max(a["domain_harm"].values()))
    verdict = None
    if p == "confirm":
        tests = [
            st.fmean(u) >= 0.020,
            sum(x > 0 for x in u) >= 4,
            worst <= 0.030,
            median_ratio <= 1.15,
        ]
        flags = dict(zip(("min_gain", "min_wins", "max_harm", "max_time"), tests, strict=True))
        need(
            flags == a["criteria"] and a["failed"] == [k for k, met in flags.items() if not met],
            "criteria",
        )
        verdict = (
            "promising on this budget"
            if all(tests)
            else ("adverse mean effect" if st.fmean(u) < 0 else "inconclusive")
        )
    need(verdict == a["verdict"], "verdict mismatch")
    return dict(
        profile=p,
        identity=b["identity"],
        score_sets=len(panel),
        policy_blocks=len(panel) * block_count,
        contrasts=len(effects),
        mean_gain=st.fmean(u),
        time_ratio=median_ratio,
        verdict=verdict,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([check(p) for p in args.receipts], indent=2))
