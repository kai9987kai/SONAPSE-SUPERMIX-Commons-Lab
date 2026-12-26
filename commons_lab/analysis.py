"""Pure paired analysis. The conditioned sign test excludes exact zeroes."""

from collections import Counter
import math
from statistics import mean, median

from .core import CFG, DOMAINS, ARMS, require


def sign_p(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(wins, losses) + 1)) / 2**n)


def describe(values):
    wins = sum(v > 0 for v in values)
    losses = sum(v < 0 for v in values)
    return dict(
        gains=values,
        mean=mean(values),
        median=median(values),
        lo=min(values),
        hi=max(values),
        wins=wins,
        losses=losses,
        ties=len(values) - wins - losses,
        sign_p=sign_p(wins, losses),
        perplexity_reduction=100 * (1 - 2 ** (-mean(values))),
    )


def decision(stats, harms, time_ratio, rule=None):
    rule = rule or CFG["rule"]
    tests = {
        "min_gain": stats["mean"] >= rule["min_gain"],
        "min_wins": stats["wins"] >= rule["min_wins"],
        "max_harm": max(harms.values()) <= rule["max_harm"],
        "max_time": time_ratio <= rule["max_time"],
    }
    status = (
        "promising on this budget"
        if all(tests.values())
        else "adverse mean effect"
        if stats["mean"] < 0
        else "inconclusive"
    )
    return dict(verdict=status, criteria=tests, failed=[k for k, v in tests.items() if not v])


def paired(profile, runs, sealed=False):
    seeds = CFG["profiles"][profile]["seeds"]
    index = {(r["arm"], r["seed"]): r for r in runs}
    expected = {(a, s) for s in seeds for a in ARMS}
    require(len(index) == len(runs) and set(index) <= expected, "unexpected or duplicate pair")
    pending = dict(
        verdict=None, status="Awaiting evaluation", missing=sorted(expected - set(index))
    )
    if set(index) != expected or any(not r.get("score") for r in runs):
        return pending
    if profile == "confirm" and not sealed:
        return pending

    def get(a, s, domain=None):
        score = index[a, s]["score"]
        return score["macro"] if domain is None else score["domains"][domain]["bpb"]

    stats = {}
    for key in [CFG["primary"], *CFG["secondary"]]:
        baseline, candidate = key.split("-")
        stats[key] = describe([get(baseline, s) - get(candidate, s) for s in seeds])
    stats["(F-G)-(D-E)"] = describe(
        [get("F", s) - get("G", s) - get("D", s) + get("E", s) for s in seeds]
    )
    harms = {d: mean(get("C", s, d) - get("B", s, d) for s in seeds) for d in DOMAINS}
    ratio = median(index["C", s]["wall"] / index["B", s]["wall"] for s in seeds)
    result = dict(
        status="sealed" if sealed else "development",
        primary=stats.pop("B-C"),
        exploratory=stats,
        domain_harm=harms,
        time_ratio=ratio,
        verdict=None,
    )
    if profile == "confirm" and sealed:
        result.update(decision(result["primary"], harms, ratio))
    return result


def coverage(events, sizes):
    source = [0] * 3
    fresh = [0] * 3
    repeated = Counter()
    ranks = []
    fallbacks = 0
    for e in events:
        i = e["source"]
        for row in e["updates"]:
            source[i] += 8
            replay = row["replay"]
            ok = replay and not replay["fallback"]
            fresh[i] += 7 if ok else 8
            if ok:
                repeated[i, replay["id"]] += 1
                ranks.append(replay["rank"] / replay["eligible"])
            elif replay:
                fallbacks += 1
    unique = sum(min(n, k) for n, k in zip(fresh, sizes)) * 128
    total = sum(source) * 128
    explicit = sum(repeated.values()) * 128
    return dict(
        unique=unique,
        repeated=total - unique,
        queue_repeats=total - unique - explicit,
        cycles=[n // k for n, k in zip(fresh, sizes)],
        replay=explicit,
        replay_distinct=len(repeated),
        replay_max=max(repeated.values(), default=0),
        replay_hhi=sum((v / (explicit / 128)) ** 2 for v in repeated.values()),
        median_rank_fraction=median(ranks) if ranks else None,
        fallbacks=fallbacks,
        source_bytes=[x * 128 for x in source],
        shares=[x * 128 / total for x in source],
    )


def difficult(events, pool):
    """Flags of the top decile of raw window loss and the complete exposure set."""
    seen = []
    for event in events:
        for step in event["updates"]:
            seen.extend((v, event["source"], w) for v, w in zip(step["losses"], step["ids"]))

    def flags(items):
        c = Counter()
        for _, i, w in items:
            d, _ = pool.locate(i, w)
            c.update(d["quality_flags"])
            c[DOMAINS[i]] += 1
        return {"windows": len(items), "document_flags": dict(c)}

    return {
        "all": flags(seen),
        "top_decile": flags(sorted(seen, reverse=True)[: math.ceil(len(seen) / 10)]),
    }
