"""Compile local QA receipts for this handover. No model inference or panel reads."""

from pathlib import Path
from collections import Counter
import hashlib
import json
import re

from recheck import check, digest, need

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "local"
RUNS = ROOT / "runs"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tests(log):
    output = log.read_text(encoding="utf-8-sig")
    match = re.search(r"(?m)^(\d+) passed in ([\d.]+)s", output)
    need(match and not re.search(r"\d+ (skipped|failed|xfailed|xpassed)", output), "unclean tests")
    return dict(passed=int(match[1]), failed=0, skipped=0, seconds=float(match[2]))


def replay_check(root):
    old = read(RUNS / "smoke/bundle.json")
    new = read(root / "runs/smoke/bundle.json")
    need(old["identity"] == new["identity"] and len(new["runs"]) == 8, "repeat did not match")
    results = []
    for u, v in zip(old["runs"], new["runs"], strict=True):
        fields = (
            "arm",
            "seed",
            "tensor",
            "initial",
            "initial_optimizer",
            "events",
            "score",
            "coverage",
        )
        need(all(u[k] == v[k] for k in fields), "changed fixture run")
        results.append(dict(arm=u["arm"], events=u["events"], tensor=u["tensor"]))
    need(
        {m["format"]: m["sha256"] for m in old["models"]}
        == {m["format"]: m["sha256"] for m in new["models"]},
        "changed fixture model",
    )
    return dict(identity=new["identity"], equal_runs=results, exports_matched=4)


def sealed_check():
    run = RUNS / "confirm"
    complete = read(run / "sealed/complete.json")
    freeze = read(run / "sealed/freeze.json")
    need(
        complete["checkpoints"] == freeze["checkpoints"] and len(freeze["checkpoints"]) == 40,
        "frozen cohort mismatch",
    )
    log = [json.loads(line) for line in (run / "sealed/reads.jsonl").read_bytes().splitlines()]
    counts = Counter(e["action"] for e in log)
    need(
        counts == {"open": 1, "score": 40, "complete": 1}
        and log[0]["freeze"] == digest(freeze)
        and log[-1]["scores"] == digest(complete["scores"]),
        "review evaluation attempts",
    )
    need({e["key"]: e["digest"] for e in log[1:-1]} == complete["scores"], "wrong scores")
    retry = read(LOCAL / "sealed-retry.json")
    need(
        retry["before"] == retry["after"] == {k: sha(run / k) for k in retry["before"]},
        "retry changed evidence",
    )
    pending = read(run / "before-bundle.json")
    need(
        not pending["sealed"]
        and pending["analysis"]["verdict"] is None
        and all(r["score"] is None for r in pending["runs"]),
        "premature scores",
    )
    need(read(LOCAL / "before-test.log")["status"] == "verified", "pre-test check missing")
    return dict(
        frozen=digest(freeze),
        counts=counts,
        retry_unchanged=retry["after"],
        verified_before_read=True,
        score_phase=complete["cost"],
    )


def export_check():
    out = {}
    for profile, stem in [("smoke", "C-7"), ("pilot", "B-19"), ("pilot", "C-19")]:
        folder = RUNS / profile / "exports"
        meta = read(folder / (stem + ".json"))
        results = {}
        for fmt, v in meta["formats"].items():
            file = folder / f"{stem}-{fmt}.commons"
            need(
                v["sha256"] == sha(file) and v["bytes"] == file.stat().st_size, "mismatched export"
            )
            rt = v["runtime"]
            need(rt["greedy_match"] and max(rt["errors"].values()) <= 1e-4, "runtime mismatch")
            results[fmt] = dict(
                bytes=v["bytes"],
                sha256=v["sha256"],
                delta_bpb=v["quantisation_bpb"],
                dev=v["dev"],
                errors=rt["errors"],
                greedy=True,
                resident_peak=rt["resident_peak"],
                weight_ram=rt["weight_ram"],
                ms_per_byte=rt["ms_per_byte"],
                invalid_bytes=sum(s["invalid_bytes"] for s in rt["samples"]),
                sample_bytes=sum(len(bytes.fromhex(s["hex"])) for s in rt["samples"]),
            )
        need(len(results) == 4, "missing export")
        out[stem] = dict(cost=meta["cost"], calibration=meta["calibration"], formats=results)
    return out


def browser_check():
    html = ROOT / "dist/Commons-Lab.html"
    browsers = {}
    for k in ("chrome", "edge"):
        b = read(LOCAL / f"browser-live-real/{k}.json")
        need(
            b["html_sha256"] == sha(html)
            and b["offline"]
            and b["real"]
            and b["combined"]
            and not b["errors"]
            and set(b["schemes"]) <= {"file", "blob", "data"}
            and set(b["widths"]) == {390, 768, 1366},
            "browser receipt for different build",
        )
        need(
            len(b["traces"]) == 12
            and all(
                r["greedy"] == 24 and max(r["hidden_max_abs"], r["logit_max_abs"]) <= 1e-4
                for r in b["traces"].values()
            ),
            "trace failure",
        )
        browsers[k] = b
    public = {}
    for k, reference in browsers.items():
        b = read(LOCAL / f"browser-live-archive/{k}.json")
        need(
            b["fixture_origin"] == "demo"
            and not b["real"]
            and b["combined"]
            and all(
                b[key] == reference[key]
                for key in ("engine", "html_sha256", "offline", "errors", "widths", "schemes")
            )
            and b["traces"]
            == {
                name: trace
                for name, trace in reference["traces"].items()
                if name.startswith("C-7-")
            }
            and len(b["traces"]) == 4,
            "portable browser evidence differs from local run",
        )
        public[k] = b
    single = read(LOCAL / "browser-live-single/chrome.json")
    need(
        single["html_sha256"] == sha(LOCAL / "live-repeat β/source/dist/Commons-Lab.html")
        and single["offline"]
        and not single["combined"]
        and not single["real"]
        and not single["errors"]
        and single["traces"] == public["chrome"]["traces"],
        "fixture-only browser mismatch",
    )
    return dict(
        bytes=html.stat().st_size,
        sha256=sha(html),
        browsers=browsers,
        portable_browsers=public,
        standalone_fixture=single,
    )


def main():
    d = read(LOCAL / "doctor-final.log")
    smoke = read(LOCAL / "fixture-repeat.json")
    need(all(all(checks.values()) for checks in smoke["matches"].values()), "fixture drift")
    acquired = read(ROOT / ".cache/commons/fetch.json")
    imported = read(LOCAL / "archives/fetch.json")
    need(
        acquired["verified"] == imported["verified"] and len(imported["verified"]) == 3,
        "archive parity",
    )
    a = read(LOCAL / "three/audit.json")
    initial = read(LOCAL / "pre-span-audit/audit.json")
    need("No broken requirements found" in (LOCAL / "pip-check.log").read_text(), "dependencies")
    verified = {}
    for name in ("smoke", "pilot", "confirm"):
        run = RUNS / name
        log = read(
            LOCAL / ("verified-confirm.log" if name == "confirm" else f"verified-final-{name}.log")
        )
        rec = check(run / "import.commons.json")
        need(
            log["status"] == "verified"
            and log["identity"] == rec["identity"]
            and log["analysis"] == read(run / "bundle.json")["analysis"],
            "missing verification",
        )
        verified[name] = dict(
            **rec,
            inventory_sha256=sha(run / "SHA256SUMS"),
            training_seconds=read(run / "status.json")["elapsed"],
            error_log_bytes=(run / "worker.stderr.log").stat().st_size,
        )
    checks = dict(
        schema="commons.local-checks/1",
        machine=d["machine"],
        torch_build=d["torch_build"],
        threads=d["threads"],
        fts5=d["fts5"],
        dependencies="pip check passed",
        source_data=dict(
            compressed=a["compressed"],
            decoded=a["decoded"],
            data_id=a["identity"],
            acquisition_matches_import=True,
            initial_shared=initial["shared"]["counts"],
            final_shared=a["shared"]["counts"],
            edges=a["edges"],
        ),
        tests=tests(LOCAL / "live-tests.log"),
        offline_repeat_tests=tests(LOCAL / "live-acceptance.log"),
        prior_smoke=smoke,
        clean_smoke=replay_check(LOCAL / "live-repeat β" / "source"),
        studies=verified,
        sealed=sealed_check(),
        branch_isolation=read(RUNS / "pilot/branch.json")["isolation"],
        html=browser_check(),
        exports=export_check(),
        fixture_retrieval={
            k: {name: val for name, val in v.items() if name != "cases"}
            for k, v in read(RUNS / "smoke/retrieval.json").items()
        },
        training_index=read(LOCAL / "reference.index.json"),
        queue_length=len(read(LOCAL / "reference.review.json")),
        probe_timing=read(LOCAL / "probe-cost.json"),
        scale=read(LOCAL / "scale-check.json"),
        scale_projection=read(LOCAL / "three/estimate-pilot-large.json"),
        pending=[
            "cross-platform CI is recorded separately on the repository",
            "independent replication",
            "real retrieval adjudication",
            "ordered-domain retention",
        ],
    )
    out = ROOT / "docs/checks.json"
    out.write_bytes(
        json.dumps(checks, sort_keys=True, ensure_ascii=False, indent=2).encode() + b"\n"
    )
    print("Compiled", out.name, out.stat().st_size, "bytes", sha(out))


if __name__ == "__main__":
    main()
