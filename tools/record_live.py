"""Compile the public live receipts from completed private runs and browser downloads."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from recheck import check, live_trace, need

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_bytes(
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2).encode() + b"\n"
    )


def load_run(folder, paired):
    from commons_lab import checkpoint
    from commons_lab.core import canonical, digest
    from commons_lab.live import history

    folder = folder.resolve()
    m = read(folder / "live.json")
    end = read(folder / "complete.json")
    cfg = m["settings"]
    need(cfg["arm"] == "G" and cfg["seed"] == 19 and cfg["paired"] is paired, "run plan")
    need(m["namespace"] == "real" and m["live_code"] == sha(ROOT / "commons_lab/live.py"), "engine")
    need(
        m["identity"] == end["identity"] == digest({k: v for k, v in m.items() if k != "identity"}),
        "identity",
    )
    state = checkpoint.load(folder, m["identity"])
    journal = folder / "events.jsonl"
    need(state["chain"] == end["events"] == sha(journal), "event chain")
    events = [json.loads(line) for line in journal.read_bytes().splitlines()]
    need(state["block"] == end["blocks"] == len(events) == cfg["blocks"] >= 64, "block count")
    need(state["tensor"] == end["tensor"] == events[-1]["tensor"], "candidate tensor")
    if paired:
        need(
            end["reference"]
            == state["reference"]["tensor"]
            == events[-1]["reference"]["tensor"]
            == checkpoint.fingerprint(state["reference"]["model"]),
            "reference tensor",
        )
    rows = history(events, cfg, m["sizes"], m["probe"])
    need(rows[-1]["probe"] == end["final_probe"] and m["probe"] == end["initial_probe"], "probes")
    for row in rows:
        for e in (row, row["reference"]) if paired else (row,):
            need(
                set(e)
                <= {
                    "adaptive_p",
                    "before",
                    "block",
                    "bytes",
                    "clipped",
                    "counts",
                    "forced",
                    "matrix",
                    "p",
                    "position",
                    "probe",
                    "queue",
                    "raw",
                    "reference",
                    "replayed",
                    "roll",
                    "row",
                    "source",
                    "tensor",
                    "train",
                },
                "unexpected field",
            )
            need(
                all(set(x) == {"id", "rank", "age", "loss"} for x in e["replayed"]), "window fields"
            )
    # Reconstruct the export at a committed boundary. Do not copy generated text,
    # machine information, filesystem paths, document content or optimizer states.
    body = dict(
        schema=m["schema"],
        engine="torch",
        settings=cfg,
        namespace=m["namespace"],
        phase="complete",
        count=len(rows),
        sizes=m["sizes"],
        data_id=m["data_id"],
        parameters=80544,
        width=96,
        initial=m["probe"],
        initial_tensor=m["initial"],
        policy=m["policy"],
        identity=m["identity"],
        chain=state["chain"],
        seconds=end["compute"]["wall"],
        rows=rows,
    )
    payload = canonical(body)
    envelope = dict(
        schema="commons.live-trace/1",
        payload=payload.decode("utf-8"),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    verified = live_trace(envelope)
    return (
        envelope,
        {
            **end,
            "source_counts": dict(Counter(m["domains"][e["source"]] for e in rows)),
            "decisions": verified,
        },
        events,
    )


def main():
    from commons_lab.core import canonical

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solo", required=True, type=Path)
    parser.add_argument("--pair", required=True, type=Path)
    parser.add_argument("--browsers", type=Path, default=ROOT / "local/live-browser")
    args = parser.parse_args()
    pilot = json.loads(read(ROOT / "demo/pilot.commons.json")["payload"])
    original = {r["arm"]: r for r in pilot["runs"]}
    _, solo, _ = load_run(args.solo, False)
    need(
        solo["blocks"] == 64
        and solo["events"] == original["G"]["events"]
        and solo["tensor"] == original["G"]["tensor"],
        "different solo trajectory",
    )
    envelope, pair, events = load_run(args.pair, True)
    prefix = {}
    for arm in ("G", "B"):
        seq = [
            e["reference"] if arm == "B" else {k: v for k, v in e.items() if k != "reference"}
            for e in events[:64]
        ]
        digest = hashlib.sha256(b"".join(canonical(e) + b"\n" for e in seq)).hexdigest()
        need(
            digest == original[arm]["events"] and seq[-1]["tensor"] == original[arm]["tensor"],
            "mismatched pilot prefix",
        )
        prefix[arm] = dict(blocks=64, events=digest, tensor=seq[-1]["tensor"])
    browsers = {}
    html = sha(ROOT / "dist/Commons-Lab.html")
    for name in ("chrome", "edge"):
        summary = read(args.browsers / (name + ".json"))
        need(summary["html_sha256"] == html, "wrong build")
        for mode, suffix in (("offline", "file"), ("local", "cpu")):
            info = summary[mode]
            need(
                not info["errors"]
                and info["widths"] == [1366, 768, 390]
                and info["independently_replayed"]
                and info["trace_and_csv"],
                "live browser QA",
            )
            need(
                info["schemes"] == (["http"] if mode == "local" else ["blob", "file"]),
                "unexpected requests",
            )
            need(info["source"] == ("real" if mode == "local" else "fixture"), "data pack")
            pair_export = check(args.browsers / f"{name}-{suffix}-pair.json")
            pause = check(args.browsers / f"{name}-{suffix}-pause.json")
            need(
                pair_export["policy_blocks"] == 16 and pause["blocks"] == info["pause_at"],
                "browser draws",
            )
            need(
                pair_export["arms"]["C"]["final_probe"] == info["paired_final"]
                and pair_export["arms"]["B"]["final_probe"] == info["equal_final"],
                "browser probes",
            )
            if mode == "offline":
                need(pair_export == check(ROOT / "demo/live-worker.json"), "changed fixture export")
            else:
                need(info["reload_verified"] and info["exported_int8"], "server-specific checks")
        browsers[name] = summary
    save(ROOT / "demo/live-cpu.json", envelope)
    result = dict(
        schema="commons.live-checks/1",
        html_sha256=html,
        solo=solo,
        paired=pair,
        pilot_prefix=prefix,
        browsers=browsers,
        worker=check(ROOT / "demo/live-worker.json"),
    )
    save(ROOT / "docs/live-checks.json", result)
    print(json.dumps(pair["decisions"], indent=2))


if __name__ == "__main__":
    main()
