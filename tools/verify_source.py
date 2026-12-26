"""Verify all members against the included checksums after extraction. No third-party imports."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys

root = Path(__file__).resolve().parents[1]


def verify_live():
    from recheck import check, need

    def read(name):
        return json.loads((root / name).read_bytes())

    review = read("docs/live-checks.json")
    html = hashlib.sha256((root / "dist/Commons-Lab.html").read_bytes()).hexdigest()
    need(review["schema"] == "commons.live-checks/1" and review["html_sha256"] == html, "live lab")
    need(review["worker"] == check(root / "demo/live-worker.json"), "worker decisions")
    need(review["paired"]["decisions"] == check(root / "demo/live-cpu.json"), "CPU decisions")
    pilot = json.loads(read("demo/pilot.commons.json")["payload"])
    live = json.loads(read("demo/live-cpu.json")["payload"])
    need(live["data_id"] == pilot["data_id"] and live["count"] == 160, "live data or length")
    need(live["chain"] == review["paired"]["events"], "live event hash")
    need(review["solo"]["events"] == review["pilot_prefix"]["G"]["events"], "solo trajectory")
    for arm in ("G", "B"):
        trial = next(r for r in pilot["runs"] if r["arm"] == arm)
        prefix = review["pilot_prefix"][arm]
        trace = [e if arm == "G" else e["reference"] for e in live["rows"]]
        need(
            prefix["events"] == trial["events"] and prefix["blocks"] == len(trial["trace"]) == 64,
            "pilot hash",
        )
        need(prefix["tensor"] == trace[63]["tensor"] == trial["tensor"], "pilot tensor")
        need(
            trace[-1]["tensor"] == review["paired"]["tensor" if arm == "G" else "reference"],
            "final tensor",
        )
        for row, prior in zip(trace[:64], trial["trace"], strict=True):
            need(
                {k: v for k, v in row.items() if k not in ("reference", "roll", "tensor")} == prior,
                "changed live decisions relative to original pilot",
            )
    print("Replayed both live traces and matched both 64-block pilot prefixes.", flush=True)


def main():
    sums = (root / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    expected = set((root / "configs/release-files.txt").read_text(encoding="utf8").splitlines())
    for entry in sums:
        value, name = entry.split("  ", 1)
        path = root / name
        if name not in expected or not path.resolve().is_relative_to(root):
            raise ValueError("unexpected archive entry")
        expected.remove(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != value:
            raise ValueError(f"changed file {name}")
    if expected:
        raise ValueError(f"missing files {sorted(expected)}")
    from build import safe_assets

    safe_assets()
    verify_live()
    print(f"Verified {len(sums)} payloads, protocol identities and HTML parity", flush=True)
    subprocess.run(
        [
            sys.executable,
            "tools/recheck.py",
            *[f"demo/{p}.commons.json" for p in ("smoke", "pilot", "confirm")],
            "demo/live-worker.json",
        ],
        check=True,
        cwd=root,
    )


if __name__ == "__main__":
    main()
