"""Build a strictly allowlisted, reproducible source archive from verified local results."""

from pathlib import Path
import argparse
import base64
import hashlib
import json
import math
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "SONAPSE-SUPERMIX-COMMONS"
RUNS = ("smoke", "pilot", "confirm")
PRECISIONS = ("fp32", "int8", "int4", "mixed")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def load_data(path):
    return json.loads(path.read_bytes())


def demo():
    """Copy only the fixture packages and text-free study receipts."""
    from recheck import check

    target = ROOT / "demo"
    target.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "runs/smoke/fixture.passages.json", target / "fixture.passages.json")
    summary = []
    for name in RUNS:
        run = ROOT / "runs" / name
        src = run / "import.commons.json"
        summary.append(check(src))
        shutil.copyfile(src, target / f"{name}.commons.json")
        lock = load_data(run / "protocol.lock.json")
        # Omit local path. This copy is evidence, never a runnable second protocol.
        lock.pop("data_path")
        checked(lock["identity"] == summary[-1]["identity"], "wrong protocol")
        (target / f"{name}.protocol.json").write_bytes(
            json.dumps(lock, sort_keys=True, indent=2).encode() + b"\n"
        )
    (target / "arithmetic.json").write_bytes(json.dumps(summary, indent=2).encode() + b"\n")
    for fmt in PRECISIONS:
        for ext in ("commons", "trace.json"):
            filename = f"C-7-{fmt}.{ext}"
            shutil.copyfile(ROOT / "runs/smoke/exports" / filename, target / filename)


def public_page():
    """Rebuild the complete lab without any runs, Python packages or source corpora."""
    public = ROOT / "demo"
    assets = dict(
        library=load_data(public / "fixture.passages.json"),
        models={
            k: base64.b64encode((public / f"C-7-{k}.commons").read_bytes()).decode("ascii")
            for k in PRECISIONS
        },
        bundles=[load_data(public / f"{p}.commons.json") for p in RUNS],
    )
    web = ROOT / "web"
    page = (web / "index.html").read_text(encoding="utf8")
    for name in ("style.css", "live.css", "runtime.js", "learn.js", "live.js", "app.js"):
        page = page.replace("{{" + name + "}}", (web / name).read_text(encoding="utf8"))
    payload = json.dumps(
        assets, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    page = page.replace("{{payload}}", payload.replace("<", "\\u003c").replace(">", "\\u003e"))
    return page.encode("utf8")


def safe_assets(content=None):
    """Inspect the HTML assets and refuse any non-fixture model or library."""
    from recheck import check, digest

    public = ROOT / "demo"
    if content is None:
        content = (ROOT / "dist/Commons-Lab.html").read_bytes()
    checked(content == public_page(), "lab does not match maintained web sources and demo")
    page = content.decode("utf8")
    prefix = '<script type="application/json" id="assets">'
    checked(page.count(prefix) == 1, "bad offline template")
    assets = json.loads(page.split(prefix, 1)[1].split("</script>", 1)[0])
    checked(set(assets) == {"library", "models", "bundles"}, "unexpected embedded assets")
    checked(
        assets["library"] == load_data(public / "fixture.passages.json")
        and assets["library"]["digest"]
        == digest({k: v for k, v in assets["library"].items() if k != "digest"})
        # Pin the reviewed synthetic passages independently of the gzip platform byte.
        and digest(assets["library"]["passages"])
        == "3f87c6b3366dbdf9fbfbd4bd7d29179310be4e619282ba327f222f8333ca2d0f",
        "wrong fixture library",
    )
    checked(
        assets["library"]["namespace"] == "fixture"
        and all(
            p["split"] == "train" and p["revision"] == "original-v1"
            for p in assets["library"]["passages"]
        ),
        "non-fixture text",
    )
    checked(len(assets["bundles"]) == len(RUNS), "unexpected study list")
    for entry, name in zip(assets["bundles"], RUNS, strict=True):
        file = public / f"{name}.commons.json"
        summary = check(file)
        lock = load_data(public / f"{name}.protocol.json")
        checked(
            "data_path" not in lock and lock.pop("identity") == summary["identity"] == digest(lock),
            "invalid public protocol",
        )
        checked(lock["engine"] and digest(lock["engine"]) == lock["code"], "wrong engine")
        for path, value in lock["engine"].items():
            local = (ROOT / path).resolve()
            checked(
                local.is_relative_to(ROOT) and sha(local.read_bytes()) == value,
                "changed engine file",
            )
        checked(entry == load_data(file), "embedded receipt mismatch")
        b = json.loads(entry["payload"])
        checked(b["profile"] == name == lock["profile"], "wrong cohort")
        checked(
            all(
                lock[k] == b[k] for k in ("settings", "plan", "code", "data_id", "panels", "split")
            ),
            "receipt and protocol differ",
        )
        checked(b.get("limits", lock["limits"]) == lock["limits"], "different resource limits")
        checked(
            b["hashes"] == {k: v["sha256"] for k, v in lock["inputs"].items()},
            "wrong source hashes",
        )
        stack = [b]
        while stack:
            v = stack.pop()
            if isinstance(v, dict):
                checked(
                    not (
                        {
                            "text",
                            "authors",
                            "title",
                            "licence_raw",
                            "upstream_id",
                            "url",
                            "prompt",
                            "samples",
                            "passages",
                            "path",
                            "data_path",
                            "provenance",
                        }
                        & v.keys()
                    ),
                    "unexpected private field",
                )
                stack.extend(v.values())
            elif isinstance(v, list):
                stack.extend(v)
            elif isinstance(v, str):
                checked(
                    "C:\\" not in v and "/Users/" not in v and "/home/" not in v, "private path"
                )
    fixture = json.loads(assets["bundles"][0]["payload"])
    checked(assets["library"]["data_id"] == fixture["data_id"], "wrong fixture namespace")
    checked(set(assets["models"]) == set(PRECISIONS), "wrong embedded models")
    for fmt in PRECISIONS:
        raw = (public / f"C-7-{fmt}.commons").read_bytes()
        trace = load_data(public / f"C-7-{fmt}.trace.json")
        checked(
            set(trace) == {"input", "greedy", "logits", "hidden"}
            and trace["input"] == [256, *"A café · 09\n".encode("utf8")]
            and len(trace["greedy"]) == 24
            and all(type(x) is int and 0 <= x < 256 for x in trace["greedy"]),
            "bad fixture trace",
        )
        for field, width in (("logits", 256), ("hidden", 96)):
            matrix = trace[field]
            checked(
                len(matrix) == len(trace["input"])
                and all(
                    len(row) == width
                    and all(type(x) in (float, int) and math.isfinite(x) for x in row)
                    for row in matrix
                ),
                f"invalid fixture {field}",
            )
        checked(base64.b64decode(assets["models"][fmt], validate=True) == raw, "wrong model")
        checked(
            any(
                m["model"] == "C-7" and m["format"] == fmt and m["sha256"] == sha(raw)
                for m in fixture["models"]
            ),
            "unreviewed weights",
        )


def archive():
    safe_assets()
    paths = (ROOT / "configs/release-files.txt").read_text(encoding="utf8").splitlines()
    checked(paths == sorted(set(paths)), "allowlist must be sorted and unique")
    selected = {}
    for path in paths:
        local = ROOT / path
        checked(
            local.resolve().is_relative_to(ROOT) and local.is_file() and not local.is_symlink(),
            f"missing or unsafe file {path}",
        )
        checked(
            local.relative_to(ROOT).as_posix() == path and ".." not in Path(path).parts, "bad name"
        )
        checked(
            path.split("/")[0] not in {"runs", "local", "build", ".cache", ".git", ".venv"},
            "private folder",
        )
        checked(
            local.suffix.lower()
            in {
                ".md",
                ".png",
                ".py",
                ".toml",
                ".txt",
                ".lock",
                ".js",
                ".css",
                ".json",
                ".html",
                ".yml",
                ".commons",
            }
            or path in (".gitignore", ".gitattributes"),
            "unexpected file suffix",
        )
        checked(
            not path.endswith(".commons")
            or path in [f"demo/C-7-{fmt}.commons" for fmt in PRECISIONS],
            "unreviewed model",
        )
        selected[path] = local.read_bytes()
    checks = "".join(f"{sha(v)}  {k}\n" for k, v in selected.items())
    selected["SHA256SUMS"] = checks.encode()
    out = ROOT / "dist" / (NAME + "-source.zip")
    tmp = out.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path, raw in selected.items():
            info = zipfile.ZipInfo(NAME + "/" + path, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(tmp) as z:
        checked(z.testzip() is None and len(z.namelist()) == len(selected), "zip integrity")
        for path, raw in selected.items():
            checked(z.read(NAME + "/" + path) == raw, "zip payload mismatch")
    tmp.replace(out)
    sums = ROOT / "SHA256SUMS"
    sums_tmp = sums.with_suffix(".partial")
    sums_tmp.write_bytes(selected["SHA256SUMS"])
    sums_tmp.replace(sums)
    checksum = sha(out.read_bytes())
    out.with_suffix(".zip.sha256").write_bytes((checksum + "  " + out.name + "\n").encode())
    print(
        json.dumps(
            dict(archive=out.name, bytes=out.stat().st_size, files=len(selected), sha256=checksum)
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--from-demo",
        action="store_true",
        help="rebuild just the full HTML from public assets and web sources",
    )
    modes.add_argument(
        "--pack-only", action="store_true", help="use existing, reviewed evidence and HTML"
    )
    modes.add_argument(
        "--fixture-only", action="store_true", help="build just the offline fixture page"
    )
    args = parser.parse_args()

    def run(*parts):
        subprocess.run([sys.executable, *parts], cwd=ROOT, check=True)

    if args.from_demo:
        content = public_page()
        safe_assets(content)
        out = ROOT / "dist/Commons-Lab.html"
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_suffix(".partial")
        tmp.write_bytes(content)
        tmp.replace(out)
        print(json.dumps(dict(html=out.name, bytes=len(content), sha256=sha(content))))
        return
    if args.fixture_only:
        run(
            "-m",
            "commons_lab",
            "workbench",
            "--run",
            "runs/smoke",
            "--out",
            "dist/Commons-Lab.html",
        )
        return
    if not args.pack_only:
        for profile in RUNS:
            run("-m", "commons_lab", "verify", "--run", "runs/" + profile)
        run(
            "-m",
            "commons_lab",
            "workbench",
            "--run",
            "runs/smoke",
            "--out",
            "dist/Commons-Lab.html",
            "--also",
            "runs/pilot",
            "--also",
            "runs/confirm",
        )
        run("tools/results.py")
        demo()
    archive()


if __name__ == "__main__":
    main()
