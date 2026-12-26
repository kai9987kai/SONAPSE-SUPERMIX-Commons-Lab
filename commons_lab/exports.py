"""Matched-state compression. Selection uses only the train calibration reader."""

import subprocess
import sys
import time
from pathlib import Path
from statistics import median
import numpy as np
from .core import Timer, atomic, write, read, require, peak, sha
from .portable import package, load_file, network, FORMATS
from .fixtures import PROMPTS
from .readers import calibration, development
from .protocol import key, open_run, arm_id
from .verify import check_files, seal_files

TRACE = [256, *"A café · 09\n".encode()]


def trace(model):
    import torch

    with torch.inference_mode():
        x = torch.tensor([TRACE])
        hs, _ = model.gru(model.embedding(x))
        logits, _ = model(x)
        out = []
        h = None
        inp = x
        for i in range(24):
            z, h = model(inp, h)
            k = int(z[0, -1].argmax())
            out.append(k)
            inp = torch.tensor([[k]])
        return dict(input=TRACE, hidden=hs[0].tolist(), logits=logits[0].tolist(), greedy=out)


def select(arrays, origin, panel):
    from .evaluation import score

    cap = len(package(arrays, "int8", origin)[0]) * 3 // 4
    groups = [k for k, v in arrays.items() if v.ndim == 2]
    upgraded = []
    log = []

    def trial(up):
        data, weights = package(arrays, "mixed", origin, up)
        return len(data), score(network(weights), panel)["macro"]

    size, current = trial([])
    smallest = size
    while True:
        choices = []
        for name in groups:
            if name in upgraded:
                continue
            proposed = upgraded + [name]
            if len(package(arrays, "mixed", origin, proposed)[0]) > cap:
                continue
            n, bpb = trial(proposed)
            choices.append(
                dict(group=name, new_size=n, bpb=bpb, gain_per_byte=(current - bpb) / (n - size))
            )
        log.append(dict(bytes=size, macro=current, trials=choices))
        if not choices:
            break
        winner = max(choices, key=lambda d: d["gain_per_byte"])
        if winner["gain_per_byte"] <= 0:
            break
        size, current = winner["new_size"], winner["bpb"]
        upgraded.append(winner["group"])
    return dict(cap=cap, minimum=smallest, feasible=smallest <= cap, upgrades=upgraded, steps=log)


def reload_check(folder, stem, formats):
    """Clean subprocess, one model at a time. Reference traces come from pre-pack arrays."""
    from .model import generate

    for fmt in formats:
        base = folder / f"{stem}-{fmt}"
        path = base.with_suffix(".commons")
        h, a = load_file(path)
        model = network(a)
        t = trace(model)
        expected = read(base.with_suffix(".trace.json"))
        errors = {
            k: float(np.max(np.abs(np.asarray(t[k]) - np.asarray(expected[k]))))
            for k in ("hidden", "logits")
        }
        tms = []
        for _ in range(3):
            t0 = time.perf_counter()
            generate(model, PROMPTS[0], length=32)
            tms.append((time.perf_counter() - t0) * 1000 / 32)
        samples = [
            generate(model, p, seed=int(stem.split("-")[1]), temperature=0.75, top_k=16, length=96)
            for p in PROMPTS
        ]
        result = dict(
            errors=errors,
            greedy_match=t["greedy"] == expected["greedy"],
            resident_peak=peak(),
            weight_ram=sum(v.nbytes for v in a.values()),
            ms_per_byte=median(tms),
            samples=samples,
        )
        write(base.with_suffix(".runtime.json"), result)
        require(
            max(errors.values()) <= 1e-4 and result["greedy_match"], "fresh-process trace mismatch"
        )
        del model, a


def export(run, arm, seed, formats="all"):
    from .checkpoint import load
    from .evaluation import score
    from .suite import history

    run = Path(run)
    lock, data = open_run(run)
    require(lock["profile"] in ("smoke", "pilot") and arm in ("B", "C"), "use smoke/pilot B or C")
    require(read(run / "status.json")["complete"], "unfinished run")
    check_files(run)
    timer = Timer()
    stem = key(arm, seed)
    folder = run / "exports"
    folder.mkdir(exist_ok=True)
    state = load(run / stem, arm_id(lock, arm, seed))
    origin = state["tensor"]
    arrays = {k: v.numpy() for k, v in state["model"].items()}
    selected = FORMATS if formats == "all" else (formats,)
    choice = select(arrays, origin, calibration(data)) if "mixed" in selected else None
    # Only now, after freezing precision, is development opened for reporting.
    dev = development(data)
    reference = score(network(arrays), dev)
    require(reference == read(run / stem / "result.json")["dev"], "original development mismatch")
    by_format = {}
    for fmt in selected:
        raw, dequant = package(arrays, fmt, origin, choice["upgrades"] if choice else ())
        base = folder / f"{stem}-{fmt}"
        net = network(dequant)
        metrics = score(net, dev)
        atomic(base.with_suffix(".commons"), raw)
        write(base.with_suffix(".trace.json"), trace(net))
        by_format[fmt] = dict(
            bytes=len(raw),
            sha256=sha(raw),
            dev=metrics,
            quantisation_bpb=metrics["macro"] - reference["macro"],
        )
    subprocess.run(
        [sys.executable, "-m", "commons_lab.exports", str(folder), stem, *selected], check=True
    )
    for fmt, item in by_format.items():
        item["runtime"] = read(folder / f"{stem}-{fmt}.runtime.json")
    result = dict(
        model=stem,
        origin=origin,
        formats=by_format,
        calibration=choice,
        reference=reference,
        cost=timer.result(),
    )
    write(folder / f"{stem}.json", result)
    history(run)
    seal_files(run)
    return {
        k: {
            "bytes": v["bytes"],
            "delta_bpb": v["quantisation_bpb"],
            "errors": v["runtime"]["errors"],
        }
        for k, v in by_format.items()
    }


if __name__ == "__main__":
    reload_check(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
