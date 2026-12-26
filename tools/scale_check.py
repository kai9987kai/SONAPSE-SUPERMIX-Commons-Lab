"""Optional scale engineering check. One isolated fixture block. No paired score or promotion."""

from pathlib import Path
import argparse
import tempfile
import json
from commons_lab.core import CFG, MiB, Timer, read, write, require, atomic
from commons_lab.protocol import preflight
from commons_lab.readers import TrainingPool
from commons_lab.model import initialize, update, batch
from commons_lab.checkpoint import fingerprint
from commons_lab.portable import package, load_model
from commons_lab.stage import audit


def check(data, estimate, out):
    a = audit(data, True)
    require(a["namespace"] == "fixture", "use a fixture for this engineering check")
    large = read(estimate)
    require(
        large["large"] and large["params"] == CFG["scale"]["params"],
        "time the large preflight first",
    )
    cost = preflight(data, "smoke", 2048)
    print(
        dict(
            **cost,
            disposable_blocks=1,
            training_bytes=8192,
            peak_estimate=large["estimated_peak_rss"],
            projected_wall_per_block=large["trials"]["probes"]["wall"] / 4,
        ),
        flush=True,
    )
    pool = TrainingPool(data)
    model, opt = initialize(7001, large=True)
    timer = Timer()
    for i in range(8):
        update(model, opt, batch([pool.window(i % 3, i * 8 + j) for j in range(8)]))
    measured = timer.result()
    state = model.state_dict()
    origin = fingerprint(state)
    result = dict(fixture=True, model=CFG["scale"], tensor=origin, training=measured, formats={})
    with tempfile.TemporaryDirectory() as tmp:
        for fmt in ("fp32", "int8", "int4"):
            raw, w = package({k: v.numpy() for k, v in state.items()}, fmt, origin)
            f = Path(tmp) / (fmt + ".commons")
            atomic(f, raw)
            restored = load_model(f)
            fp = fingerprint(restored.state_dict())
            if fmt == "fp32":
                require(fp == origin, "FP32 reload")
            else:
                require(len(raw) < 5 * MiB, "compressed size")
            result["formats"][fmt] = {
                "bytes": len(raw),
                "loaded": fp,
                "below_5_MiB": len(raw) < 5 * MiB,
            }
    write(out, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/smoke/data"))
    parser.add_argument(
        "--estimate", type=Path, default=Path("local/three/estimate-pilot-large.json")
    )
    parser.add_argument("--out", type=Path, default=Path("local/scale-check.json"))
    args = parser.parse_args()
    print(json.dumps(check(args.data, args.estimate, args.out), indent=2))
