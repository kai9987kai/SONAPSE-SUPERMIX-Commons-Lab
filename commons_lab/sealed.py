"""Single frozen, retryable test phase. No access from a training or export command."""

from pathlib import Path
from .core import read, write, append, require, digest, Timer, filehash, canonical
from .protocol import open_run, arm_id, key, pairs
from .verify import verify, seal_files, check_score


def evaluate(run):
    from .model import initialize
    from .checkpoint import load
    from .evaluation import score, bigram
    from .readers import _panel

    run = Path(run)
    lock, data = open_run(run)
    require(lock["profile"] == "confirm", "sealed evaluation needs complete confirmation")
    dst = run / "sealed"
    complete = dst / "complete.json"
    if complete.exists():
        return verify(run)
    frozen = verify(run, before_test=True, check=not (dst / "freeze.json").exists())
    freeze = {k: frozen[k] for k in ("identity", "checkpoints")}
    dst.mkdir(exist_ok=True)
    if (dst / "freeze.json").exists():
        require(read(dst / "freeze.json") == freeze, "freeze changed between attempts")
    else:
        write(dst / "freeze.json", freeze)
    marker = data / "sealed-use.json"
    anchor = {"study": lock["identity"], "freeze": digest(freeze), "run": str(run.resolve())}
    if not marker.exists():
        with marker.open("xb") as f:
            f.write(canonical(anchor))
    require(read(marker) == anchor, "sealed panel was already used by another study")
    from .suite import history

    history(run)
    append(
        dst / "reads.jsonl",
        dict(
            action="open",
            freeze=digest(freeze),
            previously_scored=sorted(p.stem for p in dst.glob("?-*.json")),
        ),
    )
    timer = Timer()
    panel = _panel(data, "test")
    scores = {}
    for arm, seed in pairs("confirm"):
        k = key(arm, seed)
        out = dst / (k + ".json")
        ck = freeze["checkpoints"][k]
        require(filehash(run / k / "final.pt") == ck, "checkpoint changed since freeze")
        if out.exists():
            rec = read(out)
            require(
                rec["checkpoint"] == ck and rec["key"] == k and rec["identity"] == lock["identity"],
                "foreign evaluation result",
            )
            check_score(rec["score"], 65536)
            require(
                digest({name: value for name, value in rec.items() if name != "checksum"})
                == rec["checksum"],
                "changed previous score",
            )
        else:
            net, _ = initialize(seed)
            net.load_state_dict(load(run / k, arm_id(lock, arm, seed))["model"])
            t = Timer()
            rec = dict(
                key=k,
                checkpoint=ck,
                identity=lock["identity"],
                score=score(net, panel),
                cost=t.result(),
            )
            check_score(rec["score"], 65536)
            rec["checksum"] = digest(rec)
            write(out, rec)
            append(dst / "reads.jsonl", dict(action="score", key=k, digest=digest(rec)))
        scores[k] = digest(rec)
        print("sealed", k, flush=True)
    write(dst / "references.json", bigram(data, panel))
    append(dst / "reads.jsonl", dict(action="complete", scores=digest(scores)))
    # Report made before evaluation is a pending receipt and stays archived.
    for name in ("bundle.json", "report.md", "import.commons.json"):
        if (run / name).exists():
            (run / name).replace(run / ("before-" + name))
    write(complete, dict(**freeze, scores=scores, cost=timer.result()))
    seal_files(run)
    return verify(run)
