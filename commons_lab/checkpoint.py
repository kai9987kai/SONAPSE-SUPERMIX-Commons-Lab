"""Two-phase block commits. Only read locally produced, trusted training checkpoints."""

import hashlib
import io
import os
from pathlib import Path
import torch
from .core import atomic, canonical, read, require, sha, write


def fingerprint(state):
    """Stable hash for tensor bytes and nested optimizer structures, independent of torch.save."""
    h = hashlib.sha256()

    def visit(value):
        if torch.is_tensor(value):
            h.update(canonical(["tensor", str(value.dtype), list(value.shape)]))
            h.update(value.detach().contiguous().cpu().numpy().tobytes())
        elif isinstance(value, dict):
            h.update(b"{")
            for k in sorted(value, key=str):
                visit(k)
                visit(value[k])
            h.update(b"}")
        elif isinstance(value, (list, tuple)):
            h.update(b"[")
            for x in value:
                visit(x)
            h.update(b"]")
        else:
            h.update(canonical(value) + b"\0")

    visit(state)
    return h.hexdigest()


def save(folder, state, final=False, special=False):
    blob = io.BytesIO()
    torch.save(state, blob)
    content = blob.getbuffer()
    name = "final.pt" if final else f"rolling-{state['block'] % 2}.pt"
    atomic(folder / name, content)
    receipt = dict(
        file=name,
        sha256=sha(content),
        block=state["block"],
        offset=state["offset"],
        chain=state["chain"],
        tensor=state["tensor"],
        identity=state["identity"],
    )
    if special:
        atomic(folder / "half.pt", content)
        write(folder / "half.json", dict(receipt, file="half.pt"))
    write(folder / "latest.json", receipt)
    # Only drop obsolete states after the new pointer is durable.
    for p in (folder / "rolling-0.pt", folder / "rolling-1.pt"):
        if p.name != name:
            p.unlink(missing_ok=True)
    return receipt


def load(folder, identity, special=False, repair=False):
    folder = Path(folder)
    receipt = read(folder / ("half.json" if special else "latest.json"))
    require(receipt["identity"] == identity, "different experiment identity")
    require(
        receipt["file"]
        in (("half.pt",) if special else ("rolling-0.pt", "rolling-1.pt", "final.pt")),
        "invalid checkpoint name",
    )
    content = (folder / receipt["file"]).read_bytes()
    require(sha(content) == receipt["sha256"], "checkpoint checksum mismatch")
    state = torch.load(io.BytesIO(content), weights_only=True, map_location="cpu")
    for k in ("block", "offset", "chain", "tensor", "identity"):
        require(state[k] == receipt[k], f"inconsistent {k}")
    require(fingerprint(state["model"]) == state["tensor"], "tensor digest mismatch")
    events = folder / "events.jsonl"
    with events.open("r+b" if repair else "rb") as f:
        data = f.read(state["offset"])
        require(
            len(data) == state["offset"] and sha(data) == state["chain"], "event prefix mismatch"
        )
        if repair and f.read(1):
            f.truncate(state["offset"])
            f.flush()
            os.fsync(f.fileno())
    return state
