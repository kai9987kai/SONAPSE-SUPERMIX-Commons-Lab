"""FP32 tied byte GRU, optimizer and continuation. No search or network dependency."""

import math
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .core import CFG, derive, require
from .windows import arrays, START


def cpu():
    torch.set_num_threads(CFG["limits"]["threads"])
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


class ByteGRU(nn.Module):
    def __init__(self, large=False):
        super().__init__()
        spec = CFG["scale" if large else "model"]
        d = spec["width"]
        self.embedding = nn.Embedding(257, d)
        self.gru = nn.GRU(d, d, spec["layers"], batch_first=True)
        require(sum(p.numel() for p in self.parameters()) == spec["params"], "parameter count")
        # Keep initial logits small with the tied head.
        nn.init.normal_(self.embedding.weight, std=0.10)

    def forward(self, x, h=None):
        out, h = self.gru(self.embedding(x), h)
        return F.linear(out, self.embedding.weight[:256]), h

    def inventory(self):
        return {k: {"shape": list(v.shape), "count": v.numel()} for k, v in self.named_parameters()}


def initialize(seed, large=False):
    cpu()
    torch.manual_seed(derive(seed, "model"))
    model = ByteGRU(large)
    opt = torch.optim.AdamW(model.parameters(), **CFG["optimizer"], foreach=False)
    return model, opt


def batch(windows):
    return tuple(torch.from_numpy(a) for a in arrays(windows))


def update(model, opt, xy):
    x, y = xy
    require(y.shape == (8, 128) and int(y.min()) >= 0, "expected eight full windows")
    opt.zero_grad(set_to_none=True)
    logits, _ = model(x)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view(8, 128).mean(1)
    mean = loss.mean()
    require(torch.isfinite(mean).item(), "non-finite train loss")
    mean.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"], error_if_nonfinite=True)
    opt.step()
    return (loss.detach() / math.log(2)).tolist(), norm.item()


def decode(raw):
    invalid = sum(0xDC80 <= ord(c) <= 0xDCFF for c in raw.decode("utf8", "surrogateescape"))
    return {
        "text": raw.decode("utf8", "replace"),
        "hex": raw.hex(),
        "invalid_bytes": invalid,
        "invalid_fraction": invalid / max(1, len(raw)),
    }


@torch.inference_mode()
def generate(model, prompt, seed=19, length=96, temperature=0, top_k=16, stop=None):
    inp = [START, *prompt.encode("utf8")]
    require(
        len(inp) <= 2049 and 0 <= length <= 512 and 0 <= temperature <= 5 and 1 <= top_k <= 256,
        "Use at most 2048 prompt bytes, 512 new bytes, temperature 0–5 and top-k 1–256",
    )
    rng = random.Random(derive(seed, "generation"))
    out = bytearray()
    h = None
    for _ in range(length):
        logits, h = model(torch.tensor([inp]), h)
        z = logits[0, -1].double().numpy()
        require(np.isfinite(z).all(), "non-finite logits")
        ids = np.argsort(-z, kind="stable")[:top_k]
        chosen = int(
            ids[0]
            if not temperature
            else rng.choices(ids, np.exp((z[ids] - z[ids[0]]) / temperature))[0]
        )
        out.append(chosen)
        inp = [chosen]
        if stop and out.endswith(stop.encode("utf8")):
            break
    return {"prompt": prompt, **decode(bytes(out))}
