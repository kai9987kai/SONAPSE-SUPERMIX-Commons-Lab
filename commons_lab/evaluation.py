"""All metrics are reconstructed using valid-byte NLL and accuracy totals."""

import math
import numpy as np
import torch
from torch.nn import functional as F

from .core import DOMAINS, require
from .model import batch
from .policy import ProbeScores
from .readers import training_documents, _panel
from .windows import arrays, START

LN2 = math.log(2)


def metrics(totals):
    require(set(totals) == set(DOMAINS), "missing domain")

    def rates(nll, count, correct):
        require(
            count > 0 and math.isfinite(nll) and nll >= 0 and 0 <= correct <= count,
            "invalid counters",
        )
        bpb = nll / (count * LN2)
        return dict(
            nll=nll,
            bytes=count,
            correct=correct,
            bpb=bpb,
            accuracy=correct / count,
            perplexity=2**bpb,
        )

    details = {s: rates(*totals[s]) for s in DOMAINS}
    macro = sum(d["bpb"] for d in details.values()) / 3
    pooled = rates(*(sum(col) for col in zip(*totals.values())))
    return dict(domains=details, macro=macro, macro_perplexity=2**macro, pooled=pooled)


def counters(report):
    return {
        s: tuple(d[k] for k in ("nll", "bytes", "correct")) for s, d in report["domains"].items()
    }


def loss(logits, y):
    return F.cross_entropy(
        logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none"
    ).view_as(y)


@torch.inference_mode()
def score(model, panel):
    totals = {}
    for s in DOMAINS:
        nll = correct = n = 0
        for start in range(0, len(panel[s]), 64):
            x, y = batch(panel[s][start : start + 64])
            logits, _ = model(x)
            nll += loss(logits, y).double().sum().item()
            n += (y != -100).sum().item()
            correct += (logits.argmax(-1) == y).sum().item()
        totals[s] = (nll, n, correct)
    return metrics(totals)


class ProbeScorer:
    """Private fixed probe. The controller receives three numbers and no examples."""

    def __init__(self, root):
        panel = _panel(root, "probe")
        self.xy = batch([w for s in DOMAINS for w in panel[s]])
        require(self.xy[1].shape == (24, 128) and self.xy[1].min() >= 0, "probe size")

    @torch.inference_mode()
    def __call__(self, model):
        x, y = self.xy
        logits, _ = model(x)
        return ProbeScores(tuple((loss(logits, y).reshape(3, -1).double().mean(1) / LN2).tolist()))


def bigram(root, panel):
    counts = np.full(257 * 256, 0.5, dtype=np.float64)
    for _, b in training_documents(root):
        arr = np.frombuffer(b, dtype=np.uint8).astype(np.int32)
        counts[START * 256 + arr[0]] += 1
        np.add.at(counts, arr[:-1] * 256 + arr[1:], 1.0)
    counts = counts.reshape(257, 256)
    prob = counts / counts.sum(1, keepdims=True)
    top = prob.argmax(1)
    totals = {}
    for s in DOMAINS:
        x, y = arrays(panel[s])
        mask = y != -100
        x, y = x[mask], y[mask]
        totals[s] = (float(-np.log(prob[x, y]).sum()), int(len(y)), int((top[x] == y).sum()))
    return {"bigram": metrics(totals), "uniform_bpb": 8.0, "smoothing": 0.5}
