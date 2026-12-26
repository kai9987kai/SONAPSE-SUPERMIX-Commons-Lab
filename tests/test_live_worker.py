"""Measure the browser-only trainer independently against autograd in float64."""

import json
import math
import shutil
import subprocess

import pytest
import torch
from torch.nn import functional as F

from commons_lab.core import ROOT
from commons_lab.policy import Selector, ProbeScores


pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="requires Node for the worker")


def node(program):
    return json.loads(subprocess.check_output(["node", "-e", program], cwd=ROOT))


def test_worker_backprop_and_adamw():
    trial = node("""
    const {ByteNet}=require('./web/learn.js'), net=new ByteNet(73);
    const samples=[[256,0,127,65,254,255,0,1],[37,200,200,0,1,2,3,4]];
    const initial=net.weights.map(x=>Array.from(x));
    const out=[];
    for(let i=0;i<3;i++){
      if(i===1) samples[0]=[256,...samples[0].slice(1).reverse()];
      const y=net.batch(samples);
      out.push({seq:samples.map(x=>x.slice()), losses:y.losses, norm:y.norm,
        weights:net.weights.map(w=>Array.from(w)), gradients:net.grad.map(g=>Array.from(g))});
    }
    let rejected=false;
    try {net.sequence(samples[0].slice().reverse(),false)}catch(e){rejected=e.message.includes("target")}
    console.log(JSON.stringify({initial,out,rejected}));
    """)
    assert trial["rejected"]
    torch.set_num_threads(2)
    gru = torch.nn.GRU(24, 24, batch_first=True, dtype=torch.float64)
    emb = torch.nn.Embedding(257, 24, dtype=torch.float64)
    params = [emb.weight, *gru.parameters()]
    assert sum(t.numel() for t in params) == 9768

    def tensor(data):
        return torch.tensor(data, dtype=torch.float64)

    with torch.no_grad():
        for p, w in zip(params, trial["initial"], strict=True):
            p.copy_(tensor(w).reshape_as(p))
    opt = torch.optim.AdamW(params, lr=0.003, weight_decay=0.01, foreach=False)
    max_grad = max_weight = 0.0
    for step in trial["out"]:
        opt.zero_grad()
        seq = torch.tensor(step["seq"])
        out, _ = gru(emb(seq[:, :-1]))
        z = F.linear(out, emb.weight[:256])
        losses = (
            F.cross_entropy(z.flatten(0, 1), seq[:, 1:].reshape(-1), reduction="none")
            .view(2, -1)
            .mean(1)
        )
        losses.mean().backward()
        assert (losses.detach() / math.log(2) - tensor(step["losses"])).abs().max().item() < 1e-11
        for p, g in zip(params, step["gradients"], strict=True):
            max_grad = max(max_grad, (p.grad.flatten() - tensor(g)).abs().max().item())
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        assert abs(norm.item() - step["norm"]) < 1e-11
        opt.step()
        for p, w in zip(params, step["weights"], strict=True):
            max_weight = max(max_weight, (p.detach().flatten() - tensor(w)).abs().max().item())
    print(f"worker gradient max {max_grad:.4g}, weight max {max_weight:.4g}")
    assert max_grad < 1e-10 and max_weight < 1e-9


def test_worker_policies_and_probe_isolation():
    trial = node("""
    const {corpus,Learner}=require('./web/learn.js'),lib=require('./demo/fixture.passages.json');
    const pack=corpus(lib), result={};
    for(const arm of 'ABCDEFGH'){
      const learner=new Learner(pack,19,arm), rows=[];
      for(let b=1;b<=18;b++){
        const d=learner.draw(b);
        // Exercise the real memory draws with injected deterministic loss and probe observations.
        learner.model.batch=(seq)=>({losses:seq.map((x,i)=>1+x[1]/256+i/10)});
        learner.probe=()=>[5-0.01*b,6+0.019*b,7+0.04*((b%3)-1)];
        rows.push(learner.observe(d,Array.from({length:8},(_,i)=>learner.update(d,i))));
      }
      result[arm]={rows,stored:learner.stores.map(q=>q.size)};
    }
    const bad=structuredClone(lib);bad.passages[1].split="test";
    let refused=false;try{corpus(bad)}catch(e){refused=true}
    console.log(JSON.stringify({result,sizes:pack.training.map(p=>p.length),
      probe:pack.probeDocs,train:pack.trainDocs,refused}));
    """)
    assert trial["refused"] and len(trial["probe"]) == 24
    assert not set(trial["probe"]).intersection(trial["train"])
    for arm, trace in trial["result"].items():
        assert max(trace["stored"]) <= 256
        panel = trace["rows"]
        assert sorted(e["source"] for e in panel[:3]) == [0, 1, 2]
        s = Selector(19, arm, trial["sizes"], ProbeScores(tuple(panel[0]["before"])))
        for j, e in enumerate(panel):
            source = e["source"]
            if j < 3:
                assert e["p"][source] == 1 and e["roll"] is None
            else:
                assert sum(e["p"][:source]) <= e["roll"] < sum(e["p"][: source + 1])
                assert s.choose(j)["p"] == pytest.approx(e["p"], abs=1e-12)
            obs = s.observe(source, ProbeScores(tuple(e["probe"])))
            assert obs["adaptive_p"] == pytest.approx(e["adaptive_p"], abs=1e-12)
            assert obs["row"] == e["row"]
            assert len(e["replayed"]) == (8 if j >= 3 and arm in "DEFG" else 0)
            for hit in e["replayed"]:
                n = hit["eligible"]
                p = (
                    1 / n
                    if arm in "DF"
                    else 0.2 / n
                    + 0.8 / math.sqrt(hit["rank"]) / sum(1 / math.sqrt(i + 1) for i in range(n))
                )
                assert p == pytest.approx(hit["p"]) and hit["age"] >= 1
