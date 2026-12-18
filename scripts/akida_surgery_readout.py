"""Converter surgery: refit Dense readout on exact Akida simulator scoring
features with a COMMON int4 scale, then hand-set FC weights (channel-major
ordering) in the fbz, bypassing QuantizeML Dense conversion semantics
(per-class act_step scaling that the final linear layer does not apply).

Stage A (this script, torch env): train linear readout on cached simulator
features results/surgery_scoring_feat_{train,val,test}.npy, fake-quant
common-scale STE, val checkpoint selection, save int weights + bias-as-
constant-feature handling info to results/surgery_readout.npz.
Bias: appended constant feature is NOT available on chip; instead bias is
folded by choosing per-class threshold? Final-layer threshold/act_step are
ignored by simulator, so bias must be encoded via a near-constant input
feature or omitted (trained without bias, class weights handle balance).
We train WITH bias first for ceiling, then without, compare on val.
"""
import json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LABELS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop",
          "go", "silence", "unknown"]
rows = [json.loads(l) for l in open("data-full/manifest-official.jsonl")]
Y = {s: np.array([LABELS.index(r["label"]) for r in rows if r["split"] == s])
     for s in ["train", "val", "test"]}

def load(split):
    f = np.load(f"results/surgery_scoring_feat_{split}.npy")
    return f.reshape(len(f), -1).astype(np.float32)  # (h,w,c) flatten

def metrics(logits, y):
    pred = logits.argmax(1)
    rec = [float((pred[y == c] == c).mean()) if (y == c).any() else float("nan")
           for c in range(12)]
    return float((pred == y).mean()), float(np.nanmean(rec)), rec

def report(tag, logits, y):
    acc, bal, rec = metrics(np.asarray(logits), y)
    print(f"{tag} acc={acc:.4f} bal={bal:.4f} unk={rec[11]:.4f} sil={rec[10]:.4f} "
          f"gate={'PASS' if acc >= 0.8836 and bal >= 0.8786 else 'FAIL'}", flush=True)
    return acc, bal

class FQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, scale):
        return torch.clamp(torch.round(w / scale), -7, 7) * scale
    @staticmethod
    def backward(ctx, g):
        return g, None

def train(bias=True, uw=2.0, wd=1e-4, epochs=30, seed=0, scale=None, lr=3e-3):
    torch.manual_seed(seed)
    dev = "cuda"
    Xtr = torch.tensor(load("train") / 15.0, device=dev)
    Xva = torch.tensor(load("val") / 15.0, device=dev)
    Xte = torch.tensor(load("test") / 15.0, device=dev)
    ytr = torch.tensor(Y["train"], device=dev)
    counts = np.bincount(Y["train"], minlength=12).astype(np.float64)
    cw = np.minimum(len(Y["train"]) / (12 * np.maximum(counts, 1)), 50.0)
    cw[11] *= uw
    cwt = torch.tensor(cw, dtype=torch.float32, device=dev)
    lin = nn.Linear(Xtr.shape[1], 12, bias=bias, device=dev)
    nn.init.zeros_(lin.weight)
    if bias:
        nn.init.zeros_(lin.bias)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best = (-1, None)
    n = len(Xtr)
    for ep in range(epochs):
        lin.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, 1024):
            idx = perm[i:i + 1024]
            w = lin.weight
            if scale is not None:
                w = FQ.apply(w, scale)
            logits = F.linear(Xtr[idx], w, lin.bias)
            loss = F.cross_entropy(logits, ytr[idx], weight=cwt)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        lin.eval()
        with torch.no_grad():
            w = FQ.apply(lin.weight, scale) if scale is not None else lin.weight
            va = F.linear(Xva, w, lin.bias).cpu().numpy()
        acc, bal, _ = metrics(va, Y["val"])
        score = acc + bal
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"ep{ep} val acc={acc:.4f} bal={bal:.4f}", flush=True)
        if score > best[0]:
            best = (score, (lin.weight.detach().cpu().numpy().copy(),
                            None if lin.bias is None else lin.bias.detach().cpu().numpy().copy(),
                            ep, acc, bal))
    w, b, ep, vacc, vbal = best[1]
    print(f"BEST ep{ep} val {vacc:.4f}/{vbal:.4f}", flush=True)
    for tag, X, y in [("val", Xva, Y["val"]), ("test", Xte, Y["test"])]:
        logits = (X.cpu().numpy() @ w.T) + (b if b is not None else 0)
        report(f"float {tag}", logits, y)
        if scale is not None:
            wq = np.clip(np.round(w / scale), -7, 7)
            logits_q = (X.cpu().numpy() * 15.0) @ wq.T + ((b / scale * 15.0) if b is not None else 0)
            report(f"int4-common {tag}", logits_q, y)
    return w, b, best[0]

if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "ceiling"
    if mode == "ceiling":
        train(bias=True, scale=None)
        train(bias=False, scale=None)
    elif mode == "sweep":
        for uw in [0.5, 1.0, 1.5]:
            for wd in [1e-4, 1e-3]:
                print(f"=== uw{uw} wd{wd} bias=False ===", flush=True)
                w, b, s = train(bias=False, scale=None, uw=uw, wd=wd)
                np.savez(f"results/surgery_readout_uw{uw}_wd{wd}.npz", w=w, score=s)
    elif mode == "fq":
        # scale in units of weight on x/15 features; sweep
        for scale in [0.02, 0.01, 0.005, 0.0025]:
            print(f"=== scale {scale} bias=False ===", flush=True)
            w, b, s = train(bias=False, scale=scale)
            np.savez(f"results/surgery_readout_scale{scale}.npz", w=w, score=s)
