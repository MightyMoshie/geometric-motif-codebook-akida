"""LIF+VQ motif head on Akida simulator features (bit-identical to silicon).
Compare vs MLP-512 host head 88.06% headline / 89.04% balanced."""
import json, numpy as np, torch, torch.nn as nn
import snntorch as snn
from snn_model import VectorQuantizer, codebook_metrics

device = "cuda"
LABELS = ["yes","no","up","down","left","right","on","off","stop","go","silence","unknown"]
rows = [json.loads(l) for l in open("data-full/manifest-official.jsonl")]
y_tr = np.array([LABELS.index(r["label"]) for r in rows if r["split"] == "train"])
y_te = np.array([LABELS.index(r["label"]) for r in rows if r["split"] == "test"])
Ftr = np.load("results/akida_sim_feats_train.npy", mmap_mode="r")
Fte = np.load("results/akida_sim_feats_test.npy", mmap_mode="r")
assert Ftr.shape == (len(y_tr), 10, 25, 64) and Fte.shape == (len(y_te), 10, 25, 64), (Ftr.shape, Fte.shape)
print(f"feats train {Ftr.shape} test {Fte.shape} labels {len(y_tr)}/{len(y_te)}", flush=True)
print("train label counts", np.bincount(y_tr, minlength=12), flush=True)

def batch(F, idx):
    x = np.asarray(F[idx], dtype=np.float32) / 15.0          # (B,10,25,64)
    x = x.transpose(0, 2, 1, 3).reshape(len(idx), 25, 640)   # time=25
    return torch.from_numpy(x).to(device)

class VQHead(nn.Module):
    def __init__(self, hidden=256, code_dim=64):
        super().__init__()
        self.encode = nn.Linear(640, hidden)
        self.lif = snn.Leaky(beta=0.9, threshold=1.0,
                             spike_grad=snn.surrogate.fast_sigmoid(slope=25))
        self.to_code = nn.Linear(hidden, code_dim)
        self.vq = VectorQuantizer(128, code_dim)
        self.readout = nn.Linear(code_dim * 4 + 128, 12)
        self.vq_on = False
    def encode_seq(self, x):
        h = self.encode(x)
        mem = self.lif.init_leaky(); outs = []
        for t in range(h.shape[1]):
            spk, mem = self.lif(h[:, t, :], mem); outs.append(spk)
        return self.to_code(torch.stack(outs, 1))
    def forward(self, x):
        z = self.encode_seq(x)
        if self.vq_on:
            z_q, vq_loss, idx = self.vq(z)
            codes = self.vq.normalized_codes()
            zn = nn.functional.normalize(z, dim=-1)
            dist = ((zn.unsqueeze(2) - codes) ** 2).sum(-1)
            soft = torch.softmax(-dist / 0.1, dim=-1).mean(dim=1)
            hard = nn.functional.one_hot(idx.view(z.shape[0], z.shape[1]), 128).float().mean(dim=1)
            hist = hard + soft - soft.detach()
        else:
            z_q, vq_loss, idx = z, torch.zeros((), device=z.device), None
            hist = z.new_zeros(z.shape[0], 128)
        seg = nn.functional.adaptive_avg_pool1d(z_q.transpose(1, 2), 4)
        return self.readout(torch.cat([seg.reshape(z.shape[0], -1), hist], 1)), vq_loss, idx

def tether_dkl(model):
    codes = model.vq.normalized_codes().detach().cpu().numpy()
    d = np.linalg.norm(codes[:, None] - codes[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    knn = np.sort(d, axis=1)[:, :4].ravel()
    hist, edges = np.histogram(knn, bins=20, density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    klein = centers ** -2; klein /= np.trapezoid(klein, centers)
    eps = 1e-9
    return float(np.sum(hist * np.log((hist + eps) / (klein + eps))) * (edges[1] - edges[0]))

model = VQHead().to(device)
counts = np.bincount(y_tr, minlength=12).astype(np.float64)
cw = np.minimum(len(y_tr) / (12 * np.maximum(counts, 1)), 50.0)
cw[11] *= 3.0  # unknown-class weighting x3 (Dec 14): headline gap was unknown recall 81.2%
print("class weights", np.round(cw,3), flush=True)
loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
B = 64
for ep in range(60):
    if ep == 3:
        model.eval(); zs = []
        with torch.no_grad():
            for i in range(0, 20000, 256):
                zs.append(model.encode_seq(batch(Ftr, np.arange(i, i + 256))).reshape(-1, 64).cpu())
        Z = torch.cat(zs).numpy(); Z /= (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        rng = np.random.RandomState(0); C = Z[rng.choice(len(Z), 128, replace=False)]
        for _ in range(50):
            idx = (Z @ C.T).argmax(1)
            for k in range(128):
                if (idx == k).any(): C[k] = Z[idx == k].mean(0)
            C /= (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
        cnt = np.bincount(idx, minlength=128); p = cnt / cnt.sum()
        print(f"  codebook seeded: perplexity={float(np.exp(-(p*np.log(p+1e-9)).sum())):.1f}/128", flush=True)
        with torch.no_grad():
            model.vq.codes.copy_(torch.tensor(C, dtype=torch.float32, device=device))
            model.vq.ema_count.fill_(1.0); model.vq.ema_sum.copy_(model.vq.codes)
        model.vq_on = True
        print("  VQ enabled after 3-epoch warmup", flush=True)
    model.train(); perm = np.random.RandomState(ep).permutation(len(y_tr))
    tot = correct = seen = 0
    for i in range(0, len(y_tr), B):
        idx = perm[i:i+B]
        xb = batch(Ftr, idx); yb = torch.from_numpy(y_tr[idx]).to(device)
        opt.zero_grad(); logits, vq_loss, _ = model(xb)
        loss = loss_fn(logits, yb) + vq_loss; loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        tot += loss.item() * len(idx); correct += (logits.argmax(1) == yb).sum().item(); seen += len(idx)
    model.eval(); preds, all_idx = [], []
    with torch.no_grad():
        for i in range(0, len(y_te), 256):
            logits, _, idx = model(batch(Fte, np.arange(i, min(i + 256, len(y_te)))))
            preds.append(logits.argmax(1).cpu().numpy())
            if idx is not None: all_idx.append(idx.cpu().numpy().ravel())
    pred = np.concatenate(preds)
    acc = (pred == y_te).mean()
    recalls = [(pred[y_te == c] == c).mean() if (y_te == c).any() else np.nan for c in range(12)]
    bal = np.nanmean(recalls)
    extra = ""
    if all_idx:
        m = codebook_metrics(np.concatenate(all_idx), 128)
        extra = f" used={m['used_fraction']:.3f} perp={m['perplexity']:.1f} DKL={tether_dkl(model):.3f}"
    print(f"  epoch {ep+1}/60 loss={tot/seen:.4f} train_acc={correct/seen:.4f} "
          f"test_acc={acc:.4f} bal_acc={bal:.4f}{extra} (akida-vq60)", flush=True)
    if True:
        print("  per-class recall: " + " ".join(f"{LABELS[c]}={recalls[c]:.3f}" for c in range(12)), flush=True)
torch.save({"model": model.state_dict()}, "results/akida_vq_head60.pt")
print("Wrote results/akida_vq_head60.pt")
