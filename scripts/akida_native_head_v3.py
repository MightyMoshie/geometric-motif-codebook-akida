"""Native mappable motif head QAT (V24) on cached Akida sim feats.

Architecture (all square convs, 1 Dense, serial):
  feats (10,25,64)/15
  -> Conv3 s2 64->256, boundedReLU3      (5,13,256)
  -> Conv3 s2 256->128 split-sign z, boundedReLU0.5  (3,7,128)
  -> Conv1 scoring 128->384 = [K=256 motif soft assignment | 128 identity z]
     boundedReLU1                         (3,7,384)
  -> Flatten -> Dense12 (position-specific structured readout)
Motif shape preserved: codes (256,64); scoring W = SS*[2C;-2C],
bias = SS*(-||c||^2 - tau). Fake-quant 4-bit weights / bounded-ReLU acts.
Teacher: V23 dup5 s2 checkpoint (codes/readout init + KD logits).
Variants via argv config name; val checkpoint selection; test once at end.
"""
import json, time, copy, sys, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
dev = "cuda"
LABELS = ["yes","no","up","down","left","right","on","off","stop","go","silence","unknown"]
K, TAU, SS, ZB, HB = 256, 0.85, 6.0, 0.5, 3.0
CFG = sys.argv[1] if len(sys.argv) > 1 else "c1_free"
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 60
# config flags
ENC_K = 5 if "enc5" in CFG else 3
ENC_S = 1 if "encS1" in CFG else 2
TWO_ENC = "twoenc" in CFG
TO_K = 1 if "to1" in CFG else 3
TO_S = 1 if "toS1" in CFG else 2
IDENT = "noident" not in CFG
NOUT = K + 128 if IDENT else K
TIED = "tied" in CFG
POS = "posreadout" in CFG
SEGRO = "segreadout" in CFG
FC2 = "fc2readout" in CFG
GAP = "gap" in CFG
RAND_INIT = "rand" in CFG
KD_ALPHA = 0.0 if "nokd" in CFG else 0.9
AUX = 0.0 if "noaux" in CFG else 1.0
CODE_LR = 1e-4
UW = 1.5 if "uw15" in CFG else (2.0 if "uw2" in CFG else (4.5 if "uw45" in CFG else 3.0))
WD = 1e-3 if "wd3" in CFG else (1e-4 if "wd4" in CFG else 0.0)
DROP = 0.1 if "drop01" in CFG else 0.0
ENC_W = 512 if "encW512" in CFG else 256
LR_MULT = 2.0 if "lr2" in CFG else (0.5 if "lr05" in CFG else 1.0)
if "tau05" in CFG: TAU = 0.5
if "tau11" in CFG: TAU = 1.1
if "ss12" in CFG: SS = 12.0
if "ss3" in CFG: SS = 3.0
print(f"CFG {CFG} seed={SEED} epochs={EPOCHS} enc_k={ENC_K} enc_s={ENC_S} two={TWO_ENC} "
      f"to_k={TO_K} to_s={TO_S} ident={IDENT} tied={TIED} gap={GAP} rand={RAND_INIT} kd_alpha={KD_ALPHA}", flush=True)

rows = [json.loads(l) for l in open("data-full/manifest-official.jsonl")]
y = {s: np.array([LABELS.index(r["label"]) for r in rows if r["split"] == s])
     for s in ["train", "val", "test"]}
FLOAT_FEATS = "floatfeats" in CFG
Fm = {}
for s in y:
    a = np.load(f"results/float_front_feats_{s}.npy" if FLOAT_FEATS else f"results/akida_sim_feats_{s}.npy")
    Fm[s] = torch.from_numpy(a).to(dev)
    print("cached", s, tuple(Fm[s].shape), Fm[s].dtype, flush=True)
# teacher logits always from simulator codes
Cm = {}
for s in (["train"] if FLOAT_FEATS else list(y)):
    Cm[s] = torch.from_numpy(np.load(f"results/akida_sim_feats_{s}.npy")).to(dev)
def batch(s, idx):
    x = Fm[s][torch.as_tensor(np.asarray(idx), device=dev)].float()
    return x / 6.0 if FLOAT_FEATS else x / 15.0

def ste(x, xq): return x + (xq - x).detach()
def fq_weight(w):
    scale = (w.detach().abs().amax(dim=1, keepdim=True) / 7).clamp(min=1e-12)
    return ste(w, torch.round(w.detach() / scale).clamp(-8, 7) * scale)
def fq_br(x, bound):
    step = bound / 15
    return ste(x, torch.round(x.detach().clamp(0, bound) / step) * step)

# ---------- teacher V23 dup5 s2: exact segment head for KD logits ----------
def seg_pool_adaptive_t(Ft):
    x = Ft.float() / 15.0
    x = x.permute(0, 2, 1, 3).reshape(len(x), 25, 640)
    out = []
    for i in range(8):
        a, b = int(np.floor(i * 25 / 8)), int(np.ceil((i + 1) * 25 / 8))
        out.append(x[:, a:b].mean(1))
    return torch.stack(out, 1)

TSD = torch.load("results/akida_qat_v23_k256_dup5_kd90_uw3_s2_bestval.pt", map_location=dev)["model"]
@torch.no_grad()
def teacher_logits(split):
    outs = []
    for i in range(0, len(y[split]), 256):
        xs = seg_pool_adaptive_t(Cm[split][i:i+256])
        h = fq_br(F.relu(F.linear(xs, fq_weight(TSD["encode.weight"]), TSD["encode.bias"])), HB)
        zraw = F.linear(h, fq_weight(TSD["to_code.weight"]), TSD["to_code.bias"])
        z = fq_br(F.relu(zraw), ZB) - fq_br(F.relu(-zraw), ZB)
        cq = fq_weight(TSD["codes"]); cqn = F.normalize(cq, dim=1)
        s = 2 * torch.einsum('btd,kd->btk', z, cq) - (cq**2).sum(1)
        a = fq_br(F.relu(s - TAU) * SS, 1.0)
        hist = a.mean(1)
        mass = a.sum(-1, keepdim=True).clamp(min=1e-6)
        zq = torch.einsum('btk,kd->btd', a / mass, cqn)
        seg = zq.reshape(len(xs), 4, 2, 64).mean(2).permute(0, 2, 1).reshape(len(xs), 256)
        outs.append(F.linear(torch.cat([seg, hist], 1), fq_weight(TSD["readout.weight"]),
                             TSD["readout.bias"]).cpu())
    return torch.cat(outs)
TLOG = {}
for sp in (["train"] if FLOAT_FEATS else ["train", "val", "test"]):
    TLOG[sp] = teacher_logits(sp)
    pred = TLOG[sp].argmax(1).numpy(); yy = y[sp]
    rec = [float((pred[yy == c] == c).mean()) if (yy == c).any() else float('nan') for c in range(12)]
    print(f"TEACHER-V23 {sp} acc={(pred==yy).mean():.4f} bal={np.nanmean(rec):.4f}", flush=True)

class NativeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Conv2d(64, ENC_W, ENC_K, stride=ENC_S, padding=ENC_K // 2)
        self.encode2 = nn.Conv2d(ENC_W, ENC_W, 3, stride=2, padding=1) if TWO_ENC else None
        self.to_code = nn.Conv2d(ENC_W, 128, TO_K, stride=TO_S, padding=TO_K // 2)
        self.codes = nn.Parameter(F.normalize(torch.randn(K, 64), dim=1))
        self.readout = None  # built after shape probe
        self.seg1 = None; self.seg2 = None; self.fc1 = None; self.fc2 = None
        self.tied_w = None
    def features(self, x):  # x N,10,25,64
        def conv_same(inp, w, b, stride, k):
            if "tfpad" in CFG:
                oh = -(-inp.shape[2] // stride); ow = -(-inp.shape[3] // stride)
                ph = max((oh - 1) * stride + k - inp.shape[2], 0)
                pw = max((ow - 1) * stride + k - inp.shape[3], 0)
                inp = F.pad(inp, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
                return F.conv2d(inp, w, b, stride=stride, padding=0)
            return F.conv2d(inp, w, b, stride=stride, padding=k // 2)
        ew = fq_weight(self.encode.weight.reshape(ENC_W, -1)).reshape_as(self.encode.weight)
        h = fq_br(F.relu(conv_same(x.permute(0, 3, 1, 2), ew, self.encode.bias, ENC_S, ENC_K)), HB)
        if self.encode2 is not None:
            ew2 = fq_weight(self.encode2.weight.reshape(ENC_W, -1)).reshape_as(self.encode2.weight)
            h = fq_br(F.relu(conv_same(h, ew2, self.encode2.bias, 2, 3)), HB)
        tw = fq_weight(self.to_code.weight.reshape(128, -1)).reshape_as(self.to_code.weight)
        zsplit = fq_br(F.relu(conv_same(h, tw, self.to_code.bias, TO_S, TO_K)), ZB)  # N,128,H,W
        z = zsplit[:, :64] - zsplit[:, 64:]
        cq = fq_weight(self.codes)
        s = 2 * torch.einsum('ndhw,kd->nhwk', z, cq) - (cq**2).sum(1)
        a = fq_br(F.relu(s - TAU) * SS, 1.0)  # N,H,W,K
        if IDENT:
            feat = torch.cat([a, zsplit.permute(0, 2, 3, 1)], -1)  # N,H,W,384
        else:
            feat = a
        return feat, a, s, z
    def forward(self, x):
        feat, a, s, z = self.features(x)
        if self.training and DROP > 0:
            feat = F.dropout(feat, DROP)
        if FC2:
            flat = feat.reshape(len(x), -1)
            h = fq_br(F.relu(F.linear(flat, fq_weight(self.fc1.weight), self.fc1.bias)), 3.0)
            logits = F.linear(h, fq_weight(self.fc2.weight), self.fc2.bias)
        elif SEGRO:
            def conv_same2(inp, w, b, stride, k=3):
                oh = -(-inp.shape[2] // stride); ow = -(-inp.shape[3] // stride)
                ph = max((oh - 1) * stride + k - inp.shape[2], 0)
                pw = max((ow - 1) * stride + k - inp.shape[3], 0)
                inp = F.pad(inp, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
                return F.conv2d(inp, w, b, stride=stride)
            h = feat.permute(0, 3, 1, 2)
            h = fq_br(F.relu(conv_same2(h, fq_weight(self.seg1.weight.reshape(128, -1)).reshape_as(self.seg1.weight), self.seg1.bias, 2)), 1.0)
            h = fq_br(F.relu(conv_same2(h, fq_weight(self.seg2.weight.reshape(128, -1)).reshape_as(self.seg2.weight), self.seg2.bias, 2)), 1.0)
            logits = F.linear(h.reshape(len(x), -1), fq_weight(self.readout.weight), self.readout.bias)
        elif GAP or POS:
            pooled = feat.mean(dim=(1, 2))
            logits = F.linear(pooled, fq_weight(self.readout.weight), self.readout.bias)
        elif TIED:
            # tied: hist mean over positions + seg-z mean over freq rows, 4 time bins
            H, Wd = feat.shape[1], feat.shape[2]
            hist = feat[..., :K].mean(dim=(1, 2))
            if IDENT:
                zp = feat[..., K:K+64] - feat[..., K+64:]  # N,H,W,64
                seg = F.adaptive_avg_pool2d(zp.permute(0, 3, 1, 2), (1, 4)).reshape(len(x), 256)
                inp = torch.cat([seg, hist], 1)
            else:
                inp = hist
            logits = F.linear(inp, fq_weight(self.tied_w), self.readout_bias)
        else:
            flat = feat.reshape(len(x), -1)
            logits = F.linear(flat, fq_weight(self.readout.weight), self.readout.bias)
        return logits, a, s, z

def init_model(model):
    with torch.no_grad():
        # shape probe
        feat, _, _, _ = model.features(batch("train", np.arange(4)))
        H, Wd = feat.shape[1], feat.shape[2]
        print(f"feat shape H={H} W={Wd} C={feat.shape[3]} flat={H*Wd*feat.shape[3]}", flush=True)
        if FC2:
            model.fc1 = nn.Linear(H * Wd * feat.shape[3], 24).to(dev)
            model.fc2 = nn.Linear(24, 12).to(dev)
            model.readout = nn.Linear(1, 12).to(dev)  # placeholder for generic code
        elif SEGRO:
            model.seg1 = nn.Conv2d(feat.shape[3], 128, 3, stride=2, padding=1).to(dev)
            model.seg2 = nn.Conv2d(128, 128, 3, stride=2, padding=1).to(dev)
            hh = -(-H // 2); ww = -(-Wd // 2); hh = -(-hh // 2); ww = -(-ww // 2)
            model.readout = nn.Linear(hh * ww * 128, 12).to(dev)
            print(f"segro readout {hh}x{ww}x128={hh*ww*128}", flush=True)
        elif GAP or POS:
            model.readout = nn.Linear(feat.shape[3], 12).to(dev)
        elif TIED:
            model.tied_w = nn.Parameter(torch.zeros(12, 256 + K if IDENT else K, device=dev))
            model.readout_bias = nn.Parameter(torch.zeros(12, device=dev))
        else:
            model.readout = nn.Linear(H * Wd * feat.shape[3], 12).to(dev)
        if RAND_INIT:
            nn.init.kaiming_normal_(model.encode.weight, nonlinearity="relu")
            model.encode.bias.zero_()
            if model.encode2 is not None:
                nn.init.kaiming_normal_(model.encode2.weight, nonlinearity="relu")
                model.encode2.bias.zero_()
            # to_code split: random W and -W
            w = torch.randn(64, ENC_W, TO_K, TO_K, device=dev) * (1.0 / math.sqrt(ENC_W * TO_K * TO_K))
            model.to_code.weight.copy_(torch.cat([w, -w], 0)); model.to_code.bias.zero_()
            model.codes.copy_(F.normalize(TSD["codes"], dim=1))
            if model.readout is not None:
                nn.init.normal_(model.readout.weight, std=0.01); model.readout.bias.zero_()
            return H, Wd
        # teacher-derived init
        enc = TSD["encode.weight"].reshape(256, 10, 64)  # out, freq, ch
        if ENC_W == 512:
            enc = torch.cat([enc, enc], 0)
        enc_mean = enc.mean(1)  # 256,64
        ew = torch.zeros(ENC_W, 64, ENC_K, ENC_K, device=dev)
        c = ENC_K // 2
        # freq taps: split 10 freq rows into ENC_K groups, average each, scale so
        # sum over taps ~= sum over freq when input constant over freq
        groups = np.array_split(np.arange(10), ENC_K)
        for dy, g in enumerate(groups):
            ew[:, :, dy, c] = enc[:, g].sum(1) / max(len(g), 1) * (10.0 / ENC_K) / 3.0
        # time taps: center full, neighbors 0.25 (temporal smoothing prior)
        for dx in range(ENC_K):
            if dx != c:
                ew[:, :, :, dx] = ew[:, :, :, c] * 0.25
        model.encode.weight.copy_(ew); model.encode.bias.copy_(torch.cat([TSD["encode.bias"], TSD["encode.bias"]]) if ENC_W == 512 else TSD["encode.bias"])
        if model.encode2 is not None:
            ew2 = torch.zeros(ENC_W, ENC_W, 3, 3, device=dev); ew2[:, :, 1, 1] = torch.eye(ENC_W, device=dev)
            model.encode2.weight.copy_(ew2); model.encode2.bias.zero_()
        tw = torch.zeros(128, ENC_W, TO_K, TO_K, device=dev)
        tc = TO_K // 2
        base = TSD["to_code.weight"]  # 64,256
        if ENC_W == 512:
            base = torch.cat([base, base], 1) / 2.0
        tw[:64, :, tc, tc] = base; tw[64:, :, tc, tc] = -base
        if TO_K > 1:
            for dy in range(TO_K):
                for dx in range(TO_K):
                    if (dy, dx) != (tc, tc):
                        tw[:, :, dy, dx] = tw[:, :, tc, tc] * 0.1
        model.to_code.weight.copy_(tw)
        model.to_code.bias.copy_(torch.cat([TSD["to_code.bias"], -TSD["to_code.bias"]]))
        model.codes.copy_(F.normalize(TSD["codes"], dim=1))
        ro = TSD["readout.weight"]  # 12,512 = [seg256 channel-major c*4+b, hist256]
        if FC2:
            nn.init.normal_(model.fc1.weight, std=0.001); model.fc1.bias.zero_()
            nn.init.normal_(model.fc2.weight, std=0.01); model.fc2.bias.zero_()
        elif SEGRO:
            with torch.no_grad():
                model.seg1.weight.zero_(); model.seg1.bias.zero_()
                C = feat.shape[3]
                for o in range(128):
                    for cc in range(o, C, 128):
                        model.seg1.weight[o, cc, 1, 1] = 1.0 / len(range(o, C, 128))
                model.seg2.weight.zero_(); model.seg2.bias.zero_()
                for o in range(128):
                    model.seg2.weight[o, o, 1, 1] = 1.0
            nn.init.normal_(model.readout.weight, std=0.01); model.readout.bias.zero_()
        elif GAP or POS:
            rw = torch.zeros(12, feat.shape[3], device=dev)
            rw[:, :K] = ro[:, 256:]
            if IDENT:
                seg_mean = ro[:, :256].reshape(12, 64, 4).mean(2)
                rw[:, K:K+64] = seg_mean; rw[:, K+64:] = -seg_mean
            model.readout.weight.copy_(rw); model.readout.bias.copy_(TSD["readout.bias"])
        elif TIED:
            model.tied_w.copy_(ro if IDENT else ro[:, 256:])
            model.readout_bias.copy_(TSD["readout.bias"])
        else:
            C = feat.shape[3]
            rw = torch.zeros(12, H * Wd * C, device=dev)
            for i in range(H):
                for j in range(Wd):
                    b = min(3, j * 4 // Wd)
                    blk = rw[:, (i * Wd + j) * C:(i * Wd + j + 1) * C]
                    blk[:, :K] = ro[:, 256:] / (H * Wd)
                    if IDENT:
                        seg_w = ro[:, b:256:4]  # 12,64
                        blk[:, K:K+64] = seg_w / H
                        blk[:, K+64:] = -seg_w / H
            model.readout.weight.copy_(rw); model.readout.bias.copy_(TSD["readout.bias"])
    return H, Wd

@torch.no_grad()
def evaluate(model, split):
    model.eval(); preds = []; soft = torch.zeros(K, device=dev); hard = []
    for i in range(0, len(y[split]), 256):
        logits, a, s, z = model(batch(split, np.arange(i, min(i + 256, len(y[split])))))
        preds.append(logits.argmax(1).cpu().numpy())
        soft += a.reshape(-1, K).sum(0); hard.append(s.argmax(-1).cpu().numpy().ravel())
    pred = np.concatenate(preds); yy = y[split]
    rec = [float((pred[yy == c] == c).mean()) if (yy == c).any() else float('nan') for c in range(12)]
    p = soft / soft.sum()
    sperp = float(torch.exp(-(p[p > 0] * torch.log(p[p > 0])).sum()))
    hp = np.bincount(np.concatenate(hard), minlength=K) / len(np.concatenate(hard))
    hperp = float(np.exp(-(hp[hp > 0] * np.log(hp[hp > 0])).sum()))
    return dict(acc=float((pred == yy).mean()), bal=float(np.nanmean(rec)), rec=rec,
                soft_used=float((soft > 0).float().mean()), soft_perp=sperp,
                hard_used=float((hp > 0).mean()), hard_perp=hperp)

def dkl_fn(codes):
    d = np.linalg.norm(codes[:, None] - codes[None], axis=-1); np.fill_diagonal(d, np.inf)
    knn = np.sort(d, axis=1)[:, :4].ravel(); hist, edges = np.histogram(knn, bins=20, density=True)
    c = (edges[:-1] + edges[1:]) / 2; klein = c**-2; klein /= np.trapezoid(klein, c); eps = 1e-9
    return float(np.sum(hist * np.log((hist + eps) / (klein + eps))) * (edges[1] - edges[0]))

def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = NativeHead().to(dev)
    H, Wd = init_model(model)
    if "initbest" in CFG:
        bw = np.load("results/akida_native_v24_c1_toS1_uw2_wd4_drop01_floatfeats_tfpad_free_s0_weights.npz")
        with torch.no_grad():
            model.encode.weight.copy_(torch.from_numpy(bw["encode.weight"]).to(dev))
            model.encode.bias.copy_(torch.from_numpy(bw["encode.bias"]).to(dev))
            model.to_code.weight.copy_(torch.from_numpy(bw["to_code.weight"]).to(dev))
            model.to_code.bias.copy_(torch.from_numpy(bw["to_code.bias"]).to(dev))
            model.codes.copy_(torch.from_numpy(bw["codes"]).to(dev))
        print("initbest backbone loaded", flush=True)
        if FC2:
            rw = torch.from_numpy(bw["readout.weight"]).to(dev)  # 12,24960
            U, S, Vt = torch.linalg.svd(rw, full_matrices=False)
            with torch.no_grad():
                scale = 0.2
                model.fc1.weight.copy_(torch.cat([Vt, -Vt], 0) * scale)
                model.fc1.bias.zero_()
                model.fc2.weight.copy_(torch.cat([U * S, -U * S], 1) / scale)
                model.fc2.bias.copy_(torch.from_numpy(bw["readout.bias"]).to(dev))
            print("fc2 SVD init", flush=True)
    if "freezebackbone" in CFG:
        for pp in [model.encode.weight, model.encode.bias, model.to_code.weight,
                   model.to_code.bias, model.codes]:
            pp.requires_grad_(False)
        print("backbone frozen", flush=True)
    init_codes = F.normalize(model.codes.detach().clone(), dim=1)
    r0 = evaluate(model, "val")
    print(f"INIT val acc={r0['acc']:.4f} bal={r0['bal']:.4f} soft {r0['soft_used']:.3f}/{r0['soft_perp']:.1f} "
          f"hard {r0['hard_used']:.3f}/{r0['hard_perp']:.1f}", flush=True)
    ema = copy.deepcopy(model); [p.requires_grad_(False) for p in ema.parameters()]
    counts = np.bincount(y["train"], minlength=12).astype(np.float64)
    cw = np.minimum(len(y["train"]) / (12 * np.maximum(counts, 1)), 50.0); cw[11] *= UW
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=dev))
    enc_params = [model.encode.weight, model.encode.bias, model.to_code.weight, model.to_code.bias]
    if model.encode2 is not None:
        enc_params += [model.encode2.weight, model.encode2.bias]
    if TIED:
        ro_params = [model.tied_w, model.readout_bias]
    elif FC2:
        ro_params = [model.fc1.weight, model.fc1.bias, model.fc2.weight, model.fc2.bias]
    elif SEGRO:
        ro_params = [model.seg1.weight, model.seg1.bias, model.seg2.weight, model.seg2.bias,
                     model.readout.weight, model.readout.bias]
    else:
        ro_params = [model.readout.weight, model.readout.bias]
    groups = [{"params": enc_params, "lr": 5e-4 * LR_MULT},
              {"params": [model.codes], "lr": CODE_LR},
              {"params": ro_params, "lr": 1e-3 * LR_MULT}]
    opt = torch.optim.AdamW(groups, weight_decay=WD)
    base = [g["lr"] for g in opt.param_groups]
    best = {"score": -1}; hist = []
    tag = f"akida_native_v24_{CFG}_s{SEED}"
    for ep in range(EPOCHS):
        t0 = time.time(); model.train()
        perm = np.random.RandomState(SEED * 1000 + ep).permutation(len(y["train"]))
        tot = corr = seen = 0
        for i in range(0, len(y["train"]), 128):
            idx = perm[i:i + 128]
            xb = batch("train", idx); yb = torch.from_numpy(y["train"][idx]).to(dev)
            opt.zero_grad(); logits, a, s, z = model(xb)
            ce = loss_fn(logits, yb)
            if KD_ALPHA > 0:
                tl = TLOG["train"][torch.as_tensor(idx)].to(dev)
                kd = F.kl_div(F.log_softmax(logits / 2.0, 1), F.softmax(tl / 2.0, 1),
                              reduction="batchmean") * 4.0
                loss = KD_ALPHA * ce + (1 - KD_ALPHA) * kd
            else:
                loss = ce
            if AUX > 0:
                cq = fq_weight(model.codes); cqn = F.normalize(cq, dim=1)
                zn = F.normalize(z.permute(0, 2, 3, 1).reshape(-1, 64), dim=-1)
                commit = ((zn - cqn[s.argmax(-1).reshape(-1)].detach())**2).mean()
                sa = torch.softmax(zn @ cqn.T / 0.05, dim=-1).mean(0)
                entropy = -(sa * (sa + 1e-9).log()).sum()
                loss = loss + AUX * (0.1 * commit - 0.01 * entropy)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.999).add_(pm.detach(), alpha=0.001)
            tot += loss.item() * len(idx); corr += (logits.argmax(1) == yb).sum().item(); seen += len(idx)
        f = (1 + math.cos(math.pi * min(ep + 1, 70) / 70)) / 2
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * 0.02 + b * 0.98 * f
        for cname, cm in [("raw", model), ("ema", ema)]:
            r = evaluate(cm, "val"); score = min(r["acc"] - 0.8836, r["bal"] - 0.8786) + 0.25 * (r["acc"] + r["bal"]) / 2
            print(f"ep{ep+1} {cname} val acc={r['acc']:.4f} bal={r['bal']:.4f} "
                  f"soft {r['soft_used']:.3f}/{r['soft_perp']:.1f} hard {r['hard_used']:.3f}/{r['hard_perp']:.1f} "
                  f"loss={tot/seen:.4f} train={corr/seen:.4f} {time.time()-t0:.0f}s", flush=True)
            hist.append(dict(epoch=ep + 1, cand=cname, **r))
            if ep + 1 >= 8 and score > best["score"]:
                best = dict(score=score, epoch=ep + 1, cand=cname, val=r)
                torch.save({"model": cm.state_dict(), "epoch": ep + 1, "cand": cname,
                            "cfg": CFG, "seed": SEED, "H": H, "W": Wd},
                           f"results/{tag}_bestval.pt")
                print(f" NEW BEST ep{ep+1} {cname} {score:.4f}", flush=True)
    torch.save({"model": model.state_dict(), "epoch": EPOCHS, "cfg": CFG, "seed": SEED,
                "H": H, "W": Wd}, f"results/{tag}_final.pt")
    ck = torch.load(f"results/{tag}_bestval.pt", map_location=dev)
    model.load_state_dict(ck["model"])
    bv = evaluate(model, "val"); bt = evaluate(model, "test"); bt2 = evaluate(model, "test")
    assert bt["acc"] == bt2["acc"] and bt["bal"] == bt2["bal"]
    codes_n = F.normalize(model.codes.detach(), dim=1)
    drift = float((codes_n - init_codes).norm(dim=1).mean())
    cos_init = float((codes_n * init_codes).sum(1).mean())
    dkl = dkl_fn(F.normalize(fq_weight(model.codes.detach()), dim=1).cpu().numpy())
    gate = bool(bt["acc"] >= 0.8836 and bt["bal"] >= 0.8786)
    print(f"BESTVAL ep{ck['epoch']} {ck['cand']} val {bv['acc']:.4f}/{bv['bal']:.4f} "
          f"test {bt['acc']:.4f}/{bt['bal']:.4f} unk={bt['rec'][11]:.4f} "
          f"soft {bt['soft_used']:.3f}/{bt['soft_perp']:.1f} hard {bt['hard_used']:.3f}/{bt['hard_perp']:.1f} "
          f"drift={drift:.4f} cos_init={cos_init:.4f} DKL={dkl:.3f} gate={'PASS' if gate else 'FAIL'}", flush=True)
    np.savez(f"results/{tag}_weights.npz",
             **{k: v.cpu().numpy() for k, v in ck["model"].items()})
    json.dump(dict(cfg=CFG, seed=SEED, epoch=int(ck["epoch"]), cand=ck["cand"], H=H, W=Wd,
                   val=bv, test=bt, gate=gate, code_drift=drift, cos_init=cos_init, dkl=dkl,
                   init_val=r0, history=hist),
              open(f"results/{tag}_summary.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
