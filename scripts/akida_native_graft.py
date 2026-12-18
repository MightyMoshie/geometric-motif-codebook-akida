"""Graft trained native head (V24) onto mel front-end, quantize/convert/map,
simulator test, save .fbz. Silicon phase: hw_only map, latency, fidelity.

Usage:
  akida_native_graft.py graft <cfg> <seed>
  akida_native_graft.py silicon <cfg> <seed>
"""
import os, sys, json, time
os.environ.setdefault("CNN2SNN_TARGET_AKIDA_VERSION", "v1")
import numpy as np
from pathlib import Path

LABELS = ["yes","no","up","down","left","right","on","off","stop","go","silence","unknown"]
K, TAU, SS, ZB, HB = 256, 0.85, 6.0, 0.5, 3.0
rows = [json.loads(l) for l in open("data-full/manifest-official.jsonl")]
Y = {s: np.array([LABELS.index(r["label"]) for r in rows if r["split"] == s])
     for s in ["train", "val", "test"]}

def parse_cfg(cfg):
    if "tau05" in cfg: tau = 0.5
    elif "tau11" in cfg: tau = 1.1
    else: tau = TAU
    ss = 12.0 if "ss12" in cfg else (3.0 if "ss3" in cfg else SS)
    return dict(enc_k=5 if "enc5" in cfg else 3,
                enc_s=1 if "encS1" in cfg else 2,
                enc_w=512 if "encW512" in cfg else 256,
                two="twoenc" in cfg,
                to_k=1 if "to1" in cfg else 3,
                to_s=1 if "toS1" in cfg else 2,
                ident="noident" not in cfg,
                tied="tied" in cfg, tau=tau, ss=ss)

def fq_weight(w):
    scale = (np.abs(w).max(axis=1, keepdims=True) / 7).clip(min=1e-12)
    return np.round(w / scale).clip(-8, 7) * scale

def load_mel(split, n):
    sel = [r for r in rows if r["split"] == split][:n]
    X = []
    for r in sel:
        mel = np.load(os.path.join("data-full/mels",
                      Path(r["path"]).parent.name + "__" + Path(r["path"]).stem + ".npy"))
        m = np.zeros((40, 98), np.float32)
        m[:, :min(98, mel.shape[1])] = mel[:, :98]
        X.append(m)
    X = np.array(X, np.float32)[..., None]
    return np.round((np.clip(X, -3, 3) + 3) / 6 * 255).astype(np.uint8)

def metrics(pred, y):
    rec = [float((pred[y == c] == c).mean()) if (y == c).any() else float('nan') for c in range(12)]
    return float((pred == y).mean()), float(np.nanmean(rec)), rec

def report(tag, logits, y):
    acc, bal, rec = metrics(np.asarray(logits).reshape(len(y), -1).argmax(1), y)
    print(f"{tag} acc={acc:.4f} bal={bal:.4f} unk={rec[11]:.4f} "
          f"gate={'PASS' if acc>=0.8836 and bal>=0.8786 else 'FAIL'}", flush=True)
    return acc, bal

def build_model(cfg, seed):
    import tf_keras as keras
    import quantizeml  # noqa
    C = parse_cfg(cfg)
    W = np.load(f"results/akida_native_v24_{cfg}_s{seed}_weights.npz")
    qm = keras.models.load_model("results/keywordcnn_qat.keras")
    convs = [l for l in qm.layers if "conv" in l.name.lower()]
    # --- front float output vs cached/15 scale calibration ---
    inp0 = keras.Input(shape=(40, 98, 1))
    x = keras.layers.Conv2D(32, 3, padding="same")(inp0)
    x = keras.layers.MaxPool2D(2, padding="same")(x); x = keras.layers.ReLU(max_value=6.0)(x)
    x = keras.layers.Conv2D(64, 3, padding="same")(x)
    x = keras.layers.MaxPool2D(2, padding="same")(x); x = keras.layers.ReLU(max_value=6.0)(x)
    front = keras.Model(inp0, x)
    cl0 = [l for l in front.layers if isinstance(l, keras.layers.Conv2D)]
    cl0[0].set_weights(convs[0].get_weights()); cl0[1].set_weights(convs[1].get_weights())
    Xcal = load_mel("train", 512)
    f = front.predict(Xcal.astype(np.float32) / 255.0, batch_size=256, verbose=0)
    u = np.asarray(np.load("results/akida_sim_feats_train.npy", mmap_mode="r")[:512],
                   dtype=np.float32) / 15.0
    alpha = float((f * u).sum() / max((u * u).sum(), 1e-9))
    corr = float(np.corrcoef(f.ravel(), u.ravel())[0, 1])
    alpha_c = np.array([float((f[..., c] * u[..., c]).sum() /
                              max((u[..., c] * u[..., c]).sum(), 1e-9)) for c in range(64)])
    print(f"FRONT scale alpha={alpha:.4f} corr={corr:.4f} f range {f.min():.3f}..{f.max():.3f} "
          f"u range {u.min():.3f}..{u.max():.3f} alpha_c {alpha_c.min():.3f}..{alpha_c.max():.3f} "
          f"mae_alpha={np.abs(f-alpha*u).mean():.4f}", flush=True)
    # --- full model ---
    inp = keras.Input(shape=(40, 98, 1))
    x = keras.layers.Conv2D(32, 3, padding="same")(inp)
    x = keras.layers.MaxPool2D(2, padding="same")(x); x = keras.layers.ReLU(max_value=6.0)(x)
    x = keras.layers.Conv2D(64, 3, padding="same")(x)
    x = keras.layers.MaxPool2D(2, padding="same")(x); x = keras.layers.ReLU(max_value=6.0)(x)
    x = keras.layers.Conv2D(C["enc_w"], C["enc_k"], strides=C["enc_s"], padding="same")(x)
    x = keras.layers.ReLU(max_value=HB)(x)
    if C["two"]:
        x = keras.layers.Conv2D(C["enc_w"], 3, strides=2, padding="same")(x)
        x = keras.layers.ReLU(max_value=HB)(x)
    x = keras.layers.Conv2D(128, C["to_k"], strides=C["to_s"], padding="same")(x)
    x = keras.layers.ReLU(max_value=ZB)(x)
    nout = K + 128 if C["ident"] else K
    x = keras.layers.Conv2D(nout, 1, padding="same")(x)
    x = keras.layers.ReLU(max_value=1.0)(x)
    feat_shape = x.shape[1:]
    x = keras.layers.Flatten()(x)
    out = keras.layers.Dense(12)(x)
    model = keras.Model(inp, out)
    cl = [l for l in model.layers if isinstance(l, keras.layers.Conv2D)]
    cl[0].set_weights(convs[0].get_weights()); cl[1].set_weights(convs[1].get_weights())
    # encode: torch (out,in,kh,kw) -> keras (kh,kw,in,out); per-input-channel scale
    ew = W["encode.weight"].transpose(2, 3, 1, 0) / alpha_c[None, None, :, None]
    cl[2].set_weights([ew.astype(np.float32), W["encode.bias"]])
    idx = 3
    if C["two"]:
        cl[idx].set_weights([W["encode2.weight"].transpose(2, 3, 1, 0).astype(np.float32),
                             W["encode2.bias"]]); idx += 1
    cl[idx].set_weights([W["to_code.weight"].transpose(2, 3, 1, 0).astype(np.float32),
                         W["to_code.bias"]]); idx += 1
    codes_q = fq_weight(W["codes"])
    sk = np.zeros((1, 1, 128, nout), np.float32)
    sk[0, 0, :64, :K] = (C["ss"] * 2 * codes_q).T
    sk[0, 0, 64:, :K] = (-C["ss"] * 2 * codes_q).T
    sb = np.zeros(nout, np.float32)
    sb[:K] = C["ss"] * (-(codes_q**2).sum(1) - C["tau"])
    if C["ident"]:
        sk[0, 0, :, K:] = np.eye(128)
    cl[idx].set_weights([sk, sb])
    H, Wd = int(feat_shape[0]), int(feat_shape[1])
    print(f"feat H={H} W={Wd} C={nout} flat={H*Wd*nout}", flush=True)
    dense = [l for l in model.layers if isinstance(l, keras.layers.Dense)][0]
    if C["tied"]:
        tw = W["tied_w"]  # 12,512 or 12,256
        rw = np.zeros((H * Wd * nout, 12), np.float32)
        for i in range(H):
            for j in range(Wd):
                b = min(3, j * 4 // Wd)
                blk = rw[(i * Wd + j) * nout:(i * Wd + j + 1) * nout]
                blk[:K] = tw[:, 256:].T / (H * Wd) if C["ident"] else tw.T / (H * Wd)
                if C["ident"]:
                    seg_w = tw[:, b:256:4]
                    blk[K:K+64] = seg_w.T / H
                    blk[K+64:] = -seg_w.T / H
        dense.set_weights([rw, W["readout_bias"]])
    else:
        dense.set_weights([W["readout.weight"].T.astype(np.float32), W["readout.bias"]])
    return model

def graft(cfg, seed):
    import akida
    from quantizeml.models import quantize, QuantizationParams
    from cnn2snn import convert
    model = build_model(cfg, seed)
    Xte = load_mel("test", 11005)
    pred = model.predict(Xte.astype(np.float32) / 255.0, batch_size=128, verbose=0)
    report(f"KERAS-FLOAT {cfg} test", pred, Y["test"])
    Xcal = load_mel("train", 1024)
    qmodel = quantize(model, qparams=QuantizationParams(
        input_weight_bits=8, weight_bits=4, activation_bits=4),
        samples=Xcal.astype(np.float32) / 255.0, num_samples=1024)
    amodel = convert(qmodel); amodel.summary()
    fbz = f"results/akida_native_v24_{cfg}_s{seed}.fbz"
    amodel.save(fbz)
    info = {"fbz": fbz, "sequences": len(amodel.sequences)}
    for mode_name, mode in [("AllNps", akida.MapMode.AllNps), ("Minimal", akida.MapMode.Minimal)]:
        try:
            m2 = convert(qmodel); m2.map(akida.AKD1500(), hw_only=True, mode=mode)
            info[mode_name] = {"ok": True, "sequences": len(m2.sequences)}
            print(f"[{cfg}] virtual {mode_name} hw_only OK seqs={len(m2.sequences)}", flush=True)
            m2.summary()
        except Exception as e:
            info[mode_name] = {"ok": False, "error": str(e)[:500]}
            print(f"[{cfg}] virtual {mode_name} hw_only FAIL {e}", flush=True)
    t0 = time.time(); out = amodel.forward(Xte); dt = time.time() - t0
    print(f"SIM {cfg} out={out.shape} {out.dtype} range {out.min()}..{out.max()} "
          f"{len(Xte)/dt:.0f} inf/s", flush=True)
    acc, bal = report(f"SIM {cfg} test", out, Y["test"])
    info["sim_acc"], info["sim_bal"] = acc, bal
    json.dump(info, open(f"results/akida_native_v24_{cfg}_s{seed}_graft.json", "w"),
              indent=1, default=str)
    print("GRAFT DONE", flush=True)

def silicon(cfg, seed):
    import akida
    fbz = f"results/akida_native_v24_{cfg}_s{seed}.fbz"
    model = akida.Model(fbz); model.summary()
    devs = akida.devices(); print("devices", devs, flush=True)
    assert devs, "no device (live server holding lock?)"
    for mode_name, mode in [("AllNps", akida.MapMode.AllNps), ("Minimal", akida.MapMode.Minimal)]:
        try:
            m2 = akida.Model(fbz); m2.map(devs[0], hw_only=True, mode=mode)
            print(f"SILICON map {mode_name} hw_only OK seqs={len(m2.sequences)}", flush=True)
            m2.summary()
        except Exception as e:
            print(f"SILICON map {mode_name} hw_only FAIL {e}", flush=True)
    model.map(devs[0], hw_only=True)
    Xte = load_mel("test", 11005)
    model.forward(Xte[:1])
    ts = []
    for i in range(50):
        t0 = time.time(); model.forward(Xte[i:i+1]); ts.append(time.time() - t0)
    ts = np.array(ts) * 1000
    print(f"SILICON single-clip ms mean={ts.mean():.2f} median={np.median(ts):.2f} "
          f"p95={np.percentile(ts, 95):.2f}", flush=True)
    t0 = time.time(); out = model.forward(Xte); dt = time.time() - t0
    print(f"SILICON batch out={out.shape} {len(Xte)/dt:.0f} inf/s", flush=True)
    report(f"SILICON {cfg} test", out, Y["test"])
    sim = akida.Model(fbz); out_sim = sim.forward(Xte[:512])
    print(f"silicon==simulator first512: {np.array_equal(out[:512], out_sim)} "
          f"maxdiff={np.abs(out[:512].astype(int)-out_sim.astype(int)).max()}", flush=True)
    a1 = model.forward(Xte[:8]); model.forward(Xte[100:108]); a2 = model.forward(Xte[:8])
    print(f"stateless repeat identical: {np.array_equal(a1, a2)}", flush=True)
    print("SILICON DONE", flush=True)

if __name__ == "__main__":
    phase, cfg, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0
    if phase == "graft": graft(cfg, seed)
    elif phase == "silicon": silicon(cfg, seed)
