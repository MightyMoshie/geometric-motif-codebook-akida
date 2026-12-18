"""Graft v2: reuse quantized front layers from keywordcnn_qat.keras verbatim,
append native head after dequantizer, quantize/convert/simulator/silicon."""
import os, sys, json, time
os.environ.setdefault("CNN2SNN_TARGET_AKIDA_VERSION", "v1")
import numpy as np
from akida_native_graft import parse_cfg, fq_weight, load_mel, report, Y, K

def build(cfg, seed, scale_mode="alpha"):
    import tf_keras as keras
    import quantizeml  # noqa
    C = parse_cfg(cfg)
    W = np.load(f"results/akida_native_v24_{cfg}_s{seed}_weights.npz")
    qm = keras.models.load_model("results/keywordcnn_qat.keras")
    deq = [l for l in qm.layers if l.name == "re_lu_1/dequantizer"][0]
    x = deq.output
    # scale calibration f vs u=codes/15
    fm = keras.Model(qm.input, deq.output)
    Xcal = load_mel("train", 512)
    f = fm.predict(Xcal.astype(np.float32) / 255.0, batch_size=256, verbose=0)
    u = np.asarray(np.load("results/akida_sim_feats_train.npy", mmap_mode="r")[:512],
                   dtype=np.float32) / 15.0
    alpha = float((f * u).sum() / max((u * u).sum(), 1e-9))
    alpha_c = np.array([float((f[..., c] * u[..., c]).sum() /
                              max((u[..., c] * u[..., c]).sum(), 1e-9)) for c in range(64)])
    print(f"FRONT alpha={alpha:.4f} corr={np.corrcoef(f.ravel(), u.ravel())[0,1]:.4f} "
          f"alpha_c {alpha_c.min():.3f}..{alpha_c.max():.3f} median {np.median(alpha_c):.3f}", flush=True)
    x = keras.layers.Conv2D(C["enc_w"], C["enc_k"], strides=C["enc_s"], padding="same", name="head_encode")(x)
    x = keras.layers.ReLU(max_value=3.0, name="head_encode_relu")(x)
    if C["two"]:
        x = keras.layers.Conv2D(C["enc_w"], 3, strides=2, padding="same", name="head_encode2")(x)
        x = keras.layers.ReLU(max_value=3.0, name="head_encode2_relu")(x)
    x = keras.layers.Conv2D(128, C["to_k"], strides=C["to_s"], padding="same", name="head_to_code")(x)
    x = keras.layers.ReLU(max_value=0.5, name="head_to_code_relu")(x)
    nout = K + 128 if C["ident"] else K
    x = keras.layers.Conv2D(nout, 1, padding="same", name="head_scoring")(x)
    x = keras.layers.ReLU(max_value=1.0, name="head_scoring_relu")(x)
    feat_shape = x.shape[1:]
    x = keras.layers.Flatten(name="head_flatten")(x)
    out = keras.layers.Dense(12, name="head_readout")(x)
    model = keras.Model(qm.input, out)
    # head conv layers are last convs
    cl = [l for l in model.layers if isinstance(l, keras.layers.Conv2D)]
    head_cl = cl[2:]
    enc_bias = W["encode.bias"].copy()
    if scale_mode == "affine":
        cal = np.load("results/akida_host_calibration.npz")
        scale_c, offset_c = cal["scale"], cal["offset"]
        denom = 15.0 * np.clip(scale_c, 1e-4, None)
        ew = W["encode.weight"].transpose(2, 3, 1, 0) / denom[None, None, :, None]
        enc_bias = enc_bias - np.einsum('oihw,i->o', W["encode.weight"],
                                        offset_c / denom)
        print(f"AFFINE scale {scale_c.min():.4f}..{scale_c.max():.4f} "
              f"offset {offset_c.min():.4f}..{offset_c.max():.4f}", flush=True)
    elif scale_mode == "alpha":
        ew = W["encode.weight"].transpose(2, 3, 1, 0) / alpha
    elif scale_mode == "alpha_c":
        ac = np.clip(alpha_c, 0.2, 5.0)
        ew = W["encode.weight"].transpose(2, 3, 1, 0) / ac[None, None, :, None]
    else:
        ew = W["encode.weight"].transpose(2, 3, 1, 0)
    head_cl[0].set_weights([ew.astype(np.float32), enc_bias])
    idx = 1
    if C["two"]:
        head_cl[idx].set_weights([W["encode2.weight"].transpose(2, 3, 1, 0).astype(np.float32),
                                  W["encode2.bias"]]); idx += 1
    head_cl[idx].set_weights([W["to_code.weight"].transpose(2, 3, 1, 0).astype(np.float32),
                              W["to_code.bias"]]); idx += 1
    codes_q = fq_weight(W["codes"])
    sk = np.zeros((1, 1, 128, nout), np.float32)
    sk[0, 0, :64, :K] = (C["ss"] * 2 * codes_q).T
    sk[0, 0, 64:, :K] = (-C["ss"] * 2 * codes_q).T
    sb = np.zeros(nout, np.float32); sb[:K] = C["ss"] * (-(codes_q**2).sum(1) - C["tau"])
    if C["ident"]:
        sk[0, 0, :, K:] = np.eye(128)
    head_cl[idx].set_weights([sk, sb])
    H, Wd = int(feat_shape[0]), int(feat_shape[1])
    print(f"feat H={H} W={Wd} C={nout}", flush=True)
    dense = [l for l in model.layers if isinstance(l, keras.layers.Dense)][-1]
    if C["tied"]:
        tw = W["tied_w"]
        rw = np.zeros((H * Wd * nout, 12), np.float32)
        for i in range(H):
            for j in range(Wd):
                b = min(3, j * 4 // Wd)
                blk = rw[(i * Wd + j) * nout:(i * Wd + j + 1) * nout]
                blk[:K] = tw[:, 256:].T / (H * Wd) if C["ident"] else tw.T / (H * Wd)
                if C["ident"]:
                    seg_w = tw[:, b:256:4]
                    blk[K:K+64] = seg_w.T / H; blk[K+64:] = -seg_w.T / H
        dense.set_weights([rw, W["readout_bias"]])
    else:
        dense.set_weights([W["readout.weight"].T.astype(np.float32), W["readout.bias"]])
    return model

def graft(cfg, seed, scale_mode="alpha"):
    import akida
    from quantizeml.models import quantize, QuantizationParams
    from cnn2snn import convert
    model = build(cfg, seed, scale_mode)
    Xte = load_mel("test", 11005)
    pred = model.predict(Xte.astype(np.float32) / 255.0, batch_size=128, verbose=0)
    report(f"KERAS {cfg} scale={scale_mode} test", pred, Y["test"])
    Xcal = load_mel("train", 1024)
    qmodel = quantize(model, qparams=QuantizationParams(
        input_weight_bits=8, weight_bits=4, activation_bits=4),
        samples=Xcal.astype(np.float32) / 255.0, num_samples=1024)
    pred = qmodel.predict(Xte.astype(np.float32) / 255.0, batch_size=128, verbose=0)
    report(f"QUANTIZED-KERAS {cfg} test", np.asarray(pred, dtype=np.float32), Y["test"])
    amodel = convert(qmodel); amodel.summary()
    fbz = f"results/akida_native_v24_{cfg}_s{seed}.fbz"
    amodel.save(fbz)
    info = {"fbz": fbz, "sequences": len(amodel.sequences), "scale_mode": scale_mode}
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
    print("GRAFT2 DONE", flush=True)

if __name__ == "__main__":
    graft(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0,
          sys.argv[3] if len(sys.argv) > 3 else "alpha")
