"""Apply surgery readout to fbz: hand-set FC integer weights in channel-major
(c,w,h) input ordering, uniform threshold/act_step. Verify simulator."""
import os, json
os.environ.setdefault("CNN2SNN_TARGET_AKIDA_VERSION", "v1")
import numpy as np
import akida
from akida_native_graft import load_mel, report, Y

SRC = "results/akida_native_v24_c1_toS1_uw2_wd4_drop01_floatfeats_tfpad_free_s0.fbz"
DST = "results/akida_surgery_k256_readout_s0.fbz"
wq = np.load("results/surgery_readout_int4.npz")["wq"]  # (12, 5*13*384) h,w,c
W = wq.reshape(12, 5, 13, 384).transpose(3, 2, 1, 0).reshape(24960, 12)  # c,w,h
m = akida.Model(SRC)
l = m.get_layer("head_readout")
l.set_variable("weights", W.reshape(1, 1, 24960, 12).astype(np.int8))
l.set_variable("threshold", np.zeros(12, np.int32))
l.set_variable("act_step", np.ones(12, np.float32))
m.save(DST)
print("saved", DST)
for split, n in [("val", 9981), ("test", 11005)]:
    X = load_mel(split, n)
    out = akida.Model(DST).forward(X)
    acc, bal = report(f"SIM surgery {split}", out, Y[split])
    if split == "test":
        json.dump({"fbz": DST, "sim_acc": acc, "sim_bal": bal},
                  open("results/akida_surgery_k256_readout_s0_sim.json", "w"), indent=1)
print("SURGERY SIM DONE")
