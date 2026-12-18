"""Post-hoc common-scale int4 quantization of surgery readout; scale chosen
on val, test reported once per scale. Also fake-quant retrain hook via
akida_surgery_readout fq mode if post-hoc fails."""
import numpy as np
from akida_surgery_readout import load, report, Y

w = np.load("results/surgery_readout_uw0.5_wd0.001.npz")["w"]  # (12,24960) on x/15
print("w absmax", np.abs(w).max(), "mean abs", np.abs(w).mean())
Xva, Xte = load("val"), load("test")  # raw 0..15
best = None
for scale in [0.04, 0.02, 0.01, 0.0075, 0.005, 0.003, 0.002, 0.001]:
    wq = np.clip(np.round(w / scale), -7, 7)
    print(f"scale {scale} nonzero frac {(wq != 0).mean():.3f} sat {(np.abs(wq) == 7).mean():.4f}")
    acc, bal = report(f"  val int4 s={scale}", Xva @ wq.T, Y["val"])
    if best is None or acc + bal > best[0]:
        best = (acc + bal, scale)
print("best val scale", best)
scale = best[1]
wq = np.clip(np.round(w / scale), -7, 7).astype(np.int8)
report("TEST int4 best-scale", Xte @ wq.T, Y["test"])
np.savez("results/surgery_readout_int4.npz", wq=wq, scale=scale)
# also per-row scale diagnostic (not chip-valid without dequant)
scales = np.abs(w).max(1, keepdims=True) / 7
wq2 = np.clip(np.round(w / scales), -7, 7)
report("TEST int4 per-row dequant (diag)", (Xte @ wq2.T) * scales.T, Y["test"])
