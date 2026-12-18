"""Silicon verify surgery fbz: hw_only map, latency, sim identity, stateless."""
import os, json, time
os.environ.setdefault("CNN2SNN_TARGET_AKIDA_VERSION", "v1")
import numpy as np
import akida
from akida_native_graft import load_mel, report, Y

FBZ = "results/akida_surgery_k256_readout_s0.fbz"
X = load_mel("test", 11005)
sim = akida.Model(FBZ)
sim_out = sim.forward(X)
sim_acc, sim_bal = report("SIM test", sim_out, Y["test"])
devices = akida.devices()
print("devices", devices, flush=True)
assert devices
hw = akida.Model(FBZ)
hw.map(devices[0], hw_only=True)
hw.summary()
print("external_memory", hw.external_memory_size, flush=True)
for i in range(5):
    hw.forward(X[i:i + 1])
lat = []
for i in range(100):
    t0 = time.perf_counter(); hw.forward(X[i:i + 1])
    lat.append((time.perf_counter() - t0) * 1000)
lat = np.array(lat)
print(f"SILICON single mean={lat.mean():.2f}ms median={np.median(lat):.2f} "
      f"p95={np.percentile(lat, 95):.2f}", flush=True)
t0 = time.time(); hw_out = hw.forward(X); dt = time.time() - t0
print(f"SILICON batch {len(X)/dt:.0f} inf/s", flush=True)
hw_acc, hw_bal = report("SILICON test", hw_out, Y["test"])
ident = bool(np.array_equal(np.asarray(hw_out), np.asarray(sim_out)))
print("silicon==simulator bit-identical:", ident, flush=True)
a = hw.forward(X[:8]); b = hw.forward(X[:8])
stateless = bool(np.array_equal(a, b))
print("stateless repeat identical:", stateless, flush=True)
json.dump({"fbz": FBZ, "sim_acc": sim_acc, "sim_bal": sim_bal,
           "hw_acc": hw_acc, "hw_bal": hw_bal, "identical": ident,
           "stateless": stateless, "single_ms_mean": float(lat.mean()),
           "single_ms_median": float(np.median(lat)),
           "single_ms_p95": float(np.percentile(lat, 95)),
           "batch_inf_s": len(X) / dt,
           "external_memory": int(hw.external_memory_size)},
          open("results/akida_surgery_k256_readout_s0_silicon.json", "w"), indent=1)
print("SILICON DONE", flush=True)
