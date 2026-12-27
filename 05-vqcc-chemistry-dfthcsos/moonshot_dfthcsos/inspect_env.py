import os, sys, json, time
import numpy as np
import kickmix as km

print("Python:", sys.version)
print("CPU count:", os.cpu_count())
for mod in ["scipy", "torch", "jax", "numba", "cvxpy", "sklearn", "ortools", "networkx", "cupy"]:
    try:
        m = __import__(mod)
        extra = ""
        if mod == "torch":
            extra = f" cuda={m.cuda.is_available()}"
            if m.cuda.is_available():
                extra += f" dev={m.cuda.get_device_name(0)}"
        if mod == "jax":
            extra = f" devices={m.devices()}"
        print(f"  {mod}: {getattr(m, '__version__', 'ok')}{extra}")
    except Exception as e:
        print(f"  {mod}: NONE ({type(e).__name__})")

print("\nkickmix dir:", [x for x in dir(km) if not x.startswith("_")])
print("CircuitBuilder dir:", [x for x in dir(km.CircuitBuilder) if not x.startswith("_")])
print("Circuit dir:", [x for x in dir(km.Circuit) if not x.startswith("_")])
print("Simulator dir:", [x for x in dir(km.Simulator) if not x.startswith("_")])

sample_dir = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/sample_submission/dfthcsos"
d = np.load(f"{sample_dir}/submission.npz", allow_pickle=False)
print("\nsubmission.npz keys:")
for k in d.files:
    arr = d[k]
    print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min() if arr.size else None}, max={arr.max() if arr.size else None}")

fs = np.load("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/FeMoCo76o113e.fixed_shifts.npz", allow_pickle=False)
print("\nfixed_shifts keys:")
for k in fs.files:
    arr = fs[k]
    print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min()}, max={arr.max()}")

from dfthcsos.verify import verify
t0 = time.time()
res = verify(sample_dir)
dt = time.time() - t0
print(f"\nOfficial verify(sample_submission) in {dt:.2f}s:")
print(json.dumps(res, indent=2))
