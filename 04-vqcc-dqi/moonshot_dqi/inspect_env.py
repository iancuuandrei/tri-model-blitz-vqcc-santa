import os
import sys
import numpy as np
import kickmix as km
from dqi.verify_submission_dqi import (
    optimal_dqi_weights,
    repetition_overhead,
    clopper_pearson_upper_bound,
)

print("=== dqi_arena ===")
arena = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/dqi_arena"
if os.path.exists(arena):
    for root, dirs, files in os.walk(arena):
        depth = root[len(arena):].count(os.sep)
        if depth <= 2:
            print(" ", root, "->", sorted(dirs), sorted(files))

print("\n=== kickmix attrs ===")
print([x for x in dir(km) if not x.startswith("__")])

f = km.GF2Field(12)
print("\n=== GF2Field(12) ===")
print("attrs:", [x for x in dir(f) if not x.startswith("__")])
print("degree:", f.degree, "primitive:", f.primitive_element)
for attr in ["modulus", "polynomial", "poly", "irreducible", "generator", "mask"]:
    if hasattr(f, attr):
        print(f"  {attr}:", getattr(f, attr))
# Determine modulus directly by multiplying x^11 * x = 2^11 * 2
prod = f.mul(1 << 11, 2)
print(f"mul(x^11, x) = {prod} = {bin(prod)} -> modulus = {hex((1 << 12) | prod)}")

w = optimal_dqi_weights(4095, 35, 12, 2016)
p = w ** 2
print("\n=== DQI weight distribution (m=4095, l=35, b=12, r=2016) ===")
mean_k = float(np.arange(len(p)) @ p)
std_k = float(np.sqrt(((np.arange(len(p)) - mean_k) ** 2) @ p))
print(f"mean k = {mean_k:.6f}, std k = {std_k:.6f}")
for k in range(len(p)):
    print(f"  k={k:2d}: p={p[k]:.8f}, cum_le={p[:k+1].sum():.8f}, cum_ge={p[k:].sum():.8f}")

print("\n=== Clopper-Pearson & R(eps_plus) for N=102400, log2_delta=-128 ===")
for errs in [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 3000, 4000]:
    ep = clopper_pearson_upper_bound(errs, 102400, -128.0)
    if ep < 1 / 16:
        print(f"  errs={errs:4d} ({errs/102400:.6f}): eps_plus={ep:.6f}, R={repetition_overhead(ep):.6f}")
    else:
        print(f"  errs={errs:4d} ({errs/102400:.6f}): eps_plus={ep:.6f} >= 1/16 (FAIL)")

c = km.Circuit()
print("\n=== Circuit methods ===")
print([x for x in dir(c) if not x.startswith("__")])

s = km.Simulator(batch_size=1)
print("\n=== Simulator methods ===")
print([x for x in dir(s) if not x.startswith("__")])

# Check op types
for name in ["Op", "Operation", "Gate", "OperationStatistics"]:
    if hasattr(km, name):
        print(f"\n=== km.{name} ===")
        print([x for x in dir(getattr(km, name)) if not x.startswith("__")])

# Check docs for key Circuit methods
for mname in ["do", "add_register", "operation_statistics", "reaction_depth", "inverted", "append"]:
    if hasattr(km.Circuit, mname):
        doc = getattr(km.Circuit, mname).__doc__
        if doc:
            print(f"\n--- Circuit.{mname} ---\n{doc[:800]}")
