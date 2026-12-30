"""Read-only quantum phase physics probe on key13 END routing & margins."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import numpy as np

KEY13 = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13"
sys.path.insert(0, KEY13)

from angles import fit
from oracle import words
from numeric import reference
from exception import offset
from router import observable

cfg = fit()
margin0 = cfg["margin"]
print(f"key13 baseline: margin={margin0}, charge={cfg['charge']:.6f}, worst_x={cfg['worst_x']}")
print("\n--- Angle deltas (ticks, 2^-64 turns) ---")
for j in range(33):
    print(f"  j={j:2d}: weight=2^{28+j:2d} ({1<<(28+j):20d})  delta={cfg['delta'][j]:15d}")

# Exact check on ALL x = 1..4095 (covers ALL of k=5,6,7,8,9!)
x = np.arange(1, 4096, dtype=np.int64)
k, q, p, u, y, _ = words(x, "root")
w0 = observable(y, k)
target, tol = reference(x)
angles = np.array(cfg["angles"], dtype=np.uint64)

def eval_err(w):
    ph = np.zeros(len(x), dtype=np.uint64)
    for i in range(36):
        bit = ((w >> i) & 1).astype(np.uint64)
        if i < 33:
            ph += angles[i] * bit
        else:
            ph += np.uint64(1 << (28 + i)) * bit
    ph += offset(x).astype(np.uint64) << 61
    err = (ph - target).view(np.int64)
    return err, tol - np.abs(err)

err0, sl0 = eval_err(w0)
print("\n--- Per-k minimum baseline slack (x in 1..4095) ---")
for kv in range(4, 10):
    m = (k == kv)
    if np.any(m):
        print(f"  k={kv}: count={int(m.sum()):4d}  min_tol={int(tol[m].min()):14d}  min_slack={int(sl0[m].min()):14d}  (vs global {margin0})")

print("\n--- Which (k, j) can be arbitrarily flipped without reducing global margin? ---")
for kv in range(5, 10):
    m = (k == kv)
    safe_js = []
    for j in range(33):
        w_flip = w0 ^ (np.int64(1) << j)
        _, sl_f = eval_err(w_flip)
        if int(sl_f[m].min()) >= margin0:
            safe_js.append(j)
    print(f"  k={kv} (count={int(m.sum()):4d}): arbitrary-flip-safe j = {safe_js}")

# Specifically test j=8 at k=9: replace alt=(y>>23)&1 with d[0]=(y>>3)&1
m9 = (k == 9)
w_j8 = np.where(m9, (w0 & ~(np.int64(1) << 8)) | (((y >> 3) & 1) << 8), w0)
err_j8, sl_j8 = eval_err(w_j8)
print("\n--- Detailed test: j=8 at k=9 changed to d[0]=(y>>3)&1 ---")
for i in np.flatnonzero(m9):
    b_old = int((w0[i] >> 8) & 1)
    b_new = int((w_j8[i] >> 8) & 1)
    print(f"  x={x[i]:2d}: old={b_old} new={b_new} err0={err0[i]:14d} err1={err_j8[i]:14d} tol={tol[i]:14d} sl1={sl_j8[i]:14d}")
print(f"  Min slack on k=9: {int(sl_j8[m9].min())} (margin0={margin0}, ratio={sl_j8[m9].min()/margin0:.1f}x)")

# Check j=4 at h=1 (k=5..9): what if j=4 uses M_3 instead of M_1 on k=5..9?
# In r=0, d[g] = (y >> (4*g + (-k)%4)) & 1.
# M_3 = d[3] if l=0 else d[2]; M_1 = d[1] if l=0 else d[0]
def d_r0(g):
    return (y >> (4 * g + ((-k) & 3))) & 1
l_r0 = ((k + 3) >> 2) & 1
h_r0 = ((k + 3) >> 2) >> 1
M3 = np.where(l_r0 == 0, d_r0(3), d_r0(2))
w_j4 = np.where(h_r0 == 1, (w0 & ~(np.int64(1) << 4)) | (M3 << 4), w0)
_, sl_j4 = eval_err(w_j4)
print(f"\n--- Detailed test: j=4 at h_r0=1 (k=5..9) changed to M_3 ---")
print(f"  Min slack on k=5..9: {int(sl_j4[h_r0 == 1].min())} (margin0={margin0})")

# Check ALL k=9 (x=4..15) observable bits and y bits!
print("\n--- k=9 (x=4..15) y values and observable bits ---")
for i in np.flatnonzero(m9):
    print(f"  x={x[i]:2d}: q={q[i]:3d} y={y[i]:026b} err0={err0[i]:14d} tol={tol[i]:14d}")
