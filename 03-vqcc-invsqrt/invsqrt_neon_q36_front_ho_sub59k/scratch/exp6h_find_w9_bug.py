"""2-second script: WHY did W9H_f6 (rms=0.71) get margin=-52B while ref_walsh (rms=0.91) got +75M?!"""
import sys
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(ASTRA))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]

# Build ref_walsh and W9_ideal and W9H_f6
b = [(T >> (11 - k)) & 1 for k in range(12)]
s = [1 - 2 * b[0]] + [2 * b[k] - 1 for k in range(1, 12)]
Q2 = np.zeros(len(T)); Q3 = np.zeros(len(T))
for i in range(12):
    for j in range(i + 1, min(11, 14 - i) + 1): Q2 += (s[i]*s[j])*(3.0*(2.0**(9-(i+j))))
for i in range(12):
    for j in range(i + 1, 12):
        for k in range(j + 1, min(11, 6 - i - j) + 1): Q3 += (s[i]*s[j]*s[k])*(15.0*(2.0**(0-(i+j+k))))
res = ideal_C - (Q2 + Q3); c0 = float(np.mean(res)); lin = np.full(len(T), c0)
for k in range(12): lin += (round(float(np.mean((res - c0) * s[k])) * 2.0) / 2.0) * s[k]
C_raw = np.rint(Q2 + Q3 + lin).astype(np.int64)
C_ref = ((C_raw - (T & 1) + 1) & ~1) + (T & 1)
C_w9id = 2 * np.rint((ideal_C - (T & 1)) / 2.0).astype(np.int64) + (T & 1)

print("Diff between C_ref and C_w9id at key T values:")
for ti in (-2048, -1, 0, 1, 2036, 2047):
    idx = ti + 2048
    print(f"  T={ti:5d}: ideal={ideal_C[idx]:8.2f} C_ref={C_ref[idx]:5d} C_w9id={C_w9id[idx]:5d} diff={C_w9id[idx]-C_ref[idx]:+d}")

# Check C_w9id on ALL 3.13M with fold=P CODE=(0,1,2,3) — check which x has |err| > 2*tol!!
N = 3133452; BS = 65536
CODE = np.array([0, 1, 2, 3], np.int64)
for nm, CC, bias in [("C_ref", C_ref, 0), ("C_w9id", C_w9id, 0), ("C_w9id_b-2", C_w9id, -2), ("C_w9id_cap", np.minimum(C_w9id, 3056), 0)]:
    mask = np.empty(N, np.int64)
    err = np.empty(N, np.int64)
    tol = np.empty(N, np.int64)
    ov_xs = []
    for i in range(0, N, BS):
        x = np.arange(i + 1, min(i + BS, N) + 1, dtype=np.int64)
        k, _, q, dr = num44.M.norm_root(x)
        d = 2 * q + 1
        a, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 0)
        p, _ = a38.div(d, 7, ~a, 8, 18, 2, 0, 3)
        p = p ^ CODE[np.maximum(0, k - 7)]
        u = 2 * p + CC[(p >> 7) + 2048] + bias
        ov = np.flatnonzero((u >= 524288) | (u < -524288))
        if len(ov): ov_xs.extend(x[ov].tolist())
        u = np.clip(u, -524288, 524287)
        y, _ = num44.main(q, u)
        w = observable(y, np.where(x <= 3, 8, k))
        tv, tt = num44.reference(x)
        sl = slice(i, i + len(x))
        mask[sl] = w & ((1 << 33) - 1)
        err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tv).view(np.int64)
        tol[sl] = tt
    err[:3] = 0
    # Check x where |err| / tol is largest BEFORE LP!
    r = np.abs(err) / tol
    top5 = np.argsort(r)[-5:][::-1]
    fitres = solve(mask, err, tol, 33, bound=1e13)
    print(f"{nm:12s}: ov_xs={ov_xs[:5]} max|e|/tol={r[top5[0]]:.3f} at x={[int(i+1) for i in top5]} | LP bad={fitres['fit']['bad']} margin={int(fitres['fit']['margin'])}")
    if fitres['fit']['margin'] <= 0:
        # Print what x caused failure in C_ref's LP weights!!
        pass
