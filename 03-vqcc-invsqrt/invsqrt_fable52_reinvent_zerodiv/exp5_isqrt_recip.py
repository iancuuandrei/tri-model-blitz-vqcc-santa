"""Paradigm 3: full-precision in-place integer square root + ONE reciprocal.

n22 = x * 4^E in [2^20, 2^22).  s = isqrt(n22 * 4^(P-11)) is the P-bit root, then
1/sqrt(x) = 2^-e * 2^P/(2s+1) (midpoint of the root cell), taken to Br bits by one division.
Accuracy is exact integer arithmetic on all 3,133,452 inputs.  Cost: non-restoring in-place
root (row i adds i+2 bits) and non-restoring division by the (P+1)-bit odd divisor.
"""
import json, math
import numpy as np
import common

xs = common.all_x()
L, f = common.normalise(xs)
tgt, tol = common.reference()
e = L >> 1
NEED = 0.10 * float(tol[-1])
NORM, END = common.NORM_CREDIT, common.END_CREDIT


def isqrt64(rad):
    """Exact floor square root of an int64 array (values < 2^62)."""
    r = np.floor(np.sqrt(rad.astype(np.float64))).astype(np.int64)
    for _ in range(3):
        r -= (r * r > rad)
        r += ((r + 1) * (r + 1) <= rad)
    return r


out = {}
print(" P  Br  status   ratio   root_fwd div_fwd   T_roundtrip  Q(full bank)  score     Q(3-wire bank) score(T x1.25)")
for P in range(11, 29):
    accs = {Br: common.MarginAcc(tgt, tol) for Br in (25, 26)}
    for a0 in range(0, len(xs), common.CHUNK):
        ec = e[a0:a0 + common.CHUNK].astype(np.int64)
        n22 = xs[a0:a0 + common.CHUNK].astype(np.int64) << (2 * (10 - ec))
        sroot = isqrt64(n22 << (2 * (P - 11)))
        for Br in (25, 26):
            Rw = (((1 << (P + Br)) + sroot) // (2 * sroot + 1)).astype(np.uint64)
            accs[Br].add(Rw << (64 - Br - ec).astype(np.uint64), a0)
    rec = None
    for Br in (25, 26):
        m, wx, ratio = accs[Br].result()
        root_fwd = sum(i + 2 for i in range(1, P + 1))
        div_fwd = (Br + 1) * (P + 2)
        T = NORM + END + 2 * (root_fwd + div_fwd)
        Qfull = 4 + (2 * P + 2) + (Br + 1 + P + 2) + (P + 1)
        Q3 = 4 + (2 * P + 2) + (Br + 1 + P + 2) + 3
        ok = m >= NEED
        crot = common.rot_toffoli_eq(10 + Br - 3, m, 1) if m > 0 else float("inf")
        cur = dict(P=P, Br=Br, status="PASS" if ok else "FAIL", margin=m, ratio=ratio,
                   root_fwd=root_fwd, div_fwd=div_fwd, T=T, Q_full=Qfull, Q_3bank=Q3,
                   score_full=Qfull * (T + crot), score_3bank=Q3 * (1.25 * T + crot))
        if rec is None or (ok and rec["status"] == "FAIL") or (ok and cur["score_full"] < rec["score_full"]):
            rec = cur
    out[f"P{P}"] = rec
    print(f"{P:2d}  {rec['Br']}  {rec['status']}  {rec['ratio']:9.3f}  {rec['root_fwd']:6d} {rec['div_fwd']:6d}  "
          f"{rec['T']:10.1f}  {rec['Q_full']:6d}  {rec['score_full']:12.0f}  {rec['Q_3bank']:6d}  {rec['score_3bank']:12.0f}")
json.dump(out, open("exp5_isqrt_recip.json", "w"), indent=1, default=float)
