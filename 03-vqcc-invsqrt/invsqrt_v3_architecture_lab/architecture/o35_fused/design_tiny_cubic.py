# SPDX-License-Identifier: Apache-2.0
"""Test flat (branchless, zero-mux!) low-AND cubics (flat_4and..flat_8and, both general and
power-of-2-friendly / auto-capped <= 60!) on BOTH p0_base and j6_1 (L=6 and L=7)!
Also measure exact column-bit counts when fused into FIVE's free empty slots!"""
import os, sys, json, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
CURVE = HERE.parent / "o35_curve"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))

from screen_v2 import z_bits
from explore_sweet_spots import folded_square_partial_h

def fit_flat_cubics():
    """Fit MILP-optimal flat cubics (auto-capped <= 60 on legal T <= 8128, ZERO cap circuit needed!)
    and check their exact bit-weights!"""
    t_grid = np.arange(-8192, 8192, dtype=np.int64)
    tf = (2.0 * t_grid + 1.0) * (2.0 ** (6 - 27))
    leg = (t_grid >= -8129) & (t_grid <= 8128)
    leg_pos = (t_grid >= 0) & (t_grid <= 8128)
    u = np.abs(tf)
    c3_mag = (1 << 27) * (u ** 3)
    c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))

    Zg = z_bits(t_grid, 14)
    z1 = Zg[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]

    p12 = m1 & m2; p13 = m1 & m3; p14 = m1 & m4; p15 = m1 & m5; p16 = m1 & m6
    p23 = m2 & m3; p24 = m2 & m4
    p123 = p12 & m3; p124 = p12 & m4; p125 = p12 & m5; p134 = p13 & m4

    def solve_one(X, y, cap=60, lb_w=-8, ub_w=40, nonneg_prods=False, n_lin=7):
        keys = [tuple(row.tolist()) for row in X.astype(np.int64)]
        buckets = {}
        for k, val in zip(keys, y):
            if k not in buckets: buckets[k] = [val, val]
            else:
                if val < buckets[k][0]: buckets[k][0] = val
                if val > buckets[k][1]: buckets[k][1] = val
        Xu = np.array(list(buckets.keys()), dtype=np.float64)
        ylo = np.array([v[0] for v in buckets.values()], dtype=np.float64)
        yhi = np.array([v[1] for v in buckets.values()], dtype=np.float64)
        mm, nf = Xu.shape
        c = np.zeros(nf + 1); c[-1] = 1.0
        rows_A = [np.column_stack([Xu, -np.ones(mm)]), np.column_stack([-Xu, -np.ones(mm)])]
        rows_ub = [ylo, -yhi]
        if cap is not None:
            rows_A.append(np.column_stack([Xu, np.zeros(mm)]))
            rows_ub.append(np.full(mm, float(cap)))
        A = np.vstack(rows_A); ub = np.concatenate(rows_ub); lb = np.full(len(ub), -np.inf)
        integ = np.ones(nf + 1); integ[-1] = 0
        lo_b = np.full(nf, float(lb_w))
        if nonneg_prods:
            lo_b[n_lin:] = 0.0
        bounds = Bounds(np.r_[lo_b, 0.0], np.r_[np.full(nf, float(ub_w)), np.inf])
        res = milp(c, integrality=integ, bounds=bounds, constraints=LinearConstraint(A, lb, ub),
                   options=dict(time_limit=10.0))
        assert res.success, res.message
        return np.rint(res.x[:-1]).astype(np.int64), float(res.x[-1])

    configs = [
        ("flat4_nocap60",  [m1,m2,m3,m4,m5,m6], [p12,p13,p14,p23],             ["p12","p13","p14","p23"], 60),
        ("flat5_nocap60",  [m1,m2,m3,m4,m5,m6], [p12,p13,p14,p15,p23],         ["p12","p13","p14","p15","p23"], 60),
        ("flat6_nocap60",  [m1,m2,m3,m4,m5,m6], [p12,p13,p14,p15,p23,p123],    ["p12","p13","p14","p15","p23","p123"], 60),
        ("flat6b_nocap60", [m1,m2,m3,m4,m5,m6], [p12,p13,p14,p23,p123,p124],   ["p12","p13","p14","p23","p123","p124"], 60),
        ("flat7_nocap60",  [m1,m2,m3,m4,m5,m6], [p12,p13,p14,p15,p23,p123,p124],["p12","p13","p14","p15","p23","p123","p124"], 60),
        ("flat8_nocap60",  [m1,m2,m3,m4,m5,m6], [p12,p13,p14,p15,p16,p23,p123,p124],["p12","p13","p14","p15","p16","p23","p123","p124"], 60),
        ("flat7_m7_nc60",  [m1,m2,m3,m4,m5,m6,m7], [p12,p13,p14,p15,p23,p123,p124],["p12","p13","p14","p15","p23","p123","p124"], 60),
        # Also test PURE POWER-OF-2 / TINY-POPCOUNT flat cubics (even fewer column bits!!):
        ("flat5_nonneg",   [m1,m2,m3,m4,m5,m6], [p12,p13,p14,p15,p23],         ["p12","p13","p14","p15","p23"], 60),
    ]

    out = {}
    for nm, lins, prods, pnames, cap in configs:
        X = np.column_stack([np.ones(len(t_grid), dtype=np.int64)] + lins + prods)
        w, e = solve_one(X[leg_pos], c3_mag[leg_pos], cap=cap, nonneg_prods=("nonneg" in nm), n_lin=1+len(lins))
        mag = X @ w
        val = sgn * mag
        err = val[leg] - c34_ex[leg]
        # Count NAF (signed-digit) bits of weights w[1:]:
        def naf_cnt(v):
            v = abs(int(v)); c = 0
            while v:
                if v & 1:
                    d = 2 - (v & 3)
                    v -= d; c += 1
                v >>= 1
            return c
        tot_bits = sum(naf_cnt(x) for x in w[1:])
        print(f"  {nm:16s} | max={int(val[leg].max()):2d} | e={e:.2f} | err=[{err.min():+5.2f},{err.max():+5.2f}] span={np.ptp(err):4.2f} std={err.std():.3f} | naf_bits={tot_bits:2d}")
        print(f"     lin={w[:1+len(lins)].tolist()}  prods={list(zip(pnames, w[1+len(lins):].tolist()))}")
        out[nm] = dict(w=w.tolist(), lins=len(lins), pnames=pnames, val=val.tolist())

    # Save coefficients (NOT full arrays) to JSON so a clean LP process can test them without HiGHS conflict!
    meta = {k: {kk: vv for kk, vv in v.items() if kk != "val"} for k, v in out.items()}
    (HERE / "_flat_cubics_tmp.json").write_text(json.dumps(meta, indent=2) + "\n")

if __name__ == "__main__":
    fit_flat_cubics()
