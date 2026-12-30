# SPDX-License-Identifier: Apache-2.0
"""5-second pinpoint diagnosis:
  1. Why did L=8 exact_cap5 / walsh6_0and / L=9 fail while L=8 walsh6_even got +164.5M?!
  2. Why did F2=0 (wr=0) get -23B? Which exact x failed?!
  3. Can F1=4 + L=8 get >100M by tuning cubic (exact / 0-AND / 1-AND) + shift + F1=4 rounding?
  4. Check free_bias (choosing optimal 33-bit mask) vs fixed skip mask!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
COUNCIL = ARCH / "council58"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

import imodel
from numeric import main as m7_main
from router import observable
from diagnose_m7 import div1_check, norm_root_m7, phase_cost, N_FULL
from screen_breakthroughs import build_h_custom
from diagnose_m7_v2 import div2_f2_0


def relaxed_lp_diag(q, k, u_even, ref_t, tol, x_arr, free_bias=False):
    y0, _ = m7_main(q, u_even)
    y1, _ = m7_main(q, u_even | 1)
    w0 = observable(y0, k); w1 = observable(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) - ref_t).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref_t).view(np.int64)
    bits = np.arange(33, dtype=np.int64)
    S = float(1 << 28)

    if free_bias:
        nvar = 34
        sign = np.zeros(33, np.int64)
        const = 0.0
    else:
        mask = 8589934562
        nvar = 33
        sign = (mask >> bits) & 1
        const = float(((1 << 33) - mask) << 28)

    d = np.zeros(nvar, dtype=np.int64)
    bias = int(const) if not free_bias else 0

    def app(w, dv):
        out = np.zeros(len(w), np.int64)
        for j in range(33):
            if dv[j]: out += ((w >> j) & 1) * dv[j]
        if free_bias:
            out += dv[33]
        return out

    v0 = e0 + app(w0, d) + bias
    v1 = e1 + app(w1, d) + bias
    y_lo = v1 < v0; y_hi = v1 > v0
    ui = np.minimum(tol - np.where(y_lo, v1, v0), tol + np.where(y_hi, v1, v0))
    use = min(len(tol) - 1, 600)
    ix = np.argpartition(ui, use)[:use]
    for _ in range(18):
        wa = np.r_[np.where(y_lo[ix], w1[ix], w0[ix]), np.where(y_hi[ix], w1[ix], w0[ix])]
        A = (((wa[:, None] >> bits) & 1) - sign).astype(np.float64)
        if free_bias:
            A = np.column_stack([A, np.ones(len(A))])
        A[len(ix):] *= -1.0
        a_ub = np.column_stack([A, np.ones(len(A))])
        b_ub = np.r_[
            (tol[ix] - np.where(y_lo[ix], e1[ix], e0[ix]) - const) / S,
            (tol[ix] + np.where(y_hi[ix], e1[ix], e0[ix]) + const) / S,
        ]
        res = linprog([0.0] * nvar + [-1.0], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        if not res.success:
            return -10**18, None, None
        z = res.x * S
        d = np.rint(z[:-1]).astype(np.int64)
        bias = int(((1 << 33) - 8589934562) << 28) - int(d @ sign) if not free_bias else 0
        v0 = e0 + app(w0, d) + bias
        v1 = e1 + app(w1, d) + bias
        y_lo = v1 < v0; y_hi = v1 > v0
        ui = np.minimum(tol - np.where(y_lo, v1, v0), tol + np.where(y_hi, v1, v0))
        if ui.min() >= z[-1] - 5000:
            break
        ix = np.union1d(ix, np.argpartition(ui, use)[:use])
    best = np.maximum(tol - np.abs(v0), tol - np.abs(v1))
    ord_i = np.argsort(best)[:5]
    worst = [(int(x_arr[i]), int(k[i]), int(q[i]), int(u_even[i]), int(best[i])) for i in ord_i]
    return int(best.min()), (d, bias), worst


def main():
    base_ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    rng = np.random.default_rng(2026)
    x_s = np.unique(np.r_[
        np.arange(1, 2049, dtype=np.int64),
        rng.integers(1, N_FULL + 1, 30000, dtype=np.int64),
    ])
    ref_s = base_ref["ref"][x_s - 1].astype(np.uint64)
    tol_s = base_ref["tol"][x_s - 1].astype(np.int64)
    k_s, q_s, dr_s = norm_root_m7(x_s)

    s_b, _ = imodel.div1(q_s, dr_s)
    D_b = imodel.div2_dividend(s_b, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
    _, P_b = imodel.quotient(imodel.div2(q_s, D_b)[0])

    s_f4, _, _ = div1_check(q_s, dr_s, F1=4, j6_cin="s6", j7_rule="mux_s6", mux_stop=15)
    D_f4 = imodel.div2_dividend(s_f4, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
    _, P_f4 = imodel.quotient(imodel.div2(q_s, D_f4)[0])

    print("=== 1. DIAGNOSE F2=0 (j10=z10, j11=mux_1, j12=mux_1, wr=0!) ===")
    _, P_f2, wr2 = div2_f2_0(q_s, D_b, j10="z10", j11="mux_1", j12_rule="mux_1", mux_stop=17, j18_mode="exact_free")
    dp = P_f2 - P_b
    print(f"  F2=0 vs P_b: wr={wr2}, dP_all=[{dp.min()},{dp.max()}], dP_x>=4=[{dp[x_s>=4].min()},{dp[x_s>=4].max()}], dP_x<=15={dp[:15].tolist()}")
    h = build_h_custom(L=7, depth=13, cubic="walsh6_0and", shift=-3)
    u = (2 * P_f2 + h[(P_f2 >> 7) + 2048]) & ~1
    m_all, _, w_all = relaxed_lp_diag(q_s, k_s, u, ref_s, tol_s, x_s, free_bias=False)
    m_free, _, w_free = relaxed_lp_diag(q_s, k_s, u, ref_s, tol_s, x_s, free_bias=True)
    print(f"  F2=0 fixed_mask: M={m_all:13,d} worst={w_all[:3]}")
    print(f"  F2=0 free_bias : M={m_free:13,d} worst={w_free[:3]}")
    # Check x>=4 only AND x>=16 only!
    for cut in (4, 16, 64, 256):
        mk = x_s >= cut
        mc, _, wc = relaxed_lp_diag(q_s[mk], k_s[mk], u[mk], ref_s[mk], tol_s[mk], x_s[mk], free_bias=False)
        print(f"  F2=0 (x>={cut:3d})  : M={mc:13,d} worst={wc[:2]}")

    print("\n=== 2. DIAGNOSE L=8 & L=9 WITH FREE_BIAS vs FIXED_MASK (BASE & F1=4) ===")
    for fname, P in [("BASE", P_b), ("F1=4", P_f4)]:
        for L in (7, 8, 9):
            B = 19 - L; half = 1 << (B - 1)
            for ctype in ("exact_cap5", "walsh6_0and", "walsh6_even", "walsh6_max5"):
                for sh in (-4, -3, -2, -1):
                    h = build_h_custom(L=L, depth=13, cubic=ctype, shift=sh, max_h=2040)
                    u = (2 * P + h[(P >> L) + half]) & ~1
                    if u.min() < -524288 or u.max() >= 524288:
                        continue
                    m_fix, _, w_fix = relaxed_lp_diag(q_s, k_s, u, ref_s, tol_s, x_s, free_bias=False)
                    m_fr, _, w_fr = relaxed_lp_diag(q_s, k_s, u, ref_s, tol_s, x_s, free_bias=True)
                    if m_fix > 0 or m_fr > 0:
                        H = (h & ~1) >> 1
                        Hr = H[(P >> L) + half]; Cr = ((P & ((1 << L) - 1)) + Hr) >> L
                        print(f"  {fname} L={L} {ctype:12s} sh={sh:+2d} | C=[{int(Cr.min())},{int(Cr.max())}] | fix_M={m_fix:12,d} | free_M={m_fr:12,d} | worst_fr={w_fr[0][:2]}", flush=True)

    print("\n=== 3. DIAGNOSE WHY L=8 exact_cap5 sh=-3 FAILED ON BASE ===")
    h8 = build_h_custom(L=8, depth=13, cubic="exact_cap5", shift=-3, max_h=2040)
    u8 = (2 * P_b + h8[(P_b >> 8) + 1024]) & ~1
    m8, _, w8 = relaxed_lp_diag(q_s, k_s, u8, ref_s, tol_s, x_s, free_bias=True)
    print(f"  BASE L=8 exact_cap5 sh=-3 free_bias: M={m8:,d} worst={w8}")
    h8w = build_h_custom(L=8, depth=13, cubic="walsh6_0and", shift=-3, max_h=2040)
    u8w = (2 * P_b + h8w[(P_b >> 8) + 1024]) & ~1
    m8w, _, w8w = relaxed_lp_diag(q_s, k_s, u8w, ref_s, tol_s, x_s, free_bias=True)
    print(f"  BASE L=8 walsh6_0and sh=-3 free_bias: M={m8w:,d} worst={w8w}")


if __name__ == "__main__":
    main()
