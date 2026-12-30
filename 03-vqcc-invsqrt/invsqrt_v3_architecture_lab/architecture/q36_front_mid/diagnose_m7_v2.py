# SPDX-License-Identifier: Apache-2.0
"""Quick 5-second diagnostic on:
  1. Why F2=0 got filtered (was it j=18 wraparound?)
  2. Why L=7 sh=-4 and L=8 sh=-5 got -2.9B (which x failed? x=1..3? or q=128?)
  3. All wr=0 F1=4 and F1=5 configs + F1=4 + F2=0 combined!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
COUNCIL = ARCH / "council58"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

import imodel
from numeric import main as m7_main
from router import observable
from diagnose_m7 import div1_check, norm_root_m7, build_h_curve, fast_relaxed_lp, phase_cost, N_FULL


def div2_f2_0(Q, D, j10="z10", j11="dig", j12_rule="mux_1", mux_stop=17, j18_mode="v6"):
    """Exact F2=0 DIV2: V starts as D (18 bits), rows j=1..17 keep p=0 (for j>=10) with bits=19-j,
    so after j=17 V has 2 bits (V in {-2, -1, 0, 1}), z[18]=(V<0).
    At j=18 (optional 1-bit sign step, NO wrap!): V_18 = V - (1-2*z[18])*cin, z[19]=(V_18<0).
    OR stop at j=17 and set z[19] = 1 - z[18] or V[0]^1 etc. (0 T for j=18!)"""
    V = D.astype(np.int64).copy()
    z = {1: (V < 0).astype(np.int64)}
    wraps = 0

    def dig(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(V)
        if 1 <= i <= 7: return (Q >> (i - 1)) & 1
        return np.zeros_like(V)

    for j in range(1, 18):
        p = (9 - j) if j <= 9 else 0
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (dig(pos, j) << pos)
        if j <= 9: cin = 0
        elif j == 10:
            cin = z[10] if j10 == "z10" else (dig(-1, 10) if j10 == "dig" else (1 if j10 == "1" else 0))
        elif j == 11:
            if j11 == "dig": cin = dig(-1, 11)
            elif j11 == "mux_1": cin = np.where(z[11] == 1, dig(-1, 11), dig(-2, 11))
            elif j11 == "mux_0": cin = np.where(z[11] == 0, dig(-1, 11), dig(-2, 11))
            elif j11 == "z11": cin = z[11]
            elif j11 == "1": cin = 1
            elif j11 == "0": cin = 0
        else:
            if j <= mux_stop:
                if j12_rule == "mux_1": cin = np.where(z[j] == 1, dig(-1, j), dig(-2, j))
                elif j12_rule == "mux_0": cin = np.where(z[j] == 0, dig(-1, j), dig(-2, j))
                elif j12_rule == "dig_m1": cin = dig(-1, j)
                elif j12_rule == "dig_m2": cin = dig(-2, j)
                elif j12_rule == "zj": cin = z[j]
                elif j12_rule == "1": cin = 1
                elif j12_rule == "0": cin = 0
            else:
                cin = dig(-1, j)
        V_new = V - (1 - 2 * z[j]) * (T + cin)
        bits = 18 if j == 1 else 19 - j
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        wraps += int(np.sum((V_new < lo_lim) | (V_new > hi_lim)))
        V = imodel._wrap(V_new, bits)
        z[j + 1] = (V < 0).astype(np.int64)

    # Now after j=17: V is 2-bit signed in {-2, -1, 0, 1}!
    # Note: V[1] is z[18], V[0] is the LSB u[0]!
    # If j=18 subtracts (1-2*z[18])*1:
    #   V = -2 -> -1 (<0 => z19=1); V = -1 -> 0 (>=0 => z19=0);
    #   V =  0 -> -1 (<0 => z19=1); V = +1 -> 0 (>=0 => z19=0)!!
    # OMG!! LOOK AT THAT TABLE FOR V - (1-2*z[18])*1:
    #   V = -2 (10) -> z19 = 1 = ~V[0]
    #   V = -1 (11) -> z19 = 0 = ~V[0]
    #   V =  0 (00) -> z19 = 1 = ~V[0]
    #   V = +1 (01) -> z19 = 0 = ~V[0]
    # WAIT A SECOND!! z[19] IS LITERALLY ~V[0] (ZERO TOFFOLIS!! ONE X GATE!!)!!
    # Because after j=17, u[0] ALREADY HOLDS 1 - z[19] FOR FREE!!
    if j18_mode == "exact_free":
        # V - (1 - 2*z[18]) * 1 < 0  <==>  (V & 1) == 0!!
        z[19] = 1 - (V & 1)
    elif j18_mode == "exact_v6":
        cin = (Q >> 6) & 1
        V18 = V - (1 - 2 * z[18]) * cin
        z[19] = (V18 < 0).astype(np.int64)
    elif j18_mode == "mux_1":
        cin = np.where(z[18] == 1, np.ones_like(V), (Q >> 6) & 1)
        V18 = V - (1 - 2 * z[18]) * cin
        z[19] = (V18 < 0).astype(np.int64)
    elif j18_mode == "zero":
        z[19] = z[18].copy()
    _, P = imodel.quotient(z)
    return z, P, wraps


def inspect_failures(name, q_s, k_s, u_even, ref_s, tol_s, x_s):
    m_rel, sol = fast_relaxed_lp(q_s, k_s, u_even, ref_s, tol_s, x_s)
    if sol is None:
        print(f"  {name}: LP INFEASIBLE")
        return
    d, bias = sol
    y0, _ = m7_main(q_s, u_even)
    y1, _ = m7_main(q_s, u_even | 1)
    w0 = observable(y0, k_s); w1 = observable(y1, k_s)
    e0 = ((w0.astype(np.uint64) << 28) - ref_s).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref_s).view(np.int64)
    def app(w):
        o = np.zeros(len(w), np.int64)
        for j in range(33):
            if d[j]: o += ((w >> j) & 1) * d[j]
        return o
    s0 = tol_s - np.abs(e0 + app(w0) + bias)
    s1 = tol_s - np.abs(e1 + app(w1) + bias)
    best = np.maximum(s0, s1)
    ord_i = np.argsort(best)[:8]
    print(f"  {name}: rel_M = {int(best.min()):13,d} | worst 6 (x, k, q, u, slack):")
    for idx in ord_i[:6]:
        print(f"     x={int(x_s[idx]):7d} k={int(k_s[idx])} q={int(q_s[idx])} u={int(u_even[idx]):+7d} slack={int(best[idx]):+14,d} tol={int(tol_s[idx]):13,d}")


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
    c0 = (8 * q_s + 4).astype(np.float64)
    eps = np.sqrt(1.0 + dr_s.astype(np.float64) / (c0 * c0)) - 1.0
    P_ex = -(2.0 ** 26) * eps
    m_ge256 = x_s >= 256

    s_b, _ = imodel.div1(q_s, dr_s)
    D_b = imodel.div2_dividend(s_b, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
    z_b, _ = imodel.div2(q_s, D_b)
    _, P_b = imodel.quotient(z_b)

    print("=== 1. WHY DID L=7 sh=-4 AND L=8 sh=-5 GET -2.9B? ===")
    for L, sh in [(7, -3), (7, -4), (8, -5), (8, -4)]:
        B = 19 - L; half = 1 << (B - 1)
        h = build_h_curve(L=L, depth=13, cubic="exact", shift=sh)
        u = 2 * P_b + h[(P_b >> L) + half]
        inspect_failures(f"L={L} sh={sh}", q_s, k_s, u & ~1, ref_s, tol_s, x_s)

    print("\n=== 2. F2=0 DIV2 (PROPER 17-ROW + FREE j=18!) ===")
    for j10 in ("z10", "dig", "1", "0"):
        for j11 in ("dig", "mux_1", "z11"):
            for j12 in ("mux_1", "mux_0", "dig_m1", "dig_m2"):
                for j18 in ("exact_free", "exact_v6", "mux_1"):
                    _, P, wr = div2_f2_0(q_s, D_b, j10=j10, j11=j11, j12_rule=j12, mux_stop=17, j18_mode=j18)
                    if wr > 0: continue
                    er = 2.0 * (P[m_ge256] - P_ex[m_ge256])
                    span = er.max() - er.min()
                    if span < 13.0:
                        best_m = -10**18; best_sh = 0
                        for sh in (-5, -3, -1):
                            h = build_h_curve(L=7, depth=13, cubic="walsh6_0and", shift=sh)
                            u = 2 * P + h[(P >> 7) + 2048]
                            if u.min() < -524288 or u.max() >= 524288: continue
                            m_rel, _ = fast_relaxed_lp(q_s, k_s, u & ~1, ref_s, tol_s, x_s)
                            if m_rel > best_m: best_m = m_rel; best_sh = sh
                        print(f"  F2=0 j10={j10:3s} j11={j11:5s} j12={j12:6s} j18={j18:10s} | wr=0 | 2dP=[{er.min():+6.2f},{er.max():+6.2f}] span={span:5.2f} | sh={best_sh:+2d} rel_M={best_m:12,d}", flush=True)

    print("\n=== 3. ALL F1=4 WR=0 CONFIGS (printing all wr=0 regardless of span!) ===")
    for j6 in ("s6", "dig", "1", "0", "ns5", "mux_s5", "mux_1", "mux_0"):
        for j7 in ("mux_s6", "mux_s6_flip", "mux_1", "mux_0", "dig_m1", "dig_m2", "sj", "nsj", "1", "0", "mux_j7dig_rest_s6"):
            s1, _, wr = div1_check(q_s, dr_s, F1=4, j6_cin=j6, j7_rule=j7, mux_stop=15)
            if wr > 0: continue
            D = imodel.div2_dividend(s1, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
            z2, _ = imodel.div2(q_s, D)
            _, P = imodel.quotient(z2)
            er = 2.0 * (P[m_ge256] - P_ex[m_ge256])
            print(f"  F1=4 j6={j6:6s} j7={j7:17s} | wr=0 | 2dP=[{er.min():+6.2f},{er.max():+6.2f}] span={er.max()-er.min():5.2f} std={er.std():.2f}", flush=True)

    print("\n=== 4. F1=4 (j6=s6, mux_s6) + F2=0 COMBINED!! ===")
    s1, _, wr1 = div1_check(q_s, dr_s, F1=4, j6_cin="s6", j7_rule="mux_s6", mux_stop=15)
    D4 = imodel.div2_dividend(s1, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
    for j12 in ("mux_1", "dig_m1"):
        for j18 in ("exact_free", "mux_1"):
            _, P, wr2 = div2_f2_0(q_s, D4, j10="z10", j11="dig", j12_rule=j12, mux_stop=17, j18_mode=j18)
            er = 2.0 * (P[m_ge256] - P_ex[m_ge256])
            h = build_h_curve(L=7, depth=13, cubic="walsh6_0and", shift=-3)
            u = 2 * P + h[(P >> 7) + 2048]
            m_rel, _ = fast_relaxed_lp(q_s, k_s, u & ~1, ref_s, tol_s, x_s)
            print(f"  F1=4 + F2=0 j12={j12:6s} j18={j18:10s} | wr={wr1}+{wr2} | 2dP=[{er.min():+6.2f},{er.max():+6.2f}] span={er.max()-er.min():5.2f} | rel_M={m_rel:12,d}", flush=True)


if __name__ == "__main__":
    main()
