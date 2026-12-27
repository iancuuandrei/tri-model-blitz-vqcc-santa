"""Scratch Exp 4b:
  1. Certify Early FOLD_K (fold on U vs D vs delta) with accurate C7 table on ALL 3,133,452 inputs!
  2. Certify hardware-realizable NO-SLOT W9 AND W10 DD7 HO tables on ALL 3,133,452 inputs!
  3. Find the EXACT sweet spot of (HO Toffolis + C_rot) for DD7 Q=36!
"""
import sys, time, math
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(W44))
sys.path.insert(1, str(E38))
sys.path.insert(2, str(ASTRA))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38

N = 3133452
BS = 65536
CODE = np.array([0, 1, 3, 2], np.int64)

def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]

def build_tables():
    tabs = {}
    # 0) Reference q2_cut=14, q3_cut=6 Walsh table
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
    tabs["ref_walsh_q14_q6"] = ((C_raw - (T & 1) + 1) & ~1) + (T & 1)

    # Helpers for W9 (NO-SLOT, 4 quad rows w11 inside mul3!) and W10 (4 quad rows w12 inside mul3!)
    w11 = np.full(len(T), 512, dtype=np.int64)
    w12 = np.full(len(T), 1024, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)
            if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)
    p1, p2, p3, p4, p5 = Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]
    q1, q2, q3, q4, q5, q6 = Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]
    r14 = sum(Z[i]^Z[14-i] for i in range(2, 7))
    u4 = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, 5))
    u5 = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, 6))
    cub4_V = np.rint((1 << 26) * 2.5 * (u4 ** 3)).astype(np.int64)
    cub5_V = np.rint((1 << 26) * 2.5 * (u5 ** 3)).astype(np.int64)
    cub4_C = np.rint((1 << 27) * 2.5 * (u4 ** 3)).astype(np.int64)
    cub5_C = np.rint((1 << 27) * 2.5 * (u5 ** 3)).astype(np.int64)

    # W9 tables: C = 2*V + (T & 1)
    def make_w9(V0):
        sh = round(float(np.mean((ideal_C - (T & 1)) / 2.0 - V0)))
        return 2 * (V0 + sh) + (T & 1)
    # W10 tables: C = C0 ^ ((C0 ^ T) & 1)
    def make_w10(C0):
        sh = round(float(np.mean(ideal_C - C0)))
        C = C0 + sh
        return C ^ ((C ^ T) & 1)

    c_cin1 = p1 & p2; c_cin2 = p3 & p4; c_cin3 = (p1 ^ p2) & (p3 ^ p4); u4_r = p1 ^ p2 ^ p3 ^ p4
    # A) W9 clk5 + 4-pop cin + 1 tail row (u4_r, p5 + 3 of q_i)
    tabs["W9_clk5_4pop_3q"] = make_w9(3*w11 + cub5_V - 3*(c_cin1+c_cin2+c_cin3) - 3*(u4_r&p5) - 2*(u4_r^p5) - q1 - q2 - q3)
    # B) W9 clk5 + exact s12 + exact s13 (ceiling for W9 without s14!)
    tabs["W9_clk5_s12_s13"] = make_w9(3*w11 + cub5_V - np.rint(1.5*(p1+p2+p3+p4+p5) + 0.75*(q1+q2+q3+q4+q5+q6)).astype(np.int64))
    # C) W9 clk5 + exact s12 + s13 + s14 (true ceiling for W9 NO-SLOT!)
    tabs["W9_ideal_round"] = make_w9(np.rint((ideal_C - (T & 1)) / 2.0).astype(np.int64))
    # D) W10 (depth=12 inside mul3: 3*w12!) + clk4 cub_C + 3 cin (6-bit popcount of q1..q6!)
    #    LOOK AT q1..q6 (weight -1.5 in C!!):
    #    EXACT SAME 4-BIT POPCOUNT TRICK ON q1..q4 -> 3 FREE `cin` SLOTS INSIDE `mul3` (weight -3 in C!!)!!
    #    `-1.5 * (q1+q2+q3+q4) = -3*(q1&q2) - 3*(q3&q4) - 3*((q1^q2)&(q3^q4)) - 1.5*(q1^q2^q3^q4)`!!
    #    And `-1.5*(q5+q6) = -3*(q5&q6) - 1.5*(q5^q6)`!!
    #    PUT `q1&q2`, `q3&q4`, `(q1^q2)&(q3^q4)`, `q5&q6` INTO `4` FREE `cin` SLOTS OF `w12` (OR 3 FREE `cin` SLOTS)!
    #    ONLY `u_q = q1^q2^q3^q4` AND `v_q = q5^q6` (2 BITS!) REMAIN FOR THE 1 POST-MUL3 TAIL ROW WITH `cub_C`!!
    qc1 = q1 & q2; qc2 = q3 & q4; qc3 = (q1 ^ q2) & (q3 ^ q4); qc4 = q5 & q6
    uq = q1 ^ q2 ^ q3 ^ q4; vq = q5 ^ q6
    tabs["W10_d12_clk4_qpop"] = make_w10(3*w12 + cub4_C - 3*(qc1+qc2+qc3+qc4) - 2*uq - vq)
    tabs["W10_d12_clk5_qpop"] = make_w10(3*w12 + cub5_C - 3*(qc1+qc2+qc3+qc4) - 2*uq - vq)
    # E) W10 d12 + clk5 + qpop + 2 of r14 (in tail)
    tabs["W10_d12_clk5_qpop_r14"] = make_w10(3*w12 + cub5_C - 3*(qc1+qc2+qc3+qc4) - 2*uq - vq - (Z[2]^Z[12]) - (Z[3]^Z[11]) - (Z[4]^Z[10]))
    # F) W10 d12 + clk4 + simple 3 q-pairs at weight -3 inside mul3 (ZERO extra ANDs!!):
    #    Wait: `-1.5*(q1..q6)` ≈ `-3*(q1 + q2 + q3)` (put q1, q2, q3 directly into 3 FREE `cin` slots of rows 3,2,1 — 0 ANDs!!)
    tabs["W10_d12_clk5_3q_0and"] = make_w10(3*w12 + cub5_C - 3*(q1 + q2 + q3))
    tabs["W10_d12_clk4_s13exact"] = make_w10(3*w12 + cub4_C - np.rint(1.5*(q1+q2+q3+q4+q5+q6)).astype(np.int64))
    tabs["W10_d12_clk5_s13exact"] = make_w10(3*w12 + cub5_C - np.rint(1.5*(q1+q2+q3+q4+q5+q6)).astype(np.int64))

    for nm, C in tabs.items():
        e = C - ideal_C
        P_all = np.arange(-262144, 262144, dtype=np.int64)
        U_all = 2 * P_all + C[(P_all >> 7) + 2048]
        coll = len(U_all) - len(np.unique(U_all))
        print(f"  table {nm:24s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} coll={coll}")
    return tabs

def main():
    tabs = build_tables()
    t0 = time.time()
    k_all = np.empty(N, np.int8)
    q_all = np.empty(N, np.int16)
    dr_all = np.empty(N, np.int32)
    tr_val = np.empty(N, np.uint64)
    tr_tol = np.empty(N, np.int64)
    for i in range(0, N, BS):
        x = np.arange(i + 1, min(i + BS, N) + 1, dtype=np.int64)
        k, n, q, dr = num44.M.norm_root(x)
        k_all[i:i+len(x)] = k; q_all[i:i+len(x)] = q; dr_all[i:i+len(x)] = dr
        tv, tt = num44.reference(x)
        tr_val[i:i+len(x)] = tv; tr_tol[i:i+len(x)] = tt
    print(f"Precomputed in {time.time()-t0:.1f}s\n", flush=True)

    tests = [
        # 1) Test Early FOLD_K (U vs D vs delta) with exact ref_walsh_q14_q6!
        ("ref_walsh_q14_q6", "U",     0, 3),
        ("ref_walsh_q14_q6", "D",     0, 3),
        ("ref_walsh_q14_q6", "delta", 0, 3),
        ("ref_walsh_q14_q6", "D",     7, 3),
        ("ref_walsh_q14_q6", "delta", 7, 3),
        # 2) Test W9 NO-SLOT tables!
        ("W9_ideal_round",   "D",     0, 3),
        ("W9_clk5_s12_s13",  "D",     0, 3),
        ("W9_clk5_4pop_3q",  "D",     0, 3),
        # 3) Test W10 depth=12 tables!
        ("W10_d12_clk5_qpop",     "D", 0, 3),
        ("W10_d12_clk4_qpop",     "D", 0, 3),
        ("W10_d12_clk5_qpop_r14", "D", 0, 3),
        ("W10_d12_clk5_s13exact", "D", 0, 3),
        ("W10_d12_clk4_s13exact", "D", 0, 3),
        ("W10_d12_clk5_3q_0and",  "D", 0, 3),
    ]
    for nm, fold_where, r1, r2 in tests:
        C_tab = tabs[nm]
        mask = np.empty(N, np.int64)
        err = np.empty(N, np.int64)
        u_over = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64)
            q = q_all[sl].astype(np.int64)
            d = 2 * q + 1
            dr = dr_all[sl].astype(np.int64)
            cd = CODE[np.maximum(0, k - 7)]
            if fold_where == "delta": dr = dr ^ cd
            a, _ = a38.div(d, 7, dr, 5, 18, 5, 0, r1)
            a_inv = ~a
            if fold_where == "D": a_inv = a_inv ^ cd
            p, _ = a38.div(d, 7, a_inv, 8, 18, 2, 0, r2)
            u = 2 * p + C_tab[(p >> 7) + 2048]
            if fold_where == "U": u = u ^ cd
            u_over += int(np.sum((u >= 524288) | (u < -524288)))
            u = np.clip(u, -524288, 524287)
            y, _ = num44.main(q, u)
            w = observable(y, np.where(x <= 3, 8, k))
            mask[sl] = w & ((1 << 33) - 1)
            err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
        err[:3] = 0
        fitres = solve(mask, err, tr_tol, 33, bound=1e13)
        m = int(fitres['fit']['margin'])
        crot = price_rot(33, m, baseT=2)
        print(f"{nm:24s} fold={fold_where:5s} r1={r1} r2={r2} | ov={u_over} bad={fitres['fit']['bad']:4d} "
              f"margin={m:11d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)

if __name__ == "__main__":
    main()
