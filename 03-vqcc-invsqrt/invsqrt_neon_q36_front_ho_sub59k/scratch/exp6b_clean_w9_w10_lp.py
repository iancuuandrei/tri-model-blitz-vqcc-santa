"""Scratch Exp 6b: Clean full 3.13M LP sweep of:
  1. `fold = P` with `CODE = (0, 1, 2, 3)` (+ bias 0, +1, +2) vs `fold = U` on DD7 (`r1=0,7,6`, `r2=3`)!
  2. Clean hardware-realizable `W9 NO-SLOT` and `W10` tables (with exact `f5`, `s12`, `s13`, `s14` — NO wrong-sign `c126`!).
  3. Also check `W9` with simple hardware-cheap `s13` & `s14` approximations!
"""
import sys, time, math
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

N = 3133452
BS = 65536
CODE_0123 = np.array([0, 1, 2, 3], np.int64)
CODE_0132 = np.array([0, 1, 3, 2], np.int64)

def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]

def best_kbit_lut(resid, bits):
    idx = np.zeros(len(T), dtype=np.int64)
    for b in bits:
        idx = (idx << 1) | Z[b]
    lut = np.zeros(1 << len(bits), dtype=np.int64)
    for k in range(1 << len(bits)):
        lut[k] = int(round(float(np.mean(resid[idx == k]))))
    return lut[idx], lut

def build_tables():
    tabs = {}
    # Reference exact Walsh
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
    tabs["ref_walsh"] = ((C_raw - (T & 1) + 1) & ~1) + (T & 1)

    w11 = np.full(len(T), 512, dtype=np.int64)
    w12 = np.full(len(T), 1024, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)
            if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)

    p = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]  # 5 bits
    q = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]  # 6 bits
    r = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]  # 5 bits
    s12 = sum(p); s13 = sum(q); s14 = sum(r)

    def make_w10(base_C, kbits=(1,2,3,4,5), bias=0):
        f_lut, _ = best_kbit_lut(ideal_C - base_C + bias, kbits)
        C = base_C + f_lut
        return C ^ ((C ^ T) & 1)

    def make_w9(base_V, kbits=(1,2,3,4,5), bias=0):
        f_lut, _ = best_kbit_lut((ideal_C + bias - (T & 1)) / 2.0 - base_V, kbits)
        return 2 * (base_V + f_lut) + (T & 1)

    # --- W10 candidates (exact 3*w12 inside mul3) ---
    # 1. Exact s13 + no s14
    tabs["W10_f5_s13"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1))
    # 2. Exact s13 + s14_half (2*(s14>>1) or 1*(s14>>1)? Weight of s14 is -0.75 -> -1.5*(s14>>1) -> -2*(s14>>1) or -(s14 - (s14>>2)))
    tabs["W10_f5_s13_s14h"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - 2*(s14 >> 1))
    # 3. Exact s13 + EXACT round(0.75*s14)
    tabs["W10_f5_s13_s14ex"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - np.rint(0.75*s14).astype(np.int64))
    # 4. CHEAP s13+s14: s13 exact via 3-AND pair-carry + 1-AND MAJ -> -3*(s13>>1) inside mul3,
    #    and in tail: -2*(s13&1) - (r0+r1+r2) [ONLY 3 of r0..r4, 0 ANDs!!]
    tabs["W10_f5_s13_r3"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - (r[0]+r[1]+r[2]))
    tabs["W10_f5_s13_r4"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - (r[0]+r[1]+r[2]+r[3]))
    # 5. EVEN CHEAPER: 4-bit f4 instead of f5!
    tabs["W10_f4_s13_s14ex"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - np.rint(0.75*s14).astype(np.int64), (1,2,3,4))
    tabs["W10_f4_s13_r3"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - (r[0]+r[1]+r[2]), (1,2,3,4))
    # 6. Joint rounding of -1.5*s13 - 0.75*s14 = -3*(s13>>1) - round(1.5*(s13&1) + 0.75*s14)
    #    AND what if we put `(s13>>1)` (2 bits) + `(s14>>2)` (1 bit: s14>=4!) inside mul3 (-3 each!)!!
    #    Wait: 0.75*4 = 3.0 EXACT!! Look at that: `s14 = 4*(s14>=4) + (s14 & 3)`!
    #    So `-0.75 * s14 = -3*(s14>=4) - 0.75*(s14 & 3)`!!
    tabs["W10_f5_s13_s14_jnt"] = make_w10(3*w12 - np.rint(1.5*s13 + 0.75*s14).astype(np.int64))

    # --- W9 NO-SLOT candidates (C = 2*V + (T&1), C=5 CLEAN WIRES!!) ---
    # 1. Exact joint round of (-1.5*s12 - 0.75*s13 - 0.375*s14) in V-units:
    tabs["W9_f5_s12_s13_s14_jnt"] = make_w9(3*w11 - np.rint(1.5*s12 + 0.75*s13 + 0.375*s14).astype(np.int64))
    # 2. Split: -3*(s12>>1) inside mul3 + -round(1.5*(s12&1) + 0.75*s13) in tail (NO s14 at all!!):
    tabs["W9_f5_s12_s13_jnt"] = make_w9(3*w11 - 3*(s12 >> 1) - np.rint(1.5*(s12 & 1) + 0.75*s13).astype(np.int64))
    # 3. Split: -3*(s12>>1) inside mul3 + -2*(s12&1) - (s13 - (s13>>2)) in tail:
    tabs["W9_f5_s12_s13_sep"] = make_w9(3*w11 - 3*(s12 >> 1) - 2*(s12 & 1) - (s13 - (s13 >> 2)))
    # 4. Super cheap W9: -3*(s12>>1) inside mul3 + -(s12&1) - round(0.75*s13) - (s14>>1)
    #    Wait: check `s12&1` weight is -1.5, `s13` weight is -0.75 -> `(2*(s12&1) + s13)` has weight -0.75!
    #    Let `M = 2*(s12&1) + s13` (ranges 0..8!). Then `-0.75 * M = -3*(M >> 2) - 0.75*(M & 3)`!!
    #    WHOA!! PUT `M >> 2` (2 bits: 0..2!!) INSIDE `mul3` (weight -3 in V!!), AND ONLY `M & 3` (2 bits: 0..3 -> 0,-1,-2,-2!) IN TAIL!!
    M = 2*(s12 & 1) + s13
    tabs["W9_f5_M_exact"] = make_w9(3*w11 - 3*(s12 >> 1) - 3*(M >> 2) - np.rint(0.75*(M & 3)).astype(np.int64))
    tabs["W9_f5_M_plus_r14"] = make_w9(3*w11 - 3*(s12 >> 1) - 3*(M >> 2) - np.rint(0.75*(M & 3)).astype(np.int64) - (s14 >= 2).astype(np.int64) - (s14 >= 5).astype(np.int64))
    # 5. Even cheaper W9: ONLY 4 of q (q0..q3) -> `M4 = 2*(s12&1) + q0+q1+q2+q3` (0..6):
    #    OR simply `-3*(s12>>1) - 2*(s12&1) - (q0+q1+q2+q3)` (4 bits, NO s13 popcount? Wait: q0+q1+q2+q3 is 3 bits 0..4 -> weight -1 vs -0.75):
    tabs["W9_f5_s12_q4"] = make_w9(3*w11 - 3*(s12 >> 1) - 2*(s12 & 1) - (q[0]+q[1]+q[2]+q[3]))
    tabs["W9_f5_s12_s13h"] = make_w9(3*w11 - 3*(s12 >> 1) - 2*(s12 & 1) - 2*(s13 >> 1))
    # 6. W9 with f4 (only 4 bits Z[1..4]!):
    tabs["W9_f4_s12_s13_jnt"] = make_w9(3*w11 - 3*(s12 >> 1) - np.rint(1.5*(s12 & 1) + 0.75*s13).astype(np.int64), (1,2,3,4))
    tabs["W9_f4_s12_s13_s14_jnt"] = make_w9(3*w11 - np.rint(1.5*s12 + 0.75*s13 + 0.375*s14).astype(np.int64), (1,2,3,4))

    for nm, C in tabs.items():
        e = C - ideal_C
        P_all = np.arange(-262144, 262144, dtype=np.int64)
        U_all = 2 * P_all + C[(P_all >> 7) + 2048]
        coll = len(U_all) - len(np.unique(U_all))
        print(f"  {nm:24s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} coll={coll}")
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
    print(f"Precomputed in {time.time()-t0:.1f}s", flush=True)

    # Precompute DD7 P for r1=0 and r1=7 and r1=6 (all r2=3)!
    P_by_r1 = {}
    for r1 in (0, 7, 6):
        p_all = np.empty(N, np.int32)
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            d = 2 * q_all[sl].astype(np.int64) + 1
            a, _ = a38.div(d, 7, dr_all[sl].astype(np.int64), 5, 18, 5, 0, r1)
            p, _ = a38.div(d, 7, ~a, 8, 18, 2, 0, 3)
            p_all[sl] = p
        P_by_r1[r1] = p_all
    print(f"Precomputed P(r1=0,7,6) in {time.time()-t0:.1f}s\n", flush=True)

    def eval_one(nm, r1, fw, code_arr, bias=0):
        C_tab = tabs[nm]
        p_all = P_by_r1[r1]
        mask = np.empty(N, np.int64)
        err = np.empty(N, np.int64)
        u_over = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64)
            q = q_all[sl].astype(np.int64)
            p = p_all[sl].astype(np.int64)
            cd = code_arr[np.maximum(0, k - 7)]
            if fw == "P":
                p = p ^ cd
                u = 2 * p + C_tab[(p >> 7) + 2048] + bias
            else:
                u = (2 * p + C_tab[(p >> 7) + 2048] + bias) ^ cd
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
        cname = "0123" if code_arr[2] == 2 else "0132"
        print(f"{nm:24s} r1={r1} fold={fw} c={cname} b={bias:+d} | ov={u_over:2d} bad={fitres['fit']['bad']:6d} "
              f"margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)

    print("=== PART A: TEST fold=P (CODE=0123) + bias ON ref_walsh ===")
    for r1 in (0, 7, 6):
        for fw, cd, b in [("P", CODE_0123, 0), ("P", CODE_0123, 2), ("P", CODE_0132, 2), ("U", CODE_0132, 0)]:
            eval_one("ref_walsh", r1, fw, cd, b)

    print("\n=== PART B: TEST ALL W10 & W9 TABLES WITH fold=U (r1=0) AND fold=P CODE=0123 (r1=0) ===")
    for nm in [k for k in tabs if k != "ref_walsh"]:
        eval_one(nm, 0, "P", CODE_0123, 0)
    print("\n=== PART C: TEST KEY W10 & W9 TABLES WITH fold=U (r1=0) ===")
    for nm in ["W10_f5_s13", "W10_f5_s13_s14h", "W10_f5_s13_s14ex", "W10_f5_s13_r3", "W10_f4_s13_s14ex",
               "W9_f5_s12_s13_s14_jnt", "W9_f5_s12_s13_jnt", "W9_f5_M_exact", "W9_f5_M_plus_r14", "W9_f4_s12_s13_s14_jnt"]:
        eval_one(nm, 0, "U", CODE_0132, 0)

if __name__ == "__main__":
    main()
