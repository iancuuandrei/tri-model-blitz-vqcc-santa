"""Scratch Exp 5:
  1. Test `fold = P` (exact #44 `scale.saturate` before HO -> k_live=3 in HO -> C=5!) on DD7!
  2. Test `W9 NO-SLOT` and `W10` with ZERO-COST `f5(Z[1..5])` (exact X^3 + X^4 + X^5 + lin!)
     + exact cheap `s12`/`s13`/`s14`/`X^3_tail` hardware-realizable formulas!
  3. Find the MINIMUM-TOFFOLI hardware-realizable DD7 HO table that PASSES all 3,133,452 inputs!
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

def best_5bit_lut(resid, scale=1.0):
    """Exact optimal integer function of (Z[1], Z[2], Z[3], Z[4], Z[5]) (32 buckets) minimizing error!
    ZERO extra adder rows: this replaces `cub5` directly!
    Note: because Z[1] is the sign of X, we can even check symmetry (antisymmetric + symmetric)!"""
    idx = (Z[1] << 4) | (Z[2] << 3) | (Z[3] << 2) | (Z[4] << 1) | Z[5]
    lut = np.zeros(32, dtype=np.int64)
    for k in range(32):
        lut[k] = int(round(float(np.mean(resid[idx == k])) / scale))
    return lut[idx] * int(round(scale)), lut

def best_4bit_lut(resid, scale=1.0):
    idx = (Z[1] << 3) | (Z[2] << 2) | (Z[3] << 1) | Z[4]
    lut = np.zeros(16, dtype=np.int64)
    for k in range(16):
        lut[k] = int(round(float(np.mean(resid[idx == k])) / scale))
    return lut[idx] * int(round(scale)), lut

def build_opt_tables():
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
    tabs["ref_walsh_q14_q6"] = ((C_raw - (T & 1) + 1) & ~1) + (T & 1)

    w11 = np.full(len(T), 512, dtype=np.int64)
    w12 = np.full(len(T), 1024, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)
            if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)

    p1, p2, p3, p4, p5 = Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]
    q1, q2, q3, q4, q5, q6 = Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]
    r1, r2, r3, r4, r5 = Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]

    # Exact s12 = p1..p5, s13 = q1..q6, s14 = r1..r5
    # 4-bit + 2-bit popcount of q1..q6:
    qc1, qc2, qc3, qc4 = q1 & q2, q3 & q4, (q1 ^ q2) & (q3 ^ q4), q5 & q6
    uq, vq = q1 ^ q2 ^ q3 ^ q4, q5 ^ q6
    # 3-pair popcount of q1..q6 (ONLY 3 ANDs!!):
    #   -1.5*(q1+q2+q3+q4+q5+q6) = -3*(q1&q2 + q3&q4 + q5&q6) - 1.5*( (q1^q2) + (q3^q4) + (q5^q6) )
    #   Let a=q1^q2, b=q3^q4, c=q5^q6. Then MAJ(a,b,c) (1 AND!) gives:
    #   -1.5*(a+b+c) = -3*MAJ(a,b,c) - 1.5*(a^b^c) !!
    #   WHOA!! 4 ANDs TOTAL FOR EXACT 6-BIT POPCOUNT OF q1..q6 -> 4 bits of weight -3 + 1 bit of weight -1.5!!
    #   EVEN BETTER: if we pair (q1&q2, q3&q4, q5&q6, MAJ(a,b,c)):
    #   `floor(s13 / 2)` is 2 bits (0..3)!! Wait: `s13 in 0..6`, so `floor(s13 / 2) in 0..3` (ONLY 2 BITS!!)!
    #   `-1.5 * s13 = -3 * (s13 >> 1) - 1.5 * (s13 & 1)`!!
    #   AND `s13 >> 1` IS ONLY **2 BITS** (weight -3 and -6 inside mul3 = bit 0 and bit 1!!)!!
    s13 = q1 + q2 + q3 + q4 + q5 + q6
    s12 = p1 + p2 + p3 + p4 + p5
    s14 = r1 + r2 + r3 + r4 + r5
    # Also note: Z[1]^Z[2]^Z[6] is the ONLY missing cubic term of weight ~1 in C!
    c126 = (Z[1] ^ Z[2] ^ Z[6])  # wait: s1*s2*s6 = 1 - 2*(Z1^Z2^Z6) if sign flips! Actually s1=1-2Z1, s2=1-2Z2, s6=1-2Z6 -> s1*s2*s6 = 1 - 2*(Z1^Z2^Z6)!
    #Wait: check sign of Z[1]: Z[1] = (T < 0) -> T < 0 means b[0]=0 -> s[0]=+1? Wait:
    # For T >= 0: X > 0, Z[1] = 0 -> s_1 = +1; Z[k] = (~T >> (12-k)) & 1 = 1 - b[k-1] -> 1 - 2*Z[k] = 2*b[k-1] - 1 = s[k-1]!
    # YES! For ALL k=1..12, (1 - 2*Z[k]) == s[k-1] when T >= 0? Wait: for T < 0, b[0]=1 -> s[0]=1-2*1=-1, Z[1]=1 -> 1-2*Z[1]=-1! YES! EXACT FOR ALL T!!

    def make_w10(base_C, use5=True):
        resid = ideal_C - base_C
        f_lut, _ = (best_5bit_lut if use5 else best_4bit_lut)(resid, 1.0)
        C = base_C + f_lut
        return C ^ ((C ^ T) & 1)

    def make_w9(base_V, use5=True):
        # C = 2*V + (T & 1) -> V_target = (ideal_C - (T & 1)) / 2
        resid = (ideal_C - (T & 1)) / 2.0 - base_V
        f_lut, _ = (best_5bit_lut if use5 else best_4bit_lut)(resid, 1.0)
        return 2 * (base_V + f_lut) + (T & 1)

    # --- W10 candidates (4 quad rows w12 inside mul3 + 1 tail row!) ---
    # 1. W10 + f5 + exact s13 (via -3*(s13>>1) inside mul3 + -2*(s13&1) in tail):
    tabs["W10_f5_s13ex"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1), use5=True)
    tabs["W10_f4_s13ex"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1), use5=False)
    # 2. W10 + f5 + exact s13 + (-2*c126) [1 bit in tail!]:
    tabs["W10_f5_s13ex_c126"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - 2*c126, use5=True)
    # 3. W10 + f5 + exact s13 + (-1*s14_3) [3 of r1..r5 at weight -1 in tail, or -2*(s14>>1)]:
    tabs["W10_f5_s13ex_r14h"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - 2*(s14 >> 1), use5=True)
    tabs["W10_f5_s13ex_r14_c126"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - 2*(s14 >> 1) - 2*c126, use5=True)
    # 4. W10 + f5 + exact s13 + EXACT round(0.75*s14) + c126:
    tabs["W10_f5_s13_s14_c126"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - np.rint(0.75*s14).astype(np.int64) - 2*c126, use5=True)
    # 5. W10 + f5 + CHEAP 3-AND s13 (-3*(q1&q2+q3&q4+q5&q6) - 2*(q1^q2) - 2*(q3^q4) - 2*(q5^q6) -> wait: put 3 pairs in tail?):
    tabs["W10_f5_qpop_c126"] = make_w10(3*w12 - 3*(qc1+qc2+qc3+qc4) - 2*uq - vq - 2*c126, use5=True)
    # 6. W10 + f5 + exact s13 + Z[6] linear term (-2*Z[6]):
    tabs["W10_f5_s13ex_z6_c126"] = make_w10(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - 2*c126 - 2*Z[6], use5=True)

    # --- W9 NO-SLOT candidates (C = 2*V + (T&1), 4 quad rows w11 inside mul3, C=5 CLEAN WIRES!!) ---
    # Remember: in V, exact weights are:
    #   w11: exact (3*w11)
    #   s12 (p1..p5): -1.5 each -> -3*(s12 >> 1) inside mul3 + -2*(s12 & 1) in tail! (ONLY 2 bits for s12>>1 in mul3!)
    #   s13 (q1..q6): -0.75 each -> -1*round(0.75*s13) OR -(s13 - (s13>>2)) in tail (3 bits: 0..5!)
    #   c126: -1*c126 in tail!
    #   s14 (r1..r5): -0.375 each -> -1*(s14 >> 1) in tail (only 0..2!)
    tabs["W9_f5_s12_s13"] = make_w9(3*w11 - 3*(s12 >> 1) - 2*(s12 & 1) - np.rint(0.75*s13).astype(np.int64), use5=True)
    tabs["W9_f5_s12_s13_c126"] = make_w9(3*w11 - 3*(s12 >> 1) - 2*(s12 & 1) - np.rint(0.75*s13).astype(np.int64) - c126, use5=True)
    tabs["W9_f5_s12_s13_z6_c126"] = make_w9(3*w11 - 3*(s12 >> 1) - 2*(s12 & 1) - np.rint(0.75*s13).astype(np.int64) - c126 - Z[6], use5=True)
    tabs["W9_f5_s12_s13_s14_c126"] = make_w9(3*w11 - 3*(s12 >> 1) - 2*(s12 & 1) - np.rint(0.75*s13).astype(np.int64) - (s14 >> 1) - c126, use5=True)
    # Super cheap W9: -3*(s12>>1) inside mul3, tail = -2*(s12&1) - (s13>>1)*2? Wait: -(s13 - (s13>>2)) is exact to 0.25!
    # Even cheaper: 4 of q1..q4 -> -(q1+q2+q3+q4) + (q1&q2&q3&q4) or -(q1+q2+q3+q4+q5+q6) + (s13>>2)
    tabs["W9_f5_s12_q4_c126"] = make_w9(3*w11 - 3*(s12 >> 1) - 2*(s12 & 1) - (q1+q2+q3+q4) - c126, use5=True)
    # W9 with exact 5-bit + s12>>1 inside mul3 + tail = f5 - 2*(s12&1) - round(0.75*s13) - round(0.375*s14) - c126:
    tabs["W9_f5_s12_s13_s14ex_c126"] = make_w9(3*w11 - 3*(s12 >> 1) - 2*(s12 & 1) - np.rint(0.75*s13).astype(np.int64) - np.rint(0.375*s14).astype(np.int64) - c126, use5=True)
    # W9 with f4 instead of f5:
    tabs["W9_f4_s12_s13_c126"] = make_w9(3*w11 - 3*(s12 >> 1) - 2*(s12 & 1) - np.rint(0.75*s13).astype(np.int64) - c126, use5=False)

    for nm, C in tabs.items():
        e = C - ideal_C
        P_all = np.arange(-262144, 262144, dtype=np.int64)
        U_all = 2 * P_all + C[(P_all >> 7) + 2048]
        coll = len(U_all) - len(np.unique(U_all))
        print(f"  {nm:26s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} coll={coll}")
    return tabs

def main():
    tabs = build_opt_tables()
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

    # Precompute DD7 P once for r1=0, r2=3!
    p_all = np.empty(N, np.int32)
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        d = 2 * q_all[sl].astype(np.int64) + 1
        a, _ = a38.div(d, 7, dr_all[sl].astype(np.int64), 5, 18, 5, 0, 0)
        p, _ = a38.div(d, 7, ~a, 8, 18, 2, 0, 3)
        p_all[sl] = p
    print(f"Precomputed DD7 (r1=0, r2=3) P in {time.time()-t0:.1f}s\n", flush=True)

    # Test EVERY table with fold=P (EXACT #44 saturate before HO -> k_live=3 in HO!!)
    # Also compare fold=U for ref_walsh and top winners!
    tests = [(nm, "P") for nm in tabs.keys()] + [("W9_f5_s12_s13_c126", "U"), ("W10_f5_s13ex_c126", "U")]
    for nm, fw in tests:
        C_tab = tabs[nm]
        mask = np.empty(N, np.int64)
        err = np.empty(N, np.int64)
        u_over = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64)
            q = q_all[sl].astype(np.int64)
            p = p_all[sl].astype(np.int64)
            cd = CODE[np.maximum(0, k - 7)]
            if fw == "P":
                p = p ^ cd
                u = 2 * p + C_tab[(p >> 7) + 2048]
            else:
                u = (2 * p + C_tab[(p >> 7) + 2048]) ^ cd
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
        print(f"{nm:26s} fold={fw} | ov={u_over} bad={fitres['fit']['bad']:6d} "
              f"margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)

if __name__ == "__main__":
    main()
