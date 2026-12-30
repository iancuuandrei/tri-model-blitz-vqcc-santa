# SPDX-License-Identifier: Apache-2.0
"""Test the HUGE discoveries we just made:
  1. L=8 (B=11, C in [0,4]!) and L=9 (B=10, C in [0,2]!) with NO edge overflow (sh=-3..-1, cap/walsh_max5)!
  2. F1=4 DIV1 (mux_stop=15,14,13,12; j6=s6) combined with L=7, L=8, L=9 and 0-AND Walsh cubics!
  3. Exact diagnosis of F2=0 DIV2 (which row wraps? can F2=0 work with wr=0 and rel_M > 0?)
  4. Check depth pruning (d=13, 12, 11) and nh pruning on L=7 and L=8!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
COUNCIL = ARCH / "council58"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

import imodel
from diagnose_m7 import div1_check, norm_root_m7, fast_relaxed_lp, phase_cost, N_FULL


def build_h_custom(L=8, depth=13, cubic="exact", shift=-3, max_h=None):
    """Build h(t) for m=7 with L in {7, 8, 9} and optional max_h cap (e.g. 2040 so U <= 524286!)."""
    B = 19 - L
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # Exact folded square for B bits:
    # Note: u_mid = sum_{j=1..B} (1-2*z(j)) * 2^(19-j)
    # u_mid^2 / 2^27 = sum_{i=1..B} 2^(11-2i) + 2 * sum_{i<j} (1-2*(z(i)^z(j))) * 2^(11-i-j)
    # Constant = 2048 - 2^(11-2*B) ... wait:
    # Notice: (1-2*z1)*(1-2*z2) = 1 - 2*(z1^z2).
    # For B=12 (L=7): max w (when all z(i)^z(j)=0) is 2048!
    # Wait: at t = +2047 (L=7), t_mid = 2047.5*128 = 262080, 2*t_mid^2/2^27 = 2046.99!
    # At t = +1020 (L=8), t_mid = 1020.5*256 = 261248, 2*t_mid^2/2^27 = 2034.0!
    # WAIT A SECOND! Why did build_h_curve give U_max = 524288 at L=8 sh=-3?!
    # CHECK w(t=1020) for L=8!!
    # For L=8, B=11, max |t|=1020 -> z(1)=0, t=1020 = 0b1111111100 -> ~t = 0b0000000011 -> z(10)=1, z(11)=1!
    # So z(i)^z(j)=1 for i in 1..9, j in {10,11} -> sum_{i=1..9, j in 10,11, i+j<=13}:
    #   j=10: i=1 (2^2=4), i=2 (2^1=2), i=3 (2^0=1) -> 7
    #   j=11: i=1 (2^1=2), i=2 (2^0=1) -> 3
    #   total drop = 10 -> w(1020) = 2038!
    #   Then cub(1020) = +7, sh = -3 -> h = 2038 + 7 - 3 = 2042!!
    #   And 2 * 261123 + 2042 = 522246 + 2042 = 524288!! (ONLY 2 ABOVE 524286!!)
    # Compare L=7 at t=2040 (261123 >> 7 = 2040 = 0b11111111000):
    #   z(10)=1, z(11)=1, z(12)=1 -> j=12 adds i=1 (2^0=1) -> drop=11 -> w(2040) = 2037!
    #   Then 2037 + 7 - 3 = 2041 -> &~1 = 2040 -> 522246 + 2040 = 524286!!
    # OH!! LITERALLY JUST 1 BIT (w(1020) is 2038 instead of 2037 because z(12) doesn't exist in L=8!!)!
    w = np.full_like(t, 2048)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= depth:
                w -= (z(i) ^ z(j)) << (13 - i - j)

    u4 = sum((1 - 2 * z(j)) * (2.0 ** (19 - j)) for j in range(1, min(5, B + 1)))
    cub_ex = np.rint(u4 ** 3 / (2.0 ** 54)).astype(np.int64)
    mag = (t ^ (t >> 31)) >> (B - 4)
    sgn = 1 - 2 * (t < 0).astype(np.int64)

    if cubic == "exact":
        cub = cub_ex
    elif cubic == "exact_cap5":
        cub = np.clip(cub_ex, -5, 5)
    elif cubic == "exact_cap6":
        cub = np.clip(cub_ex, -6, 6)
    elif cubic == "walsh6_0and":
        # [0, 0, 0, 0, 1, 3, 5, 7]
        cub = 7 - 4 * z(1) - 4 * z(2) - 2 * z(3) - 2 * (z(1) ^ z(2) ^ z(3)) - z(4) - (z(1) ^ z(2) ^ z(4))
    elif cubic == "walsh6_max5":
        # Pure 0-AND Walsh with max = 5!!
        # [0, 0, 0, 1, 2, 3, 4, 5] or [0, 0, 0, 0, 1, 3, 4, 5]?
        # Check: 6 - 3*z1 - 3*z2 - 2*z3 - 2*(z1^z2^z3) - z4 - (z1^z2^z4) -> wait:
        # At z1=0, mag=0..7:
        #   6 - 3*(1-A) - 2*(1-B) - 2*(A^B) - (1-D) - (A^D)
        # Wait: let's express in o1, o2, o3, o4, o123, o124!
        # o1+o2 = [0,0,0,0,2,2,2,2]
        # o3+o123 = [0,0,0,0,-2,-2,2,2]
        # o4+o124 = [0,0,0,0,-2,2,-2,2]
        # 1.5*(o1+o2) + 0.5*(o3+o123) + 0.5*(o4+o124) = [0,0,0,0,1,3,3,5] -> 5 - 3*z1 - 3*z2 - z3 - (z1^z2^z3) - z4 - (z1^z2^z4)
        # Wait: at z1=1 (negative t), o_S negates! So it's STILL ODD!
        cub = 5 - 3 * z(1) - 3 * z(2) - z(3) - (z(1) ^ z(2) ^ z(3)) - z(4) - (z(1) ^ z(2) ^ z(4))
    elif cubic == "walsh_even6":
        # [0, 0, 0, 0, 2, 2, 6, 6]
        cub = 6 - 4 * z(1) - 4 * z(2) - 2 * z(3) - 2 * (z(1) ^ z(2) ^ z(3))
    elif cubic == "walsh_even4":
        # [0, 0, 0, 0, 0, 2, 4, 4]? Wait: 1*(o1+o2) + 1*(o3+o123) = [0,0,0,0,0,0,4,4]
        cub = 4 - 2 * z(1) - 2 * z(2) - 2 * z(3) - 2 * (z(1) ^ z(2) ^ z(3))
    elif cubic == "walsh6_even":
        # [0, 0, 0, 0, 2, 2, 4, 6] -> 1.5*(o1+o2) + 0.5*(o3+o123) + ... no, let's do exact Walsh of [0,0,0,0,1,3,5,6] -> not odd-even
        # Try 6 - 3*z1 - 3*z2 - 2*z3 - 2*(z1^z2^z3) - z4 - (z1^z2^z4)? Wait:
        # At z1=0: 6 - 0 - 3(1-A) - 2(1-B) - 2(A^B) - (1-D) - (A^D)
        # Let's check: A=0 -> 6 - 3 - 2 + 2B - 2B - 1 + D - D = 0!!
        # A=1 -> 6 - 0 - 2 + 2B - 2(1-B) - 1 + D - (1-D) = 6 - 2 - 2 - 1 - 1 + 4B + 2D = 4B + 2D = [0, 2, 4, 6]!!
        # WHOA!! CHECK z1=1 (negative t):
        # z2=A, z3=B, z4=D (since for negative t, mag bit = z1^z_k ^ 1 = z_k!):
        # Wait: z1^z2^z3 = 1^A^B, z1^z2^z4 = 1^A^D:
        # 6 - 3 - 3A - 2B - 2(1-(A^B)) - D - (1-(A^D)) = -3A - 2B + 2(A^B) - D + (A^D)
        # If A=0: -2B + 2B - D + D = 0!!
        # If A=1: -3 - 2B + 2(1-B) - D + (1-D) = -4B - 2D = [0, -2, -4, -6]!!
        # OMG!! [0, 0, 0, 0, 0, 2, 4, 6] IS ALWAYS EVEN, ODD-SYMMETRIC, MAX = 6, AND 0 AND GATES!!
        # DIVIDE BY 2 (H units): 3 - (3*z1 + 3*z2)/2 ... wait 3*z1 + 3*z2 is integer in U,
        # in H units: (0,0,0,0, 0, 1, 2, 3) = A * (2*B + D)!!
        # WAIT A SECOND!! THAT'S LITERALLY `sgn * A * (2*B + D)` IN H-UNITS = `2 * sgn * A * (2*B + D)` IN U-UNITS!!
        # CHECK IT!! A*(2*B + D) = 2*(A&B) + (A&D) — OR AS 0-AND WALSH:
        # 6 - 3*z1 - 3*z2 - 2*z3 - 2*(z1^z2^z3) - z4 - (z1^z2^z4)!!
        # WAIT A SECOND! IS THAT REALLY TRUE?!
        # Let's verify: (1-z1)*(1-z2) = A (when z1=0), and z1*z2 = A (when z1=1)!
        # Let's test it!!
        cub = 6 - 3 * z(1) - 3 * z(2) - 2 * z(3) - 2 * (z(1) ^ z(2) ^ z(3)) - z(4) - (z(1) ^ z(2) ^ z(4))
    else:
        raise ValueError(cubic)

    h = w + cub + shift
    if max_h is not None:
        h = np.minimum(h, max_h)
    h ^= (h ^ t) & 1
    return h


def main():
    base_ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    rng = np.random.default_rng(2026)
    x_s = np.unique(np.r_[
        np.arange(1, 2049, dtype=np.int64),
        rng.integers(1, N_FULL + 1, 35000, dtype=np.int64),
    ])
    ref_s = base_ref["ref"][x_s - 1].astype(np.uint64)
    tol_s = base_ref["tol"][x_s - 1].astype(np.int64)
    k_s, q_s, dr_s = norm_root_m7(x_s)

    # Baseline P_b
    s_b, _ = imodel.div1(q_s, dr_s)
    D_b = imodel.div2_dividend(s_b, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
    z_b, _ = imodel.div2(q_s, D_b)
    _, P_b = imodel.quotient(z_b)

    # F1=4 P_f4
    s_f4, _, wr4 = div1_check(q_s, dr_s, F1=4, j6_cin="s6", j7_rule="mux_s6", mux_stop=15)
    assert wr4 == 0
    D_f4 = imodel.div2_dividend(s_f4, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
    z_f4, _ = imodel.div2(q_s, D_f4)
    _, P_f4 = imodel.quotient(z_f4)

    # F1=4 mux_stop=13, 14
    s_f4_14, _, wr4_14 = div1_check(q_s, dr_s, F1=4, j6_cin="s6", j7_rule="mux_s6", mux_stop=14)
    D_f4_14 = imodel.div2_dividend(s_f4_14, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
    _, P_f4_14 = imodel.quotient(imodel.div2(q_s, D_f4_14)[0])

    s_f4_13, _, wr4_13 = div1_check(q_s, dr_s, F1=4, j6_cin="s6", j7_rule="mux_s6", mux_stop=13)
    D_f4_13 = imodel.div2_dividend(s_f4_13, np.zeros_like(k_s)) ^ np.array([0, 1, 2])[np.maximum(0, k_s - 7)]
    _, P_f4_13 = imodel.quotient(imodel.div2(q_s, D_f4_13)[0])

    # Check F2=0 row-by-row wraps on D_b!
    print("=== 0. F2=0 ROW-BY-ROW WRAP CHECK ON BASE D_b ===")
    for j10 in ("z10", "dig", "1", "0"):
        for j11 in ("dig", "mux_1", "z11"):
            for j12 in ("mux_1", "dig_m1"):
                V = D_b.astype(np.int64).copy()
                z = {1: (V < 0).astype(np.int64)}
                def dig(pos, j):
                    i = pos - (9 - j)
                    if i == 0 or i == 8: return np.ones_like(V)
                    if 1 <= i <= 7: return (q_s >> (i - 1)) & 1
                    return np.zeros_like(V)
                wrow = {}
                for j in range(1, 18):
                    p = (9 - j) if j <= 9 else 0
                    T = np.zeros_like(V)
                    for pos in range(p, 19): T = T + (dig(pos, j) << pos)
                    if j <= 9: cin = 0
                    elif j == 10: cin = z[10] if j10 == "z10" else (dig(-1, 10) if j10 == "dig" else (1 if j10 == "1" else 0))
                    elif j == 11: cin = dig(-1, 11) if j11 == "dig" else (np.where(z[11] == 1, dig(-1, 11), dig(-2, 11)) if j11 == "mux_1" else z[11])
                    else: cin = np.where(z[j] == 1, dig(-1, j), dig(-2, j)) if j12 == "mux_1" else dig(-1, j)
                    Vn = V - (1 - 2 * z[j]) * (T + cin)
                    bits = 18 if j == 1 else 19 - j
                    nw = int(np.sum((Vn < -(1 << (bits - 1))) | (Vn >= (1 << (bits - 1)))))
                    if nw: wrow[j] = nw
                    V = imodel._wrap(Vn, bits)
                    z[j + 1] = (V < 0).astype(np.int64)
                if not wrow or max(wrow.values()) < 50:
                    z[19] = 1 - (V & 1)
                    _, Pf2 = imodel.quotient(z)
                    h = build_h_custom(L=7, depth=13, cubic="walsh6_0and", shift=-3, max_h=2040)
                    u = 2 * Pf2 + h[(Pf2 >> 7) + 2048]
                    m_rel = -10**18
                    if u.min() >= -524288 and u.max() < 524288:
                        m_rel, _ = fast_relaxed_lp(q_s, k_s, u & ~1, ref_s, tol_s, x_s)
                    print(f"  F2=0 j10={j10:3s} j11={j11:5s} j12={j12:6s} | wraps={wrow} | rel_M={m_rel:12,d}", flush=True)

    print("\n=== 1. L=7, L=8, L=9 WITH ZERO-OVERFLOW (walsh6_max5, walsh6_even, exact_cap5, walsh6_0and+cap) ===")
    for fname, P in [("BASE (F1=5, F2=1)", P_b), ("F1=4 mux15", P_f4), ("F1=4 mux14", P_f4_14), ("F1=4 mux13", P_f4_13)]:
        print(f"\n  --- {fname} (P_max={int(P.max())}) ---", flush=True)
        for L in (7, 8, 9):
            B = 19 - L; half = 1 << (B - 1)
            for depth in (13, 12, 11) if L <= 8 else (13, 12):
                for ctype in ("exact_cap5", "walsh6_0and", "walsh6_even", "walsh6_max5", "walsh_even6"):
                    if depth < 13 and ctype not in ("walsh6_even", "walsh6_max5"):
                        continue
                    for sh in (-3, -2, -1, 0):
                        # Test WITHOUT cap first (natural max_h=None), then WITH max_h=2040 if needed
                        h = build_h_custom(L=L, depth=depth, cubic=ctype, shift=sh, max_h=None)
                        u = 2 * P + h[(P >> L) + half]
                        cap_tag = "NOCAP"
                        if u.min() < -524288 or u.max() >= 524288:
                            h = build_h_custom(L=L, depth=depth, cubic=ctype, shift=sh, max_h=2040)
                            u = 2 * P + h[(P >> L) + half]
                            cap_tag = "cap2040"
                            if u.min() < -524288 or u.max() >= 524288:
                                continue
                        m_rel, _ = fast_relaxed_lp(q_s, k_s, u & ~1, ref_s, tol_s, x_s)
                        if m_rel > 0:
                            H = (h & ~1) >> 1
                            Hr = H[(P >> L) + half]
                            Cr = ((P & ((1 << L) - 1)) + Hr) >> L
                            print(f"    [PASS!] L={L} d={depth:2d} {ctype:12s} sh={sh:+2d} {cap_tag:7s} | H=[{int(Hr.min()):+d},{int(Hr.max())}] C=[{int(Cr.min())},{int(Cr.max())}] | rel_M={m_rel:11,d} | ph={phase_cost(m_rel):.3f} T", flush=True)


if __name__ == "__main__":
    main()
