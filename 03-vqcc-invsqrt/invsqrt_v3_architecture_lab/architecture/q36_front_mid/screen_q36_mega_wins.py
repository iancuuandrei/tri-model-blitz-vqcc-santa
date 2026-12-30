# SPDX-License-Identifier: Apache-2.0
"""Mega 3,133,452-input screen for Q=36 m=7:
  Part 1: ALL (j6_cin, j7_cin) non-wrapping DIV1 rounding rules (j6_1 analogue on m=7!)
  Part 2: L=7 & L=8 (8+1!) curve simplifications (nh=6..0, 0-AND Walsh / 1-AND / 2-AND cubics, H>=0)
          on a15_m18 (0 extra T), a16_m18, a17_m18 (and best Part 1 frontend if found!).
  Part 3: Exact L=8 (8+1) carry structure (C in [0,4], A-partition, exact bit-dependency of c1, c2).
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
from numeric import main as m7_main
from router import observable
from diagnose_m7 import phase_cost, N_FULL
from verify_m7_taps_3m import solve_lp_full
from sweep_m7_telescoping import div1_m7_param, div2_m7_param


def build_h_custom(L, half_pairs, mag_vals, shift=-3, max_h=None, min_h=None, use_linlow=False):
    """Build h(t) with explicit list of i+j=13 half_pairs kept (subsets of [(1,12),(2,11),(3,10),(4,9),(5,8),(6,7)])."""
    B = 19 - L
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    w = np.full_like(t, 2048)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j < 13:
                w -= (z(i) ^ z(j)) << (13 - i - j)
    for (i, j) in half_pairs:
        if j <= B:
            w -= (z(i) ^ z(j))
    mag = (t ^ (t >> 31)) >> (B - 4)
    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mv = np.array(mag_vals, dtype=np.int64)
    cub = mv[mag] * sgn
    if use_linlow:
        g = ((mag >> 2) ^ (mag >> 1)) & 1
        cub = ((np.abs(cub) & -2) | g) * sgn
    h = w + cub + shift
    if max_h is not None:
        h = np.minimum(h, max_h)
    if min_h is not None:
        h = np.maximum(h, min_h)
    h ^= (h ^ t) & 1
    return h


def fast_eval_3m(k_all, q_all, P_all, L, h, base_ref, free_bias=True):
    B = 19 - L; half = 1 << (B - 1)
    H = (h & ~1) >> 1
    w0 = np.empty(N_FULL, dtype=np.int64)
    w1 = np.empty(N_FULL, dtype=np.int64)
    C_min = 999; C_max = -999; H_min = 9999; H_max = -9999
    for lo in range(0, N_FULL, 131072):
        hi = min(lo + 131072, N_FULL)
        p = P_all[lo:hi].astype(np.int64)
        q = q_all[lo:hi].astype(np.int64)
        k = k_all[lo:hi].astype(np.int64)
        hr = H[(p >> L) + half]
        ue = 2 * p + 2 * hr
        if ue.min() < -524288 or (ue | 1).max() >= 524288:
            return -10**18, -1, (0, 0), (0, 0), -1
        sf = int(np.sum((ue ^ p) < 0))
        if sf:
            return -10**17, -sf, (0, 0), (0, 0), -1
        cr = ((p & ((1 << L) - 1)) + hr) >> L
        H_min = min(H_min, int(hr.min())); H_max = max(H_max, int(hr.max()))
        C_min = min(C_min, int(cr.min())); C_max = max(C_max, int(cr.max()))
        y0, _ = m7_main(q, ue); y1, _ = m7_main(q, ue | 1)
        w0[lo:hi] = observable(y0, k); w1[lo:hi] = observable(y1, k)
    ref = base_ref["ref"]; tol = base_ref["tol"]
    e0 = ((w0.astype(np.uint64) << 28) - ref).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref).view(np.int64)
    m_rel, _, _, _, _, both = solve_lp_full([w0, w1], [e0, e1], tol, allow=True,
                                             free_bias=free_bias, fixed_mask=None if free_bias else 8589934562)
    sl_max = both.max(axis=0)
    wx = int(np.argmin(sl_max)) + 1
    return m_rel, wx, (H_min, H_max), (C_min, C_max), int(k_all[wx - 1])


def div1_m7_j567(Q, delta, j6_mode="s6", j7_mode="mux", adapt_upto=15):
    """Test non-wrapping j6/j7 rounding rules on m=7 F1=5 DIV1!"""
    F1 = 5
    U = imodel._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    wraps = 0

    def dig(pos, j):
        if pos == 13 - j: return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6: return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return np.zeros_like(U)

    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5:
            cin = dig(p - 1, j)
        elif j == 6:
            if j6_mode == "s6": cin = s[6]
            elif j6_mode == "1-s6": cin = 1 - s[6]
            elif j6_mode == "1-s5": cin = 1 - s[5]
            elif j6_mode == "s5": cin = s[5]
            elif j6_mode == "1-s4": cin = 1 - s[4]
            elif j6_mode == "s4": cin = s[4]
            elif j6_mode == "0": cin = 0
            elif j6_mode == "1": cin = 1
            elif j6_mode == "dm1": cin = dig(-4, 6)
        elif j == 7:
            if j7_mode == "mux": cin = np.where(s[7] == s[6], dig(-7, 7), dig(-6, 7))
            elif j7_mode == "s7": cin = s[7]
            elif j7_mode == "1-s7": cin = 1 - s[7]
            elif j7_mode == "dm1": cin = dig(-6, 7)
            elif j7_mode == "dm2": cin = dig(-7, 7)
            elif j7_mode == "0": cin = 0
            elif j7_mode == "1": cin = 1
        elif j <= adapt_upto:
            cin = np.where(s[j] == s[6], dig(-7, j), dig(-6, j))
        else:
            cin = dig(-6, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << 4) + (1 << 3)
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << 2
        elif j == 7: ext = ((s[6] ^ s[4]) << 1) + (s[6] ^ s[5])
        U_new = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        bits = 15 - j + F1
        lo_lim = -(1 << (bits - 1)); hi_lim = (1 << (bits - 1)) - 1
        wraps += int(np.sum((U_new < lo_lim) | (U_new > hi_lim)))
        if wraps > 0:
            return None, None, wraps
        U = imodel._wrap(U_new, bits)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U, 0


def main():
    t0 = time.perf_counter()
    base_ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    nr = np.load(HERE / "cache_nr_m7.npz")
    k_all, q_all, dr_all = nr["k"], nr["q"], nr["dr"]
    code_arr = np.array([0, 1, 2], dtype=np.int64)

    print("=== PART 1: SCAN ALL (j6_mode, j7_mode) NON-WRAPPING RULES ON ALL 3.13M ===", flush=True)
    # Fast filter on 65k corners + worst inputs first, then verify 0 wraps on ALL 3.13M!
    rng = np.random.default_rng(7)
    idx_sub = np.unique(np.r_[
        np.arange(0, 4096),
        np.arange(N_FULL - 4096, N_FULL),
        rng.integers(0, N_FULL, 60000),
    ])
    q_sub = q_all[idx_sub].astype(np.int64)
    dr_sub = dr_all[idx_sub].astype(np.int64)

    j6_modes = ["s6", "1-s6", "1-s5", "s5", "1-s4", "s4", "0", "1", "dm1"]
    j7_modes = ["mux", "s7", "1-s7", "dm1", "dm2", "0", "1"]
    survivors_j67 = []
    for m6 in j6_modes:
        for m7 in j7_modes:
            _, _, wr = div1_m7_j567(q_sub, dr_sub, m6, m7, adapt_upto=15)
            if wr == 0:
                # Verify ALL 3.13M wraps!
                wr_all = 0
                P_arr = np.empty(N_FULL, dtype=np.int32)
                for lo in range(0, N_FULL, 262144):
                    hi = min(lo + 262144, N_FULL)
                    s1, _, wr_c = div1_m7_j567(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), m6, m7, adapt_upto=15)
                    if wr_c > 0:
                        wr_all = wr_c; break
                    D_c = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
                    _, P_c, w2 = div2_m7_param(q_all[lo:hi].astype(np.int64), D_c, mux_upto=18)
                    if w2 > 0:
                        wr_all = w2; break
                    P_arr[lo:hi] = P_c
                if wr_all == 0:
                    h7 = build_h_custom(7, [(1,12),(2,11),(3,10),(4,9),(5,8),(6,7)], [0,0,0,1,1,3,4,6], shift=-3)
                    m_rel, wx, hr, cr, wk = fast_eval_3m(k_all, q_all, P_arr, 7, h7, base_ref, free_bias=True)
                    print(f"  [0-WRAP!] j6={m6:4s} j7={m7:4s} | 3.13M L7 rel={m_rel/1e6:+7.2f}M (wx={wx:7d}, k={wk})", flush=True)
                    survivors_j67.append((m6, m7, m_rel, P_arr if m_rel > 7e7 else None))
    print(f"Part 1 done ({len(survivors_j67)} zero-wrap rules) in {time.perf_counter()-t0:.1f}s\n", flush=True)

    # Precompute P_a15 and P_a17 (and P_a16)
    P_map = {}
    d5 = np.load(HERE / "cache_F1_5_F2_1.npz")
    P_map["a15"] = d5["P"]
    for au in (16, 17):
        P_arr = np.empty(N_FULL, dtype=np.int32)
        for lo in range(0, N_FULL, 262144):
            hi = min(lo + 262144, N_FULL)
            s1, _, wr = div1_m7_param(q_all[lo:hi].astype(np.int64), dr_all[lo:hi].astype(np.int64), adapt_upto=au)
            assert wr == 0
            D_c = imodel.div2_dividend(s1, np.zeros(hi - lo, dtype=np.int64)) ^ code_arr[np.maximum(0, k_all[lo:hi].astype(np.int64) - 7)]
            _, P_c, w2 = div2_m7_param(q_all[lo:hi].astype(np.int64), D_c, mux_upto=18)
            assert w2 == 0
            P_arr[lo:hi] = P_c
        P_map[f"a{au}"] = P_arr

    print("=== PART 2: L=7 & L=8 CURVE GOLDMINE ON ALL 3,133,452 INPUTS ===", flush=True)
    H6 = [(1,12),(2,11),(3,10),(4,9),(5,8),(6,7)]
    H5 = [(2,11),(3,10),(4,9),(5,8),(6,7)]
    H4 = [(2,11),(3,10),(4,9),(5,8)]
    H3 = [(2,11),(3,10),(4,9)]
    H2 = [(2,11),(3,10)]
    H1 = [(2,11)]
    H0 = []

    tests = [
        # --- L=7: drop half-bits + 0/1/2-AND cubics + H>=0 ---
        ("L7_nh6_00011346_sh-3",   7, H6, [0,0,0,1,1,3,4,6], -3, None, None, False),
        ("L7_nh6_00000246_sh-3",   7, H6, [0,0,0,0,0,2,4,6], -3, None, None, False),
        ("L7_nh6_00000246_sh-2",   7, H6, [0,0,0,0,0,2,4,6], -2, 2040, None, False),
        ("L7_nh6_00000246_Hge0",   7, H6, [0,0,0,0,0,2,4,6], -2, 2040, 0,    False),
        ("L7_nh6_00000044_sh-3",   7, H6, [0,0,0,0,0,0,4,4], -3, None, None, False),
        ("L7_nh6_00000046_sh-3",   7, H6, [0,0,0,0,0,0,4,6], -3, None, None, False),
        ("L7_nh6_00000244_sh-3",   7, H6, [0,0,0,0,0,2,4,4], -3, None, None, False),
        ("L7_nh6_00002246_sh-3",   7, H6, [0,0,0,0,2,2,4,6], -3, None, None, False),
        ("L7_nh6_00000000_sh-3",   7, H6, [0,0,0,0,0,0,0,0], -3, None, None, False),
        ("L7_nh5_00011346_sh-3",   7, H5, [0,0,0,1,1,3,4,6], -3, None, None, False),
        ("L7_nh4_00011346_sh-3",   7, H4, [0,0,0,1,1,3,4,6], -3, None, None, False),
        ("L7_nh3_00011346_sh-4",   7, H3, [0,0,0,1,1,3,4,6], -4, None, None, False),
        ("L7_nh3_00011346_sh-3",   7, H3, [0,0,0,1,1,3,4,6], -3, None, None, False),
        ("L7_nh3_00000246_sh-4",   7, H3, [0,0,0,0,0,2,4,6], -4, None, None, False),
        ("L7_nh2_00011346_sh-4",   7, H2, [0,0,0,1,1,3,4,6], -4, None, None, False),
        ("L7_nh1_00011346_sh-5",   7, H1, [0,0,0,1,1,3,4,6], -5, None, None, False),
        ("L7_nh0_00011346_sh-5",   7, H0, [0,0,0,1,1,3,4,6], -5, None, None, False),
        ("L7_nh0_00011346_sh-6",   7, H0, [0,0,0,1,1,3,4,6], -6, None, None, False),
        ("L7_nh0_00000246_sh-6",   7, H0, [0,0,0,0,0,2,4,6], -6, None, None, False),
        # --- L=8 (8+1!): drop half-bits + 0/1/2-AND cubics + H>=0 ---
        ("L8_nh5_00011246_sh-3",   8, H5, [0,0,0,1,1,2,4,6], -3, None, None, False),
        ("L8_nh5_00011246_Hge0",   8, H5, [0,0,0,1,1,2,4,6], -3, None, 0,    False),
        ("L8_nh5_00001246_sh-3",   8, H5, [0,0,0,0,1,2,4,6], -3, None, None, False),
        ("L8_nh5_00000246_sh-3",   8, H5, [0,0,0,0,0,2,4,6], -3, None, None, False),
        ("L8_nh5_00000246_Hge0",   8, H5, [0,0,0,0,0,2,4,6], -3, None, 0,    False),
        ("L8_nh5_00000246_sh-2",   8, H5, [0,0,0,0,0,2,4,6], -2, 2040, 0,    False),
        ("L8_nh5_00000044_sh-3",   8, H5, [0,0,0,0,0,0,4,4], -3, None, None, False),
        ("L8_nh4_00011246_sh-3",   8, H4, [0,0,0,1,1,2,4,6], -3, None, None, False),
        ("L8_nh3_00011246_sh-4",   8, H3, [0,0,0,1,1,2,4,6], -4, None, None, False),
        ("L8_nh3_00000246_sh-4",   8, H3, [0,0,0,0,0,2,4,6], -4, None, None, False),
        ("L8_nh2_00011246_sh-4",   8, H2, [0,0,0,1,1,2,4,6], -4, None, None, False),
        ("L8_nh0_00011246_sh-5",   8, H0, [0,0,0,1,1,2,4,6], -5, None, None, False),
        ("L8_nh0_00011246_sh-6",   8, H0, [0,0,0,1,1,2,4,6], -6, None, None, False),
        ("L8_nh0_00000246_sh-5",   8, H0, [0,0,0,0,0,2,4,6], -5, None, None, False),
    ]

    for fname in ("a15", "a17"):
        print(f"\n--- Frontend: {fname} (m18) ---", flush=True)
        P_arr = P_map[fname]
        for tname, L, hp, mv, sh, mxh, mnh, ll in tests:
            h = build_h_custom(L, hp, mv, shift=sh, max_h=mxh, min_h=mnh, use_linlow=ll)
            m_rel, wx, hr, cr, wk = fast_eval_3m(k_all, q_all, P_arr, L, h, base_ref, free_bias=True)
            tag = "GOLD" if m_rel > 5e7 else ("PASS" if m_rel > 2e7 else ("MARG" if m_rel > 0 else "FAIL"))
            print(f"  [{tag}] {fname}_{tname:24s} | H=[{hr[0]:+4d},{hr[1]:4d}] C=[{cr[0]:+d},{cr[1]}] | rel={m_rel/1e6:+7.2f}M (wx={wx:7d}, k={wk})", flush=True)

    print(f"\n=== PART 3: EXACT L=8 (8+1) CARRY STRUCTURE CHECK ON a17 L8_nh5_00000246_Hge0 ===", flush=True)
    P17 = P_map["a17"]
    h8 = build_h_custom(8, H5, [0,0,0,0,0,2,4,6], shift=-3, min_h=0)
    H8 = (h8 & ~1) >> 1
    T8 = P17.astype(np.int64) >> 8
    L8 = P17.astype(np.int64) & 255
    hr8 = H8[T8 + 1024]
    C8 = (L8 + hr8) >> 8
    T8_new = T8 + C8
    A_old = ((T8 ^ (T8 >> 31)) >> 9) & 1  # |T8| >= 512
    A_new = ((T8_new ^ (T8_new >> 31)) >> 9) & 1
    print(f"  Overall C8 values: {sorted(np.unique(C8).tolist())}")
    print(f"  A_old==0 -> C8 values: {sorted(np.unique(C8[A_old == 0]).tolist())}")
    print(f"  A_old==1 -> C8 values: {sorted(np.unique(C8[A_old == 1]).tolist())}")
    print(f"  A_new==0 -> C8 values: {sorted(np.unique(C8[A_new == 0]).tolist())}")
    print(f"  A_new==1 -> C8 values: {sorted(np.unique(C8[A_new == 1]).tolist())}")
    # Check if c2 == (~A_old)&(~c0) and c2 == (~A_new)&(~c0)!
    c0 = C8 & 1
    c2 = (C8 >> 2) & 1
    print(f"  c2 == (~A_old)&(~c0) mismatches: {int(np.sum(c2 != ((1 - A_old) & (1 - c0))))}")
    print(f"  c2 == (~A_new)&(~c0) mismatches: {int(np.sum(c2 != ((1 - A_new) & (1 - c0))))}")
    print(f"  Count of C8==4: {int(np.sum(C8 == 4))}, C8==0: {int(np.sum(C8 == 0))}")
    print(f"\nTotal time: {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
