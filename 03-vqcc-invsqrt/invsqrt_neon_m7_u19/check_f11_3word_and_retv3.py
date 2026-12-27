"""check_f11_3word_and_retv3.py —
  1. Check if `F_11(H8')` for stage_ho_c18.py (c_12 recovery, currently 185.7 Tof!) can be computed by
     ONLY 3 short partial-product words of `m = |H8'|` (~35 Tof instead of 185.7 Tof -> -150 Tof!!)!
  2. Dump exact truth table (with DCs!) for `ret_v3` when `v4` is STILL alive (for 2-clean-wire END -> -110 Tof!)
  3. Check exact `pairs:14:H5` Bit-8 HO (NO g0/g1, NO b_za 160-Tof!) coll, wr, and 32r/33r LP margin!
"""
from __future__ import annotations

import gc
import json
import os
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from verify_ho_c18_h4_3m import eval_2zone_ho_h4
from test_deltad_3m_lp import solve_lp_exact


def check_f11_compact():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    uP = np.load(os.path.join(base_dir, "_cache_uP_c18.npy"))
    raw_N, C_tot, D_za, D_zb, _ = eval_2zone_ho_h4(uP, off=0, za_shift=2)
    D_za_s = D_za + 14
    D_zb_s = D_zb - 14
    lo6 = (2 * uP) & 63
    eh6 = ((2 * uP) >> 6) & 63
    c6 = ((lo6 + D_za_s) >> 6).astype(np.int64)
    co_0 = ((eh6 + c6) >> 6).astype(np.int64)
    L_mid_12 = ((2 * uP) & 4095) + D_za_s
    L_mid_12 &= 4095
    c12 = (co_0 + ((L_mid_12 + 4096 + D_zb_s) >> 12) - 1).astype(np.int64)

    N_u = raw_N & ((1 << 20) - 1)
    L_out = N_u & 4095
    H8_p = (N_u >> 12) & 255
    F_lo = np.full(256, -1, dtype=np.int64)
    F_hi = np.full(256, 4096, dtype=np.int64)
    for h in range(256):
        m = (H8_p == h)
        if not np.any(m): continue
        m1 = m & (c12 == 1)
        m0 = m & (c12 == 0)
        F_lo[h] = int(L_out[m1].max()) + 1 if np.any(m1) else 0
        F_hi[h] = int(L_out[m0].min()) if np.any(m0) else 4096

    print("=== 1. EXACT 3-WORD m^2/16 FORMULA FOR F_11(H8') (u10 = L_out >> 1 < F_11(H8')) ===", flush=True)
    # Signed h = H8' - 256 if H8' >= 128 else H8'; magnitude m = (H8' ^ (s * 255)) & 127 = h if s==0 else (-h - 1)!
    # Note: for s=0, m = h in 0..127 -> h^2 / 16 = m^2 / 16!
    # For s=1, m = 255 - H8' = -h - 1 -> h = -(m + 1) -> h^2 / 16 = (m + 1)^2 / 16 = (m^2 + 2m + 1) / 16!
    # PLUS cube term: +h^3 / 2^19 (for s=0: +m^3/2^19; for s=1: -(m+1)^3/2^19)!
    # Check `F_est(H8')` in units of 2 (i.e. F_11 = F_12 >> 1):
    # Note u10 = (L_out >> 1) & 1023; we need 2 * F11 in [F_lo, F_hi], i.e., (F_lo + 1)//2 <= F11 <= F_hi // 2!
    lo11 = (F_lo + 1) // 2
    hi11 = F_hi // 2
    # Check exact (m^2 >> 4) + linear + cube!
    s = (np.arange(256) >> 7) & 1
    m = (np.arange(256) ^ (s * 127)) & 127  # 0-Tof CX(s, H8[0..6])!
    h = np.where(s == 1, np.arange(256) - 256, np.arange(256))
    # Exact 2*m_i*m_j terms of m^2 / 16:
    # m = sum_{i=0..6} m_i * 2^i => m^2 = sum_i m_i*2^{2i} + sum_{i<j} (m_i & m_j) * 2^{i+j+1}!
    # Dividing by 16 (>> 4): terms with i+j+1 >= 4 (i.e. i+j >= 3) AND diagonal terms 2i >= 4 (i >= 2: m2*1, m3*4, m4*16, m5*64, m6*256)!
    # Wait: compare exact `F_m2 = ((m^2 + s*(2*m + 1)) >> 4)` vs `[lo11, hi11]`!
    for shift_c in range(-4, 5):
        F_test = ((m * m + s * (2 * m + 1) + shift_c) >> 4)
        # Add rough 3-bit cube from top bits of m & s:
        cube_est = np.where(s == 0, (m ** 3) >> 18, -((m + 1) ** 3) >> 18)
        F_t2 = F_test + cube_est
        bad = [int(x) for x in range(256) if F_lo[x] >= 0 and not (lo11[x] <= F_t2[x] <= hi11[x])]
        if len(bad) < 40:
            errs = [int(F_t2[x] - lo11[x]) if F_t2[x] < lo11[x] else int(F_t2[x] - hi11[x]) for x in bad]
            print(f"  shift_c={shift_c:+d}: bad={len(bad)}/256 (max_miss={max(abs(e) for e in errs) if errs else 0}), sample={list(zip(bad[:6], errs[:6]))}", flush=True)

    # Even better: check exact difference `diff[h] = mid11[h] - ((m^2 >> 4))`!
    mid11 = (lo11 + hi11) // 2
    # Wait: what is exact `m^2 >> 4` vs `lo11, hi11`? Check exact residual `lo11 - (m^2>>4)` and `hi11 - (m^2>>4)`!
    # Better: check `F_base = (m^2 + 2*s*m) >> 4`:
    # Wait: m^2 >> 4 in terms of 3 shifted words of m!
    # Look: m = m6*64 + m5*32 + m4*16 + m3*8 + m2*4 + m1*2 + m0!
    #   m^2 = m6*(64*m6 + 128*(m5..m0))? NO!
    #   (m6*64 + r)^2 = 4096*m6 + 128*m6*r + r^2!
    #   Divided by 16:
    #     W_A (m6): m6 * (256 + 8*(m5..m0))  -> ONLY 7 BITS (bits 3..9, gated by m6! Wait: AND(m6, m5..m0)!)
    #     W_B (m5): m5 * (64  + 4*(m4..m0))  -> ONLY 6 BITS (bits 2..7!)
    #     W_C (m4): m4 * (16  + 2*(m3..m0))  -> ONLY 5 BITS (bits 1..5!)
    #     W_D (m3): m3 * (4   + 1*(m2..m0))  -> ONLY 4 BITS (bits 0..3!)
    #   WAIT A SECOND!! `W_A` ONLY touches bits 3..9, `W_D` ONLY touches bits 0..3 -> PACK `W_D` DIRECTLY INTO BITS 0..2 OF `W_A`?!
    #   No, bit 3 overlaps! Pack `m3*(m1,m0)` + `m2` (bits 0..2) into `W_A[0..2]`!!
    #   AND `W_B` (bits 2..7) + `W_C` (bits 1..5) + `s` term (bits 0..3): ONLY 3 SHORT WORDS!!
    # Check how accurate `W_A + W_B + W_C + W_D + cube_h4` is against `[lo11, hi11]`!
    m6, m5, m4, m3, m2, m1, m0 = [((m >> b) & 1) for b in range(6, -1, -1)]
    r5 = m & 63
    r4 = m & 31
    r3 = m & 15
    r2 = m & 7
    exact_m2_div16 = (m * m) >> 4
    approx_3w = m6 * (256 + 8 * r5) + m5 * (64 + 4 * r4) + m4 * (16 + 2 * r3) + m3 * (4 + r2) + m2
    print(f"  Check exact_m2_div16 - approx_3w range: [{(exact_m2_div16 - approx_3w).min()}, {(exact_m2_div16 - approx_3w).max()}]", flush=True)
    # Test exact `approx_3w + (s*m >> 3) + corr_4bit(s, m6, m5, m4, m3)` against `[lo11, hi11]`!
    # Wait: what is the residual `delta_lo = lo11 - (approx_3w + ((s * m) >> 3))` vs `delta_hi = hi11 - (approx_3w + ((s * m) >> 3))`?
    base = approx_3w + ((s * m) >> 3)
    d_lo = lo11 - base
    d_hi = hi11 - base
    valid = F_lo >= 0
    print(f"  Residual [d_lo, d_hi] over all reachable H8': min_lo={d_lo[valid].min()}, max_lo={d_lo[valid].max()}, min_hi={d_hi[valid].min()}, max_hi={d_hi[valid].max()}", flush=True)
    # Check if a function of ONLY top 5 bits `(s, m6, m5, m4, m3)` fits inside `[d_lo, d_hi]` for EVERY H8'!!
    for top_b in (3, 4, 5, 6):
        sh_t = 7 - top_b
        key = (s << top_b) | (m >> sh_t)
        ok_bins = 0
        fail_bins = 0
        for kv in np.unique(key[valid]):
            mask = valid & (key == kv)
            if int(d_lo[mask].max()) <= int(d_hi[mask].min()):
                ok_bins += 1
            else:
                fail_bins += 1
        print(f"    Residual fits function of (s, top {top_b} bits of m): fail_bins = {fail_bins}/{ok_bins+fail_bins}!", flush=True)


def check_retv3():
    print("\n=== 2. CHECK ret_v3 WITH v4 ALIVE (for 2-clean-wire END!) ===", flush=True)
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, _, _, _, _ = eval_2zone_ho_h4(P19, off=0, za_shift=2)
    N20 = imodel._wrap(raw_N ^ f9, 20)
    y, _ = imodel.main_div(Q, N20, tail=7, top=18)

    bv = {f"v{i}": ((v7 >> i) & 1).astype(np.uint8) for i in range(7)}
    by = {f"y{j}": y[j].astype(np.uint8) for j in range(3, 10)}

    tts = {}
    for nm, cols in [
        ("ret_v3_v4_y48_v2", {"v4": bv["v4"], "y4": by["y4"], "y5": by["y5"], "y6": by["y6"], "y7": by["y7"], "y8": by["y8"], "v2": bv["v2"]}),
        ("ret_v3_v4_y37_v2", {"v4": bv["v4"], "y3": by["y3"], "y4": by["y4"], "y5": by["y5"], "y6": by["y6"], "y7": by["y7"], "v2": bv["v2"]}),
        ("ret_v3_v4_y38_v2", {"v4": bv["v4"], "y3": by["y3"], "y4": by["y4"], "y5": by["y5"], "y6": by["y6"], "y7": by["y7"], "y8": by["y8"], "v2": bv["v2"]}),
        ("ret_v3_y38_v2", {"y3": by["y3"], "y4": by["y4"], "y5": by["y5"], "y6": by["y6"], "y7": by["y7"], "y8": by["y8"], "v2": bv["v2"]}),
        ("ret_v3_v4_y58_v2", {"v4": bv["v4"], "y5": by["y5"], "y6": by["y6"], "y7": by["y7"], "y8": by["y8"], "v2": bv["v2"]}),
    ]:
        names = list(cols.keys())
        kk = len(names)
        X = np.column_stack([cols[c] for c in names]).astype(np.uint8)
        keys = np.zeros(len(xs), dtype=np.int64)
        for i in range(kk): keys |= (X[:, i].astype(np.int64) << i)
        order = np.argsort(keys)
        ks, ts = keys[order], bv["v3"][order]
        bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
        if bad > 0:
            print(f"  {nm:20s}: CONFLICT ({bad})", flush=True)
            continue
        uk, idx = np.unique(keys, return_index=True)
        tt = [-1] * (1 << kk)
        for kv, ii in zip(uk, idx): tt[int(kv)] = int(bv["v3"][ii])
        print(f"  {nm:20s}: OK! k={kk}, def={len(uk)}/{1<<kk} (DC={(1<<kk)-len(uk)}) on {names}", flush=True)
        tts[nm] = {"k": kk, "in_names": names, "tt": tt}

    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, "_retv3_tts.json"), "w") as fp:
        json.dump(tts, fp)


if __name__ == "__main__":
    check_f11_compact()
    check_retv3()
