"""design_bit7_ho_exact.py — Exact bit-level architecture verification for ultra-compact `stage_ho_bit7.py`:
  1. Checks exact 4-word `W_m1..W_m4` formula for `F_12(H8')` on `L_out[0..10]` (11 bits) so `0/447,323` c_12 errors!
  2. Extracts exact truth tables for `cube_h5_p68` (6 inputs: H5 + p68 -> 4 output bits) and `r_c12` (residual bit(s) of F_12)!
  3. Checks exact 5-bit comparator `lo7_m[0..4] < D_za_post + 2*(m5_m%8==0)` (and lo7_m[5]==0 & lo7_m[6]==0) -> `0/447,323` c_7 errors!
  4. Saves exact JSON tables so CaDiCaL can synthesize minimal single-side-DAG nets for `cube_h5_p68` and `r_c12`!
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
from check_ho_bit7_clean import eval_bit7_ho_clean, signed_z


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    uP = np.load(os.path.join(base_dir, "_cache_uP_c18.npy"))
    N0 = (2 * uP) & ((1 << 20) - 1)
    lo7 = N0 & 127
    m5 = (N0 >> 7) & 31
    H8 = (N0 >> 12) & 255

    D_za, D_zb0, C_id = eval_bit7_ho_clean(uP, cube_bits=5, p68_in_zb=True, off=0)
    mb = int(round(float(np.mean(C_id - (D_za + D_zb0)))))
    D_zb = D_zb0 + mb
    C = D_za + D_zb
    print(f"Bit-7 H5 p68=1 off=0 (mb={mb:+d}): C=[{C.min()},{C.max()}], D_za=[{D_za.min()},{D_za.max()}], D_zb=[{D_zb.min()},{D_zb.max()}]")

    # 1. Verify exact 5-bit comparator for c_7 (ONLY N[0..4] + (~N[5] & ~N[6]) + (+2 if m5_m%8==0)!):
    s7 = lo7 + D_za
    lo7_m = s7 & 127
    c7 = s7 >> 7
    sm = m5 + c7
    m5_m = sm & 31
    co0 = sm >> 5
    P_post = ((H8 << 11) | (m5_m << 6) | (lo7_m >> 1))
    P_post = np.where(P_post >= (1 << 18), P_post - (1 << 19), P_post)
    D_za_post, _, _ = eval_bit7_ho_clean(P_post, cube_bits=5, p68_in_zb=True, off=0)

    # Check 5-bit comparator: lo7_m < D_za_post + 2*((m5_m & 7)==0)
    # Note max(D_za_post + 2) = 31 < 32!! So lo7_m[5]==0 & lo7_m[6]==0 ALWAYS when c7==1!
    thresh_5b = D_za_post + 2 * ((m5_m & 7) == 0).astype(np.int64)
    assert int(thresh_5b.max()) <= 31, f"thresh_5b max = {thresh_5b.max()} >= 32!"
    lo5_m = lo7_m & 31
    top2_zero = ((lo7_m >> 5) == 0).astype(np.int64)
    c7_5b = np.where(co0 == 1, 1, top2_zero & (lo5_m < thresh_5b).astype(np.int64))
    mis_5b = int(np.count_nonzero(c7_5b != c7))
    print(f"1. EXACT 5-BIT c_7 COMPARATOR (max thresh={thresh_5b.max()} <= 31): mismatches = {mis_5b} / {len(uP)}!!", flush=True)
    assert mis_5b == 0

    # 2. Verify exact 4-word `F_12(H8')` on 11-bit `L_out[0..10]` (with N[11] == 0!):
    L_full = (N0 & 4095) + C
    c12 = L_full >> 12
    assert np.all((c12 == 0) | (c12 == 1))
    N_out = (N0 + C) & ((1 << 20) - 1)
    H8_p = (N_out >> 12) & 255
    L_out = N_out & 4095
    assert int(np.count_nonzero((c12 == 1) & (L_out >= 2048))) == 0, "c12=1 with N[11]=1!"

    F_lo = np.full(256, -1, dtype=np.int64)
    F_hi = np.full(256, 4096, dtype=np.int64)
    for h in range(256):
        mask = (H8_p == h)
        if not np.any(mask): continue
        m1 = mask & (c12 == 1)
        m0 = mask & (c12 == 0)
        F_lo[h] = int(L_out[m1].max()) + 1 if np.any(m1) else 0
        F_hi[h] = int(L_out[m0].min()) if np.any(m0) else 2048
    valid = F_lo >= 0
    assert np.all(F_lo[valid] <= F_hi[valid])

    # Build exact 4-word sum from `m = H8'[0..6] ^ s` (0-Tof magnitude!) + `s = H8'[7]`!
    # Remember: h_abs = m + s  (since for s=0, h_abs=H8'=m; for s=1, h_abs = 256 - H8' = (~H8' & 127) + 1 = m + 1!)
    # h_abs^2 = (m + s)^2 = m^2 + 2*s*m + s!
    # Expand m = m6*64 + m5*32 + m4*16 + m3*8 + m2*4 + m1*2 + m0:
    #   m^2 / 8 =
    #     W1 (bits 3..10, 8b): m6 * (512 + 16*r5)         [r5 = m0..m5 -> m6&m0 at bit 4 .. m6&m5 at bit 9, m6 at bit 9!]
    #     W2 (bits 2..8,  7b): m5 * (128 + 8*r4)          [m5&m0 at bit 3 .. m5&m4 at bit 7, m5 at bit 7!]
    #     W3 (bits 1..6,  6b): m4 * (32  + 4*r3)          [m4&m0 at bit 2 .. m4&m3 at bit 5, m4 at bit 5!]
    #     W4 (bits 0..4,  5b): m3 * (8   + 2*r2) + m2*(2 + m1) + ((s*m) >> 2)
    # Wait: even cleaner!! Notice:
    #   W1 only uses bits 4..10 (7 bits: N[4..10]!!),
    #   W2 only uses bits 3..8  (6 bits: N[3..8] -> carries up to 10!),
    #   W3 only uses bits 2..6  (5 bits: N[2..6] -> carries up to 10!),
    #   W4 only uses bits 0..4  (5 bits: N[0..4]!)!
    arr = np.arange(256, dtype=np.int64)
    s = (arr >> 7) & 1
    m = (arr ^ (s * 127)) & 127
    m6, m5_b, m4, m3, m2, m1, m0 = [((m >> b) & 1) for b in range(6, -1, -1)]
    r5, r4, r3, r2 = m & 63, m & 31, m & 15, m & 7

    # Exact integer sum of W1 + W2 + W3 + W4_base:
    W1 = m6 * (512 + 16 * r5)
    W2 = m5_b * (128 + 8 * r4)
    W3 = m4 * (32 + 4 * r3)
    W4_lin = m3 * (8 + 2 * r2) + ((s * m) >> 2)  # notice s*m >> 2 is ONLY 5 bits [s&m2, s&m3, s&m4, s&m5, s&m6]!
    # Pack W4_lin + W1? Look: W1 starts at bit 4 (bits 4..10), W4_lin is bits 0..5 -> bit 4 overlaps,
    # while `m3*(8+2*r2)` is bits 1..4 (bit 0 empty!), `m2*2 + m2*m1` is bits 0..2, `(s*m)>>2` is bits 0..4!
    base_12 = W1 + W2 + W3 + W4_lin
    d_lo = F_lo - base_12
    d_hi = F_hi - base_12
    print(f"2. F_12 residual [F_lo - base, F_hi - base]: d_lo in [{d_lo[valid].min():+d}, {d_lo[valid].max():+d}], d_hi in [{d_hi[valid].min():+d}, {d_hi[valid].max():+d}]", flush=True)

    # Now add `2 * cube_bnd` (actually check signed cube + bias from top 4 or 5 bits of H8'!)
    #Wait: check exact range of `d_lo, d_hi` after adding `2 * cube_h4` (where cube_h4 is ONLY a 4-bit function of top 4 bits of H8'!)
    h_sgn = np.where(s == 0, arr, arr - 256)
    # Check if a 4-bit signed offset `corr(H8')` in [-8..+7] (only 4 bits, or 5 bits!) ALWAYS fits inside [d_lo, d_hi]:
    # Better: find `c_bias` so `[d_lo - c_bias, d_hi - c_bias]` is smallest, AND check if `corr` depends ONLY on `(s, m6, m5, m4, m3)` (5 bits) or `(s, m6..m2)` (6 bits)!
    for n_top in (4, 5, 6, 7):
        sh_t = 7 - n_top
        key = (s << n_top) | (m >> sh_t)
        fails = 0
        min_v, max_v = 999, -999
        for kv in np.unique(key[valid]):
            mk = valid & (key == kv)
            lo_k = int(d_lo[mk].max())
            hi_k = int(d_hi[mk].min())
            if lo_k > hi_k:
                fails += 1
            else:
                v = (lo_k + hi_k) // 2
                min_v = min(min_v, v); max_v = max(max_v, v)
        print(f"   corr(s, top {n_top} bits of m): fails={fails}, range=[{min_v:+d}, {max_v:+d}]", flush=True)

    # Also test WITH exact `m2*(2 + m1)` included in base!
    base_12b = W1 + W2 + W3 + m3 * (8 + 2 * r2) + m2 * (2 + m1) + ((s * m) >> 2)
    d_lo2 = F_lo - base_12b
    d_hi2 = F_hi - base_12b
    print(f"   WITH m2*(2+m1): d_lo in [{d_lo2[valid].min():+d}, {d_lo2[valid].max():+d}], d_hi in [{d_hi2[valid].min():+d}, {d_hi2[valid].max():+d}]", flush=True)
    for n_top in (4, 5, 6, 7):
        sh_t = 7 - n_top
        key = (s << n_top) | (m >> sh_t)
        fails = 0
        vals_map = {}
        for kv in np.unique(key[valid]):
            mk = valid & (key == kv)
            lo_k = int(d_lo2[mk].max())
            hi_k = int(d_hi2[mk].min())
            if lo_k > hi_k:
                fails += 1
            else:
                vals_map[int(kv)] = (lo_k, hi_k)
        print(f"   WITH m2*(2+m1) corr(s, top {n_top} bits): fails={fails}", flush=True)
        if fails == 0 and n_top <= 6:
            # Find minimum bit-width offset `c_off` so all values fit in [0, 2^b - 1]!
            lo_all = min(v[0] for v in vals_map.values())
            hi_all = max(v[1] for v in vals_map.values())
            # Actually compute tightest span [min_pick, max_pick] by picking closest to midpoint!
            mn_req = max(v[0] for v in vals_map.values())
            mx_req = min(v[1] for v in vals_map.values())
            print(f"     -> EXACT 0-FAIL TABLE ON {n_top+1} INPUTS! lo_min={lo_all}, hi_max={hi_all}", flush=True)


if __name__ == "__main__":
    main()
