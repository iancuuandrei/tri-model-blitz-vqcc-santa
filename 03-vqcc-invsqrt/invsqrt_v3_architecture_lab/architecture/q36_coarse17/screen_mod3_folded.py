# SPDX-License-Identifier: Apache-2.0
"""Screen 3 * S_folded(T) + residual(S13, S14) + tiny cubic across ALL 3,133,452 inputs!
Tests exact mod-3x sandwich curves:
  h_P(T) = 3 * (512 - S_{<=12} - floor((S13 + a14)/2)) + r_mod3 + cubic(T) + sh
where:
  - S_{<=12} = sum_{i+j <= 12} (z_i ^ z_j) * 2^{12 - i - j}  [4 triangular rows in w=9!]
  - S13 = sum_{i+j == 13} (z_i ^ z_j)  [6 pairs: (1,12)..(6,7)]
  - S14 = sum_{i+j == 14} (z_i ^ z_j)  [5 pairs: (2,12)..(6,8)]
  - cubic(T) = exact 3-bit folded unsigned cubic [0,0,0,1,1,3,4,7] * (1-2s) [IDENTICAL to skip/folded.py last_word!!]
    OR exact 4-bit folded cubic [0..10] * (1-2s)!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
PAIRCOST = ARCH / "paircost"
for _p in (HERE, SKIP, SKIP / "vendor", PAIRCOST):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import phase1_curve_screen as pcs
import pairroute


def build_mod3_folded_curves():
    t = np.arange(-2048, 2048, dtype=np.int64)
    B = 12
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # Exact S_{<=12} = 512 - sum_{i+j <= 12} (z_i^z_j) * 2^(11 - i - j)?
    # CHECK SCALE! At t = +2047: z_1 = 0, z_2..z_12 = 0 -> all z_i^z_j = 0 -> S = 512!
    # At t = 0: z_1 = 0, z_2..z_12 = 1 -> z_1^z_j = 1 for j=2..12 -> sum_{j=2..11} 2^(11-1-j) = 2^9+..+2^0 = 1023?
    # WAIT A SECOND! 2^(11 - 1 - 2) = 2^8 = 256! Sum_{j=2..10} 2^(10-j) = 256+128+64+32+16+8+4+2+1 = 511!
    # YES!! i+j <= 11 has weight 2^(11 - i - j) in [1..256], so sum_{j=2..10} = 511!!
    # Check: (1 - 2z_i)(1 - 2z_j) = 1 - 2(z_i^z_j)!
    # With t_norm = sum_{i=1}^{12} (1 - 2z_i) * 2^{-i}:
    #   t_norm^2 = sum_i 2^{-2i} + 2 * sum_{i<j} (1 - 2(z_i^z_j)) 2^{-i-j}
    #            = 1/3*(1 - 2^{-24}) + 2 * sum_{i<j} 2^{-i-j} - 4 * sum_{i<j} (z_i^z_j) 2^{-i-j}
    #            = 1 - 4 * sum_{i<j} (z_i^z_j) 2^{-i-j}!!
    # Therefore: 512 * t_norm^2 = 512 - sum_{i<j} (z_i^z_j) * 2^{11 - i - j}!!
    #   i+j = 3 -> 256
    #   ...
    #   i+j = 11 -> 1    (LAST integer weight in S_512!!)
    #   i+j = 12 -> 1/2  (5 pairs: (1,11),(2,10),(3,9),(4,8),(5,7)!)
    #   i+j = 13 -> 1/4  (6 pairs: (1,12),(2,11),(3,10),(4,9),(5,8),(6,7)!)
    #   i+j = 14 -> 1/8  (5 pairs: (2,12),(3,11),(4,10),(5,9),(6,8)!)
    # Multiply by 3 -> 1536 * t_norm^2 = 3 * (512 - S_{<=11}) - (3/2)*S12 - (3/4)*S13 - (3/8)*S14!
    # WHOA!! i+j <= 11 IS ONLY 4 ROWS (i=1: j=2..10 [9 bits], i=2: j=3..9 [7 bits], i=3: j=4..8 [5 bits], i=4: j=5..7 [3 bits], i=5: j=6 [1 bit])!
    # Let's verify 1536 * t_norm^2 vs exact (3/4) * p_mid^2 * 2^25!
    S11 = np.full_like(t, 512)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 11:
                S11 -= (z(i) ^ z(j)) << (11 - i - j)
    S12 = sum(z(i) ^ z(12 - i) for i in range(1, 6))       # 5 pairs, weight -3/2 P
    S13 = sum(z(i) ^ z(13 - i) for i in range(1, 7))       # 6 pairs, weight -3/4 P
    S14 = sum(z(i) ^ z(14 - i) for i in range(2, 7))       # 5 pairs, weight -3/8 P

    p_mid = (t.astype(float) + 0.5) / float(1 << 18)
    q_ex = (2.0**26) * 0.375 * p_mid * p_mid
    c_ex = (2.0**26) * 0.3125 * p_mid * p_mid * p_mid

    # Check exactness of 3*S11 - 1.5*S12 - 0.75*S13 - 0.375*S14 vs q_ex!
    err_exact = (3 * S11 - 1.5 * S12 - 0.75 * S13 - 0.375 * S14) - q_ex
    print(f"Check 3*S11 - 1.5*S12 - 0.75*S13 - 0.375*S14 - q_ex: [{err_exact.min():.4f}, {err_exact.max():.4f}]", flush=True)

    # Cubics:
    # c3_fold: 3-bit top magnitude (tabs >> 8 in 0..7) -> [0, 0, 0, 1, 2, 3, 5, 8] * (1-2s) (ONLY 3 bits + s!)
    top3 = tabs >> 8
    c3_lut = np.array([0, 0, 0, 1, 2, 4, 6, 9], dtype=np.int64)
    c3_mag = c3_lut[top3]
    c3 = np.where(s == 0, c3_mag, -c3_mag)
    # skip's exact 3-bit cubic [0,0,0,1,1,3,4,7] scaled? Wait: max cubic in P-units is 10.0 at t=2047!
    # Check 4-bit top magnitude (tabs >> 7 in 0..15):
    top4 = tabs >> 7
    a4 = (top4.astype(float) + 0.5) / 16.0 / 128.0
    c4_mag = np.rint((2.0**26) * 0.3125 * a4**3).astype(np.int64)
    c4 = np.where(s == 0, c4_mag, -c4_mag)
    # Check 2-AND cubic (same cost as skip's last_word! top3 = A, B, D -> A&B, A&D):
    # Note: top3 in 0..7: 0,0,0,0, 1,3,5,8 -> A=bit2, B=bit1, D=bit0 -> A*(1 + 2*D + 2*B + 2*(B&D) + B)?
    # Even simpler: c_3b_lin = A * (1 + 2*B + 2*D + 3*(B&D)) -> [0,0,0,0,1,3,3,8]? No, [0,0,0,0,2,4,6,9] = A*(2 + 2*D + 4*B + (B&D))!
    # Check error of c3 and c4 vs c_ex:
    print(f"Cubic err: c3=[{(c3-c_ex).min():.2f},{(c3-c_ex).max():.2f}], c4=[{(c4-c_ex).min():.2f},{(c4-c_ex).max():.2f}]", flush=True)

    curves = {}
    # 1. Exact 3*(S11 - floor((S12 + floor(S13/2))/2)) + r_mod3 + cubic!
    # Look! Let K = S12 + floor(S13/2) + b13_? Wait:
    #   3*S11 - 3/2 * S12 - 3/4 * S13
    #   = 3*(S11 - (S12 >> 1)) - (3/2)*(S12 & 1) - (3/4)*S13!
    #   Notice: (S12 & 1) is PURELY LINEAR (0 ANDs: z1^z11^z2^z10^...^z5^z7)!
    #   And if we fold S13 >> 1 into S12:
    #   Let q13 = S13 >> 1 (0..3), r13 = S13 & 1 (LINEAR! 0 ANDs!).
    #   Then 3*S11 - 3/2*(S12 + q13) - 3/4*r13
    #   = 3*(S11 - ((S12 + q13) >> 1)) - 2*((S12 + q13) & 1) + 0.5*((S12+q13)&1) - 0.75*r13!
    #   WAIT A SECOND!! Look at `((S12 + q13) & 1)`: ONLY 1 bit `rem` (takes -1 or -2 in MUL3 as `r0` or `r1`!!)!
    #   Even simpler: S12 + (S13 >> 1) has `q_in = (S12 + (S13 >> 1)) >> 1` (0..4) fed into the 4 rows' carry-ins,
    #   and `r_bit = (S12 + (S13 >> 1)) & 1` fed into MUL3 (as `-2*r_bit` or `-1*r_bit`), PLUS `r13 = S13 & 1` (LINEAR! `-1*r13`)!!
    q13 = S13 >> 1
    r13 = S13 & 1
    M_sum = S12 + q13
    q_in = M_sum >> 1
    r_m = M_sum & 1

    # Variant A: pure S12 only (NO S13 at all! 5 pairs -> 2 MAJs!), -2*(S12&1) + c3/c4!
    curves["S11_S12_r2_c3"] = 3 * (S11 - (S12 >> 1)) - 2 * (S12 & 1) + c3
    curves["S11_S12_r2_c4"] = 3 * (S11 - (S12 >> 1)) - 2 * (S12 & 1) + c4
    curves["S11_S12_r1_c4"] = 3 * (S11 - (S12 >> 1)) - 1 * (S12 & 1) + c4
    # Variant B: S12 + (S13 >> 1) (ONLY 2 MAJs for S13>>1? Wait: 6 bits -> 3-bit popcount = 3 MAJs!), r_m in MUL3 + r13 linear!
    curves["S11_S12_q13_r2_c3"] = 3 * (S11 - q_in) - 2 * r_m + c3
    curves["S11_S12_q13_r2_c4"] = 3 * (S11 - q_in) - 2 * r_m + c4
    curves["S11_S12_q13_r1_r13_c3"] = 3 * (S11 - q_in) - 1 * r_m - 1 * r13 + c3
    curves["S11_S12_q13_r2_r13_c3"] = 3 * (S11 - q_in) - 2 * r_m - 1 * r13 + c3
    curves["S11_S12_q13_r2_r13_c4"] = 3 * (S11 - q_in) - 2 * r_m - 1 * r13 + c4
    # Variant C: rounded q13 = (S13 + 1) >> 1 (biases S13 nicely!) + -2*r_m + c3/c4 (NO r13 needed!)
    M2 = S12 + ((S13 + 1) >> 1)
    curves["S11_S12_q13r_r2_c3"] = 3 * (S11 - (M2 >> 1)) - 2 * (M2 & 1) + c3
    curves["S11_S12_q13r_r2_c4"] = 3 * (S11 - (M2 >> 1)) - 2 * (M2 & 1) + c4
    curves["S11_S12_q13r_r1_c4"] = 3 * (S11 - (M2 >> 1)) - 1 * (M2 & 1) + c4
    # Variant D: EXACT half-bit S_10b = 2*S11 - S12 - q13 -> 3*S_10b >> 1 + c3/c4!
    # Wait: (3 * (2*S11 - S12 - q13) + 1) >> 1 == 3*S11 - ((3*(S12 + q13)) >> 1)!
    # Notice: (3*M_sum) >> 1 == 3*(M_sum >> 1) + (M_sum & 1) + ((M_sum & 1)>>1)!!
    # Wait: for M_sum even: 3*(M/2). For M_sum odd (2k+1): 3k + 1.5 -> round to 3k+1 or 3k+2!
    # That IS literally r1 or r2 above!!
    # Variant E: Include S14 >> 2 (or (S13 + (S14>>1)) >> 1)!
    M3 = S12 + ((S13 + (S14 >> 1) + 1) >> 1)
    curves["S11_S12_13_14_r2_c3"] = 3 * (S11 - (M3 >> 1)) - 2 * (M3 & 1) + c3
    curves["S11_S12_13_14_r2_c4"] = 3 * (S11 - (M3 >> 1)) - 2 * (M3 & 1) + c4
    # Variant F: ZERO-AND Walsh cubic w4 / w6 + S11_S12_q13_r2!
    s1, s2, s3, s4 = [1 - 2 * z(i) for i in range(1, 5)]
    cw4 = 3 * s1 + 2 * s2 + 1 * s3 + (s1 * s2 * s3)
    cw6 = (5 * s1 + 4 * s2 + 2 * s3 + 1 * s4 + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4) - 1) >> 1
    curves["S11_S12_q13r_r2_cw4"] = 3 * (S11 - (M2 >> 1)) - 2 * (M2 & 1) + cw4
    curves["S11_S12_q13r_r2_cw6"] = 3 * (S11 - (M2 >> 1)) - 2 * (M2 & 1) + cw6
    curves["S11_S12_q13_r1_r13_cw6"] = 3 * (S11 - q_in) - 1 * r_m - 1 * r13 + cw6

    for k_n, v in curves.items():
        d = v - (q_ex + c_ex)
        print(f"  {k_n:26s}: err=[{d.min():+6.2f}, {d.max():+6.2f}] span={d.max()-d.min():5.2f} std={d.std():.3f}", flush=True)
    return curves


def main():
    t0 = time.time()
    curves = build_mod3_folded_curves()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(float)) - 1.0)

    fronts = [
        ("F5_dm1+D2_m18", 5, "dm1", 18, 482.5),
        ("F6_dm1+D2_m15", 6, "dm1", 15, 488.0),
        ("F6_dm1+D2_m16", 6, "dm1", 16, 490.0),
        ("F5_mux+D2_m17", 5, "mux", 17, 502.0),
    ]
    fronts_data = {}
    for fn, F1, m1, mu2, fcost in fronts:
        D, w1 = pd.div1_lin_tuned(q, delta, 18, F1, m1, "1ms")
        assert not w1
        P, w2 = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", mu2)
        assert not w2
        fronts_data[fn] = (P, fcost)

    res_all = []
    for name, hp in curves.items():
        print(f"\n=== {name} ===", flush=True)
        for fn, (P, fcost) in fronts_data.items():
            T = P >> 7
            T0 = T & 1
            best = None
            for sh in range(-3, 5):
                hp2 = hp + sh
                H = P + hp2[T + 2048]
                if int(H.max()) > 262143 or int(H.min()) < -262144:
                    continue
                if int(np.sum((H ^ P) < 0)) > 0:
                    continue
                eU = (2 * H + T0) - u_id
                sp = float(eU.max() - eU.min())
                cen = float(max(abs(eU.min()), abs(eU.max())))
                if best is None or cen < best[0]:
                    best = (cen, sp, sh, hp2, H)
            if best is None:
                continue
            cen, sp, sh, hp2, H = best
            if sp > 16.5:
                print(f"  [{fn:15s}] SKIP sh={sh:+d} span={sp:5.2f}", flush=True)
                continue
            U = (2 * H + T0) ^ code_k
            y0, _ = ps.skip_main(q, U)
            if int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26)))):
                continue
            w0 = pairroute.observable(y0, k)
            m33, ch33, _ = ps.solve_lp_exact(w0, off, target, tol, 33)
            y1, _ = ps.skip_main(q, U ^ 1)
            w1 = pairroute.observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med = int(np.median(e0))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
            mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
            m32, ch32 = (-1, 999.0)
            if mr33 > 90_000_000:
                m32, ch32, _ = ps.solve_lp_exact(wb, off, target, tol, 32)
            props = pcs.check_lift_recover_props(hp2, L=7) if (m33 > 0 or mr33 > 0) else {}
            tag = "WIN!" if (m33 > 0 or mr33 > 0) else "FAIL"
            print(
                f"  [{fn:15s}] {tag} sh={sh:+d} sp={sp:5.2f} | "
                f"33={m33/1e6:+6.1f}M({ch33:6.2f}T) R33={mr33/1e6:+6.1f}M({chr33:6.2f}T) R32={m32/1e6:+5.1f}M | {props}",
                flush=True,
            )
            res_all.append(dict(
                name=name, front=fn, fcost=fcost, sh=sh, span=round(sp, 3),
                m33=int(m33), ch33=round(ch33, 4), mr33=int(mr33), chr33=round(chr33, 4),
                m32=int(m32), ch32=round(ch32, 4), props=props,
            ))

    (HERE / "screen_mod3_folded_results.json").write_text(json.dumps(res_all, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
