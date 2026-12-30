# SPDX-License-Identifier: Apache-2.0
"""Screen the BREAKTHROUGH `f0`-augmented w=10 Mod-3x Sandwich wrapping `folded.py`!

Exact arithmetic identity:
  Start with [f0=0, L[0..6], c0=0, c1=0] (10 bits, 0.5-P-unit resolution!):
  1. DIV3_from_zero on [L[0..6], c0, c1] (w=9, f0=0 untouched -> 12.00 T!) -> holds 3^-1 * (2*L) mod 1024.
  2. Add S_1024(T) + cub_1024(T) into [f0, L[0..6], c0, c1] (EXACT 4-row folded.py + tiny last_word!):
       S_1024(T) = 1024 - sum_{i+j<=12} (z_i^z_j)*2^(12-i-j) - floor((S13 + a14)/2)
       cub_1024(T) in [-7, +7] (3-bit folded unsigned cubic [0,0,0,1,1,2,4,6] or [0,0,0,1,1,3,4,7] * (1-2s)!)
     Register holds 3^-1 * (2*L) + S_1024(T) + cub_1024(T) mod 1024!
  3. MUL3_2pass on [f0, L[0..6], c0, c1] (w=10 -> 24.25 T!):
     Register now holds:
       2*L + 3*(S_1024(T) + cub_1024(T)) mod 1024!
     Look at bit 0 (f0):
       f0_out = (S_1024(T) + cub_1024(T)) & 1  (DEPENDS ONLY ON T, ZERO DEPENDENCE ON L!!)
     Look at bits 1..9 ([L_out[0..6], c0, c1]):
       (2*L + 3*(S_1024 + cub_1024)) >> 1 = L + floor(3*(S_1024 + cub_1024) / 2) mod 512!!
     -> H_P(T) = floor(3 * (S_1024(T) + cub_1024(T)) / 2)!!
  4. HMR(f0) + pay f0_out(T) -> frees f0 cleanly before LIFT!
  5. LIFT (unsigned 4-bit C in [0, 12] -> T[0..10]) + RECOVER!

Tests ALL variants across ALL 3,133,452 inputs!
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


def build_f0_sandwich_curves():
    t = np.arange(-2048, 2048, dtype=np.int64)
    B = 12
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # Exact 1024 * t_norm^2 = 1024 - sum_{i<j} (z_i^z_j) * 2^{12 - i - j}
    #   i+j <= 12 -> INTEGER bits (weights 512 down to 1 -> 4 rows i=1..4 + (5,6)=2 + (5,7)=1!)
    #   i+j == 13 -> 6 pairs: (1,12),(2,11),(3,10),(4,9),(5,8),(6,7), weight -1/2 each!
    #   i+j == 14 -> 5 pairs: (2,12),(3,11),(4,10),(5,9),(6,8), weight -1/4 each!
    S12 = np.full_like(t, 1024)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 12:
                S12 -= (z(i) ^ z(j)) << (12 - i - j)
    S13 = sum(z(i) ^ z(13 - i) for i in range(1, 7))       # 6 pairs
    S14 = sum(z(i) ^ z(14 - i) for i in range(2, 7))       # 5 pairs

    p_mid = (t.astype(float) + 0.5) / float(1 << 18)
    q_ex = (2.0**26) * 0.375 * p_mid * p_mid
    c_ex = (2.0**26) * 0.3125 * p_mid * p_mid * p_mid

    # 3-bit folded cubics in S_1024 units (multiplied by 3/2 -> P-units!):
    # Exact target cubic in S_1024 units is (2/3) * c_ex in [-6.67, +6.67]!
    top3 = tabs >> 8
    top4 = tabs >> 7
    cub_map = {
        # EXACT skip/folded.py last_word cubic: [0,0,0,1,1,3,4,7] (only 2 ANDs: A&B, A&D!)
        "skip3":   np.array([0, 0, 0, 1, 1, 3, 4, 7], dtype=np.int64)[top3],
        # Tighter 3-bit cubic (same 2 ANDs or 3 ANDs!): [0,0,0,1,1,2,4,6] -> 3/2 * = [0,0,0,1.5,1.5,3,6,9]!
        "opt3a":   np.array([0, 0, 0, 1, 1, 2, 4, 6], dtype=np.int64)[top3],
        "opt3b":   np.array([0, 0, 0, 0, 1, 2, 4, 6], dtype=np.int64)[top3],
        "opt3c":   np.array([0, 0, 0, 1, 1, 2, 3, 6], dtype=np.int64)[top3],
        # Exact 4-bit cubic (tabs >> 7, 0..15): round((2/3) * 10 * ((k+0.5)/16)^3)
        "opt4":    np.rint((2.0 / 3.0) * 10.0 * (((np.arange(16) + 0.5) / 16.0) ** 3)).astype(np.int64)[top4],
        # 2-AND signed-cubic using top 4 bits? Let's check Walsh 0-AND cubic in S_1024 units!
    }
    # Zero-AND Walsh cubic in S_1024 units (target: 2/3 * 10 * x^3 in [-6.67, +6.67]):
    # 2*s1 + 2*s2 + s3 + s1*s2*s3 -> [-6, +6] (ONLY 4 TERMS!! ZERO ANDs!!)
    # 3*s1 + 2*s2 + s3 + s1*s2*s3 -> [-7, +7] (ONLY 4 TERMS!! ZERO ANDs!!)
    s1, s2, s3, s4 = [1 - 2 * z(i) for i in range(1, 5)]
    walsh_cub = {
        "w4_6":  2 * s1 + 2 * s2 + 1 * s3 + (s1 * s2 * s3),
        "w5_6":  2 * s1 + 2 * s2 + 1 * s3 + 1 * s4 + (s1 * s2 * s3),
        "w5_7":  (5 * s1 + 4 * s2 + 2 * s3 + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4)) >> 1,
    }

    # Quadratic S_1024 variants:
    # Note: In skip/folded.py, S13 is compressed using 4 carry-ins (maj_a, maj_b, maj_abz, c4)
    # which computes EXACTLY `S13 >> 1` (plus optional rounding bit `(S13 + 1) >> 1` or `S13 & 1` parity!)
    # AND notice: if S_1024 = S12 - (S13 >> 1) + cub, then `f0_out = S_1024 & 1`!
    # Check ALSO `f0_lin` variant where we pick `cub` / `q13` so `S_1024 & 1` is SUPER cheap to uncompute!
    # WAIT A SECOND!! What IS `S12 & 1`?
    #   S12 & 1 = sum_{i+j==12} (z_i ^ z_j) mod 2 = z1^z11^z2^z10^z3^z9^z4^z8^z5^z7 (PURELY LINEAR! 0 ANDs!)
    # What IS `(S13 >> 1) & 1`?
    #   In folded.py, S13 = a + b where a = 3 pairs -> (sa, ca=maj_a), b = 3 pairs -> (sb, cb=maj_b),
    #   so (S13 >> 1) = ca + cb + (sa & sb), and ((S13 >> 1) & 1) = ca ^ cb ^ (sa & sb) = maj_a ^ maj_b ^ (sa & sb)!
    #   WAIT: Even simpler! What if we just use `c_in = S13` directly without `>> 1`? No, S13 has weight -1/2!
    #   Wait: `ca = maj_a` (1 AND), `cb = maj_b` (1 AND), `sa & sb` (1 AND) -> ONLY 3 ANDs (or 0 T via HMR? No, 3 ANDs to pay `f0`? Wait: 3*0.5 = 1.5 T? No, 3 ANDs = 3 T, OR compute `S13_lo = (S13 >> 1)` with ONLY 2 terms `ca + cb` -> `ca ^ cb` = 2 CZs = 0.00 T!!)!
    #   WHOA!! CHECK `q13_2maj = maj_a + maj_b` (dropping `sa & sb`, i.e., `S13_a >= 2` + `S13_b >= 2` -> error <= 0.5 in S_1024, AND `q13_2maj & 1 = maj_a ^ maj_b` -> PAY `f0` IN `0.00 T` (TWO `CZ`s!!)!!)!
    p1 = z(1) ^ z(12); p2 = z(2) ^ z(11); p3 = z(3) ^ z(10)
    p4 = z(4) ^ z(9);  p5 = z(5) ^ z(8);  p6 = z(6) ^ z(7)
    maj_a = ((p1 + p2 + p3) >= 2).astype(np.int64)
    maj_b = ((p4 + p5 + p6) >= 2).astype(np.int64)
    q13_ex = S13 >> 1
    q13_r  = (S13 + 1) >> 1
    q13_2m = maj_a + maj_b  # ZERO-T f0 phase payment (2 CZs)!!
    q13_14 = (S13 + (S14 >> 1)) >> 1

    # Also check: what if `f0_init = 1` (constant +1 before MUL3 -> adds +1.5 -> shifts rounding by 0.5!)?
    # Actually `(2*L + 3*S_1024 + r0) >> 1` where `r0 in {0, 1}` (constant 0 or 1!):
    # If we start with `f0 = 1` (`c.x(f0)`), then `DIV3` on `[1, L[0..6], c0, c1]`? No, just add constant 1 to S_1024!
    curves = {}
    for qn, qv in [
        ("ex13", q13_ex),
        ("r13",  q13_r),
        ("2maj", q13_2m),
        ("13_14", q13_14),
    ]:
        for cn, cmag in cub_map.items():
            cv = np.where(s == 0, cmag, -cmag)
            S_tot = S12 - qv + cv
            # Exact P-unit h_P = (3 * S_tot) >> 1 (with +0 or +1 before >>1!)
            hp = (3 * S_tot) >> 1
            curves[f"{qn}_{cn}"] = (hp, S_tot)
        for cn, cv in walsh_cub.items():
            S_tot = S12 - qv + cv
            hp = (3 * S_tot) >> 1
            curves[f"{qn}_{cn}"] = (hp, S_tot)

    print("=== Approximation Errors in P-units (vs exact q_ex + c_ex) ===", flush=True)
    for nm, (hp, _) in curves.items():
        d = hp - (q_ex + c_ex)
        print(f"  {nm:16s}: err=[{d.min():+5.2f}, {d.max():+5.2f}] span={d.max()-d.min():4.2f} std={d.std():.3f}", flush=True)
    return curves


def main():
    t0 = time.time()
    curves = build_f0_sandwich_curves()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(float)) - 1.0)

    fronts = [
        ("F5_dm1+D2_m17", 5, "dm1", 17, 480.5),
        ("F5_dm1+D2_m18", 5, "dm1", 18, 482.5),
        ("F6_dm1+D2_m15", 6, "dm1", 15, 488.0),
        ("F6_dm1+D2_m16", 6, "dm1", 16, 490.0),
        ("F5_mux+D2_m15", 5, "mux", 15, 497.5),
        ("F5_mux+D2_m17", 5, "mux", 17, 502.0),
    ]
    fronts_data = {}
    for fn, F1, m1, mu2, fcost in fronts:
        D, w1 = pd.div1_lin_tuned(q, delta, 18, F1, m1, "1ms")
        assert not w1
        P, w2 = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", mu2)
        assert not w2
        fronts_data[fn] = (P, fcost)

    # Filter to curves with span <= 4.0 P-units!
    res_all = []
    for nm, (hp0, S_tot0) in curves.items():
        # Try constant shift dS in {-3..+3} INSIDE S_1024 (i.e. hp = (3*(S_tot + dS)) >> 1, 0 T!)
        # AND optional cap_top = -1 at top octant if needed? First test PURE constant dS (0 T!)
        print(f"\n=== {nm} ===", flush=True)
        for fn, (P, fcost) in fronts_data.items():
            T = P >> 7
            T0 = T & 1
            best = None
            for dS in range(-5, 6):
                hp = (3 * (S_tot0 + dS)) >> 1
                H = P + hp[T + 2048]
                if int(H.max()) > 262143 or int(H.min()) < -262144:
                    continue
                if int(np.sum((H ^ P) < 0)) > 0:
                    continue
                eU = (2 * H + T0) - u_id
                sp = float(eU.max() - eU.min())
                cen = float(max(abs(eU.min()), abs(eU.max())))
                if best is None or cen < best[0]:
                    best = (cen, sp, dS, hp, H)
            if best is None:
                continue
            cen, sp, dS, hp, H = best
            if sp > 16.0:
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
            if mr33 > 80_000_000:
                m32, ch32, _ = ps.solve_lp_exact(wb, off, target, tol, 32)
            props = pcs.check_lift_recover_props(hp, L=7) if (m33 > 0 or mr33 > 0) else {}
            tag = "WIN!" if (m33 > 0 or mr33 > 0) else "FAIL"
            print(
                f"  [{fn:13s}] {tag} dS={dS:+2d} sp={sp:5.2f} | "
                f"33={m33/1e6:+6.1f}M({ch33:6.2f}T) R33={mr33/1e6:+6.1f}M({chr33:6.2f}T) R32={m32/1e6:+5.1f}M | {props}",
                flush=True,
            )
            res_all.append(dict(
                name=nm, front=fn, fcost=fcost, dS=dS, span=round(sp, 3),
                m33=int(m33), ch33=round(ch33, 4), mr33=int(mr33), chr33=round(chr33, 4),
                m32=int(m32), ch32=round(ch32, 4), props=props,
            ))

    (HERE / "screen_f0_sandwich_results.json").write_text(json.dumps(res_all, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
