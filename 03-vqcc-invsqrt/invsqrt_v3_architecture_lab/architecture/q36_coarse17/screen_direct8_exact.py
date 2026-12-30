# SPDX-License-Identifier: Apache-2.0
"""Screen our ZERO-DIV3 / ZERO-MUL3 / ZERO-f0/f1 / ZERO-c1 / ZERO-RECOVER `DIRECT8_W8` curve!

Exact algebraic identity (all integer P-units, added directly into w = 8 [L[0..6], c0]!):
  h_P(T) = 1536 - sum_{i+j<=11} 3*(z_i^z_j)*2^(11-i-j) - S12 - q_frac(S12, S13, S14) + cub(T) + sh
Notice:
  - 1536 - sum_{i+j<=11} 3*(z_i^z_j)*2^(11-i-j) - S12  is LITERALLY:
      (1024 - sum_{i+j<=12} (z_i^z_j)*2^(12-i-j))   [4 rows: 1a, 2a, 3a, 4a + (5,6)*2 + (5,7)*1]
    + ( 512 - sum_{i+j<=11} (z_i^z_j)*2^(11-i-j))   [4 rows: 1b, 2b, 3b, 4b + (5,6)*1]
  - Residual quadratic tail below 2^0 is ONLY:
      -0.5 * S12 - 0.75 * S13 - 0.375 * S14 - 0.1875 * S15 - ...
  - We have EIGHT `cin` slots across the 8 rows (ZERO extra adder rows!) to feed q_frac!
  - Plus 1 tiny 4-bit cubic row (or 3-bit / octant-linear cubic) into L[0..4]!
  - ZERO DIV3, ZERO MUL3, ZERO f0/f1, ZERO c1, ZERO RECOVER -> FIVE = ~108-120 T, LIFT = ~30 T!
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
import screen_s2048_sandwich as s2048
import pairroute


def build_direct8_curves():
    t = np.arange(-2048, 2048, dtype=np.int64)
    B = 12
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # Exact base = 1536 - sum_{i+j<=11} 3*(z_i^z_j)*2^(11-i-j) - S12
    base = np.full_like(t, 1536)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            ij = i + j
            xij = z(i) ^ z(j)
            if ij <= 11:
                base -= 3 * (xij << (11 - ij))
            elif ij == 12:
                base -= xij
    p12 = [z(i) ^ z(12 - i) for i in range(1, 6)]  # 5 pairs, weight -0.5 each
    p13 = [z(i) ^ z(13 - i) for i in range(1, 7)]  # 6 pairs, weight -0.75 each
    p14 = [z(i) ^ z(14 - i) for i in range(2, 7)]  # 5 pairs, weight -0.375 each
    p15 = [z(i) ^ z(15 - i) for i in range(3, 8)]  # 5 pairs, weight -0.1875 each
    S12 = sum(p12)
    S13 = sum(p13)
    S14 = sum(p14)
    S15 = sum(p15)

    p_mid = (t.astype(float) + 0.5) / float(1 << 18)
    q_ex = (2.0**26) * 0.375 * p_mid * p_mid
    c_ex = (2.0**26) * 0.3125 * p_mid * p_mid * p_mid

    # Ultra-cheap cin compressors (each bit feeds 1 of our 8 cin slots directly!):
    # 1. S12 (5 pairs, weight 0.5 -> 0..2.5):
    #    - 2 ANDs: maj(p12[0..2]) + (p12[3] & p12[4])  [2 cin slots!]
    #    - 3 ANDs (EXACT S12>>1): (S12 >> 1) [2 cin slots!]
    m12_2a = (((p12[0] + p12[1] + p12[2]) >= 2).astype(np.int64) + (p12[3] & p12[4]))
    m12_ex = S12 >> 1

    # 2. S13 (6 pairs, weight 0.75 -> 0..4.5):
    #    Group into two triples A = p13[0..2], B = p13[3..5]:
    #    - `3/4 * A` rounded = (A >= 1) + (A >= 2) = OR3(A) + MAJ3(A) [2 cin slots, 2 ANDs? OR3 is 2 ANDs, MAJ3 is 1 AND -> 3 ANDs, OR wait:
    #      Notice: A in {0,1,2,3} -> A - (A==3) = A - (p0&p1&p2)!! Wait: we only have 8 cin slots total!]
    #    - Check EXACT (3*S13 + 2) >> 2 vs triple-OR/MAJ vs S13 - (S13 >> 2)!
    #      WHOA!! LOOK AT `A` (3 bits):
    #      `OR3(A) + MAJ3(A)` = [0, 1, 2, 2] -> err on {0, 0.75, 1.5, 2.25} is [0, +0.25, +0.5, -0.25]!
    #      AND `OR3(A) = 1 ^ (~p0 & ~p1 & ~p2)` (2 ANDs), `MAJ3(A)` (1 AND) -> or `A_0 + A_1 + A_2 - (A_0 & A_1 & A_2)`!
    #      EVEN BETTER: `f_3q(p0,p1,p2) = (p0 | p1) + (p2 & (p0 ^ p1))`? Wait: check values of `(p0|p1) + (p2 & ~(p0&p1))`?
    #      At (0,0,0)->0, (1,0,0)->1, (0,1,0)->1, (0,0,1)->1, (1,1,0)->1, (1,0,1)->2, (0,1,1)->2, (1,1,1)->1! No!
    #      Check `p0 + (p1 | p2) - (p0 & p1 & p2)`: at 3 gives 1+1-1=1!
    #      How about `m13_4b`: JUST `A1 + A2` = `MAJ3(A) + (p0|p1|p2)` -> [0, 1, 2, 2] (for BOTH triples -> 4 cin slots!)
    #      Wait: what about `m13_cheap`: `p0 + p1 + p2` (3 cin slots, 0 ANDs!) for half and `MAJ3` for other? No, error too big!
    #      What about `m13_pair` (3 pairs of 2: (p0,p1), (p2,p3), (p4,p5), weight 0.75 each -> pair sum in {0, 0.75, 1.5}):
    #        For EACH pair (a, b): `a | b` = [0, 1, 1] (ONLY 1 AND!! err on {0, 0.75, 1.5} = [0, +0.25, -0.5]!)
    #        AND add `maj(p0&p1, p2&p3, p4&p5)` (weight +1 when >=2 pairs are both 1!) -> 4 ANDs total, 4 cin slots!
    a13 = p13[0] + p13[1] + p13[2]
    b13 = p13[3] + p13[4] + p13[5]
    m13_om = (a13 >= 1).astype(np.int64) + (a13 >= 2).astype(np.int64) + (b13 >= 1).astype(np.int64) + (b13 >= 2).astype(np.int64)
    m13_or = (p13[0] | p13[1]) + (p13[2] | p13[3]) + (p13[4] | p13[5])  # ONLY 3 ANDs, 3 cin slots!!
    c13_and = (p13[0] & p13[1]) + (p13[2] & p13[3]) + (p13[4] & p13[5])
    m13_or_m = m13_or + (c13_and >= 2).astype(np.int64)  # +1 MAJ -> 4 cin slots!
    m13_ex = (3 * S13 + 2) >> 2

    # 3. S14 (5 pairs, weight 0.375 -> 0..1.875):
    #    - 1 AND: maj(p14[0..2]) [1 cin slot!]
    #    - 2 ANDs: maj(p14[0..2]) + (p14[3] & p14[4]) [2 cin slots!]
    m14_1a = ((p14[0] + p14[1] + p14[2]) >= 2).astype(np.int64)
    m14_2a = m14_1a + (p14[3] & p14[4])
    m14_ex = (3 * S14 + 4) >> 3

    # 4. Exact combined tail round(0.5*S12 + 0.75*S13 + 0.375*S14) (oracle benchmark!)
    tail_ex = np.rint(0.5 * S12 + 0.75 * S13 + 0.375 * S14 + 0.1875 * S15).astype(np.int64)

    # Cubics in P-units (target: 10 * x^3 in [-10, +10]):
    top4 = tabs >> 7
    top5 = tabs >> 6
    c4_mag = np.rint(10.0 * (((np.arange(16) + 0.5) / 16.0) ** 3)).astype(np.int64)[top4]
    c5_mag = np.rint(10.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)[top5]
    # Also exact piecewise-linear octant cubic on top3 + bit 7 (A=tabs>>8, b7=(tabs>>7)&1 -> literally c4_mag!)
    # Check 3-AND / 4-AND smooth cubic on top 5 bits: e.g. octant base + slope * bit_low!
    # Wait: c4_mag has ONLY 16 entries (4 bits -> 4 bits: [0,0,0,0, 0,0,1,1, 2,2,3,4, 5,6,8,9])!
    # Look at c4_mag error vs c_ex:
    c4 = np.where(s == 0, c4_mag, -c4_mag)
    c5 = np.where(s == 0, c5_mag, -c5_mag)
    # 5-bit cubic via 4-bit base + 1 extra bit at top 2 octants (tabs >= 1536): ONLY +1 AND!
    c4p_mag = c4_mag + ((tabs >= 1536) & (((tabs >> 6) & 1) == 1)).astype(np.int64) - ((tabs >= 1792) & (((tabs >> 6) & 1) == 0)).astype(np.int64)
    c4p = np.where(s == 0, c4p_mag, -c4p_mag)

    curves = {}
    tails = [
        ("t_cheap6",   m12_2a + m13_or + m14_1a),      # 6 cin slots, 6 ANDs!!
        ("t_cheap7",   m12_2a + m13_or_m + m14_1a),    # 7 cin slots, 7-8 ANDs!!
        ("t_8slot_or", m12_2a + m13_or_m + m14_2a),    # 8 cin slots!!
        ("t_8slot_om", m12_2a + m13_om + m14_2a),      # 8 cin slots!!
        ("t_ex12_om",  m12_ex + m13_om + m14_2a),      # 8 cin slots!!
        ("t_ex1234",   m12_ex + m13_ex + m14_ex),      # exact separate
        ("t_oracle",   tail_ex),                        # exact combined
    ]
    for tn, tv in tails:
        for cn, cv in [("c4", c4), ("c4p", c4p), ("c5", c5)]:
            hp = base - tv + cv
            curves[f"{tn}_{cn}"] = hp

    print("=== DIRECT8_W8 Approximation Errors in P-units (vs exact q_ex + c_ex) ===", flush=True)
    for nm, hp in curves.items():
        d = hp - (q_ex + c_ex)
        print(f"  {nm:16s}: err=[{d.min():+5.2f}, {d.max():+5.2f}] span={d.max()-d.min():4.2f} std={d.std():.3f}", flush=True)
    return curves


def main():
    t0 = time.time()
    curves = build_direct8_curves()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(float)) - 1.0)

    fronts = [
        ("F6_dm1+D2_dm1", 6, "dm1", 0,  479.0),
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
        m2 = "dm1" if mu2 == 0 else "mux"
        P, w2 = pd.div2_lin_tuned(q, D, 19, 18, 1, m2, "1ms", mu2)
        assert not w2
        fronts_data[fn] = (P, fcost)

    res_all = []
    for nm, hp0 in curves.items():
        print(f"\n=== {nm} ===", flush=True)
        for fn, (P, fcost) in fronts_data.items():
            T = P >> 7
            T0 = T & 1
            best = None
            for sh in range(-4, 5):
                hp = hp0 + sh
                H = P + hp[T + 2048]
                if int(H.max()) > 262143 or int(H.min()) < -262144:
                    continue
                if int(np.sum((H ^ P) < 0)) > 0:
                    continue
                eU = (2 * H + T0) - u_id
                sp = float(eU.max() - eU.min())
                cen = float(max(abs(eU.min()), abs(eU.max())))
                if best is None or cen < best[0]:
                    best = (cen, sp, sh, hp, H)
            if best is None:
                continue
            cen, sp, sh, hp, H = best
            if sp > 15.6:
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
            props = s2048.check_lift_c0_only(hp, L=7) if (m33 > 0 or mr33 > 0) else {}
            tag = "WIN!" if (m33 > 0 or mr33 > 0) else "FAIL"
            print(
                f"  [{fn:13s}] {tag} sh={sh:+d} sp={sp:5.2f} | "
                f"33={m33/1e6:+6.1f}M({ch33:6.2f}T) R33={mr33/1e6:+6.1f}M({chr33:6.2f}T) R32={m32/1e6:+5.1f}M | {props}",
                flush=True,
            )
            res_all.append(dict(
                name=nm, front=fn, fcost=fcost, sh=sh, span=round(sp, 3),
                m33=int(m33), ch33=round(ch33, 4), mr33=int(mr33), chr33=round(chr33, 4),
                m32=int(m32), ch32=round(ch32, 4), props=props,
            ))

    (HERE / "screen_direct8_results.json").write_text(json.dumps(res_all, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
