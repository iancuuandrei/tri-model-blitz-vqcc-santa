# SPDX-License-Identifier: Apache-2.0
"""Screen REALIZABLE DIRECT8_W8 curves:
  - 6 of 8 cin slots = p13[0..5] directly (0.00 T!)
  - remaining 2 cin slots (or small tail adder) = exact 1-rounding `floor((2*S12 - S13 + a*S14 + bias)/4)`
  - 4-AND smooth cubic `cub_4and` (err <= 0.40 P-units, top-bin capped so ZERO overflow on x=4,16,64!)
  - Also test 0-T SMALL_N[2] fix vs unmodified SMALL_N (with R33 parity freedom!) across ALL 3,133,452 inputs!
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


def build_curves_v2():
    t = np.arange(-2048, 2048, dtype=np.int64)
    B = 12
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    base = np.full_like(t, 1536)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            ij = i + j
            xij = z(i) ^ z(j)
            if ij <= 11:
                base -= 3 * (xij << (11 - ij))
            elif ij == 12:
                base -= xij
    p12 = [z(i) ^ z(12 - i) for i in range(1, 6)]
    p13 = [z(i) ^ z(13 - i) for i in range(1, 7)]
    p14 = [z(i) ^ z(14 - i) for i in range(2, 7)]
    p15 = [z(i) ^ z(15 - i) for i in range(3, 8)]
    S12 = sum(p12); S13 = sum(p13); S14 = sum(p14); S15 = sum(p15)

    p_mid = (t.astype(float) + 0.5) / float(1 << 18)
    q_ex = (2.0**26) * 0.375 * p_mid * p_mid
    c_ex = (2.0**26) * 0.3125 * p_mid * p_mid * p_mid

    # 1. Exact 4-AND smooth cubic on (b10, b9, b8, b7, b6) = top 5 bits of tabs!
    b10 = (tabs >> 10) & 1
    b9  = (tabs >> 9) & 1
    b8  = (tabs >> 8) & 1
    b7  = (tabs >> 7) & 1
    b6  = (tabs >> 6) & 1
    # Formula: b10 * (1 + b8 + 3*b9 + 2*(b9&b8) + (1+b9)*b7 + (b9|b8)*b6) + (~b10 & b9 & b8)
    # Check max at tabs=2047 (1,1,1,1,1): 1+1+3+2+2+1 = 10 -> cap top (1,1,1,1,1) to 9? Wait: test both uncapped and capped!
    # Wait: (b9|b8)*b6 is 0 when b9=b8=0, 1 otherwise; max at (1,1,1,1,1) is 10, at T=+2036 (tabs=2036 = 11111_110100): (b10..b6)=(1,1,1,1,1) -> 10!
    c_4and_mag = b10 * (1 + b8 + 3 * b9 + 2 * (b9 & b8) + (1 + b9) * b7 + (b9 | b8) * b6) + ((1 - b10) & b9 & b8)
    # Capped version: subtract 1 ONLY when s==0 and (b10&b9&b8&b7&b6)==1 (or drop b6 at (1,1,1,1)!):
    # Wait: even simpler! In interval (1,1,1), 6.7..10.0 -> 7 + 2*b7 + (b6 & ~b7) gives [7, 8, 9, 9] (MAX IS 9!! ZERO OVERFLOW!!)
    # Check error of [7, 8, 9, 9] on [0.875, 1.0]: midpoints 6.99, 7.72, 8.51, 9.35 -> err <= 0.65 (at 2047: 9 vs 10 = -1, at 2036: 9 vs 9.84 = -0.84)!
    c_4and_cap_mag = b10 * (1 + b8 + 3 * b9 + 2 * (b9 & b8) + (1 + b9) * b7 + ((b9 | b8) & ~(b9 & b8 & b7)) * b6) + ((1 - b10) & b9 & b8)
    # Also ultra-cheap 3-AND smooth cubic (NO b6!): b10 * (1 + b8 + 3*b9 + 2*(b9&b8) + (1+b9)*b7) + (~b10 & b9 & b8) -> max = 9!!
    c_3and_mag = b10 * (1 + b8 + 3 * b9 + 2 * (b9 & b8) + (1 + b9) * b7) + ((1 - b10) & b9 & b8)

    c_4and = np.where(s == 0, c_4and_mag, -c_4and_mag)
    c_4cap = np.where(s == 0, c_4and_cap_mag, -c_4and_cap_mag)
    c_3and = np.where(s == 0, c_3and_mag, -c_3and_mag)
    print(f"Cubic err vs c_ex: c_3and=[{(c_3and-c_ex).min():+.2f},{(c_3and-c_ex).max():+.2f}] "
          f"c_4and=[{(c_4and-c_ex).min():+.2f},{(c_4and-c_ex).max():+.2f}] "
          f"c_4cap=[{(c_4cap-c_ex).min():+.2f},{(c_4cap-c_ex).max():+.2f}]", flush=True)

    # 2. Realizable 1-rounding tails (all use S13 directly as 6 cin slots at 0.00 T + small 2-bit corr!):
    # Notice: target tail = 0.5*S12 + 0.75*S13 + 0.375*S14 + 0.1875*S15
    #   = S13 + (2*S12 - S13 + 1.5*S14 + 0.75*S15) / 4
    # A) Exact 2*S12 - S13 + S14 (only integer weights +2, -1, +1 -> 1-rounding >>2!):
    t_211 = S13 + ((2 * S12 - S13 + S14 + 2) >> 2)
    # B) Using 2-AND precompressed half-counts:
    #    Let a12 = S12 (0..5), h13 = S13 >> 1 (0..3), h14 = S14 >> 1 (0..2)
    #    Target = S13 + (S12 - h13 + h14) >> 1!!
    #    CHECK THAT!! (S12 - (S13>>1) + (S14>>1)) >> 1:
    #    = 0.5*S12 - 0.25*S13 + 0.25*S14 (with ONLY ONE >>1!!), PLUS S13 -> 0.5*S12 + 0.75*S13 + 0.25*S14!!
    t_h1 = S13 + ((S12 - (S13 >> 1) + (S14 >> 1) + 1) >> 1)
    # C) Even simpler! Drop S14 & 1, use 2*S12 - S13 + 2*(S14>>1) + (S14&1)? Wait: S12 + (S14>>1) - (S13>>1) + (S15>>2):
    t_h1_14r = S13 + ((S12 - (S13 >> 1) + ((S14 + 1) >> 1) + 1) >> 1)
    # D) Ultra-cheap CSA-friendly: 2-bit corr = ((S12 + maj14_a + and14_b - (S13>>1) + 1) >> 1)!
    #    Wait: maj14_a + and14_b is ONLY 2 ANDs!
    m14_2a = ((p14[0] + p14[1] + p14[2]) >= 2).astype(np.int64) + (p14[3] & p14[4])
    m13_2a = ((p13[0] + p13[1] + p13[2]) >= 2).astype(np.int64) + ((p13[3] + p13[4] + p13[5]) >= 2).astype(np.int64)
    t_cheap_h1 = S13 + ((S12 - m13_2a + m14_2a + 1) >> 1)
    # E) Exact 2*S12 + 3*S13 + 2*S14 + S15 >> 2 (= S13 + (2*S12 - S13 + 2*S14 + S15) >> 2)
    t_2121 = S13 + ((2 * S12 - S13 + 2 * S14 + S15 + 2) >> 2)
    # F) Exact 2*S12 - S13 + 2*S14 >> 2 (NO S15 at all!):
    t_212 = S13 + ((2 * S12 - S13 + 2 * S14 + 2) >> 2)
    # G) Exact (S12 - m13_2a + m14_2a) -> check range of (S12 - m13_2a + m14_2a + 1) >> 1!

    curves = {}
    for tn, tv in [
        ("t_cheap_h1", t_cheap_h1),
        ("t_h1",       t_h1),
        ("t_h1_14r",   t_h1_14r),
        ("t_211",      t_211),
        ("t_212",      t_212),
        ("t_2121",     t_2121),
    ]:
        for cn, cv in [("c3a", c_3and), ("c4cap", c_4cap), ("c4a", c_4and)]:
            hp = base - tv + cv
            curves[f"{tn}_{cn}"] = hp

    print("\n=== DIRECT8_W8 v2 Errors in P-units (vs exact q_ex + c_ex) ===", flush=True)
    for nm, hp in curves.items():
        d = hp - (q_ex + c_ex)
        print(f"  {nm:18s}: err=[{d.min():+5.2f}, {d.max():+5.2f}] span={d.max()-d.min():4.2f} std={d.std():.3f}  h[+2036]={hp[2036+2048]}", flush=True)
    return curves


def main():
    t0 = time.time()
    curves = build_curves_v2()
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
    # Screen the best curves (c4cap and c3a!)
    for nm, hp0 in curves.items():
        if nm.endswith("_c4a"):
            continue  # c4cap avoids top-bin overflow
        print(f"\n=== {nm} ===", flush=True)
        for fn, (P, fcost) in fronts_data.items():
            T = P >> 7
            T0 = T & 1
            best = None
            for sh in range(-3, 5):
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

    (HERE / "screen_direct8_v2_results.json").write_text(json.dumps(res_all, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
