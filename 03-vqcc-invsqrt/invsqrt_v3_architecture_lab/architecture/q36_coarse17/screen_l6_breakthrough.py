# SPDX-License-Identifier: Apache-2.0
"""Test the L = 6 (w = 7 [L[0..5], c0]!) BREAKTHROUGH on Q = 36, m = 7!

At L = 6:
  - L_in = P[0..5] (6 bits, 0..63), T = P >> 6 (13 bits, [-4096, +4095])
  - Intra-bin quadratic drift is 2x SMALLER (±0.75 U vs ±1.50 U at L=7 -> +1.50 U free margin!)
  - DIRECT8_W7 ([L[0..5], c0] = 7 bits!): 8 rows x 11.00 T = 88.00 T (-16 T vs L=7!)
  - S_2048 w=9 ([f0, f1, L[0..5], c0] = 9 bits!): DIV3_w7(9 T) + 5 rows(75 T) + MUL3_w9(19.125 T) = 103.125 T (-26 T vs L=7!)
  - C = (L_in + h_P) >> 6 in [0, 24] (5 bits!)

Screens ALL cheap frontends (F5_dm1 + D2_dm1 / m15 / m16 / m17 / m18, F4_mux + D2_m15 / m17, F5_mux + D2_dm1)
with BOTH exact h_P(T) AND ultra-cheap realizable DIRECT8_W7 & S_2048_W9 curves + verifies LIFT decodability!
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
for _p in (PAIRCOST, SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import pairroute


def check_lift_l6(h_p):
    """Verify injectivity and C[1..4] (c0-only) AND C[2..4] (c0+c1) decodability for L = 6 across ALL 524,288 P!"""
    L = 6; B = 13; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    T_old = P >> L; L_in = P & 63
    h = h_p[T_old + half]
    H = P + h
    reach = (H >= -262144) & (H < 262144)
    key_u = ((H[reach] + 262144) << 1) | (T_old[reach] & 1)
    bij = (len(np.unique(key_u)) == int(np.sum(reach)))

    S = L_in[reach] + h[reach]
    C = S >> L; L_out = S & 63
    T_o = T_old[reach]; T_n = T_o + C
    mag_o = np.where(T_o < 0, ~T_o, T_o); mag_n = np.where(T_n < 0, ~T_n, T_n)
    c0 = C & 1; c1 = (C >> 1) & 1

    # Check c0-only: C >> 1 from (fold(T, kf), L_out_top(lb), c0) agreeing on T_o and T_n!
    best_c0 = None
    for lb in (0, 1, 2):
        lh = (L_out >> (L - lb)) if lb else np.zeros_like(L_out)
        for kf in range(5, 9):
            fo = mag_o >> (B - 1 - kf); fn = mag_n >> (B - 1 - kf)
            nb = kf + lb + 1
            ko = (((fo << lb) | lh) << 1) | c0
            kn = (((fn << lb) | lh) << 1) | c0
            ns = 1 << nb
            mn0 = np.full(ns, 99, np.int64); mx0 = np.full(ns, -99, np.int64)
            mn1 = np.full(ns, 99, np.int64); mx1 = np.full(ns, -99, np.int64)
            np.minimum.at(mn0, ko, C >> 1); np.maximum.at(mx0, ko, C >> 1)
            np.minimum.at(mn1, kn, C >> 1); np.maximum.at(mx1, kn, C >> 1)
            if not np.any(mx0 > mn0) and not np.any(mx1 > mn1):
                both = (mn0 < 99) & (mn1 < 99)
                if not np.any(mn0[both] != mn1[both]):
                    cand = (nb, kf, lb)
                    if best_c0 is None or cand[0] < best_c0[0]:
                        best_c0 = cand
                    break

    # Check c0+c1: C >> 2 from (fold(T, kf), c1, c0) agreeing on T_o and T_n!
    best_c01 = None
    for kf in range(3, 8):
        fo = mag_o >> (B - 1 - kf); fn = mag_n >> (B - 1 - kf)
        ko = (fo << 2) | (c1 << 1) | c0
        kn = (fn << 2) | (c1 << 1) | c0
        ns = 1 << (kf + 2)
        mn0 = np.full(ns, 99, np.int64); mx0 = np.full(ns, -99, np.int64)
        mn1 = np.full(ns, 99, np.int64); mx1 = np.full(ns, -99, np.int64)
        np.minimum.at(mn0, ko, C >> 2); np.maximum.at(mx0, ko, C >> 2)
        np.minimum.at(mn1, kn, C >> 2); np.maximum.at(mx1, kn, C >> 2)
        if not np.any(mx0 > mn0) and not np.any(mx1 > mn1):
            both = (mn0 < 99) & (mn1 < 99)
            if not np.any(mn0[both] != mn1[both]):
                best_c01 = (kf + 2, kf)
                break

    return dict(bij=bij, C=[int(C.min()), int(C.max())], lift_c0=best_c0, lift_c01=best_c01)


def build_l6_curves():
    L = 6; B = 13; half = 4096
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)  # 0..4095 (12 bits: b11..b0)
    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    p_mid = (t.astype(float) + 0.5) / float(1 << 19)  # |p_mid| <= 2^-7
    q_ex = (2.0**26) * 0.375 * p_mid * p_mid
    c_ex = (2.0**26) * 0.3125 * p_mid * p_mid * p_mid

    # Exact bipolar for B = 13:
    #   512 * t_norm^2 = 512 - sum_{i<j} (z_i^z_j) * 2^{11 - i - j}  [SAME weights! i+j <= 11 are integer!]
    #   1024 * t_norm^2 = 1024 - sum_{i<j} (z_i^z_j) * 2^{12 - i - j} [i+j <= 12 are integer!]
    #   Note: i+j == 12 now has (1,11),(2,10),(3,9),(4,8),(5,7) [STILL 5 pairs! i+j=12 doesn't touch z13!]
    #   i+j == 13 has (1,12),(2,11),(3,10),(4,9),(5,8),(6,7) [STILL 6 pairs!]
    #   i+j == 14 has (1,13),(2,12),(3,11),(4,10),(5,9),(6,8) [6 pairs, weight -3/8 P!]
    #   WHOA!! Notice that DIRECT8_W7 mod 128 DROPS ALL TERMS WITH WEIGHT >= 128!!
    #   Check weights mod 128:
    #     r1a (1024, i=1): j=5..11 (7 bits: 64..1)
    #     r1b ( 512, i=1): j=4..10 (7 bits: 64..1)
    #     r2a (1024, i=2): j=4..10 (7 bits: 64..1)
    #     r2b ( 512, i=2): j=3..9  (7 bits: 64..1)
    #     r3a (1024, i=3): j=4..9  (6 bits: 32..1)
    #     r3b ( 512, i=3): j=4..8  (5 bits: 16..1)
    #     r4a (1024, i=4): j=5..8  (4 bits:  8..1)
    #     r4b ( 512, i=4): j=5..7  (3 bits:  4..1)
    #   EXACTLY THE SAME 8 ROWS, NOW ONLY 7 BITS WIDE (11.00 T EACH = 88.00 T TOTAL!!)!
    base = np.full_like(t, 1536)
    S13_full = np.full_like(t, 2048)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            ij = i + j; xij = z(i) ^ z(j)
            if ij <= 11: base -= 3 * (xij << (11 - ij))
            elif ij == 12: base -= xij
            if ij <= 13: S13_full -= xij << (13 - ij)
    p12 = [z(i) ^ z(12 - i) for i in range(1, 6)]
    p13 = [z(i) ^ z(13 - i) for i in range(1, 7)]
    p14 = [z(i) ^ z(14 - i) for i in range(1, 7)]  # 6 pairs now (includes (1,13)!)
    p15 = [z(i) ^ z(15 - i) for i in range(2, 8)]
    S12 = sum(p12); S13 = sum(p13); S14 = sum(p14); S15 = sum(p15)

    # Smooth cubics on tabs >> 7 (5 bits) and tabs >> 8 (4 bits):
    b11 = (tabs >> 11) & 1; b10 = (tabs >> 10) & 1; b9 = (tabs >> 9) & 1; b8 = (tabs >> 8) & 1; b7 = (tabs >> 7) & 1
    c_3and_mag = b11 * (1 + b9 + 3 * b10 + 2 * (b10 & b9) + (1 + b10) * b8) + ((1 - b11) & b10 & b9)
    c_4cap_mag = b11 * (1 + b9 + 3 * b10 + 2 * (b10 & b9) + (1 + b10) * b8 + ((b10 | b9) & ~(b10 & b9 & b8)) * b7) + ((1 - b11) & b10 & b9)
    top5 = tabs >> 7
    c5_lut = np.rint(10.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_cap = np.where(s == 0, np.minimum(c5_lut, 9)[top5], -c5_lut[top5])
    c_3and = np.where(s == 0, c_3and_mag, -c_3and_mag)
    c_4cap = np.where(s == 0, c_4cap_mag, -c_4cap_mag)

    # S_2048_W9 cubics:
    c5s_lut = np.rint((4.0 / 3.0) * 10.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5s_cap = np.where(s == 0, np.minimum(c5s_lut, 12)[top5], -c5s_lut[top5])
    top4 = tabs >> 8
    c4s_lut = np.rint((4.0 / 3.0) * 10.0 * (((np.arange(16) + 0.5) / 16.0) ** 3)).astype(np.int64)
    c4s_cap = np.where(s == 0, np.minimum(c4s_lut, 12)[top4], -c4s_lut[top4])

    # Cheap tails:
    m14_2a = ((p14[0] + p14[1] + p14[2]) >= 2).astype(np.int64) + ((p14[3] + p14[4] + p14[5]) >= 2).astype(np.int64)
    m13_2a = ((p13[0] + p13[1] + p13[2]) >= 2).astype(np.int64) + ((p13[3] + p13[4] + p13[5]) >= 2).astype(np.int64)

    curves = {
        "EXACT_L6":        np.minimum(np.rint(q_ex + c_ex).astype(np.int64), 1528),
        "D8_cheap_c3a":    base - (S13 + ((S12 - m13_2a + m14_2a + 1) >> 1)) + c_3and,
        "D8_cheap_c4cap":  base - (S13 + ((S12 - m13_2a + m14_2a + 1) >> 1)) + c_4cap,
        "D8_t212_c4cap":   base - (S13 + ((2 * S12 - S13 + 2 * S14 + 2) >> 2)) + c_4cap,
        "D8_t2121_c4cap":  base - (S13 + ((2 * S12 - S13 + 2 * S14 + S15 + 2) >> 2)) + c_4cap,
        "D8_t2121_c5cap":  base - (S13 + ((2 * S12 - S13 + 2 * S14 + S15 + 2) >> 2)) + c5_cap,
        "S2048_2m_c4s":    (3 * (S13_full - m14_2a + c4s_cap)) >> 2,
        "S2048_ex14_c4s":  (3 * (S13_full - (S14 >> 1) + c4s_cap)) >> 2,
        "S2048_ex14_c5s":  (3 * (S13_full - (S14 >> 1) + c5s_cap)) >> 2,
        "S2048_1415_c5s":  (3 * (S13_full - ((S14 + (S15 >> 1)) >> 1) + c5s_cap)) >> 2,
    }
    print("=== L = 6 Curve Errors in P-units (h[+4072] is T(x=4,16,64)) ===", flush=True)
    for nm, hp in curves.items():
        d = hp - (q_ex + c_ex)
        print(f"  {nm:16s}: err=[{d.min():+5.2f}, {d.max():+5.2f}] span={d.max()-d.min():4.2f} std={d.std():.3f} h[+4072]={hp[4072+4096]}", flush=True)
    return curves


def main():
    t0 = time.time()
    curves = build_l6_curves()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(float)) - 1.0)

    fronts = [
        ("F5_dm1+D2_dm1", 5, "dm1", 0,  472.0),
        ("F5_dm1+D2_m15", 5, "dm1", 15, 483.5),
        ("F5_dm1+D2_m16", 5, "dm1", 16, 485.5),
        ("F5_dm1+D2_m17", 5, "dm1", 17, 487.5),
        ("F5_dm1+D2_m18", 5, "dm1", 18, 489.5),
        ("F5_mux+D2_dm1", 5, "mux", 0,  493.5),
        ("F6_dm1+D2_m15", 6, "dm1", 15, 501.5),
        ("F6_dm1+D2_m16", 6, "dm1", 16, 503.5),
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
        print(f"\n=== {nm} [L=6, U^(0,1,2)] ===", flush=True)
        for fn, (P, fcost) in fronts_data.items():
            T = P >> 6; T0 = T & 1
            best = None
            for sh in range(-3, 4):
                hp = hp0 + sh
                H = P + hp[T + 4096]
                if int(H.max()) > 262143 or int(H.min()) < -262144: continue
                if int(np.sum((H ^ P) < 0)) > 0: continue
                eU = (2 * H + T0) - u_id
                sp = float(eU.max() - eU.min())
                cen = float(max(abs(eU.min()), abs(eU.max())))
                if best is None or cen < best[0]:
                    best = (cen, sp, sh, hp, H)
            if best is None: continue
            cen, sp, sh, hp, H = best
            if sp > 16.0:
                continue
            U = (2 * H + T0) ^ code_k
            y0, _ = ps.skip_main(q, U)
            if int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26)))): continue
            w0 = pairroute.observable(y0, k)
            m33, ch33, _ = ps.solve_lp_exact(w0, off, target, tol, 33)
            y1, _ = ps.skip_main(q, U ^ 1)
            w1 = pairroute.observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med = int(np.median(e0))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
            mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
            props = check_lift_l6(hp) if (m33 > 0 or mr33 > 0) else {}
            tag = "WIN!" if (m33 > 0 or mr33 > 0) else "FAIL"
            print(
                f"  [{fn:13s} {fcost:5.1f}T] {tag} sh={sh:+d} sp={sp:5.2f} | "
                f"33={m33/1e6:+6.1f}M({ch33:6.2f}T) R33={mr33/1e6:+6.1f}M({chr33:6.2f}T) | {props}",
                flush=True,
            )
            res_all.append(dict(
                name=nm, front=fn, fcost=fcost, sh=sh, span=round(sp, 3),
                m33=int(m33), ch33=round(ch33, 4), mr33=int(mr33), chr33=round(chr33, 4), props=props,
            ))

    (HERE / "screen_l6_results.json").write_text(json.dumps(res_all, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
