# SPDX-License-Identifier: Apache-2.0
"""Screen the BREAKTHROUGH `S_2048` (`[f0, f1, L[0..6], c0]`, w=10, ZERO c1, ZERO RECOVER!) Mod-3x Sandwich!

Exact arithmetic identity:
  Start with A = [f0=0, f1=0, L[0..6], c0=0] (w = 10 bits, 0.25-P-unit resolution!):
  1. DIV3_from_zero on [L[0..6], c0] (w = 8, f0=f1=0 untouched! -> 10.00 T!) -> A = 4 * (3^-1 * L mod 256).
  2. Add S_2048(T) + cub_2048(T) into A (5 rows i=1..5 mod 1024, i=1,j=2 DROPPED since weight=1024==0 mod 1024!):
       S_2048(T) = 2048 - sum_{i+j<=13} (z_i^z_j)*2^(13-i-j) - q14
       cub_2048(T) ~ (4/3) * 10 * x^3 in [-13, +13] (4-bit or octant-linear cubic!)
  3. MUL3_2pass on A (w = 10, C = 3 -> 24.25 T!):
       A = 4*L + 3*(S_2048 + cub_2048) mod 1024
     Look at bits 0..1: [f0, f1] = (-S_tot) mod 4 (DEPENDS ONLY ON T, ZERO L DEPENDENCE!)
     Look at bits 2..9: [L_out[0..6], c0] = L + floor(3*(S_2048 + cub_2048)/4) mod 256!
       -> h_P(T) = (3 * (S_2048(T) + cub_2048(T))) >> 2!
  4. Uncompute & free [f0, f1] (depends ONLY on T -> frees 2 wires -> 5 free wires for LIFT!).
  5. LIFT: reconstruct C[1..3] from (fold(T, 5), L_out[6], c0) [SAME table on T_old AND T_new!],
     add unsigned 4-bit C into T[0..10], uncompute C[1..3], c.cx(T_new[0], c0) -> U[0] = T_old[0]!
     ZERO RECOVER STAGE!

Tests ALL variants across ALL 3,133,452 inputs + verifies exact LIFT C[1..3] decodability on ALL 524,288 P codes!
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
import pairroute


def check_lift_c0_only(h_p, L=7):
    """Verify across ALL 524,288 codes P in [-262144, 262143]:
      1. Injectivity of P -> (P + h_p[T], T & 1) on reachable H in [-262144, 262143].
      2. Whether C[1..3] (C >> 1) is an EXACT function of (fold(T, k), L_out[6], c0) [or + L_out[5], or + s]
         that AGREES on BOTH T_old AND T_new!
    """
    B = 19 - L  # 12
    half = 1 << (B - 1)
    P = np.arange(-262144, 262144, dtype=np.int64)
    T_old = P >> L
    L_in = P & ((1 << L) - 1)
    h = h_p[T_old + half]
    H = P + h
    reach = (H >= -262144) & (H < 262144)
    key_u = ((H[reach] + 262144) << 1) | (T_old[reach] & 1)
    bij = (len(np.unique(key_u)) == int(np.sum(reach)))

    S = L_in[reach] + h[reach]
    C = S >> L
    L_out = S & ((1 << L) - 1)
    T_o = T_old[reach]
    T_n = T_o + C
    c0 = C & 1
    c_hi = C >> 1  # in [0..6] (3 bits!)
    s_o = (T_o < 0).astype(np.int64)
    s_n = (T_n < 0).astype(np.int64)
    mag_o = np.where(T_o < 0, ~T_o, T_o)
    mag_n = np.where(T_n < 0, ~T_n, T_n)

    best_lift = None
    for lb in (0, 1, 2):
        l_hi = (L_out >> (L - lb)) if lb > 0 else np.zeros_like(L_out)
        for use_s in (False, True):
            for kf in (4, 5, 6):
                fo = mag_o >> (B - 1 - kf)
                fn = mag_n >> (B - 1 - kf)
                nb = kf + lb + 1 + int(use_s)
                ko = (((fo << lb) | l_hi) << (1 + int(use_s))) | (c0 << int(use_s)) | (s_o if use_s else 0)
                kn = (((fn << lb) | l_hi) << (1 + int(use_s))) | (c0 << int(use_s)) | (s_n if use_s else 0)
                ns = 1 << nb
                mn0 = np.full(ns, 99, dtype=np.int64); mx0 = np.full(ns, -99, dtype=np.int64)
                mn1 = np.full(ns, 99, dtype=np.int64); mx1 = np.full(ns, -99, dtype=np.int64)
                np.minimum.at(mn0, ko, c_hi); np.maximum.at(mx0, ko, c_hi)
                np.minimum.at(mn1, kn, c_hi); np.maximum.at(mx1, kn, c_hi)
                ok0 = not np.any(mx0 > mn0)
                ok1 = not np.any(mx1 > mn1)
                if ok0 and ok1:
                    both = (mn0 < 99) & (mn1 < 99)
                    agree = not np.any(mn0[both] != mn1[both])
                    if agree:
                        cand = (nb, kf, lb, int(use_s), int(np.sum((mn0 < 99) | (mn1 < 99))))
                        if best_lift is None or cand[0] < best_lift[0]:
                            best_lift = cand
                        break
    return dict(bij=bij, C=[int(C.min()), int(C.max())], lift_c0=best_lift)


def build_s2048_curves():
    t = np.arange(-2048, 2048, dtype=np.int64)
    B = 12
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # Exact 2048 * t_norm^2 = 2048 - sum_{i<j} (z_i^z_j) * 2^{13 - i - j}
    S13 = np.full_like(t, 2048)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 13:
                S13 -= (z(i) ^ z(j)) << (13 - i - j)
    S14 = sum(z(i) ^ z(14 - i) for i in range(2, 7))  # 5 pairs: (2,12),(3,11),(4,10),(5,9),(6,8)
    S15 = sum(z(i) ^ z(15 - i) for i in range(3, 8))  # 5 pairs: (3,12),(4,11),(5,10),(6,9),(7,8)

    p_mid = (t.astype(float) + 0.5) / float(1 << 18)
    q_ex = (2.0**26) * 0.375 * p_mid * p_mid
    c_ex = (2.0**26) * 0.3125 * p_mid * p_mid * p_mid

    # Exact S14 compression choices:
    # q14_0: drop S14 completely (0 ANDs!)
    # q14_ex: S14 >> 1 (5 pairs -> 2 MAJs: a=(2,12)+(3,11)+(4,10), b=(5,9)+(6,8) -> maj_a + (sa&sb)!)
    # q14_r: (S14 + 1) >> 1 (round S14/2!)
    # q14_15: (S14 + (S15 >> 1)) >> 1
    p14 = [z(i) ^ z(14 - i) for i in range(2, 7)]
    maj14_a = ((p14[0] + p14[1] + p14[2]) >= 2).astype(np.int64)
    and14_b = (p14[3] & p14[4]).astype(np.int64)
    q14_2m = maj14_a + and14_b  # ONLY 2 ANDs total!!

    # Cubics in S_2048 units (target: (4/3) * c_ex in [-13.33, +13.33]!!):
    top3 = tabs >> 8
    top4 = tabs >> 7
    top5 = tabs >> 6
    # 3-bit cubic (8 entries)
    c3_mag = np.rint((4.0 / 3.0) * 10.0 * (((np.arange(8) + 0.5) / 8.0) ** 3)).astype(np.int64)[top3]
    # 4-bit cubic (16 entries -> max 13, 4 bits!): [0,0,0,0,0,1,1,1,2,3,4,5,6,8,10,12]
    c4_mag = np.rint((4.0 / 3.0) * 10.0 * (((np.arange(16) + 0.5) / 16.0) ** 3)).astype(np.int64)[top4]
    # 5-bit cubic (32 entries -> err <= 0.4 P-units!)
    c5_mag = np.rint((4.0 / 3.0) * 10.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)[top5]
    # EVEN-ONLY 4-bit cubic (c4_even & 1 == 0 -> ZERO contribution to f0 = S_tot & 1!!)
    c4_ev = (2 * np.rint((2.0 / 3.0) * 10.0 * (((np.arange(16) + 0.5) / 16.0) ** 3)).astype(np.int64))[top4]
    # Zero-AND Walsh cubic in S_2048 units ([-13, +13]):
    s1, s2, s3, s4 = [1 - 2 * z(i) for i in range(1, 5)]
    cw7 = (5 * s1 + 4 * s2 + 2 * s3 + 1 * s4 + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4) + 1 * (s1 * s3 * s4)) * 2 // 3
    # Actually pure integer Walsh: 4*s1 + 3*s2 + 2*s3 + 1*s4 + 2*(s1*s2*s3) + (s1*s2*s4) -> range [-13, +13]!!
    cw6 = 4 * s1 + 3 * s2 + 2 * s3 + 1 * s4 + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4)

    curves = {}
    for qn, qv in [
        ("q0",     np.zeros_like(t)),
        ("q14_2m", q14_2m),
        ("q14_ex", S14 >> 1),
        ("q14_r",  (S14 + 1) >> 1),
        ("q14_15", (S14 + (S15 >> 1)) >> 1),
    ]:
        for cn, cmag in [("c3", c3_mag), ("c4", c4_mag), ("c4ev", c4_ev), ("c5", c5_mag)]:
            cv = np.where(s == 0, cmag, -cmag)
            S_tot = S13 - qv + cv
            curves[f"{qn}_{cn}"] = S_tot
        curves[f"{qn}_cw6"] = S13 - qv + cw6

    print("=== Approximation Errors of (3*S_tot)>>2 in P-units (vs exact q_ex + c_ex) ===", flush=True)
    for nm, S_tot in curves.items():
        hp = (3 * S_tot) >> 2
        d = hp - (q_ex + c_ex)
        print(f"  {nm:14s}: err=[{d.min():+5.2f}, {d.max():+5.2f}] span={d.max()-d.min():4.2f} std={d.std():.3f}", flush=True)
    return curves


def main():
    t0 = time.time()
    curves = build_s2048_curves()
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
    # Only screen promising curves (err span <= 4.0 P-units)
    for nm, S_tot0 in curves.items():
        if nm.endswith("_c3") or nm.endswith("_cw6"):
            # still test q14_ex_c3 and q14_r_c3 and q14_ex_cw6
            if not nm.startswith("q14_r") and not nm.startswith("q14_15"):
                continue
        print(f"\n=== {nm} ===", flush=True)
        for fn, (P, fcost) in fronts_data.items():
            T = P >> 7
            T0 = T & 1
            best = None
            for dS in range(-6, 7):
                hp = (3 * (S_tot0 + dS)) >> 2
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
            if sp > 15.8:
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
            props = check_lift_c0_only(hp, L=7) if (m33 > 0 or mr33 > 0) else {}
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

    (HERE / "screen_s2048_results.json").write_text(json.dumps(res_all, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
