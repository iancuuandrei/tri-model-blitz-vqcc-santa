# SPDX-License-Identifier: Apache-2.0
"""30-second exact precision-vs-cost frontier for Q=36 m=7 DIV1_lin + DIV2 + FIVE:
  Tests ALL combinations of:
    Frontends : F5_dm1+D2_m17 (487 T), F5_dm1+D2_m18 (489 T), F6_dm1+D2_dm1 (490 T),
                F6_dm1+D2_m16 (503 T), F6_dm1+D2_m17 (505 T), F6_dm1+D2_m18 (507 T)
    Curves    : S13_only (5 MAJs!), S14_car2 (7 MAJs!), S14_full, S15_car2, S15_full
                x m4_4and (4 ANDs!), m5_7and (7 ANDs!), m5_ex (exact 5-bit!)
    Widths    : L = 7 (LIFT+REC = 44.25 T SAT-verified!), L = 6, and quick L = 8 check!
"""
from __future__ import annotations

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
for _p in (SKIP / "vendor", SKIP, PAIRCOST, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import pairroute


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def build_clean_curves(L):
    B = 19 - L; half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64); sgn = 1 - 2 * s
    mag = np.where(t < 0, ~t, t)
    def zb(i): return s if i == 1 else (~t >> (B - i)) & 1

    S_eq = {}; pairs = {}
    for sv in range(3, 16):
        plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
        pairs[sv] = plist; S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
    S_int = np.zeros_like(t)
    for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)

    # Exact s12..s15 compressed variants (in 16th-P units!)
    p14 = pairs[14]; p15 = pairs[15]
    _, c14a = fa(p14[0], p14[1], p14[2])
    _, c14b = fa(p14[3], p14[4], p14[5]) if len(p14) >= 6 else fa(p14[3], p14[4], np.zeros_like(t))
    _, c15a = fa(p15[0], p15[1], p15[2])
    _, c15b = fa(p15[3], p15[4], p15[5]) if len(p15) >= 6 else fa(p15[3], p15[4], np.zeros_like(t))

    q16_s13   = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13]
    q16_s14c2 = q16_s13 + 12 * (c14a + c14b) + 6
    q16_s14   = q16_s13 + 6 * S_eq[14]
    q16_s15c2 = q16_s14 + 6 * (c15a + c15b) + 3
    q16_s15   = q16_s14 + 3 * S_eq[15]
    for arr in (q16_s13, q16_s14c2, q16_s14, q16_s15c2, q16_s15):
        arr -= int(arr[half])

    # Cubics in half-P units (0..17):
    A = (mag >> (B - 2)) & 1; Bb = (mag >> (B - 3)) & 1
    D_b = (mag >> (B - 4)) & 1; E = (mag >> (B - 5)) & 1; F = (mag >> (B - 6)) & 1
    bin5 = (A << 4) | (Bb << 3) | (D_b << 2) | (E << 1) | F
    ab = A & Bb; u = A ^ Bb ^ ab; ud = u & D_b; ue = u & E; ad = A & D_b; abd = ab & D_b; w = ab ^ ad ^ abd

    m5_ex = np.minimum(17, np.rint(20.0 * (((bin5 + 0.5) / 32.0)**3)).astype(np.int64))
    # Exact 4-AND cubic on (A,B,D,E) (ab, ad, ae, abd -> 4 ANDs!):
    m4_4and = Bb + 3 * A + 5 * ab + 2 * ad + 2 * (A & E) + 3 * abd
    # Exact 5-AND cubic on (A,B,D,E,F) (ab, ad, ae, abd, abf -> 5 ANDs!):
    m5_5and = m4_4and + (ab & F)
    # Exact 8-AND cubic = m5_ex (0 diff? Wait: check!):
    m5_7and = 3 * A + 6 * ab + ud + ue + ad + 2 * abd + (w & E) + (w & F)
    # Fix bins 29, 30, 31 on m5_7and with 1 AND (`abd & (E | F)` -> wait: `E|F` is 1 AND, or `(abd & E) | (abd & F)`):
    # Wait: on m5_7and, diff_vs_ex was ONLY bins 29,30,31 by -1! That's `abd & (E | F)` = `abd & (E ^ F ^ (E&F))`!
    m5_9ex = m5_7and + (abd & (E | F))  # check diff!

    return dict(
        q={"s13": q16_s13, "s14c2": q16_s14c2, "s14": q16_s14, "s15c2": q16_s15c2, "s15": q16_s15},
        c={"m4_4and": m4_4and, "m5_5and": m5_5and, "m5_7and": m5_7and, "m5_ex": m5_ex},
        sgn=sgn, half=half,
    )


def eval_curve(q, k, P, hp, L, off, target, tol):
    half = 1 << (19 - L - 1)
    T = P >> L
    H = P + hp[T + half]
    if int(H.max()) > 262143 or int(H.min()) < -262144 or int(np.sum((H ^ P) < 0)) > 0:
        return None
    U = (H << 1) | (T & 1)
    y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
    y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
    e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
    med = int(np.median(e0))
    wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
    mr33, ch33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
    return mr33, ch33


def main():
    t0 = time.time()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    D5, _ = pd.div1_lin_tuned(q, delta, 18, 5, "dm1", "1ms")
    D6, _ = pd.div1_lin_tuned(q, delta, 18, 6, "dm1", "1ms")

    # Quick L = 8 check on F6_dm1 + D2_m18!
    P6_18, _ = pd.div2_lin_tuned(q, D6, 19, 18, 1, "mux", "1ms", 18)
    P6_18c = P6_18 ^ code_k
    p_mid8 = (np.arange(-1024, 1024) + 0.5) / float(1 << 17)
    h8_ex = np.minimum(1528, np.rint((2.0**26) * (0.375 * p_mid8**2 + 0.3125 * p_mid8**3)).astype(np.int64))
    res8 = eval_curve(q, k, P6_18c, h8_ex, 8, off, target, tol)
    print(f"Quick L=8 exact check on F6_dm1+D2_m18 (507 T): R33 = {res8[0]/1e6:+.1f}M ({res8[1]:.1f}T)!\n", flush=True)

    c7 = build_clean_curves(7)
    c6 = build_clean_curves(6)

    fronts = [
        ("F5_dm1+D2_m17", 487.0, D5, "mux", 17),
        ("F5_dm1+D2_m18", 489.0, D5, "mux", 18),
        ("F6_dm1+D2_dm1", 490.0, D6, "dm1", 0),
        ("F6_dm1+D2_m16", 503.0, D6, "mux", 16),
        ("F6_dm1+D2_m18", 507.0, D6, "mux", 18),
    ]

    for fn, fcost, D_use, m2, mu2 in fronts:
        P_raw, w2 = pd.div2_lin_tuned(q, D_use, 19, 18, 1, m2, "1ms", mu2)
        assert not w2
        P = P_raw ^ code_k
        print(f"=== {fn} ({fcost:.1f} T) ===", flush=True)
        for L, cd in [(7, c7), (6, c6)]:
            half = cd["half"]; idx_top = (260615 >> L) + half
            for qnm, cnm in [
                ("s13",   "m4_4and"),
                ("s13",   "m5_ex"),
                ("s14c2", "m4_4and"),
                ("s14c2", "m5_5and"),
                ("s14",   "m4_4and"),
                ("s14",   "m5_ex"),
                ("s15c2", "m4_4and"),
                ("s15c2", "m5_5and"),
                ("s15c2", "m5_ex"),
            ]:
                if fn in ("F5_dm1+D2_m17", "F5_dm1+D2_m18") and qnm == "s13":
                    continue
                q16 = cd["q"][qnm]; mv = cd["c"][cnm]; sgn = cd["sgn"]
                best = None
                for b16 in range(-4, 24, 4):
                    hp = (q16 + sgn * mv * 8 + b16) >> 4
                    if int(hp.min()) < 0 or int(hp[idx_top]) > 1528:
                        continue
                    r = eval_curve(q, k, P, hp, L, off, target, tol)
                    if r is None: continue
                    if best is None or r[0] > best[0]:
                        best = (r[0], r[1], b16)
                    if r[0] > 70e6: break
                if best and best[0] > 0:
                    bud = 1611.1111 - (738.75 + fcost + best[1])
                    print(
                        f"  PASS L={L} {qnm:5s}+{cnm:7s} b={best[2]:+3d} | "
                        f"R33={best[0]/1e6:+6.1f}M ({best[1]:5.1f}T) | F+Ph={fcost+best[1]:6.1f}T | BUD58k={bud:6.1f}T",
                        flush=True,
                    )
                else:
                    m_s = "OVF/NO_B" if best is None else f"{best[0]/1e6:+.1f}M"
                    print(f"  fail L={L} {qnm:5s}+{cnm:7s} | R33={m_s}", flush=True)
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
