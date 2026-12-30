# SPDX-License-Identifier: Apache-2.0
"""15-second L = 8 (B = 11, C in [0, 6]!) BREAKTHROUGH AUDIT:
  1. Check L = 8 exact + hardware curves (`s13`, `s14c2`, `s14`, `s15c2`, `s15` x `m4_4and`, `m5_5and`, `m5_ex`)
     across ALL frontends: F5_dm1+D2_m17 (487 T), F5_dm1+D2_m18 (489 T), F6_dm1+D2_dm1 (490 T),
     F6_dm1+D2_m16 (503 T), F6_dm1+D2_m18 (507 T)!
  2. Check L = 8 LIFT.populate for BOTH:
     - Mode A (`w = 9` c0-ONLY FIVE -> RECOVER = 0.00 T!!): does `(A5, c0)` or `(A5, c0, s)` determine `(C[2], C[1])` on BOTH T_old and T_new?!
     - Mode B (`w = 10` c0+c1 FIVE): `(A3/A4, c1, c0)` -> SINGLE BIT `C[2]` (2 ANDs?!) + `RECOVER(c1)`!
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


def check_l8_lift_modes(hp):
    print("=== 1. L = 8 (C in [0, 6]) LIFT.populate & RECOVER SUPPORT ANALYSIS ===", flush=True)
    L = 8; B = 11; half = 1024
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 255; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 255
    To = To[reach]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    so = (To < 0).astype(np.int64); sn = (Tn < 0).astype(np.int64)
    c0 = C & 1; c1 = (C >> 1) & 1; c2 = (C >> 2) & 1
    C12 = C >> 1  # in [0..3] (2 bits: c2, c1)
    print(f"  C range: [{C.min()}, {C.max()}]")

    # Mode A (c0-ONLY FIVE -> ZERO RECOVER!!): check (A_k, c0) -> (c2, c1) on BOTH T_old and T_new!
    for use_s in (False, True):
        for kf in range(4, 8):
            ao = mo >> (10 - kf); an = mn >> (10 - kf)
            ko = (ao << 1) | c0; kn = (an << 1) | c0
            if use_s: ko = (ko << 1) | so; kn = (kn << 1) | sn
            nb = kf + 1 + int(use_s); ns = 1 << nb
            tab = np.full(ns, -1, dtype=np.int64)
            ok = True
            for kk in (ko, kn):
                for kv, cv in zip(kk, C12):
                    if tab[kv] == -1: tab[kv] = cv
                    elif tab[kv] != cv: ok = False; break
                if not ok: break
            if ok:
                print(f"  MODE A (c0-ONLY, ZERO RECOVER!!): (A{kf}, c0, s={use_s}) [{nb}b] -> (C2,C1) EXACT on BOTH! care={int(np.sum(tab>=0))}/{ns}", flush=True)
                break

    # Mode B (c0+c1 FIVE): check (A_k, c1, c0) -> C[2] (SINGLE BIT!!) on BOTH T_old and T_new!
    for kf in (3, 4, 5):
        ao = mo >> (10 - kf); an = mn >> (10 - kf)
        ko = (ao << 2) | (c1 << 1) | c0; kn = (an << 2) | (c1 << 1) | c0
        ns = 1 << (kf + 2)
        tab = np.full(ns, -1, dtype=np.int64)
        ok = True
        for kk in (ko, kn):
            for kv, cv in zip(kk, c2):
                if tab[kv] == -1: tab[kv] = cv
                elif tab[kv] != cv: ok = False; break
            if not ok: break
        if ok:
            print(f"  MODE B (c0+c1): (A{kf}, c1, c0) [{kf+2}b] -> SINGLE BIT C[2] EXACT on BOTH! care={int(np.sum(tab>=0))}/{ns}", flush=True)
            if kf <= 4:
                for a in range(1 << kf):
                    vals = [int(tab[(a << 2) | cc]) for cc in range(4)]
                    if any(v >= 0 for v in vals):
                        print(f"    a{kf}={a:2d} ({a:0{kf}b}): cc=0..3 -> " + " ".join("." if v < 0 else str(v) for v in vals))
            break

    # Mode B RECOVER(c1) on T_new ONLY:
    for lb in (0, 1, 2):
        lh = (Lo >> (L - lb)) if lb else np.zeros_like(Lo)
        for kf in range(4, 7):
            fn = mn >> (10 - kf)
            nb = kf + lb + 1
            kk = (((fn << lb) | lh) << 1) | c0
            ns = 1 << nb
            mn1 = np.full(ns, 9, np.int64); mx1 = np.full(ns, -9, np.int64)
            np.minimum.at(mn1, kk, c1); np.maximum.at(mx1, kk, c1)
            if not np.any(mx1 > mn1):
                print(f"  MODE B T_new-only RECOVER(c1): kf={kf} lb={lb} -> {nb} inputs, {int(np.sum(mn1<9))}/{ns} care!", flush=True)
                break


def main():
    t0 = time.time()
    L = 8; B = 11; half = 1024
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64); sgn = 1 - 2 * s
    mag = np.where(t < 0, ~t, t)
    def zb(i): return s if i == 1 else (~t >> (B - i)) & 1

    p_mid8 = (t.astype(float) + 0.5) / float(1 << 17)
    h8_ex = np.minimum(1528, np.rint((2.0**26) * (0.375 * p_mid8**2 + 0.3125 * p_mid8**3)).astype(np.int64))
    check_l8_lift_modes(h8_ex)

    # Build L = 8 hardware curves (B = 11!)
    S_eq = {}; pairs = {}
    for sv in range(3, 16):
        plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
        pairs[sv] = plist; S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
    print(f"\nL = 8 (B = 11) pair counts: s12={len(pairs[12])}, s13={len(pairs[13])}, s14={len(pairs[14])}, s15={len(pairs[15])}", flush=True)
    S_int = np.zeros_like(t)
    for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)
    q16_s13 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13]
    q16_s14 = q16_s13 + 6 * S_eq[14]
    q16_s15 = q16_s14 + 3 * S_eq[15]
    for arr in (q16_s13, q16_s14, q16_s15):
        arr -= int(arr[half])

    A = (mag >> 9) & 1; Bb = (mag >> 8) & 1; D_b = (mag >> 7) & 1; E = (mag >> 6) & 1; F = (mag >> 5) & 1
    bin5 = (A << 4) | (Bb << 3) | (D_b << 2) | (E << 1) | F
    ab = A & Bb; ad = A & D_b; abd = ab & D_b
    m5_ex = np.minimum(17, np.rint(20.0 * (((bin5 + 0.5) / 32.0)**3)).astype(np.int64))
    m4_4and = Bb + 3 * A + 5 * ab + 2 * ad + 2 * (A & E) + 3 * abd
    m3_3and = Bb + 3 * A + 6 * ab + 3 * ad + 3 * abd

    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    D5, _ = pd.div1_lin_tuned(q, delta, 18, 5, "dm1", "1ms")
    D6, _ = pd.div1_lin_tuned(q, delta, 18, 6, "dm1", "1ms")

    print("\n=== 2. L = 8 3.13M LP (R33) ACROSS ALL FRONTENDS ===", flush=True)
    idx_top = (260615 >> 8) + half
    for fn, fcost, D_use, m2, mu2 in [
        ("F5_dm1+D2_m17", 487.0, D5, "mux", 17),
        ("F5_dm1+D2_m18", 489.0, D5, "mux", 18),
        ("F6_dm1+D2_dm1", 490.0, D6, "dm1", 0),
        ("F6_dm1+D2_m16", 503.0, D6, "mux", 16),
        ("F6_dm1+D2_m17", 505.0, D6, "mux", 17),
        ("F6_dm1+D2_m18", 507.0, D6, "mux", 18),
    ]:
        P_raw, _ = pd.div2_lin_tuned(q, D_use, 19, 18, 1, m2, "1ms", mu2)
        P = P_raw ^ code_k; T = P >> 8
        print(f"  --- {fn} ({fcost:.1f} T) ---", flush=True)
        for nm, q16, mv in [
            ("L8_exact",     None,    None),
            ("L8_s15+m5ex",  q16_s15, m5_ex),
            ("L8_s14+m5ex",  q16_s14, m5_ex),
            ("L8_s13+m5ex",  q16_s13, m5_ex),
            ("L8_s14+m4_4",  q16_s14, m4_4and),
            ("L8_s13+m4_4",  q16_s13, m4_4and),
            ("L8_s13+m3_3",  q16_s13, m3_3and),
        ]:
            best = None
            if q16 is None:
                cands = [(0, h8_ex)]
            else:
                cands = []
                for b16 in range(-4, 24, 4):
                    hp = (q16 + sgn * mv * 8 + b16) >> 4
                    if int(hp.min()) >= 0 and int(hp[idx_top]) <= 1528:
                        cands.append((b16, hp))
            for b16, hp in cands:
                H = P + hp[T + half]
                if int(H.max()) > 262143 or int(H.min()) < -262144 or int(np.sum((H ^ P) < 0)) > 0:
                    continue
                U = (H << 1) | (T & 1)
                y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
                y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
                e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
                e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
                med = int(np.median(e0))
                wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
                mr, ch, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
                if best is None or mr > best[0]: best = (mr, ch, b16)
                if mr > 65e6: break
            if best and best[0] > 0:
                bud = 1611.1111 - (738.75 + fcost + best[1])
                print(f"    PASS {nm:13s} b={best[2]:+3d} | R33={best[0]/1e6:+6.1f}M ({best[1]:5.1f}T) | F+Ph={fcost+best[1]:6.1f}T | BUD58k={bud:6.1f}T", flush=True)
            else:
                ms = "OVF" if best is None else f"{best[0]/1e6:+.1f}M"
                print(f"    fail {nm:13s} | R33={ms}", flush=True)
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
