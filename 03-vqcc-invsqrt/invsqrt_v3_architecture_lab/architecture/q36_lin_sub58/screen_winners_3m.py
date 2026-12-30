# SPDX-License-Identifier: Apache-2.0
"""Fast, bug-free 3.13M screen of tight L=7 AND L=6 algebraic curves (fixed quarter-U units, 0 negative shifts!).

Tests:
  - Quadratic: 2*S(<=14)+S(<=14) [+-0.58U], 2*S(<=14)+S(<=13) [+-1.08U], 2*S(<=13)+S(<=13) [+-1.88U]
  - Cubic:     w0_12f (0 ANDs, +-1.59U), 4and_F (4 ANDs, +-1.51U), 5and_F (5 ANDs, +-0.85U), exact
  - Frontends: t5+D2_mux17 (491.0T), t5+D2_mux18 (493.0T), t6+D2_dm1 (493.5T), t6+D2_mux17 (509.0T), t6+D2_mux18 (511.0T)
  - Both L=7 (C in [0, 12], 4 bits!) AND L=6 (C in [0, 24], 5 bits!)
  - Both 33 rotations AND TRUE 32 rotations (w & ~1)!
"""
from __future__ import annotations

import os, sys, time, math, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36M8 = ARCH / "q36_m8"
for _p in (HERE, SKIP, SKIP / "vendor", Q36M8):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_front import (
    load_reference, norm_root_m7_full, div2_m7_from_D19,
    main_m, obs_std, check_skip_dropin_invariants, MAX_X, offset,
)
from screen_p021_3m import div1_tapered_m7
from screen_l6_l7_3m import eval_both_parity


def build_hP_clean(q_mode, c_mode, L=7, b_qu=0):
    """Build exact integer h_P(T) in QUARTER-U (= EIGHTH-P) units (ZERO negative shifts!).
    1 P-unit = 2 U-units = 8 quarter-U units!
      - 2*S term at s=i+j: weight 2^(15 - s) quarter-U (s=15 -> 1 qU = 0.25 U; s=14 -> 2 qU = 0.5 U)
      - 1*S term at s=i+j: weight 2^(14 - s) quarter-U (s=14 -> 1 qU = 0.25 U; s=13 -> 2 qU = 0.5 U)
      - Total exact quad at max: 12288 quarter-U (= 3072 U = 1536 P).
      - Cubic at max: 80 quarter-U (= 20 U = 10 P).
      - Ideal target in quarter-U: 4 + qp_ex + cp_ex (since +1 U = +4 qU for P + 0.5!).
      - For best-of-{2*hP, 2*hP+1} covering to +-0.5 U: hP = floor((h_ideal_U + 0.5) / 2) = (h_qU + 2) >> 3!
    """
    B = 19 - L
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    a_mid = (t + 0.5) * (1 << L) / (2.0**25)
    if q_mode == "exact_q":
        qu_q = np.rint(6.0 * (a_mid**2) * (2.0**25)).astype(np.int64)
    else:
        s2, s1 = {
            "2s14_s14": (14, 14),  # exact +-0.58 U!
            "2s14_s13": (14, 13),  # exact +-1.08 U!
            "2s13_s13": (13, 13),  # exact +-1.88 U!
            "2s14_s12": (14, 12),
            "4s14_s13": (14, 13),  # identical to 4*S(<=14)-S(<=13) check below
        }[q_mode]
        qu_q = np.full_like(t, 12288)
        if q_mode == "4s14_s13":
            for i in range(1, B + 1):
                for j in range(i + 1, B + 1):
                    s = i + j; xij = z(i) ^ z(j)
                    if s <= 14: qu_q -= xij << (16 - s)
                    if s <= 13: qu_q += xij << (14 - s)
        else:
            for i in range(1, B + 1):
                for j in range(i + 1, B + 1):
                    s = i + j; xij = z(i) ^ z(j)
                    if s <= s2: qu_q -= xij << (15 - s)
                    if s <= s1: qu_q -= xij << (14 - s)

    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    A = (mag >> (B - 2)) & 1; Bb = (mag >> (B - 3)) & 1
    D = (mag >> (B - 4)) & 1; E = (mag >> (B - 5)) & 1; F = (mag >> (B - 6)) & 1
    sv = [None] + [1 - 2 * z(i) for i in range(1, 8)]

    if c_mode == "exact_c":
        qu_c = np.rint(5.0 * (a_mid**3) * (2.0**25)).astype(np.int64)
    elif c_mode == "w0_12f":
        # 0-AND Walsh in half-U (*2 -> quarter-U), max|e| = 1.59 U!
        qu_c = 2 * (10*sv[1] + 9*sv[2] + 5*sv[3] + 2*sv[4] + 1*sv[5] + 1*sv[6]
                    + 4*sv[1]*sv[2]*sv[3] + 2*sv[1]*sv[2]*sv[4]
                    + 1*sv[1]*sv[3]*sv[4] + 1*sv[1]*sv[2]*sv[5]
                    + 1*sv[2]*sv[3]*sv[4] + 1*sv[1]*sv[3]*sv[5])
    elif c_mode == "w0_10f":
        qu_c = 2 * (10*sv[1] + 9*sv[2] + 5*sv[3] + 2*sv[4] + 1*sv[5] + 1*sv[6]
                    + 4*sv[1]*sv[2]*sv[3] + 2*sv[1]*sv[2]*sv[4]
                    + 1*sv[1]*sv[3]*sv[4] + 1*sv[1]*sv[2]*sv[5])
    elif c_mode == "4and_F":
        # 4 ANDs (ab, ad, abd, abe) + F, half-U -> max|e| = 1.51 U!
        ab = A & Bb; ad = A & D; abd = ab & D; abe = ab & E
        qu_c = 2 * sgn * (7*A + 1*Bb + 0*D + 1*E + 2*F + 9*ab + 5*ad + 7*abd + 6*abe)
    elif c_mode == "5and_F":
        # 5 ANDs (ab, ad, abd, abe, abf) in half-U -> max|e| ~ 0.90 U!
        ab = A & Bb; ad = A & D; abd = ab & D; abe = ab & E; abf = ab & F
        # Fit weights: exact*2 on top bins (A=B=1, D,E,F=0..7):
        # 11000->9.1, 11001->10.3, 11010->11.6, 11011->13.0, 11100->14.5, 11101->16.1, 11110->17.8, 11111->19.6 (*2 = 18..39!)
        # 4*A + 1*Bb + 1*D + 1*E + 1*F + 13*ab + 4*ad + 6*abd + 5*abe + 3*abf
        qu_c = 2 * sgn * (4*A + 1*Bb + 1*D + 1*E + 1*F + 13*ab + 4*ad + 6*abd + 5*abe + 3*abf)
    else:
        raise ValueError(c_mode)

    # h_qU = qu_q + qu_c + 4 + b_qu; hP = (h_qU + 2) >> 3
    hP = (qu_q + qu_c + 6 + b_qu) >> 3
    ex_u = 1.0 + 1.5 * (a_mid**2) * (2.0**25) + 1.25 * (a_mid**3) * (2.0**25)
    # Best-of-{2*hP, 2*hP+1} error (true 1-U error achievable with taps!)
    err_best = np.minimum(np.abs(2.0 * hP - ex_u), np.abs(2.0 * hP + 1.0 - ex_u))
    return hP, float(err_best.max()), float(np.sqrt(np.mean(err_best**2)))


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    specs = [
        (7, "exact_q",  "exact_c"),
        (7, "2s14_s14", "5and_F"),
        (7, "2s14_s14", "w0_12f"),
        (7, "2s14_s14", "4and_F"),
        (7, "2s14_s13", "5and_F"),
        (7, "2s14_s13", "w0_12f"),
        (7, "2s14_s13", "4and_F"),
        (7, "2s13_s13", "w0_12f"),
        (6, "exact_q",  "exact_c"),
        (6, "2s14_s14", "5and_F"),
        (6, "2s14_s14", "w0_12f"),
        (6, "2s14_s13", "5and_F"),
        (6, "2s14_s13", "w0_12f"),
        (6, "2s14_s13", "4and_F"),
        (6, "2s13_s13", "w0_12f"),
        (6, "2s13_s13", "4and_F"),
    ]
    print("=== CURVE BEST-OF-2-PARITY ERRORS (U-units) ===", flush=True)
    built = []
    for L, qm, cm in specs:
        B = 19 - L; half = 1 << (B - 1)
        idx_260615 = (260615 >> L) + half
        best = None
        for bq in range(-32, 33):
            hP, mx, rms = build_hP_clean(qm, cm, L=L, b_qu=bq)
            if int(hP[idx_260615]) <= 1528 and int(hP.min()) >= 0:
                if best is None or mx < best[0] or (mx == best[0] and rms < best[1]):
                    best = (mx, rms, bq, hP)
        if best is None:
            for bq in range(-32, 33):
                hP, mx, rms = build_hP_clean(qm, cm, L=L, b_qu=bq)
                if int(hP[idx_260615]) <= 1528:
                    if best is None or mx < best[0] or (mx == best[0] and rms < best[1]):
                        best = (mx, rms, bq, hP)
        mx, rms, bq, hP = best
        print(f"  L={L} {qm:8s}+{cm:7s} bq={bq:+3d}: hP=[{hP.min():4d},{hP.max():4d}] hP(260615)={hP[idx_260615]:4d} | max|e|={mx:4.2f}U rms={rms:4.2f}U", flush=True)
        built.append((L, qm, cm, bq, hP, mx, rms))

    D5, _ = div1_tapered_m7(q, dl, f=5)
    D6, _ = div1_tapered_m7(q, dl, f=6)
    frontends = [
        ("t5+D2_mux18@C6", D5, 18, 493.0),
        ("t6+D2_dm1@C6",   D6,  0, 493.5),
        ("t6+D2_mux17@C6", D6, 17, 509.0),
        ("t6+D2_mux18@C6", D6, 18, 511.0),
    ]
    results = []
    inv_done = False
    for fnm, D, d2m, fc in frontends:
        _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=d2m)
        P = P0 ^ code
        print(f"\n=== {fnm} (DIV1+DIV2 = {fc:.1f} T) ===", flush=True)
        for L, qm, cm, bq, hP, mx, rms in built:
            B = 19 - L; half = 1 << (B - 1)
            T = P >> L
            hv = hP[T + half]
            u0 = 2 * (P + hv)
            u1 = u0 ^ 1
            if int(u1.max()) >= 524288 or int(u0.min()) < -524288:
                continue
            C_val = ((P & ((1 << L) - 1)) + hv) >> L
            y0, _, wb0 = main_m(q, u0, 7, 3)
            y1, _, wb1 = main_m(q, u1, 7, 3)
            if wb0 or wb1:
                continue
            m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, n_rot=33)
            if m33 > 95_000_000:
                m32, c32, wx32 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, n_rot=32)
            else:
                m32, c32, wx32 = -1, 999.0, -1
            bph = min(c33, c32); rt = "32r" if c32 < c33 else "33r"
            tag = "WIN!" if m33 > 0 else "FAIL"
            print(
                f"  {tag} L={L} {qm:8s}+{cm:7s} bq={bq:+3d} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] | "
                f"R33={m33/1e6:+6.1f}M({c33:6.2f}T,wx={wx33:7d}) | T32={m32/1e6:+5.1f}M({c32:6.2f}T) | "
                f"D12+Ph={fc+bph:6.2f}T [{rt}]",
                flush=True,
            )
            results.append(dict(
                front=fnm, f_cost=fc, L=L, qm=qm, cm=cm, bq=bq, max_u=round(mx, 3),
                C=[int(C_val.min()), int(C_val.max())],
                m33=int(m33), ch33=round(c33, 4), wx33=int(wx33),
                m32=int(m32), ch32=round(c32, 4), wx32=int(wx32),
                d12_plus_ph=round(fc + bph, 4), best_rt=rt,
            ))
            if not inv_done and m33 > 50_000_000 and qm != "exact_q":
                bad = check_skip_dropin_invariants(q, u0)
                print(f"    >>> DROP-IN BM_HEAD & END.recode CHECK (ALL 3.13M x 2): bad={bad} <<<", flush=True)
                inv_done = True

    (HERE / "screen_winners_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
