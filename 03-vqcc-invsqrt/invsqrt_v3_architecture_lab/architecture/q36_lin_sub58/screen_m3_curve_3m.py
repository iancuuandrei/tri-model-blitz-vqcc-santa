# SPDX-License-Identifier: Apache-2.0
"""3,133,452-input screening of the M3-factored curve:
    h_P(T) = 3 * (v4 >> 2) + ((v4 >> 1) & 1) + (v4 & 1)
where v4(T) ≈ 4 * ( (1/4) p^2 / 2^24 + (5/24) p^3 / 2^49 ) = 4 * S(T) + (5/6) p^3 / 2^49 (in quarter-P)!
Notice:
  - S(T) has ONLY 4 integer rows (W_1..W_4, IDENTICAL to council58/skip!)
  - Cubic in quarter-P has max ONLY 13.33 -> ultra-tiny 0-AND Walsh OR 2-AND cubic (0 extra rows!)
  - Adding b_{-1} + b_{-2} inside M3 costs ONLY +2.00 T (ZERO extra adder rows!)
  - Total FIVE = ~86 T (L=6) / ~98 T (L=7) -> FIVE+LIFT+RECOVER = ~133-139 T -> Q*C ~ 57,500!!
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36M8 = ARCH / "q36_m8"
for _p in (HERE, SKIP, SKIP / "vendor", Q36M8):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_front import (
    load_reference, norm_root_m7_full, div2_m7_from_D19,
    main_m, MAX_X, offset, check_skip_dropin_invariants,
)
from screen_p021_3m import div1_tapered_m7
from screen_l6_l7_3m import eval_both_parity


def fit_walsh_v4_cubic(B, n_terms=8):
    """Fit 4 * (5/24) a^3 * 2^25 = (5/6) a^3 * 2^25 (max = 40/3 = 13.333 in quarter-P!) using 0-AND Walsh."""
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    sv = [None] + [1 - 2 * z(i) for i in range(1, 8)]
    a_mid = (t + 0.5) * (1 << (19 - B)) / (2.0**25)
    target_v4 = (5.0 / 6.0) * (a_mid**3) * (2.0**25)  # max = 13.333!
    all_terms = [
        ("s1", sv[1]), ("s2", sv[2]), ("s3", sv[3]), ("s4", sv[4]), ("s5", sv[5]),
        ("123", sv[1]*sv[2]*sv[3]), ("124", sv[1]*sv[2]*sv[4]),
        ("125", sv[1]*sv[2]*sv[5]), ("134", sv[1]*sv[3]*sv[4]),
        ("s6", sv[6]), ("126", sv[1]*sv[2]*sv[6]), ("135", sv[1]*sv[3]*sv[5]),
    ][:n_terms]
    Xp = np.column_stack([f for _, f in all_terms])[half:].astype(float)
    yp = target_v4[half:]
    m = len(all_terms)
    c = np.zeros(m + 1); c[-1] = 1.0
    A_ub = np.vstack([np.column_stack([Xp, -np.ones(half)]), np.column_stack([-Xp, -np.ones(half)])])
    b_ub = np.concatenate([yp, -yp])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    w = np.rint(res.x[:m]).astype(np.int64)
    val = Xp @ w; best_e = np.max(np.abs(val - yp))
    for _ in range(4):
        for j in range(m):
            for dw in (-1, 1):
                e2 = np.max(np.abs(val + dw * Xp[:, j] - yp))
                if e2 < best_e - 1e-9:
                    w[j] += dw; val += dw * Xp[:, j]; best_e = e2
    full = np.zeros(2 * half, dtype=np.int64)
    for j, (_, f) in enumerate(all_terms):
        full += w[j] * f
    return full, float(best_e * 1.5), [(all_terms[j][0], int(w[j])) for j in range(m) if w[j] != 0]


def fit_and_v4_cubic(B, n_ands=3):
    """Fit (5/6) a^3 * 2^25 (max = 13.333 in quarter-P!) using 2, 3, or 4 ANDs on signed mag!"""
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    A = (mag >> (B - 2)) & 1; Bb = (mag >> (B - 3)) & 1
    D = (mag >> (B - 4)) & 1; E = (mag >> (B - 5)) & 1; F = (mag >> (B - 6)) & 1
    ab = A & Bb; ad = A & D; abd = ab & D; abe = ab & E
    if n_ands == 2:
        feats = [("A", A), ("B", Bb), ("D", D), ("E", E), ("ab", ab), ("ad", ad)]
    elif n_ands == 3:
        feats = [("A", A), ("B", Bb), ("D", D), ("E", E), ("ab", ab), ("ad", ad), ("abd", abd)]
    else:
        feats = [("A", A), ("B", Bb), ("D", D), ("E", E), ("F", F), ("ab", ab), ("ad", ad), ("abd", abd), ("abe", abe)]
    a_mid = (t + 0.5) * (1 << (19 - B)) / (2.0**25)
    yp = (5.0 / 6.0) * (a_mid[half:]**3) * (2.0**25)
    Xp = np.column_stack([f[half:] for _, f in feats]).astype(float)
    m = len(feats)
    c = np.zeros(m + 1); c[-1] = 1.0
    A_ub = np.vstack([np.column_stack([Xp, -np.ones(half)]), np.column_stack([-Xp, -np.ones(half)])])
    b_ub = np.concatenate([yp, -yp])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    w = np.rint(res.x[:m]).astype(np.int64)
    val = Xp @ w; best_e = np.max(np.abs(val - yp))
    for _ in range(4):
        for j in range(m):
            for dw in (-1, 1):
                e2 = np.max(np.abs(val + dw * Xp[:, j] - yp))
                if e2 < best_e - 1e-9:
                    w[j] += dw; val += dw * Xp[:, j]; best_e = e2
    full = np.zeros(2 * half, dtype=np.int64)
    for j, (_, f) in enumerate(feats):
        full += w[j] * f
    full *= sgn
    return full, float(best_e * 1.5), [(feats[j][0], int(w[j])) for j in range(m) if w[j] != 0]


def build_m3_hP(L, s_max, c_kind, b4=0, frac_map="b1_plus_b0"):
    """Compute h_P = 3*(v4 >> 2) + f(v4 & 3)!
    In quarter-P units of v = S(T) + (5/24) a^3 * 2^25:
      4 * S(T) = 2048 - sum_{s <= s_max} (z_i ^ z_j) * 2^(13 - s)  (integer for s <= 13; half for s = 14!)
    If s_max == 14: compute in eighth-P (`v8 = 4096 - sum_{s<=14} xij * 2^(14-s) + 2*c4 + b8`), then v4 = v8 >> 1!
    """
    B = 19 - L; half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    a_mid = (t + 0.5) * (1 << L) / (2.0**25)
    ex_u = 1.0 + 1.5 * (a_mid**2) * (2.0**25) + 1.25 * (a_mid**3) * (2.0**25)

    if c_kind == "exact":
        c4 = np.rint((5.0 / 6.0) * (a_mid**3) * (2.0**25)).astype(np.int64)
    elif c_kind.startswith("w0_"):
        c4, _, _ = fit_walsh_v4_cubic(B, int(c_kind[3:]))
    elif c_kind.startswith("and"):
        c4, _, _ = fit_and_v4_cubic(B, int(c_kind[3:]))
    else:
        raise ValueError(c_kind)

    if s_max == 13:
        v4 = np.full_like(t, 2048) + c4 + b4
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                s = i + j
                if s <= 13:
                    v4 -= (z(i) ^ z(j)) << (13 - s)
    elif s_max == 14:
        v8 = np.full_like(t, 4096) + 2 * c4 + b4
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                s = i + j
                if s <= 14:
                    v8 -= (z(i) ^ z(j)) << (14 - s)
        v4 = v8 >> 1
    else:
        raise ValueError(s_max)

    q_int = v4 >> 2
    b1 = (v4 >> 1) & 1
    b0 = v4 & 1
    if frac_map == "b1_plus_b0":
        # 00->0, 01->1, 10->1, 11->2 (ONLY +b1 + b0 inside M3 -> +2.00 T, ZERO extra rows!)
        hP = 3 * q_int + b1 + b0
    elif frac_map == "b1_only":
        # 00->0, 01->0, 10->1, 11->1 (ONLY +b1 as cin to M3 -> +0.50 T!)
        hP = 3 * q_int + b1
    else:
        raise ValueError(frac_map)

    err = np.minimum(np.abs(2.0 * hP - ex_u), np.abs(2.0 * hP + 1.0 - ex_u))
    return hP, float(err.max()), float(np.sqrt(np.mean(err**2)))


def main():
    t0 = time.time()
    print("=== M3 CUBIC FITS (quarter-P of v = h_P / 3, max = 13.33) ===", flush=True)
    for k in (6, 8, 10):
        _, eu, sp = fit_walsh_v4_cubic(12, k)
        print(f"  w0_{k:2d}: max_U_err={eu:.2f}U | {sp}", flush=True)
    for na in (2, 3, 4):
        _, eu, sp = fit_and_v4_cubic(12, na)
        print(f"  and{na}: max_U_err={eu:.2f}U | {sp}", flush=True)

    print("\n=== M3-FACTORED CURVE ERRORS (U-units, best-of-2-parity) ===", flush=True)
    cands = []
    for L in (7, 6):
        B = 19 - L; half = 1 << (B - 1); idx_260615 = (260615 >> L) + half
        for s_max in (13, 14):
            for c_kind in ("w0_8", "w0_10", "and3", "and4", "exact"):
                if c_kind == "exact" and s_max == 13:
                    continue
                for fm in ("b1_plus_b0",):
                    best_ge0 = None; best_any = None
                    rng_b = range(-12, 9) if s_max == 13 else range(-20, 17)
                    for bv in rng_b:
                        hP, mx, rms = build_m3_hP(L, s_max, c_kind, b4=bv, frac_map=fm)
                        if int(hP[idx_260615]) <= 1528:
                            cand = (mx, rms, bv, hP)
                            if best_any is None or mx < best_any[0] or (mx == best_any[0] and rms < best_any[1]):
                                best_any = cand
                            if int(hP.min()) >= 0:
                                if best_ge0 is None or mx < best_ge0[0] or (mx == best_ge0[0] and rms < best_ge0[1]):
                                    best_ge0 = cand
                    mx, rms, bv, hP = best_ge0 if best_ge0 is not None else best_any
                    nm = f"s{s_max}+{c_kind}"
                    print(f"  L={L} {nm:10s} b={bv:+3d}: hP=[{hP.min():4d},{hP.max():4d}] hP(260615)={hP[idx_260615]:4d} | max|e|={mx:.2f}U rms={rms:.2f}U", flush=True)
                    cands.append((L, nm, s_max, c_kind, bv, hP, mx, rms))

    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)
    D5, _ = div1_tapered_m7(q, dl, f=5)
    D6, _ = div1_tapered_m7(q, dl, f=6)

    results = []
    for fnm, D, d2m, fc in [
        ("t5+D2_mux18@C6", D5, 18, 493.0),
        ("t6+D2_dm1@C6",   D6,  0, 493.5),
        ("t6+D2_mux17@C6", D6, 17, 509.0),
    ]:
        _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=d2m)
        P = P0 ^ code
        print(f"\n=== {fnm} (DIV1+DIV2 = {fc:.1f} T) ===", flush=True)
        for L, nm, s_max, c_kind, bv, hP, mx, rms in cands:
            if mx > 3.2 and fc < 500:
                continue
            B = 19 - L; half = 1 << (B - 1)
            hv = hP[(P >> L) + half]
            u0 = 2 * (P + hv)
            if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288:
                continue
            C_val = ((P & ((1 << L) - 1)) + hv) >> L
            y0, _, wb0 = main_m(q, u0, 7, 3)
            y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
            if wb0 or wb1:
                continue
            m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
            m32, c32, wx32 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 32) if m33 > 95_000_000 else (-1, 999.0, -1)
            bph = min(c33, c32); rt = "32r" if c32 < c33 else "33r"
            tag = "WIN!" if m33 > 0 else "FAIL"
            print(
                f"  {tag} L={L} {nm:10s} b={bv:+3d} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] max={mx:.2f}U | "
                f"R33={m33/1e6:+6.1f}M({c33:6.2f}T,wx={wx33:7d}) | T32={m32/1e6:+5.1f}M({c32:6.2f}T) | "
                f"D12+Ph={fc+bph:6.2f}T [{rt}]",
                flush=True,
            )
            results.append(dict(
                front=fnm, f_cost=fc, L=L, nm=nm, s_max=s_max, c_kind=c_kind, bv=bv, max_u=round(mx, 3),
                C=[int(C_val.min()), int(C_val.max())],
                m33=int(m33), ch33=round(c33, 4), wx33=int(wx33),
                m32=int(m32), ch32=round(c32, 4), wx32=int(wx32),
                d12_plus_ph=round(fc + bph, 4),
            ))

    (HERE / "screen_m3_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
