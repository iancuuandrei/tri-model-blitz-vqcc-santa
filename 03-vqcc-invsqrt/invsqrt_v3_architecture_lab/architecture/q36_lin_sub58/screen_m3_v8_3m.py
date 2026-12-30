# SPDX-License-Identifier: Apache-2.0
"""3,133,452-input screening of the v8 M3-factored curve:
    h_P(T) = 3 * (v8 >> 3) + f0(b) + f1(b)
where b = v8 & 7 = (b2, b1, b0), f0 = b2 | b1, f1 = b2 & (b1 | b0) -> [0,0,1,1,1,2,2,2]!
Only 4 integer rows of S(T) + M3_inv(11-13T) + M3_with_frac(13-15.5T) -> TOTAL FIVE ~ 86-98 T!!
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


def fit_walsh_v8_cubic(B, n_terms=10):
    """Fit 8 * (5/24) a^3 * 2^25 = (5/3) a^3 * 2^25 (max = 80/3 = 26.67 in eighth-P!) using 0-AND Walsh."""
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    sv = [None] + [1 - 2 * z(i) for i in range(1, 8)]
    a_mid = (t + 0.5) * (1 << (19 - B)) / (2.0**25)
    yp = (5.0 / 3.0) * (a_mid[half:]**3) * (2.0**25)  # max = 26.67!
    all_terms = [
        ("s1", sv[1]), ("s2", sv[2]), ("s3", sv[3]), ("s4", sv[4]), ("s5", sv[5]), ("s6", sv[6]),
        ("123", sv[1]*sv[2]*sv[3]), ("124", sv[1]*sv[2]*sv[4]),
        ("125", sv[1]*sv[2]*sv[5]), ("134", sv[1]*sv[3]*sv[4]),
        ("234", sv[2]*sv[3]*sv[4]), ("126", sv[1]*sv[2]*sv[6]), ("135", sv[1]*sv[3]*sv[5]),
    ][:n_terms]
    Xp = np.column_stack([f[half:] for _, f in all_terms]).astype(float)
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
    return full, float(best_e * 0.75), [(all_terms[j][0], int(w[j])) for j in range(m) if w[j] != 0]


def fit_and_v8_cubic(B, n_ands=4):
    """Fit (5/3) a^3 * 2^25 (max = 26.67 in eighth-P!) using 3 or 4 ANDs on signed mag."""
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    A = (mag >> (B - 2)) & 1; Bb = (mag >> (B - 3)) & 1
    D = (mag >> (B - 4)) & 1; E = (mag >> (B - 5)) & 1; F = (mag >> (B - 6)) & 1
    ab = A & Bb; ad = A & D; abd = ab & D; abe = ab & E; abf = ab & F
    if n_ands == 3:
        feats = [("A", A), ("B", Bb), ("D", D), ("E", E), ("ab", ab), ("ad", ad), ("abd", abd)]
    elif n_ands == 4:
        feats = [("A", A), ("B", Bb), ("D", D), ("E", E), ("F", F), ("ab", ab), ("ad", ad), ("abd", abd), ("abe", abe)]
    else:
        feats = [("A", A), ("B", Bb), ("D", D), ("E", E), ("F", F), ("ab", ab), ("ad", ad), ("abd", abd), ("abe", abe), ("abf", abf)]
    a_mid = (t + 0.5) * (1 << (19 - B)) / (2.0**25)
    yp = (5.0 / 3.0) * (a_mid[half:]**3) * (2.0**25)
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
    return full, float(best_e * 0.75), [(feats[j][0], int(w[j])) for j in range(m) if w[j] != 0]


def build_m3_v8_hP(L, s_max, c_kind, b8=0):
    """Exact h_P = 3 * (v8 >> 3) + (b2 | b1) + (b2 & (b1 | b0))!
    In eighth-P units of v = S(T) + (5/24) a^3 * 2^25:
      8 * S(T) = 4096 - sum_{s <= s_max} xij * 2^(14 - s)  (integer for s <= 14; half for s = 15!)
    """
    B = 19 - L; half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    a_mid = (t + 0.5) * (1 << L) / (2.0**25)
    ex_u = 1.0 + 1.5 * (a_mid**2) * (2.0**25) + 1.25 * (a_mid**3) * (2.0**25)

    if c_kind == "exact":
        c8 = np.rint((5.0 / 3.0) * (a_mid**3) * (2.0**25)).astype(np.int64)
    elif c_kind.startswith("w0_"):
        c8, _, _ = fit_walsh_v8_cubic(B, int(c_kind[3:]))
    elif c_kind.startswith("and"):
        c8, _, _ = fit_and_v8_cubic(B, int(c_kind[3:]))
    else:
        raise ValueError(c_kind)

    if s_max == 14:
        v8 = np.full_like(t, 4096) + c8 + b8
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                s = i + j
                if s <= 14:
                    v8 -= (z(i) ^ z(j)) << (14 - s)
    elif s_max == 15:
        v16 = np.full_like(t, 8192) + 2 * c8 + b8
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                s = i + j
                if s <= 15:
                    v16 -= (z(i) ^ z(j)) << (15 - s)
        v8 = v16 >> 1
    else:
        raise ValueError(s_max)

    q_int = v8 >> 3
    b2 = (v8 >> 2) & 1; b1 = (v8 >> 1) & 1; b0 = v8 & 1
    f0 = b2 | b1
    f1 = b2 & (b1 | b0)
    hP = 3 * q_int + f0 + f1
    err = np.minimum(np.abs(2.0 * hP - ex_u), np.abs(2.0 * hP + 1.0 - ex_u))
    return hP, float(err.max()), float(np.sqrt(np.mean(err**2)))


def main():
    t0 = time.time()
    print("=== M3 v8 CUBIC FITS (eighth-P of v = h_P / 3, max = 26.67) ===", flush=True)
    for k in (8, 10, 13):
        _, eu, sp = fit_walsh_v8_cubic(12, k)
        print(f"  w0_{k:2d}: max_U_err={eu:.2f}U | {sp}", flush=True)
    for na in (3, 4, 5):
        _, eu, sp = fit_and_v8_cubic(12, na)
        print(f"  and{na}: max_U_err={eu:.2f}U | {sp}", flush=True)

    print("\n=== M3 v8 CURVE ERRORS (U-units, best-of-2-parity) ===", flush=True)
    cands = []
    for L in (7, 6):
        B = 19 - L; half = 1 << (B - 1); idx_260615 = (260615 >> L) + half
        for s_max in (14, 15):
            for c_kind in ("w0_10", "w0_13", "and4", "and5", "exact"):
                if c_kind == "exact" and s_max == 14:
                    continue
                best_ge0 = None; best_any = None
                rng_b = range(-24, 17) if s_max == 14 else range(-32, 25)
                for bv in rng_b:
                    hP, mx, rms = build_m3_v8_hP(L, s_max, c_kind, b8=bv)
                    if int(hP[idx_260615]) <= 1528:
                        cand = (mx, rms, bv, hP)
                        if best_any is None or mx < best_any[0] or (mx == best_any[0] and rms < best_any[1]):
                            best_any = cand
                        if int(hP.min()) >= 0:
                            if best_ge0 is None or mx < best_ge0[0] or (mx == best_ge0[0] and rms < best_ge0[1]):
                                best_ge0 = cand
                # Save BOTH best_any (unbiased!) and best_ge0 if different!
                mx, rms, bv, hP = best_any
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
    inv_done = False
    for fnm, D, d2m, fc in [
        ("t5+D2_mux18@C6", D5, 18, 493.0),
        ("t6+D2_dm1@C6",   D6,  0, 493.5),
        ("t6+D2_mux17@C6", D6, 17, 509.0),
    ]:
        _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=d2m)
        P = P0 ^ code
        print(f"\n=== {fnm} (DIV1+DIV2 = {fc:.1f} T) ===", flush=True)
        for L, nm, s_max, c_kind, bv, hP, mx, rms in cands:
            if mx > 2.8 and fc < 500:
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
            if not inv_done and m33 > 40_000_000 and c_kind != "exact":
                bad = check_skip_dropin_invariants(q, u0)
                print(f"    >>> DROP-IN BM_HEAD & END.recode CHECK (ALL 3.13M x 2): bad={bad} <<<", flush=True)
                inv_done = True

    (HERE / "screen_m3_v8_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
