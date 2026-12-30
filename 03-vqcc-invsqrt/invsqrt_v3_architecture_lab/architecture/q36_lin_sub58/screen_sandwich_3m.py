# SPDX-License-Identifier: Apache-2.0
"""Decisive 3,133,452-input screen of our EXACT Mod-3x Sandwich curves:
    h_P(T) = 3 * S_int(T) + F_rem(T) + C_cubic(T)
on the newly discovered 472.0 - 489.5 T `F5_dm1` frontends (`div1_lin.py` 237.00 T + `div2_opt.py` 235.0-252.5 T)!

Key structure of `3 * S_int + F_rem + C_cubic`:
  - `S_int`: exact sum of `~x_{ij} * 2^(11 - s)` for `s <= 11` (ONLY 4 rows W_1..W_4, + carry-ins from s=12, 13!)
    - `s=12` (5 pairs): pop12 = 2*q12 + r12 -> add `q12` (2 bits: c12a, c12b) INTO `S_int` (multiplied by 3 for 0 T!!),
      leaving ONLY 1 bit `r12` (weight 3/2 P = 1.5 P) in `F_rem`!
    - `s=13` (6 pairs): pop13 = 2*q13 + r13 -> `q13` has weight 1/2 in S (= 3/2 P); combine `(r12, q13_0, q13_1)` -> carry into `S_int`!
  - `F_rem + C_cubic`: tiny 5-bit integer (`<= 31`) added ONCE into `L` BEFORE `DIV3` (or AFTER `MUL3`)!
    - Zero-AND Walsh cubic (`w0_10t` or `w0_12t`, max|e| = 1.1–1.5 U) OR 3/4-AND cubic (`max|e| = 1.0–1.5 U`)!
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
    main_m, MAX_X, offset, _wrap, check_skip_dropin_invariants,
)
from screen_l6_l7_3m import eval_both_parity


def div1_f5_dm1(Q, delta, mode="s"):
    """Exact match to div1_lin.py F1=5 dm1 (237.00 T verified!). mode='s' or '1ms' (both 237.00 T!)."""
    d_bits = 15; t0 = 6; F1 = 5; p_cut = -4; d = 2 * Q + 1
    V = _wrap(delta.astype(np.int64) << F1, d_bits + 1 + F1)
    s = {1: (V < 0).astype(np.int64)}
    w_tot = 0
    for j in range(1, 19):
        t = t0 - j
        if t >= p_cut: p, cin, ext = t, 0, 0
        elif t == p_cut - 1:
            p, ext = p_cut, 0
            cin = (1 - s[j]) if mode == "1ms" else s[j]
        elif t == p_cut - 2:
            p, cin, ext = p_cut, (d >> 1) & 1, 0
        else:
            p = -F1
            cin = (d >> (p - 1 - t)) & 1
            ext = (s[j - 1] ^ (Q & 1)) if (t == p_cut - 3) else 0
        T = (d >> (p - t)) << (p + F1)
        Vn = V + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wb = (d_bits + 1 - j) + F1
        lim = 1 << (wb - 1)
        w_tot += int(np.sum((Vn < -lim) | (Vn >= lim)))
        V = _wrap(Vn, wb)
        s[j + 1] = (V < 0).astype(np.int64)
    D = (1 - s[1]) << 18
    for j in range(2, 20): D = D + (s[j] << (19 - j))
    assert w_tot == 0
    return _wrap(D, 19)


def fit_cubic_P(B, c_mode):
    """Fit exact cubic (5/8) a^3 * 2^25 in HALF-P units (= U-units, max = 20 U = 10 P!) or QUARTER-P units."""
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
    sv = [None] + [1 - 2 * z(i) for i in range(1, 8)]
    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    A = (mag >> (B - 2)) & 1; Bb = (mag >> (B - 3)) & 1
    D = (mag >> (B - 4)) & 1; E = (mag >> (B - 5)) & 1; F = (mag >> (B - 6)) & 1
    ab = A & Bb; ad = A & D; abd = ab & D; abe = ab & E; abf = ab & F; ae = A & E
    a_mid = (t + 0.5) * (1 << (19 - B)) / (2.0**25)
    # In QUARTER-P (= HALF-U) units: max = 40!
    yp = 2.5 * (a_mid[half:]**3) * (2.0**25)

    if c_mode == "exact":
        return np.rint(2.5 * (a_mid**3) * (2.0**25)).astype(np.int64), 0.0, []
    elif c_mode == "w0_10":
        feats = [("s1", sv[1]), ("s2", sv[2]), ("s3", sv[3]), ("s4", sv[4]), ("s5", sv[5]), ("s6", sv[6]),
                 ("123", sv[1]*sv[2]*sv[3]), ("124", sv[1]*sv[2]*sv[4]),
                 ("125", sv[1]*sv[2]*sv[5]), ("134", sv[1]*sv[3]*sv[4])]
        sym = False
    elif c_mode == "w0_12":
        feats = [("s1", sv[1]), ("s2", sv[2]), ("s3", sv[3]), ("s4", sv[4]), ("s5", sv[5]), ("s6", sv[6]),
                 ("123", sv[1]*sv[2]*sv[3]), ("124", sv[1]*sv[2]*sv[4]),
                 ("125", sv[1]*sv[2]*sv[5]), ("134", sv[1]*sv[3]*sv[4]),
                 ("234", sv[2]*sv[3]*sv[4]), ("126", sv[1]*sv[2]*sv[6])]
        sym = False
    elif c_mode == "4and":
        feats = [("A", A), ("B", Bb), ("D", D), ("E", E), ("F", F), ("ab", ab), ("ad", ad), ("abd", abd), ("abe", abe)]
        sym = True
    elif c_mode == "3and":
        feats = [("A", A), ("B", Bb), ("D", D), ("E", E), ("ab", ab), ("ad", ad), ("abd", abd)]
        sym = True
    elif c_mode == "6and":
        feats = [("A", A), ("B", Bb), ("D", D), ("E", E), ("F", F), ("ab", ab), ("ad", ad), ("ae", ae), ("abd", abd), ("abe", abe), ("abf", abf)]
        sym = True
    else:
        raise ValueError(c_mode)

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
    if sym:
        full *= sgn
    return full, float(best_e * 0.5), [(feats[j][0], int(w[j])) for j in range(m) if w[j] != 0]


def build_sandwich_hP(L, s_max, c_mode, b_qp=0, _cache={}):
    """Exact Mod-3x Sandwich curve (cached s_arr & c_qp for 100x faster bias sweep!)."""
    B = 19 - L; half = 1 << (B - 1)
    key = (L, s_max, c_mode)
    if key not in _cache:
        t = np.arange(-half, half, dtype=np.int64)
        def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
        a_mid = (t + 0.5) * (1 << L) / (2.0**25)
        ex_u = 1.0 + 1.5 * (a_mid**2) * (2.0**25) + 1.25 * (a_mid**3) * (2.0**25)
        c_qp, c_eu, c_spec = fit_cubic_P(B, c_mode)
        sh_q = {13: 13, 14: 14, 15: 15}[s_max]
        base = {13: 2048, 14: 4096, 15: 8192}[s_max]
        s_arr = np.full_like(t, base)
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                s = i + j
                if s <= s_max:
                    s_arr -= (z(i) ^ z(j)) << (sh_q - s)
        num_base = 3 * s_arr + (c_qp << (s_max - 13))
        _cache[key] = (num_base, ex_u, c_spec, s_max - 11)
    num_base, ex_u, c_spec, rshift = _cache[key]
    hP = (num_base + b_qp) >> rshift
    err = np.minimum(np.abs(2.0 * hP - ex_u), np.abs(2.0 * hP + 1.0 - ex_u))
    return hP, float(err.max()), float(np.sqrt(np.mean(err**2))), c_spec


def main():
    t0 = time.time()
    print("=== MOD-3x SANDWICH CURVE ERRORS (3*S_int + F_rem + C_cubic, best-of-2-parity U-units) ===", flush=True)
    cands = []
    for L in (7, 6):
        B = 19 - L; half = 1 << (B - 1); idx_260615 = (260615 >> L) + half
        for s_max in (13, 14, 15):
            for cm in ("w0_10", "w0_12", "4and", "6and"):
                if s_max == 13 and cm in ("w0_10", "6and"): continue
                if s_max == 15 and cm in ("w0_10", "4and"): continue
                rng_b = range(-24, 25) if s_max == 13 else (range(-48, 33) if s_max == 14 else range(-96, 65))
                best_ge0 = None; best_any = None
                for bv in rng_b:
                    hP, mx, rms, sp = build_sandwich_hP(L, s_max, cm, b_qp=bv)
                    if int(hP[idx_260615]) <= 1528:
                        cand = (mx, rms, bv, hP, sp)
                        if best_any is None or mx < best_any[0] or (mx == best_any[0] and rms < best_any[1]):
                            best_any = cand
                        if int(hP.min()) >= 0:
                            if best_ge0 is None or mx < best_ge0[0] or (mx == best_ge0[0] and rms < best_ge0[1]):
                                best_ge0 = cand
                mx, rms, bv, hP, sp = best_ge0 if (best_ge0 is not None and best_ge0[0] <= best_any[0] + 0.35) else best_any
                nm = f"s{s_max}+{cm}"
                print(f"  L={L} {nm:9s} b={bv:+4d}: hP=[{hP.min():4d},{hP.max():4d}] hP(260615)={hP[idx_260615]:4d} | max|e|={mx:.2f}U rms={rms:.2f}U", flush=True)
                cands.append((L, nm, s_max, cm, bv, hP, mx, rms))

    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    D_s = div1_f5_dm1(q, dl, "s")
    D_1 = div1_f5_dm1(q, dl, "1ms")
    frontends = [
        ("F5_dm1_s   + D2_dm1@C6",   D_s,  0, 472.0),
        ("F5_dm1_1ms + D2_mux17@C6", D_1, 17, 487.5),
        ("F5_dm1_s   + D2_mux17@C6", D_s, 17, 487.5),
        ("F5_dm1_s   + D2_mux18@C6", D_s, 18, 489.5),
    ]

    results = []
    inv_done = False
    for fnm, D, d2m, fc in frontends:
        _, P0, w2 = div2_m7_from_D19(q, D, F2=1, mux_upto=d2m)
        assert not w2
        P = P0 ^ code
        print(f"\n=== {fnm} (DIV1+DIV2 = {fc:.1f} T) ===", flush=True)
        for L, nm, s_max, cm, bv, hP, mx, rms in cands:
            if fc < 480 and (L == 7 or mx > 2.2):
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
            # Compute exact remaining FIVE+LIFT+RECOVER budget for < 58,000 (1611.11 T - (182.75 + 10.50 + 546.75 + 0.25 + fc + bph))!
            bud58k = 1611.1111 - (740.25 + fc + bph)
            print(
                f"  {tag} L={L} {nm:9s} b={bv:+4d} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] max={mx:.2f}U | "
                f"R33={m33/1e6:+6.1f}M({c33:6.2f}T,wx={wx33:7d}) | D12+Ph={fc+bph:6.2f}T | BUD58k={bud58k:+6.2f}T [{rt}]",
                flush=True,
            )
            results.append(dict(
                front=fnm, f_cost=fc, L=L, nm=nm, s_max=s_max, cm=cm, bv=bv, max_u=round(mx, 3),
                C=[int(C_val.min()), int(C_val.max())],
                m33=int(m33), ch33=round(c33, 4), wx33=int(wx33),
                m32=int(m32), ch32=round(c32, 4), wx32=int(wx32),
                d12_plus_ph=round(fc + bph, 4), bud58k=round(bud58k, 2),
            ))
            if not inv_done and m33 > 60_000_000:
                bad = check_skip_dropin_invariants(q, u0)
                print(f"    >>> DROP-IN BM_HEAD & END.recode CHECK (ALL 3.13M x 2): bad={bad} <<<", flush=True)
                inv_done = True

    (HERE / "screen_sandwich_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
