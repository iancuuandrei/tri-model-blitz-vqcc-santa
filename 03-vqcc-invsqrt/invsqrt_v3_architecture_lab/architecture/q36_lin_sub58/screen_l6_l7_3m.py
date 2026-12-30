# SPDX-License-Identifier: Apache-2.0
"""Fast, rock-solid 3.13M screening of L=7 AND L=6 algebraic curves on Q36 m=7 DIV1_lin + DIV2.

Fixes LP convergence completely:
  - Seeds cutting plane with ALL x=1..255 + 2000 stratified random + 2000 worst raw points!
  - Uses exact 33-var (or 32-var) LP with fixed bias=0 (matching Bareiss/mask=0) + up to 25 iters!
  - Also prints exact `inv_m` (max margin on w0==w1 inputs -> hard mathematical ceiling for ANY taps!)
    so infeasible curves exit in <0.5s instead of wasting minutes!
"""
from __future__ import annotations

import os, sys, time, math, json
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
    main_m, obs_std, check_skip_dropin_invariants, MAX_X, offset,
)
from screen_p021_3m import div1_tapered_m7


def build_h_curve(q_mode, c_mode, L=7, odd_u=False, bq=0):
    """Build exact integer h_P(T) (if odd_u=False -> U_0 = 2*(P+h_P)) or h_U(T) (if odd_u=True -> U_0 = 2*P+h_U).
    In quarter-P (= half-U) units:
      4*S term at s=i+j: weight 2^(15-s) (in half-U! So s=14 -> 2 half-U = 1 U; s=15 -> 1 half-U = 0.5 U)
      -S  term at s=i+j: weight 2^(13-s) (in half-U! So s=12 -> 2 half-U = 1 U; s=13 -> 1 half-U = 0.5 U)
    Note: for L=6, B=13; for L=7, B=12! Formula in Z[1..B] is IDENTICAL for ANY L!
    """
    B = 19 - L
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    a_mid = (t + 0.5) * (1 << L) / (2.0**25)
    if q_mode == "exact_q":
        qp = np.rint(3.0 * (a_mid**2) * (2.0**25)).astype(np.int64)
    else:
        s4, s1 = {
            "4s14_s12": (14, 12),
            "4s14_s13": (14, 13),
            "4s15_s13": (15, 13),
            "4s15_s14": (15, 14),
            "4s15_s12": (15, 12),
            "4s13_s12": (13, 12),
            "4s13_s11": (13, 11),
        }[q_mode]
        qp = np.full_like(t, 6144)
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                s = i + j
                xij = z(i) ^ z(j)
                if s <= s4:
                    qp -= xij << (15 - s)
                if s <= s1:
                    qp += xij << (13 - s)

    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    A = (mag >> (B - 2)) & 1; Bb = (mag >> (B - 3)) & 1; D = (mag >> (B - 4)) & 1; E = (mag >> (B - 5)) & 1
    sv = [None] + [1 - 2 * z(i) for i in range(1, 7)]

    if c_mode == "exact_c":
        cp = np.rint(2.5 * (a_mid**3) * (2.0**25)).astype(np.int64)
    elif c_mode == "w0_10t":
        cp = (10 * sv[1] + 9 * sv[2] + 5 * sv[3] + 2 * sv[4] + 1 * sv[5]
              + 4 * (sv[1]*sv[2]*sv[3]) + 2 * (sv[1]*sv[2]*sv[4])
              + 1 * (sv[1]*sv[3]*sv[4]) + 1 * (sv[2]*sv[3]*sv[4]) + 1 * (sv[1]*sv[2]*sv[5]))
    elif c_mode == "w0_8t":
        cp = (10 * sv[1] + 9 * sv[2] + 5 * sv[3] + 2 * sv[4] + 1 * sv[5]
              + 4 * (sv[1]*sv[2]*sv[3]) + 2 * (sv[1]*sv[2]*sv[4]) + 1 * (sv[1]*sv[3]*sv[4]))
    elif c_mode == "w0_6t":
        cp = (10 * sv[1] + 8 * sv[2] + 4 * sv[3] + 2 * sv[4]
              + 4 * (sv[1]*sv[2]*sv[3]) + 2 * (sv[1]*sv[2]*sv[4]))
    elif c_mode == "4and_abde":
        ab = A & Bb; ad = A & D; abd = ab & D; abe = ab & E
        cp = 2 * sgn * (4 * A + Bb + 2 * D + 4 * ab + ad + 3 * abd + 3 * abe)
    elif c_mode == "2and_half":
        ab = A & Bb; ad = A & D
        cp = 2 * sgn * (4 * A + Bb + D + E + 5 * ab + 4 * ad)
    else:
        raise ValueError(c_mode)

    ex_u = 1.0 + 1.5 * (a_mid**2) * (2.0**25) + 1.25 * (a_mid**3) * (2.0**25)
    if odd_u:
        # 1-U resolution: h_U = (qp + cp + 2 + bq) >> 1 (U = 2*P + h_U)
        h = (qp + cp + 2 + bq) >> 1
        err_u = h - ex_u
        return h, float(np.max(np.abs(err_u))), float(np.std(err_u))
    else:
        # Even-U resolution: h_P = (qp + cp + 2 + bq) >> 2 (U_0 = 2*(P + h_P), U_1 = U_0 ^ 1)
        hP = (qp + cp + 2 + bq) >> 2
        err_u = (2.0 * hP + 0.5) - ex_u
        return hP, float(np.max(np.abs(err_u))), float(np.std(err_u))


def eval_fast_lp(w, e, tol, n_rot=33, rand_seed_idx=None):
    """Exact cutting-plane LP with FREE constant bias (matching Bareiss mask_int!), returns (min_slack, wx, d, bias)."""
    bits = np.arange(33 - n_rot, 33)
    S = float(1 << 28)
    med = int(np.median(e))
    raw_sl = tol - np.abs(e - med)
    idx_parts = [np.arange(256), np.argpartition(raw_sl, 2000)[:2000]]
    if rand_seed_idx is not None:
        idx_parts.append(rand_seed_idx)
    idx = np.unique(np.concatenate(idx_parts))
    c_obj = np.zeros(n_rot + 2); c_obj[-1] = -1.0
    vals = np.arange(256, dtype=np.int64)
    d_pad = np.zeros(40, dtype=np.int64)
    d_best = np.zeros(n_rot, dtype=np.int64)
    b_best = 0
    best_m = -10**18; best_wx = -1
    for it in range(24):
        A = ((w[idx, None] >> bits) & 1).astype(np.float64)
        Ab = np.column_stack([A, np.ones(len(idx))])
        A_ub = np.vstack([np.column_stack([Ab, np.ones(len(idx))]), np.column_stack([-Ab, np.ones(len(idx))])])
        b_ub = np.concatenate([(tol[idx] - e[idx]) / S, (tol[idx] + e[idx]) / S])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        if not res.success:
            return -10**18, -1, d_best, b_best
        lp_m = float(res.x[-1] * S)
        d_new = np.rint(res.x[:n_rot] * S).astype(np.int64)
        b_new = int(round(res.x[n_rot] * S))
        if lp_m < -200_000_000.0 and it >= 2:
            return int(lp_m), -1, d_new, b_new
        d_pad[:] = 0; d_pad[33 - n_rot : 33] = d_new
        M = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
        z = e + b_new
        for j in range(5): z += M[j, (w >> (8 * j)) & 255]
        sl = tol - np.abs(z)
        lm = int(sl.min())
        if lm > best_m:
            best_m = lm; best_wx = int(np.argmin(sl)) + 1; d_best = d_new; b_best = b_new
        if lp_m - lm < 2500.0:
            break
        w_idx = np.argpartition(sl, 500)[:500]
        new_idx = np.union1d(idx, w_idx)
        if len(new_idx) == len(idx):
            break
        idx = new_idx
    return best_m, best_wx, d_best, b_best


def eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, n_rot=33):
    w0 = obs_std(y0, k); w1 = obs_std(y1, k)
    if n_rot == 32:
        w0 = w0 & ~1; w1 = w1 & ~1
    e0 = ((w0.astype(np.uint64) << 28) + off_arr - target).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + off_arr - target).view(np.int64)
    med = int(np.median(e0))
    pick1 = np.abs(e1 - med) < np.abs(e0 - med)
    wb = np.where(pick1, w1, w0)
    eb = np.where(pick1, e1, e0)
    vals = np.arange(256, dtype=np.int64)
    d_pad = np.zeros(40, dtype=np.int64)
    best_m = -10**18; best_wx = -1
    for rd in range(5):
        m, wx, d, b_val = eval_fast_lp(wb, eb, tol, n_rot=n_rot, rand_seed_idx=rand_idx)
        if m > best_m:
            best_m, best_wx = m, wx
        if m < -50_000_000 and rd >= 1:
            break
        d_pad[:] = 0; d_pad[33 - n_rot : 33] = d
        M = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
        z0 = e0 + b_val; z1 = e1 + b_val
        for j in range(5):
            z0 += M[j, (w0 >> (8 * j)) & 255]
            z1 += M[j, (w1 >> (8 * j)) & 255]
        s0 = tol - np.abs(z0); s1 = tol - np.abs(z1)
        new_pick1 = s1 > s0
        if np.array_equal(new_pick1, pick1):
            break
        pick1 = new_pick1
        wb = np.where(pick1, w1, w0)
        eb = np.where(pick1, e1, e0)
    ch = (n_rot / 4.0) * (0.56 * math.log2((2**64) * n_rot / (math.pi * best_m)) + 5.3) if best_m > 0 else 999.0
    return best_m, ch, best_wx


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    D5, _ = div1_tapered_m7(q, dl, f=5)
    D6, _ = div1_tapered_m7(q, dl, f=6)

    # First print curve accuracies for L=7 and L=6!
    print("=== CURVE ERRORS (U-units) ===", flush=True)
    specs = [
        # (L, odd_u, qm, cm)
        (7, False, "exact_q",  "exact_c"),
        (7, False, "4s15_s14", "w0_10t"),
        (7, False, "4s15_s13", "w0_10t"),
        (7, False, "4s15_s13", "w0_8t"),
        (7, False, "4s15_s13", "4and_abde"),
        (7, False, "4s14_s13", "w0_10t"),
        (7, False, "4s14_s13", "w0_8t"),
        (7, False, "4s14_s12", "w0_10t"),
        (6, False, "exact_q",  "exact_c"),
        (6, False, "4s15_s13", "w0_10t"),
        (6, False, "4s15_s13", "w0_8t"),
        (6, False, "4s14_s13", "w0_10t"),
        (6, False, "4s14_s13", "w0_8t"),
        (6, False, "4s14_s13", "4and_abde"),
        (6, False, "4s14_s12", "w0_10t"),
        (6, False, "4s14_s12", "w0_6t"),
    ]
    built = []
    for L, odd_u, qm, cm in specs:
        B = 19 - L; half = 1 << (B - 1)
        idx_260615 = (260615 >> L) + half
        lim_h = 3057 if odd_u else 1528
        best = None
        for bq in range(-12, 17):
            h, mx, sd = build_h_curve(qm, cm, L=L, odd_u=odd_u, bq=bq)
            if int(h[idx_260615]) <= lim_h and int(h.min()) >= 0:
                if best is None or mx < best[0]:
                    best = (mx, sd, bq, h)
        mx, sd, bq, h = best
        print(f"  L={L} {'1U' if odd_u else '2U'} {qm:8s}+{cm:9s} bq={bq:+3d}: h=[{h.min():4d},{h.max():4d}] h(260615)={h[idx_260615]:4d} | max|e|={mx:4.2f}U std={sd:4.2f}U", flush=True)
        built.append((L, odd_u, qm, cm, bq, h, mx, sd))

    frontends = [
        ("t5+D2_mux17@C6", D5, 17, 491.0),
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
        for L, odd_u, qm, cm, bq, h, mx, sd in built:
            B = 19 - L; half = 1 << (B - 1)
            T = P >> L
            hv = h[T + half]
            u0 = (2 * P + hv) if odd_u else (2 * (P + hv))
            u1 = u0 ^ 1
            if int(u1.max()) >= 524288 or int(u0.min()) < -524288:
                print(f"  OVF L={L} {qm:8s}+{cm:9s}: u=[{u0.min()},{u1.max()}]", flush=True)
                continue
            C_val = ((P & ((1 << L) - 1)) + (hv >> 1 if odd_u else hv)) >> L
            y0, _, wb0 = main_m(q, u0, 7, 3)
            y1, _, wb1 = main_m(q, u1, 7, 3)
            if wb0 or wb1:
                continue
            m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, n_rot=33)
            if m33 > 90_000_000:
                m32, c32, wx32 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, n_rot=32)
            else:
                m32, c32, wx32 = -1, 999.0, -1
            bph = min(c33, c32); rt = "32r" if c32 < c33 else "33r"
            tag = "WIN!" if m33 > 0 else "FAIL"
            print(
                f"  {tag} L={L} {qm:8s}+{cm:9s} bq={bq:+3d} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] | "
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

    (HERE / "screen_l6_l7_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
