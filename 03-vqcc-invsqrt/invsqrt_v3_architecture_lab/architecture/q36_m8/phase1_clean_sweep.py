# SPDX-License-Identifier: Apache-2.0
"""Clean, fast, exact full-3.13M Phase 1 sweep for m=8 and m=9 using standard 4-lane observable."""
from __future__ import annotations

import sys
import time
import json
from pathlib import Path
from math import log2, pi
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from phase1_fast_oracle import (
    load_reference, norm_root_m, div1_fast, div2_fast, main_m, h_spec_m, MAX_X
)


def observable_std(y, k, complement_bit0=True):
    """Exact 4-lane router observable WITHOUT the m=7-specific k=9 extra<<11 hack."""
    w = y << k
    for j in range(10):
        w |= (((y >> ((j & ~3) + ((j - k) & 3))) & 1) & (k > j)).astype(np.int64) << j
    for r in (0, 1):
        p = (k + 3 - r) >> 2
        for g in (1, 2):
            j = 4 * g + r
            alt = (y >> ((r - k) & 3)) & 1
            w = np.where(p == 3, (w & ~(1 << j)) | (alt << j), w)
    if complement_bit0:
        kc = np.minimum(k, 7)
        a = (y & 1) ^ ((kc >> 0) & 1) ^ ((kc >> 1) & 1)
        return (w & ~1) | a
    return w


def solve_lp_fast(w, target, tol, n_rot=33, skip_low_x=4):
    """Fast exact full-domain cutting-plane LP with warm start and early infeasibility exit."""
    sl = slice(skip_low_x - 1, None)
    w_s = w[sl]
    t_s = target[sl]
    tol_s = tol[sl]
    err_s = ((w_s.astype(np.uint64) << 28) - t_s).view(np.int64)

    bits = list(range(33 - n_rot, 33))
    d_dim = len(bits) + 1
    # Seed with small x (4..255) + worst raw-error points + random sample
    med_err = int(np.median(err_s))
    raw_slack = tol_s - np.abs(err_s - med_err)
    rng = np.random.default_rng(42)
    idx = np.unique(np.concatenate([
        np.arange(0, 260),
        np.argpartition(raw_slack, 400)[:400],
        rng.integers(0, len(w_s), 1500),
    ]))

    c_obj = np.zeros(d_dim + 1)
    c_obj[-1] = -1.0
    bounds = [(-1e13, 1e13)] * (d_dim + 1)

    def make_A(ii):
        ww = w_s[ii]
        cols = [((ww >> b) & 1).astype(np.float64) for b in bits]
        cols.append(np.ones(len(ii), dtype=np.float64))
        return np.column_stack(cols)

    min_slack = -10**18
    min_i = -1
    for it in range(18):
        A_sub = make_A(idx)
        e_sub = err_s[idx].astype(np.float64)
        tl_sub = tol_s[idx].astype(np.float64)
        A_ub = np.vstack([
            np.column_stack([A_sub, np.ones(len(idx))]),
            np.column_stack([-A_sub, np.ones(len(idx))]),
        ])
        b_ub = np.concatenate([tl_sub - e_sub, tl_sub + e_sub])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return -10**18, 999.0, -1
        sol = res.x
        lp_M = float(sol[-1])
        # Early exit if upper bound is already negative!
        if lp_M < -5e6:
            return int(lp_M), 999.0, -1
        d_int = np.rint(sol[:len(bits)]).astype(np.int64)
        bias_int = int(round(sol[len(bits)]))
        pred = np.full(len(w_s), bias_int, dtype=np.int64)
        for k_b, b in enumerate(bits):
            pred += ((w_s >> b) & 1).astype(np.int64) * d_int[k_b]
        slack = tol_s - np.abs(err_s + pred)
        min_i = int(np.argmin(slack))
        min_slack = int(slack[min_i])
        if lp_M - min_slack < 2000.0:
            break
        worst_idx = np.argpartition(slack, 150)[:150]
        new_idx = np.union1d(idx, worst_idx)
        if len(new_idx) == len(idx):
            break
        idx = new_idx

    if min_slack <= 0:
        return min_slack, 999.0, min_i + skip_low_x
    charge = (n_rot / 4.0) * (0.56 * log2((2**64) * n_rot / (pi * min_slack)) + 5.3)
    return min_slack, charge, min_i + skip_low_x


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)

    # First check m=7 reference baseline WITH observable_std (no idle taps, no extra<<11)!
    k7, n7, q7, dl7 = norm_root_m(x, 7)
    _, D7, _ = div1_fast(q7, dl7, 7, F1=5, adapt_upto=15)
    D7c = D7 ^ np.array([0, 1, 2], dtype=np.int64)[np.clip(k7 - 7, 0, 2)]
    _, P7, _ = div2_fast(q7, D7c, 7, F2=1, mux_upto=18)
    from folded import correction
    h7 = correction()
    u7 = 2 * P7 + h7[(P7 >> 7) + 2048]
    y7, _, _ = main_m(q7, u7, 7, mux_stop=3)
    m33_7, ch33_7, wx7 = solve_lp_fast(observable_std(y7, k7), target, tol, n_rot=33)
    # Also check WITH idle.py taps on m=7!
    from idle import adjusted
    y7_tap, _ = adjusted(q7, u7, k7)
    m33_7t, ch33_7t, wx7t = solve_lp_fast(observable_std(y7_tap, k7), target, tol, n_rot=33)
    print(f"m=7 skip (no tap)  : M33={m33_7/1e6:+7.2f}M ({ch33_7:6.2f}T) wx={wx7}")
    print(f"m=7 skip (with tap): M33={m33_7t/1e6:+7.2f}M ({ch33_7t:6.2f}T) wx={wx7t}  [ref: ~72M / 238.6T]")

    # Also check RELAXED LP (allowing u ^ b for arbitrary b in {0,1} per x — i.e., upper bound of idle.py!)
    # Wait: first check raw (no tap) AND relaxed (min over u, u^1) for m=8!
    k8, n8, q8, dl8 = norm_root_m(x, 8)
    d8 = 2 * q8 + 1
    c0_8 = (q8 << 2) + 2
    u_ex8 = (1 << 27) * (c0_8 / np.sqrt(n8.astype(np.float64)) - 1.0)

    # Check ideal u_ex8 first!
    y8_id, _, _ = main_m(q8, np.rint(u_ex8).astype(np.int64), 8, mux_stop=3)
    m33_id, ch33_id, wx_id = solve_lp_fast(observable_std(y8_id, k8), target, tol, n_rot=33)
    m32_id, ch32_id, wx32_id = solve_lp_fast(observable_std(y8_id, k8), target, tol, n_rot=32)
    print(f"m=8 IDEAL u_ex     : M33={m33_id/1e6:+7.2f}M ({ch33_id:6.2f}T) | M32={m32_id/1e6:+7.2f}M ({ch32_id:6.2f}T)")

    # Sweep m=8 frontends & P->U!
    print("\n=== m=8 FULL 3.13M SWEEP (NO TAPS YET — RAW MARGIN!) ===", flush=True)
    frontends = [
        ("F1=5_au14 + F2=1_mux17", 5, 14, 1, 17),
        ("F1=5_au14 + F2=1_mux16", 5, 14, 1, 16),
        ("F1=5_au14 + F2=1_dm1",   5, 14, 1, 0),
        ("F1=5_au12 + F2=1_mux17", 5, 12, 1, 17),
        ("F1=5_au12 + F2=1_dm1",   5, 12, 1, 0),
        ("F1=5_au0  + F2=1_mux17", 5, 0,  1, 17),
        ("F1=5_au14 + F2=0_mux17", 5, 14, 0, 17),
        ("F1=5_au14 + F2=0_dm1",   5, 14, 0, 0),
        ("F1=4_au14 + F2=1_mux17", 4, 14, 1, 17),
        ("F1=4_au14 + F2=1_dm1",   4, 14, 1, 0),
        ("F1=4_au12 + F2=1_mux17", 4, 12, 1, 17),
        ("F1=4_au0  + F2=1_mux17", 4, 0,  1, 17),
        ("F1=4_au14 + F2=0_mux17", 4, 14, 0, 17),
    ]
    d1_c = {}
    results = []

    def test_cfg(f_name, P, L, depth_u, shift, cub, ms, do_relaxed=True):
        B = 18 - L
        h = h_spec_m(8, L, depth_u, shift=shift, cubic_mode=cub)
        T = P >> L
        hv = h[T + (1 << (B - 1))]
        u = 2 * P + hv
        u_ok = (u[3:].min() >= -(1 << 18)) and (u[3:].max() < (1 << 18))
        sgn_bad = int(np.sum((u[3:] ^ P[3:]) < 0))
        P_low = P & ((1 << L) - 1)
        h_P = hv >> 1
        C_val = (P_low + h_P) >> L
        rem0 = (1 << 27) + u[3:] - 3 * d8[3:] * (1 << 16)
        init_bad = int(np.sum(np.abs(rem0) >= (d8[3:] << 16)))
        y0, _, w_bm = main_m(q8, u, 8, mux_stop=ms)
        y_bad = int(np.sum((y0[3:] < (1 << 25)) | (y0[3:] >= (1 << 26))))
        w0 = observable_std(y0, k8)
        m33, ch33, wx33 = solve_lp_fast(w0, target, tol, n_rot=33)
        m32, ch32, wx32 = solve_lp_fast(w0, target, tol, n_rot=32) if m33 > 0 else (-1, 999.0, -1)

        # Also check RELAXED idle-tap margin (choosing best of u vs u^1 per x, which is the upper bound of idle.py!)
        m33_rel, ch33_rel = m33, ch33
        m32_rel, ch32_rel = m32, ch32
        if do_relaxed:
            y1, _, _ = main_m(q8, u ^ 1, 8, mux_stop=ms)
            # Pick y closer to exact y_ex for each x (actually LP can choose per-x, let's check simple nearest-to-target!)
            w1 = observable_std(y1, k8)
            e0 = ((w0.astype(np.uint64) << 28) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) - target).view(np.int64)
            # Note median bias shifts e0,e1; pick one closer to median(e0)
            med = int(np.median(e0[3:]))
            pick1 = np.abs(e1 - med) < np.abs(e0 - med)
            w_best = np.where(pick1, w1, w0)
            m33_rel, ch33_rel, _ = solve_lp_fast(w_best, target, tol, n_rot=33)
            m32_rel, ch32_rel, _ = solve_lp_fast(w_best, target, tol, n_rot=32) if m33_rel > 0 else (-1, 999.0, -1)

        rec = dict(
            front=f_name, L=L, d=depth_u, sh=shift, cub=cub, ms=ms,
            hP=[int(h_P[3:].min()), int(h_P[3:].max())],
            C=[int(C_val[3:].min()), int(C_val[3:].max())],
            bad=[sgn_bad, init_bad, w_bm, y_bad, int(not u_ok)],
            m33=int(m33), ch33=round(ch33, 2),
            m33_rel=int(m33_rel), ch33_rel=round(ch33_rel, 2),
            m32_rel=int(m32_rel), ch32_rel=round(ch32_rel, 2),
            wx33=int(wx33),
        )
        results.append(rec)
        print(
            f"  {f_name:23s} L={L} d={depth_u:2d} sh={shift:+d} {cub:4s} ms={ms} "
            f"hP={str(rec['hP']):10s} C={rec['C']} bad={rec['bad']} | "
            f"RAW33={m33/1e6:+6.1f}M({ch33:6.2f}T) | REL33={m33_rel/1e6:+6.1f}M({ch33_rel:6.2f}T) | REL32={m32_rel/1e6:+6.1f}M({ch32_rel:6.2f}T)",
            flush=True,
        )

    for f_name, F1, au, F2, mu in frontends:
        if (F1, au) not in d1_c:
            _, D, w1 = div1_fast(q8, dl8, 8, F1=F1, adapt_upto=au)
            d1_c[(F1, au)] = (D, w1)
        D, w1 = d1_c[(F1, au)]
        D_code = D ^ np.array([0, 1, 2], dtype=np.int64)[np.clip(k8 - 7, 0, 2)]
        _, P, w2 = div2_fast(q8, D_code, 8, F2=F2, mux_upto=mu)
        if w1 or w2:
            continue
        # Test primary L=8, d=11, sh=-3 (centered!)
        test_cfg(f_name, P, L=8, depth_u=11, shift=-3, cub="none", ms=3)
        if f_name in ("F1=5_au14 + F2=1_mux17", "F1=5_au14 + F2=1_dm1", "F1=4_au14 + F2=1_mux17", "F1=4_au14 + F2=1_dm1", "F1=5_au14 + F2=0_mux17"):
            for L, d_u, sh, cb, ms in [
                (8, 11, -3, "none", 2),
                (8, 11, -3, "1bit", 3),
                (8, 11, -2, "none", 3),
                (8, 10, -3, "none", 3),
                (8, 12, -1, "none", 3),
                (7, 11, -3, "none", 3),
                (9, 11, -3, "none", 3),
            ]:
                test_cfg(f_name, P, L=L, depth_u=d_u, shift=sh, cub=cb, ms=ms)

    # Also test m=9!
    print("\n=== QUICK SCREEN FOR m = 9 (STANDARD OBSERVABLE) ===", flush=True)
    k9, n9, q9, dl9 = norm_root_m(x, 9)
    for F1, au, F2, mu in [(5, 13, 1, 16), (4, 13, 1, 16), (4, 13, 1, 0), (4, 13, 0, 0), (5, 13, 0, 0)]:
        _, D9, w1 = div1_fast(q9, dl9, 9, F1=F1, adapt_upto=au)
        D9c = D9 ^ np.array([0, 1, 2], dtype=np.int64)[np.clip(k9 - 7, 0, 2)]
        _, P9, w2 = div2_fast(q9, D9c, 9, F2=F2, mux_upto=mu)
        if w1 or w2:
            continue
        for L, d_u, sh in [(7, 9, -2), (8, 9, -2)]:
            B = 17 - L
            h9 = h_spec_m(9, L, d_u, shift=sh, cubic_mode="none")
            T9 = P9 >> L
            hv9 = h9[T9 + (1 << (B - 1))]
            u9 = 2 * P9 + hv9
            P_low9 = P9 & ((1 << L) - 1)
            C9 = (P_low9 + (hv9 >> 1)) >> L
            y9, _, w_bm9 = main_m(q9, u9, 9, mux_stop=3)
            w0 = observable_std(y9, k9)
            m33, ch33, _ = solve_lp_fast(w0, target, tol, n_rot=33)
            # Relaxed
            y9_1, _, _ = main_m(q9, u9 ^ 1, 9, mux_stop=3)
            w1_o = observable_std(y9_1, k9)
            e0 = ((w0.astype(np.uint64) << 28) - target).view(np.int64)
            e1 = ((w1_o.astype(np.uint64) << 28) - target).view(np.int64)
            med = int(np.median(e0[3:]))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1_o, w0)
            m33r, ch33r, _ = solve_lp_fast(wb, target, tol, n_rot=33)
            m32r, ch32r, _ = solve_lp_fast(wb, target, tol, n_rot=32) if m33r > 0 else (-1, 999.0, -1)
            print(
                f"  m=9 F1={F1} au={au:2d} F2={F2} mu={mu:2d} L={L} d={d_u} hP=[{int((hv9[3:]>>1).min())},{int((hv9[3:]>>1).max())}] C=[{int(C9[3:].min())},{int(C9[3:].max())}] "
                f"RAW33={m33/1e6:+6.1f}M({ch33:6.2f}T) | REL33={m33r/1e6:+6.1f}M({ch33r:6.2f}T) | REL32={m32r/1e6:+6.1f}M({ch32r:6.2f}T)",
                flush=True,
            )

    (HERE / "phase1_clean_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
