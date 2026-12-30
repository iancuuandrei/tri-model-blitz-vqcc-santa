# SPDX-License-Identifier: Apache-2.0
"""Step 1 Full-3,133,452-Input Screening for Q36 m=7 DIV1_lin + DIV2 + Taylor f(p) + 33 vs TRUE 32-Rot.

Key fixes applied:
- Uses clean `obs_std` (exact router.py WITHOUT the k=9 `alias` / `extra << 11` drift-patch -> 0.00 T extra!).
- Includes ALL 3,133,452 inputs x = 1..3,133,452 (with SMALL_N x=1..3 -> k=8, offset(x)<<61, CODE=(0,1,2) on D[0..1]).
- TRUE 32-rotation LP masks bit 0 (`w & ~1`) before computing `err` so bit 0 contributes ZERO phase!
- Uses 1e9-scaled HiGHS cutting-plane LP with raw_slack seeding (exact convergence in ~4-6 iters).
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
from math import log2, pi
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36M8 = ARCH / "q36_m8"
for _p in (SKIP, SKIP / "vendor", Q36M8):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from phase1_fast_oracle import load_reference, norm_root_m, main_m, _wrap, MAX_X
from exception import offset
from norm_root import SMALL_N


def obs_std(y, k):
    """Exact council58/skip router observable WITHOUT the k=9 alias/extra<<11 drift-patch (0.00 T extra!)."""
    w = y << k
    for j in range(10):
        w |= (((y >> ((j & ~3) + ((j - k) & 3))) & 1) & (k > j)).astype(np.int64) << j
    for r in (0, 1):
        p = (k + 3 - r) >> 2
        for g in (1, 2):
            j = 4 * g + r
            alt = (y >> ((r - k) & 3)) & 1
            w = np.where(p == 3, (w & ~(1 << j)) | (alt << j), w)
    kc = np.minimum(k, 7)
    a = (y & 1) ^ ((kc >> 0) & 1) ^ ((kc >> 1) & 1)
    return (w & ~1) | a


def norm_root_m7_full(x):
    """Exact norm_root(m=7) INCLUDING SMALL_N recoding for x=1,2,3 -> k=8."""
    k, n, q, dl = norm_root_m(x, 7)
    _, _, q3, dl3 = norm_root_m(np.array(SMALL_N, dtype=np.int64), 7)
    for j in range(1, 4):
        m = x == j
        if np.any(m):
            k[m] = 8
            q[m] = q3[j - 1]
            dl[m] = dl3[j - 1]
    return k, q, dl


def div1_lin_m7(Q, delta, F1=5, rows=18, mux_upto=18):
    """Exact DIV2-style linear division of delta (15b) by d = 2*Q+1 (9b) for m=7."""
    d_bits = 15
    t0 = 6
    d = 2 * Q + 1
    p_cut = -(F1 - 1)

    V = _wrap(delta.astype(np.int64) << F1, d_bits + 1 + F1)
    s = {1: (V < 0).astype(np.int64)}
    wraps_by_j = {}

    for j in range(1, rows + 1):
        t = t0 - j
        if t >= p_cut:
            p = t
            cin = 0
            ext = 0
        elif t == p_cut - 1:
            p = p_cut
            cin = s[j]
            ext = 0
        elif t == p_cut - 2:
            p = p_cut
            cin = (d >> 1) & 1  # v[0]
            ext = 0
        else:
            p = -F1
            def dig_d(pos):
                idx = pos - t
                return (d >> idx) & 1 if idx >= 0 else 0
            if j <= mux_upto:
                cin = np.where(s[j] == 1, dig_d(p - 1), dig_d(p - 2))
            else:
                cin = dig_d(p - 1)
            ext = (s[j - 1] ^ (Q & 1)) if (t == p_cut - 3) else 0

        shift_d = p - t
        T = (d >> shift_d) << (p + F1)
        V_next = V + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wbits = (d_bits + 1 - j) + F1
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w:
            wraps_by_j[j] = w
        V = _wrap(V_next, wbits)
        s[j + 1] = (V < 0).astype(np.int64)

    D_bits = rows + 1  # 19
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1):
        D = D + (s[j] << (D_bits - j))
    D = _wrap(D, D_bits)
    return s, D, wraps_by_j


def div2_m7_from_D19(Q, D19, F2=1, mux_upto=18):
    """Exact DIV2 taking 19-bit signed D (no sign-copy allocation!) and outputting 19-bit signed P."""
    rows = 18
    t0 = 9
    d = 2 * Q + 1

    V = D19.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps_by_j = {}

    for j in range(1, rows + 1):
        t = t0 - j
        if F2 == 0:
            p = t if t >= 0 else 0
        else:
            p = t if t >= 0 else (0 if j <= 11 else -1)
        shift_d = p - t
        T = (d >> shift_d) << (p + F2)

        def dig_d(pos):
            idx = pos - t
            return (d >> idx) & 1 if idx >= 0 else 0

        if t >= 0:
            cin = 0
        elif t == -1:
            cin = z[j]
        elif F2 == 0:
            cin = np.where(z[j] == 1, dig_d(-1), dig_d(-2)) if j <= mux_upto else dig_d(-1)
        else:
            if t == -2:
                cin = dig_d(-1)
            elif j <= mux_upto:
                cin = np.where(z[j] == 1, dig_d(p - 1), dig_d(p - 2))
            else:
                cin = dig_d(p - 1)

        ext = (z[11] ^ (Q & 1)) if (F2 == 1 and j == 12) else 0
        V_next = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        wbits = (19 - j) + F2
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w:
            wraps_by_j[j] = w
        V = _wrap(V_next, wbits)
        z[j + 1] = (V < 0).astype(np.int64)

    P_bits = 19
    P = -(z[1] << (P_bits - 1))
    for j in range(2, P_bits + 1):
        P = P + ((1 - z[j]) << (P_bits - j))
    return z, P, wraps_by_j


def h_taylor_m7(L, shift=0, parity_force=True):
    B = 19 - L
    t = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)
    p_mid = (t.astype(np.float64) + 0.5) * (1 << L)
    pf = p_mid / (2.0**26)
    val = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**27)
    h = np.rint(val).astype(np.int64) + shift
    h = np.clip(h, 0, (1 << 19) - 2)
    if parity_force:
        h ^= (h ^ t) & 1
    return h


def solve_lp_all(w, off_arr, target, tol, n_rot=33):
    """Exact 1e9-scaled cutting-plane LP across ALL 3,133,452 inputs INCLUDING x=1,2,3!
    For TRUE n_rot=32 (omitting angles[0]), masks bit 0 (`w & ~1`) so bit 0 contributes ZERO phase!
    """
    w_eff = (w & ~1) if n_rot == 32 else w
    err = ((w_eff.astype(np.uint64) << 28) + (off_arr.astype(np.uint64) << 61) - target).view(np.int64)
    bits = list(range(33 - n_rot, 33))
    S = 1e9
    med = int(np.median(err))
    raw_sl = tol - np.abs(err - med)
    rng = np.random.default_rng(42)
    idx = np.unique(np.concatenate([
        np.arange(0, 300),
        np.argpartition(raw_sl, 800)[:800],
        rng.integers(0, len(w_eff), 1600),
    ]))
    c_obj = np.zeros(len(bits) + 2)
    c_obj[-1] = -1.0

    min_slack = -10**18
    min_i = -1
    d_int = None
    bias_int = 0
    for _ in range(18):
        A_sub = np.column_stack([((w_eff[idx] >> b) & 1).astype(np.float64) for b in bits] + [np.ones(len(idx))])
        A_ub = np.vstack([
            np.column_stack([A_sub, np.ones(len(idx))]),
            np.column_stack([-A_sub, np.ones(len(idx))]),
        ])
        b_ub = np.concatenate([(tol[idx] - err[idx]) / S, (tol[idx] + err[idx]) / S])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(-1e5, 1e5), method="highs")
        if not res.success:
            return -10**18, 999.0, -1, None, 0
        sol = res.x * S
        lp_M = float(sol[-1])
        if lp_M < -5e6:
            return int(lp_M), 999.0, -1, None, 0
        d_int = np.rint(sol[:len(bits)]).astype(np.int64)
        bias_int = int(round(sol[len(bits)]))
        pred = np.full(len(w_eff), bias_int, dtype=np.int64)
        for kb, b in enumerate(bits):
            pred += ((w_eff >> b) & 1).astype(np.int64) * d_int[kb]
        slack = tol - np.abs(err + pred)
        min_i = int(np.argmin(slack))
        min_slack = int(slack[min_i])
        if lp_M - min_slack < 3000.0:
            break
        worst_idx = np.argpartition(slack, 200)[:200]
        new_idx = np.union1d(idx, worst_idx)
        if len(new_idx) == len(idx):
            break
        idx = new_idx

    if min_slack <= 0:
        return min_slack, 999.0, min_i + 1, d_int, bias_int
    charge = (n_rot / 4.0) * (0.56 * log2((2**64) * n_rot / (pi * min_slack)) + 5.3)
    return min_slack, charge, min_i + 1, d_int, bias_int


def eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=33):
    w0 = obs_std(y0, k)
    w1 = obs_std(y1, k)
    w0_eff = (w0 & ~1) if n_rot == 32 else w0
    w1_eff = (w1 & ~1) if n_rot == 32 else w1
    m_raw, ch_raw, wx_raw, d, bias = solve_lp_all(w0, off_arr, target, tol, n_rot=n_rot)
    if d is None:
        # Try median-seeded relaxed pick first in case raw failed!
        e0 = ((w0_eff.astype(np.uint64) << 28) + (off_arr.astype(np.uint64) << 61) - target).view(np.int64)
        e1 = ((w1_eff.astype(np.uint64) << 28) + (off_arr.astype(np.uint64) << 61) - target).view(np.int64)
        med = int(np.median(e0))
        wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
        m2, ch2, wx2, d, bias = solve_lp_all(wb, off_arr, target, tol, n_rot=n_rot)
        if d is None:
            return m_raw, ch_raw, m2, ch2, wx2
        best_m, best_ch, best_wx = m2, ch2, wx2
    else:
        best_m, best_ch, best_wx = m_raw, ch_raw, wx_raw
    bits = list(range(33 - n_rot, 33))
    for _ in range(3):
        sl = []
        for w_c in (w0_eff, w1_eff):
            err = ((w_c.astype(np.uint64) << 28) + (off_arr.astype(np.uint64) << 61) - target).view(np.int64)
            pred = np.full(len(w_c), bias, dtype=np.int64)
            for kb, b in enumerate(bits):
                pred += ((w_c >> b) & 1).astype(np.int64) * d[kb]
            sl.append(tol - np.abs(err + pred))
        wb = np.where(sl[1] > sl[0], w1, w0)
        m2, ch2, wx2, d2, bias2 = solve_lp_all(wb, off_arr, target, tol, n_rot=n_rot)
        if m2 > best_m:
            best_m, best_ch, best_wx, d, bias = m2, ch2, wx2, d2, bias2
        else:
            break
    return m_raw, ch_raw, best_m, best_ch, best_wx


def check_skip_dropin_invariants(q, u0):
    import formulae as F
    from verify_logic import run
    v = q - 128
    d = 2 * q + 1
    bad = {}
    for parity_flip in (0, 1):
        u = u0 ^ parity_flip
        if int(u.min()) < -524288 or int(u.max()) >= 524288:
            bad[f"u_range_{parity_flip}"] = (int(u.min()), int(u.max()))
            continue
        for start in range(0, len(u), 500_000):
            sl = slice(start, min(start + 500_000, len(u)))
            vs = v[sl]; ds = d[sl]; us = u[sl]
            bits = {f"q{15+i}": (vs >> i) & 1 for i in range(7)}
            bits.update({f"v{i}": (vs >> i) & 1 for i in range(7)})
            acc = (1 << 27) + us
            for t in range(18, 10, -1):
                bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
                bits[f"r{t}"] = (acc >> 23) & 1
                acc = acc - np.where(acc >= 0, ds << t, -(ds << t))
            for kname in ("w22", "w23", "w24", "w24b", "q18", "q19", "q20"):
                tgt = "w24" if kname == "w24b" else kname
                got = run(getattr(F, kname), bits)[0]
                err_n = int(np.sum(got != bits[tgt]))
                if err_n:
                    bad[f"{kname}_{parity_flip}"] = bad.get(f"{kname}_{parity_flip}", 0) + err_n
            for t in (16, 15, 14):
                got = run(getattr(F, f"frame{t}"), bits)[0]
                exp = bits[f"w{t+9}"] ^ bits[f"w{t+10}"]
                err_n = int(np.sum(got != exp))
                if err_n:
                    bad[f"frame{t}_{parity_flip}"] = bad.get(f"frame{t}_{parity_flip}", 0) + err_n
    return bad


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x)
    k, q, dl = norm_root_m7_full(x)
    code_xor = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    print(f"Loaded m=7 full 3,133,452 inputs (incl. SMALL_N x=1..3 + CODE=(0,1,2)) in {time.time()-t0:.2f}s", flush=True)

    d1_configs = [
        ("F1=5_mux18", 5, 18),
        ("F1=5_dm1",   5, 0),
        ("F1=4_mux18", 4, 18),
        ("F1=4_dm1",   4, 0),
    ]
    d2_configs = [
        ("D2_mux18", 1, 18),
        ("D2_mux17", 1, 17),
        ("D2_dm1",   1, 0),
        ("D2_F2=0",  0, 18),
    ]

    results = []
    inv_done = False
    for d1_name, F1, d1_mu in d1_configs:
        _, D, w1 = div1_lin_m7(q, dl, F1=F1, rows=18, mux_upto=d1_mu)
        D_in = D ^ code_xor
        print(f"\n=== {d1_name}: D=[{D.min()}, {D.max()}], w1={w1} ===", flush=True)
        if w1:
            continue
        for d2_name, F2, d2_mu in d2_configs:
            _, P, w2 = div2_m7_from_D19(q, D_in, F2=F2, mux_upto=d2_mu)
            if w2:
                print(f"  WRAPS {d1_name} + {d2_name}: w2={w2}", flush=True)
                continue
            for L in (7, 8):
                B = 19 - L
                T = P >> L
                # Choose smallest negative shift (multiple of 2) so max(u) <= 524286 AND y < 2^26!
                h0 = h_taylor_m7(L, shift=0)
                u_max0 = int((2 * P + h0[T + (1 << (B - 1))]).max())
                sh = 0 if u_max0 <= 524286 else -(((u_max0 - 524286) + 1) & ~1) - 2
                h_tab = h_taylor_m7(L, shift=sh)
                hv = h_tab[T + (1 << (B - 1))]
                u = 2 * P + hv
                uo = int(np.sum((u < -524288) | (u >= 524288)))
                sf = int(np.sum((u ^ P) < 0))
                hP = hv >> 1
                C_val = ((P & ((1 << L) - 1)) + hP) >> L
                y0, _, w_bm = main_m(q, u, 7, mux_stop=3)
                yb = int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26))))
                if uo or w_bm or yb:
                    print(f"  BAD {d1_name}+{d2_name} L={L} sh={sh}: uo={uo} w_bm={w_bm} yb={yb}", flush=True)
                    continue
                y1, _, _ = main_m(q, u ^ 1, 7, mux_stop=3)
                m33_raw, ch33_raw, m33_rel, ch33_rel, wx33 = eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=33)
                m32_raw, ch32_raw, m32_rel, ch32_rel, wx32 = eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=32) if m33_rel > 0 else (-1, 999.0, -1, 999.0, -1)
                best_ch = min(ch33_rel, ch32_rel)
                best_mode = "32rot" if ch32_rel < ch33_rel else "33rot"
                tag = "WIN!" if m33_rel > 0 else "FAIL"
                print(
                    f"  {tag} {d1_name:10s}+{d2_name:8s} L={L} sh={sh:3d} sf={sf:2d} hP=[{int(hP.min()):4d},{int(hP.max()):4d}] C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] | "
                    f"R33={m33_rel/1e6:+6.1f}M({ch33_rel:6.2f}T,raw={m33_raw/1e6:+6.1f}M) | "
                    f"TRUE32={m32_rel/1e6:+6.1f}M({ch32_rel:6.2f}T,wx={wx32}) [{best_mode}:{best_ch:.2f}T]",
                    flush=True,
                )
                results.append(dict(
                    d1=d1_name, d2=d2_name, L=L, sh=sh, sf=sf,
                    hP=[int(hP.min()), int(hP.max())], C=[int(C_val.min()), int(C_val.max())],
                    m33_raw=int(m33_raw), m33_rel=int(m33_rel), ch33_rel=round(ch33_rel, 4), wx33=int(wx33),
                    m32_raw=int(m32_raw), m32_rel=int(m32_rel), ch32_rel=round(ch32_rel, 4), wx32=int(wx32),
                ))
                if not inv_done and m33_rel > 50_000_000:
                    bad = check_skip_dropin_invariants(q, u)
                    print(f"    >>> DROP-IN BM_HEAD & END.recode INVARIANT CHECK (ALL 3.13M x 2): bad={bad} <<<", flush=True)
                    inv_done = True

    (HERE / "screen_front_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nFinished in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
