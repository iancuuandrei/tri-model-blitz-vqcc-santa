# SPDX-License-Identifier: Apache-2.0
"""Test F1=5 and adaptive-carry F1=4 bit-exact integer TRCR-3/4 on all 3,133,449 legal x in [4, 3133452],
plus clean minimax LP angle calibration on passing/near-passing configs (with full-domain exact verification).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

from exp_trcr_fixed import (
    MAX_X, MASK64, CHUNK, build_reference_all, _wrap, norm_root_m,
    div1_trcr, div2_trcr, main_trcr, build_ho_table,
)


def div1_trcr_adaptive(q: np.ndarray, delta: np.ndarray, m: int, F1: int, rows: int) -> np.ndarray:
    """Bit-exact tapered non-restoring continued root with key13-style adaptive carry-in:
    for truncated rows, choose bit (rsh-2) if s_j == s_ref else bit (rsh-1), cancelling drift!
    """
    d = 2 * q + 1
    scale_B = rows - 10 + m
    rsh = 2 * scale_B - F1
    B_scaled = d << (rows - 1)
    U = (3 * delta) << F1
    s = {1: (U < 0).astype(np.int64)}
    ref_j = 8  # first row where truncation is active
    for j in range(1, rows + 1):
        sj = s[j]
        sigma = 1 - 2 * sj
        w_sc = 1 << (rows + 1 - j)
        X = (B_scaled << (rows + 2 - j)) + sigma * (w_sc * w_sc)
        if rsh > 0:
            b1 = (X >> (rsh - 1)) & 1
            if j > ref_j and rsh >= 2:
                b2 = (X >> (rsh - 2)) & 1
                cin = np.where(sj == s[ref_j], b2, b1)
            else:
                cin = b1
            T_q = (X >> rsh) + cin
        else:
            T_q = X << (-rsh)
        U = U - sigma * T_q
        B_scaled = B_scaled + sigma * w_sc
        s[j + 1] = (U < 0).astype(np.int64)
    v = (1 - s[1]) << rows
    for j in range(2, rows + 2):
        v = v + (s[j] << (rows + 1 - j))
    return _wrap(v, rows + 1)


def div2_trcr_adaptive(q: np.ndarray, D: np.ndarray, m: int, D_bits: int, rows: int, F2: int) -> np.ndarray:
    """Bit-exact tapered odd division with key13-style adaptive carry-in (bit -F2-1 if z_j==1 else -F2-2)."""
    d = 2 * q + 1
    top_shift = D_bits - m - 3
    V = (D.astype(np.int64) << F2) + (1 << (F2 - 1))
    z = {1: (V < 0).astype(np.int64)}
    for j in range(1, rows + 1):
        zj = z[j]
        sigma = 1 - 2 * zj
        sh = top_shift + 1 - j + F2
        if sh >= 0:
            T = d << sh
        else:
            rsh = -sh
            b1 = (d >> (rsh - 1)) & 1
            b2 = (d >> (rsh - 2)) & 1 if rsh >= 2 else 0
            cin = np.where(zj == 1, b1, b2) if rsh >= 2 else b1
            T = (d >> rsh) + cin
        V = V - sigma * T
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << rows)
    for j in range(2, rows + 2):
        P = P + ((1 - z[j]) << (rows + 1 - j))
    return P


def eval_full(target_all: np.ndarray, tol_all: np.ndarray,
              m: int, F1: int, rows1: int, rows2: int, F2: int,
              ho_mag_bits: int, y_bits: int = 25,
              adapt1: bool = False, adapt2: bool = False, tail_mode: str = 'nearest',
              run_lp: bool = False) -> dict:
    p_shift = rows2 + m - 1
    num_shift = p_shift + 1
    sh = y_bits + m - 1 - num_shift
    idx_shift = p_shift - (m - 1) - ho_mag_bits
    h_table, h_off = build_ho_table(m, num_shift, ho_mag_bits)

    n_rot = y_bits + 9
    step_num = 1 << (64 - y_bits - 8)
    ang_base = np.array([((step_num << j) + 1) // 3 for j in range(n_rot)], dtype=np.uint64)

    def compute_w_shift(xs: np.ndarray) -> np.ndarray:
        k, n, q, delta = norm_root_m(xs, m)
        d = 2 * q + 1
        D = div1_trcr_adaptive(q, delta, m, F1, rows1) if adapt1 else div1_trcr(q, delta, m, F1, rows1)
        P = div2_trcr_adaptive(q, D, m, rows1 + 1, rows2, F2) if adapt2 else div2_trcr(q, D, m, rows1 + 1, rows2, F2)
        p_hi = np.clip((P >> idx_shift) + h_off, 0, len(h_table) - 1)
        main_rnd = (d + (1 << sh)) >> (sh + 1)
        U = (P << 1) + 1 + h_table[p_hi] + main_rnd
        y_hat = main_trcr(q, U, m, num_shift=num_shift, y_bits=y_bits, tail_mode=tail_mode)
        return y_hat << k

    def eval_angles(ang: np.ndarray, bias: int = 0, harvest_k: int = 0):
        min_s = 1 << 62
        n_f = 0
        w_rat = -1.0
        w_x = 0
        pool_x, pool_w, pool_e0, pool_t = [], [], [], []
        for start in range(4, MAX_X + 1, CHUNK):
            stop = min(MAX_X + 1, start + CHUNK)
            xs = np.arange(start, stop, dtype=np.int64)
            target = target_all[start - 1 : stop - 1]
            tol = tol_all[start - 1 : stop - 1]
            w_shift = compute_w_shift(xs)
            phase = np.full(len(xs), np.uint64(bias & MASK64), dtype=np.uint64)
            for j in range(n_rot):
                phase += (((w_shift >> j) & 1).astype(np.uint64)) * ang[j]
            err = (phase - target).view(np.int64)
            used = np.abs(err)
            slack = tol - used
            n_f += int(np.sum(slack <= 0))
            cm = int(np.min(slack))
            if cm < min_s:
                min_s = cm
            rats = used / tol
            im = int(np.argmax(rats))
            if float(rats[im]) > w_rat:
                w_rat = float(rats[im])
                w_x = int(xs[im])
            if harvest_k > 0:
                kp = min(harvest_k, len(xs))
                pick = np.argpartition(slack, kp - 1)[:kp]
                # Nominal err relative to ang_base
                ph0 = np.zeros(len(pick), dtype=np.uint64)
                wp = w_shift[pick]
                for j in range(n_rot):
                    ph0 += (((wp >> j) & 1).astype(np.uint64)) * ang_base[j]
                pool_x.append(xs[pick])
                pool_w.append(wp)
                pool_e0.append((ph0 - target[pick]).view(np.int64))
                pool_t.append(tol[pick])
        return min_s, n_f, w_rat, w_x, pool_x, pool_w, pool_e0, pool_t

    min_s, n_f, w_rat, w_x, px, pw, pe0, pt = eval_angles(ang_base, 0, harvest_k=120 if run_lp else 0)
    c_rot_nom = None
    if min_s > 0:
        eps = math.pi * min_s / (2**64 * n_rot)
        c_rot_nom = round((n_rot / 4.0) * (0.56 * math.log2(1.0 / eps) + 5.3), 4)

    res = dict(
        m=m, F1=F1, rows1=rows1, rows2=rows2, F2=F2, num_shift=num_shift, tail_sh=sh,
        ho_mag_bits=ho_mag_bits, y_bits=y_bits, adapt1=adapt1, adapt2=adapt2,
        tail_mode=tail_mode, n_rot=n_rot,
        n_fail_nom=n_f, min_slack_nom=min_s, worst_ratio_nom=round(w_rat, 6),
        worst_x_nom=w_x, c_rot_nom=c_rot_nom,
    )

    if run_lp:
        sel_x = np.concatenate(px)
        sel_w = np.concatenate(pw)
        sel_e0 = np.concatenate(pe0)
        sel_t = np.concatenate(pt)
        sc = 1e-9
        best_slack = min_s
        best_nf = n_f
        best_wr = w_rat
        best_wx = w_x
        best_delta = np.zeros(n_rot, dtype=np.int64)
        best_bias = 0
        for it in range(6):
            A_bits = ((sel_w[:, None] >> np.arange(n_rot, dtype=np.int64)) & 1).astype(np.float64)
            ones = np.ones((len(sel_x), 1), dtype=np.float64)
            A_ub = np.vstack([
                np.hstack([A_bits, ones, ones]),
                np.hstack([-A_bits, -ones, ones]),
            ])
            b_ub = np.concatenate([(sel_t - sel_e0) * sc, (sel_t + sel_e0) * sc])
            c_obj = np.zeros(n_rot + 2, dtype=np.float64)
            c_obj[-1] = -1.0
            # Constrain delta_j within +-1e10 ticks so no uint64 wrap
            bounds = [(-10.0, 10.0)] * (n_rot + 1) + [(None, None)]
            sol = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
            if not sol.success:
                break
            lp_pred = sol.x[-1] / sc
            d_try = np.rint(sol.x[:n_rot] / sc).astype(np.int64)
            b_try = int(round(sol.x[n_rot] / sc))
            ang_try = (ang_base.astype(np.int64) + d_try).astype(np.uint64)
            ms2, nf2, wr2, wx2, px2, pw2, pe2, pt2 = eval_angles(ang_try, b_try, harvest_k=60)
            if ms2 > best_slack:
                best_slack, best_nf, best_wr, best_wx = ms2, nf2, wr2, wx2
                best_delta, best_bias = d_try, b_try
            if ms2 >= lp_pred - 5e5:
                break
            # Merge unique x into active set
            all_x = np.concatenate([sel_x] + px2)
            all_w = np.concatenate([sel_w] + pw2)
            all_e = np.concatenate([sel_e0] + pe2)
            all_t = np.concatenate([sel_t] + pt2)
            _, uniq = np.unique(all_x, return_index=True)
            sel_x, sel_w, sel_e0, sel_t = all_x[uniq], all_w[uniq], all_e[uniq], all_t[uniq]

        res['lp_n_fail'] = best_nf
        res['lp_min_slack'] = best_slack
        res['lp_worst_ratio'] = round(best_wr, 6)
        res['lp_worst_x'] = best_wx
        if best_slack > 0:
            eps = math.pi * best_slack / (2**64 * n_rot)
            res['c_rot_lp'] = round((n_rot / 4.0) * (0.56 * math.log2(1.0 / eps) + 5.3), 4)
        else:
            res['c_rot_lp'] = None
        res['lp_delta'] = best_delta.tolist()
        res['lp_bias'] = best_bias
    return res


def main():
    t0 = time.time()
    target_all, tol_all = build_reference_all()
    print(f"Ref tabulated in {time.time()-t0:.2f}s", flush=True)

    # First fast pass (no LP) to see exact F1=5 and adaptive-F1=4 failures
    configs = [
        # m=7
        (7, 5, 18, 19, 1, 3, 25, False, False, 'nearest', False),
        (7, 5, 18, 19, 2, 3, 25, False, False, 'nearest', False),
        (7, 5, 18, 19, 1, 4, 25, False, False, 'nearest', False),
        (7, 5, 18, 19, 2, 4, 25, False, False, 'nearest', False),
        (7, 5, 18, 19, 1, 3, 25, False, True,  'key13_mux3', False),
        (7, 4, 18, 19, 1, 4, 25, True,  True,  'key13_mux3', False),
        # m=6
        (6, 5, 19, 20, 1, 6, 25, False, False, 'nearest', False),
        (6, 5, 19, 20, 2, 6, 25, False, False, 'nearest', False),
        (6, 5, 19, 20, 1, 7, 25, False, False, 'nearest', False),
        (6, 5, 19, 20, 2, 7, 25, False, False, 'nearest', False),
        (6, 5, 19, 20, 1, 6, 25, False, True,  'key13_mux3', False),
        (6, 4, 19, 20, 1, 7, 25, True,  True,  'key13_mux3', False),
    ]
    results = []
    for cfg in configs:
        t1 = time.time()
        r = eval_full(target_all, tol_all, *cfg)
        r['elapsed_s'] = round(time.time() - t1, 2)
        results.append(r)
        print(json.dumps(r), flush=True)

    # Now run LP on the best passing / near-passing configs for m=7 and m=6!
    lp_configs = [
        (7, 5, 18, 19, 1, 4, 25, False, False, 'nearest', True),
        (7, 5, 18, 19, 2, 3, 25, False, False, 'nearest', True),
        (6, 5, 19, 20, 1, 7, 25, False, False, 'nearest', True),
        (6, 5, 19, 20, 2, 6, 25, False, False, 'nearest', True),
    ]
    lp_results = []
    for cfg in lp_configs:
        t1 = time.time()
        r = eval_full(target_all, tol_all, *cfg)
        r['elapsed_s'] = round(time.time() - t1, 2)
        lp_results.append(r)
        # Print without huge delta array
        r_short = {k: v for k, v in r.items() if k != 'lp_delta'}
        print("LP:", json.dumps(r_short), flush=True)

    out = Path(__file__).resolve().parent / "trcr_pass_results.json"
    out.write_text(json.dumps(dict(total_s=round(time.time() - t0, 2), nominal=results, lp=lp_results), indent=2) + "\n")
    print(f"Saved {out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
