# SPDX-License-Identifier: Apache-2.0
"""Synthesize exact END.class unscale masks (auto-trying 9.00-T Rank-2 Q2 first, then 9.50-T Stump-CCZ)
and exact 34-witness fraction-free Bareiss rational coordinates `(WITNESS, BOUNDARY, MASK_INT)`
for our DIV1_hyb(K=5, F1=6, cm='s', dc=15) + skip DIV2 + configurable BM_TAIL (mux or dm1) + router_opt!"""
from __future__ import annotations

import json, os, sys, time
from fractions import Fraction
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
M7D = ARCH / "q35_m7_div12"
for _p in (HERE, M7D, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from exception import offset
from folded import correction
from numeric import reference
from angles import solve as bareiss_solve
import bm_opt, endpoint_opt, main_opt_q36
from opt_taps_hyb import adjust_pre_div2_hyb
from build_q36_hybrid_div1 import adjusted_hyb, fit_bareiss_hyb

N = 3133452
H_CORR = correction()


def extract_bareiss_basis_hyb(d_lp, b_lp, taps, fmask, tight_xs, j3_mode="mux", j6_low=0):
    xs = np.array(sorted(set(int(x) for x in tight_xs)), dtype=np.int64)
    ks, qs, Ps, _, _ = adjust_pre_div2_hyb(xs)
    us = 2 * Ps + H_CORR[(Ps >> 7) + 2048]
    ys, _ = adjusted_hyb(qs, us, ks, taps=taps, j3_mode=j3_mode, j6_low=j6_low)
    ws = endpoint_opt.observable(ys, ks, fmask=fmask)
    ts, tols = reference(xs)
    ofs = offset(xs).astype(np.uint64) << 61
    e_raw = ((ws.astype(np.uint64) << 28) + ofs - ts).view(np.int64)
    A_raw = ((ws[:, None] >> np.arange(33)) & 1).astype(np.int64)

    mask_guess = 8589934562
    for _ in range(8):
        s_d = sum(int(d_lp[j]) for j in range(1, 33) if (mask_guess >> j) & 1)
        q_est = round((int(b_lp) + s_d) / (1 << 29))
        mask_guess = ((1 << 33) - 2 * q_est) & ((1 << 33) - 1)
        if mask_guess == 0:
            mask_guess = (1 << 33) - 2

    q_base = ((1 << 33) - mask_guess) // 2
    best = None
    SC = 1e-8
    M = len(xs)
    r_p = np.arange(M)
    r_m = np.arange(M, 2 * M)

    for dq in range(-4, 5):
        q_try = q_base + dq
        if q_try <= 0 or q_try >= (1 << 32):
            continue
        mask_int = (1 << 33) - 2 * q_try
        inverted = np.array([(mask_int >> j) & 1 for j in range(33)], dtype=np.int64)
        A = (A_raw - inverted).astype(np.float64)
        constant = ((1 << 33) - mask_int) << 28
        e = (e_raw + constant).astype(np.float64)
        nz_r, nz_c = np.nonzero(A)
        rows = np.concatenate([nz_r, r_p, nz_r + M, r_m])
        cols = np.concatenate([nz_c, np.full(M, 33), nz_c, np.full(M, 33)])
        vals = np.concatenate([A[nz_r, nz_c], np.ones(M), -A[nz_r, nz_c], np.ones(M)])
        A_ub = csc_matrix((vals, (rows, cols)), shape=(2 * M, 34))
        b_ub = np.concatenate([(tols - e) * SC, (tols + e) * SC])
        c_obj = np.zeros(34); c_obj[33] = -1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * 34, method="highs")
        if not res.success:
            continue
        m_val = float(res.x[33] / SC)
        if best is None or m_val > best[0]:
            best = (m_val, mask_int, res, A, e)

    assert best is not None
    m_val, mask_int, res, A_f, e_f = best
    d_sol = res.x[:33] / SC
    sl_p = tols - (e_f + A_f @ d_sol) - m_val
    sl_m = tols + (e_f + A_f @ d_sol) - m_val
    duals = np.abs(res.ineqlin.marginals)
    d_p = duals[:M]; d_m = duals[M:]

    tight = []
    for i in range(M):
        if sl_p[i] < 5e3: tight.append((d_p[i], -sl_p[i], i, +1))
        if sl_m[i] < 5e3: tight.append((d_m[i], -sl_m[i], i, -1))
    tight.sort(key=lambda r: (r[0] > 1e-12, r[0], r[1]), reverse=True)

    A_int = A_f.astype(np.int64)
    chosen = []; chosen_x = set()
    for dw, _, i, side in tight:
        if int(xs[i]) in chosen_x: continue
        cand = chosen + [(i, side)]
        mat = np.column_stack([A_int[[r[0] for r in cand]], np.array([r[1] for r in cand], dtype=np.int64)])
        if np.linalg.matrix_rank(mat.astype(np.float64)) == len(cand):
            chosen = cand; chosen_x.add(int(xs[i]))
            if len(chosen) == 34: break
    assert len(chosen) == 34

    rows_A = A_int[[r[0] for r in chosen]]
    for last_idx in range(33, -1, -1):
        sub = np.delete(rows_A, last_idx, axis=0)
        if np.linalg.matrix_rank(sub.astype(np.float64)) == 33:
            chosen = [chosen[k] for k in range(34) if k != last_idx] + [chosen[last_idx]]
            break

    witness = [int(xs[r[0]]) for r in chosen]
    sides = [int(r[1]) for r in chosen]
    rows_A = A_int[[r[0] for r in chosen]]
    weights = bareiss_solve(rows_A[:-1].T, -rows_A[-1]) + [Fraction(1)]
    boundary = [(j, sides[j]) for j, w in enumerate(weights) if w == 0]
    fit = fit_bareiss_hyb(witness, boundary, mask_int, taps=taps, fmask=fmask, j3_mode=j3_mode, j6_low=j6_low)
    return dict(witness=witness, boundary=boundary, mask_int=int(mask_int), fit=fit)


def build_config(taps_json_path=None, out_path=None):
    t0 = time.time()
    p_in = Path(taps_json_path) if taps_json_path else (HERE / "best_taps_hyb.json")
    p_out = Path(out_path) if out_path else (HERE / "champion_config.json")
    champ = json.loads(p_in.read_text())
    foldk = json.loads((HERE / "foldk_masks_hyb.json").read_text())["s_dc15"]
    taps = {k: tuple(v) for k, v in champ["taps"].items()}
    bm_opt.validate_taps(taps)
    fmask = int(champ["fmask"])
    j3_mode = str(champ.get("j3_mode", "mux"))
    j6_low = int(champ.get("j6_low", 0))
    print(f"Loaded taps champion: M={champ['margin']:,}, wx={champ['worst_x']}, fm={fmask}, j3={j3_mode}, j6={j6_low}, src={champ['source']}", flush=True)

    def w255_fn():
        x255 = np.arange(1, 256, dtype=np.int64)
        k_r, q_in, P, _, k_orig = adjust_pre_div2_hyb(x255)
        u = 2 * P + H_CORR[(P >> 7) + 2048]
        y, r = adjusted_hyb(q_in, u, k_r, taps=taps, j3_mode=j3_mode, j6_low=j6_low)
        return k_r, q_in, y, r, k_orig

    um = endpoint_opt.synth_unscale_for_taps(taps=taps, words_255_fn=w255_fn, seed=20261230, try_rank2=True, rank2_trials=2500)
    assert endpoint_opt.verify_unscale_masks(um, taps=taps, words_255_fn=w255_fn)
    print(f"Synthesized END.class unscale_masks: q2_kind={um['q2_kind']}, q1_neg_surv={um['q1_neg_surv']} [{time.time()-t0:.1f}s]", flush=True)

    d_lp = np.array(champ["delta"], dtype=np.int64)
    b_lp = int(champ["bias"])

    x_all = np.arange(1, N + 1, dtype=np.int64)
    k_all, q_all, P_all, _, _ = adjust_pre_div2_hyb(x_all)
    u_all = 2 * P_all + H_CORR[(P_all >> 7) + 2048]
    y_all, _ = adjusted_hyb(q_all, u_all, k_all, taps=taps, j3_mode=j3_mode, j6_low=j6_low)
    w_all = endpoint_opt.observable(y_all, k_all, fmask=fmask)
    t_all, tol_all = reference(x_all)
    off_all = offset(x_all).astype(np.uint64) << 61
    lut_bits = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11, dtype=np.int64)[None, :]) & 1)
    c0 = (w_all & 0x7FF).astype(np.int32)
    c1 = ((w_all >> 11) & 0x7FF).astype(np.int32)
    c2 = ((w_all >> 22) & 0x7FF).astype(np.int32)
    e_raw_all = ((w_all.astype(np.uint64) << 28) + off_all - t_all).view(np.int64)

    def scan_fit_3m(fit_dict, thresh=55_000_000):
        dl = np.array(fit_dict["delta"], dtype=np.int64)
        b_i = int(fit_dict["bias"])
        L0 = lut_bits @ dl[0:11]; L1 = lut_bits @ dl[11:22]; L2 = lut_bits @ dl[22:33]
        sl = tol_all - np.abs(e_raw_all + b_i + L0[c0] + L1[c1] + L2[c2])
        mn = int(sl.min()); wx = int(sl.argmin()) + 1; fails = int(np.sum(sl <= 0))
        ix = np.flatnonzero(sl < thresh)
        return fails, mn, wx, (ix + 1)

    rng = np.random.default_rng(42)
    anch = [np.arange(1, 1025, dtype=np.int64)]
    for lo, hi, cnt in [(1025, 16384, 500), (16384, 262144, 800), (262144, N + 1, 1200)]:
        anch.append(rng.integers(lo, hi, cnt, dtype=np.int64))
    f0, m0_chk, wx0_chk, t0_x = scan_fit_3m(dict(delta=champ["delta"], bias=champ["bias"]), thresh=max(55_000_000, champ["margin"] + 25_000_000))
    print(f"Initial LP scan 3.13M: fails={f0}, M={m0_chk:,} (wx={wx0_chk}), tight={len(t0_x)} [{time.time()-t0:.1f}s]", flush=True)
    tight_set = set(np.concatenate(anch).tolist()) | set(t0_x.tolist())

    for cp in range(6):
        b_res = extract_bareiss_basis_hyb(d_lp, b_lp, taps, fmask, sorted(tight_set), j3_mode=j3_mode, j6_low=j6_low)
        fit_b = b_res["fit"]
        fb, mb, wxb, add_x = scan_fit_3m(fit_b, thresh=max(42_000_000, fit_b["margin"] + 6_000_000))
        print(f"[Bareiss cp={cp}] witness_m={fit_b['margin']:,}, true_3m={mb:,} (wx={wxb}), fails={fb}, mask={b_res['mask_int']}, |B|={len(b_res['boundary'])} [{time.time()-t0:.1f}s]", flush=True)
        if fb == 0 and mb >= fit_b["margin"] - 10:
            cfg = dict(
                architecture=f"Q36_m7_DIV1_hyb_K5_F6_s_dc15 + DIV2_m7_opt + BM_j3_{j3_mode} + router_opt",
                div1_params=dict(K=5, F1=6, cm="s", dc=15),
                j3_mode=j3_mode,
                j6_low=j6_low,
                source=champ["source"],
                taps={k: list(v) for k, v in taps.items()},
                fmask=fmask,
                drop_bit0=False,
                witness=b_res["witness"],
                boundary=[list(b) for b in b_res["boundary"]],
                mask_int=b_res["mask_int"],
                bareiss_margin=int(fit_b["margin"]),
                true_3m_margin=int(mb),
                worst_x=int(wxb),
                phase_charge=float(fit_b["charge"]),
                foldk_masks=dict(
                    PRE_FI=foldk["PRE_FI"],
                    PRE_NINE=foldk["PRE_NINE"],
                    PRE_EIGHT=foldk["PRE_EIGHT"],
                ),
                unscale_masks=dict(
                    n_bits=um["n_bits"],
                    q1_masks=list(um["q1_masks"]),
                    q2_kind=um["q2_kind"],
                    q2_masks=list(um["q2_masks"]),
                    q1_neg_surv=um["q1_neg_surv"],
                    p9=[um["p9"][0], [list(t) for t in um["p9"][1]]],
                ),
            )
            p_out.write_text(json.dumps(cfg, indent=2) + "\n")
            print(f"*** SAVED EXACT BAREISS {p_out.name}!! ***", flush=True)
            return cfg
        tight_set.update(add_x.tolist())
        d_lp = np.array(fit_b["delta"], dtype=np.int64)
        b_lp = int(fit_b["bias"])
    raise RuntimeError("Bareiss basis did not converge in 6 cutting planes")


if __name__ == "__main__":
    p_in = sys.argv[1] if len(sys.argv) > 1 else None
    p_out = sys.argv[2] if len(sys.argv) > 2 else None
    build_config(p_in, p_out)
