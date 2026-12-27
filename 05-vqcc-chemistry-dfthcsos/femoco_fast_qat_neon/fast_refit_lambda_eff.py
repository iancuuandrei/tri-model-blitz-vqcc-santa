# SPDX-License-Identifier: Apache-2.0
"""Fast Constrained lambda_eff Refit (skips redundant 5-min kicks_on gauge when warm-starting from guarded.npz!).
Runs constrained projected L-BFGS + Gauss-Newton retraction (dfthc_refit.refit + penalty_refit fallback)
+ libfemoco_fast 1-body exhaustive+pair CD in ~60 seconds!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data" / "official" / "verifiers"
MANWITHACAT = (
    Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit")
    if os.name == "nt"
    else Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/tools/dfthc-refit")
)
for _p in (str(HERE), str(VERIFIERS), str(MANWITHACAT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dfthc_refit as dr
import price_words as pw
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, reconstruct_x
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import load_femoco_data
from femoco_fast import decode_batch_fast
from refit_lambda_eff import E_GAP_FLOOR, optimize_W_initial, solve_best_1body

N = 76


def run_fast_refit(
    ckpt_path: Path,
    out_path: Path,
    *,
    rounds: int = 3,
    max_evals: int = 350,
    e2_target_mHa: float = 19.995,
    gap_margin: float = 5e-6,
    keep_words1_fixed: bool = False,
) -> dict:
    t0 = time.time()
    torch.set_num_threads(2)
    data = load_femoco_data(K_z=750)
    z = np.load(ckpt_path, allow_pickle=False)
    words1 = np.asarray(z["words1"], dtype=np.int32).copy()
    words2 = np.asarray(z["words2"], dtype=np.int32).copy()
    w = np.asarray(z["w"], dtype=np.float64).copy()
    W = np.asarray(z["W"], dtype=np.float64).copy()
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    brot = int(z["brot"]) if "brot" in z.files else 7
    gauge = str(z["gauge"]) if "gauge" in z.files else "signed"
    R, B, C = w.shape

    U_dec = decode_batch_fast(edges, words2, brot=brot).reshape(R, B, N)
    X_dec = reconstruct_x(U_dec, w)
    X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)

    if not keep_words1_fixed:
        # Refine existing words1 using libfemoco_fast ONLY if it improves error_1 (NEVER worsen!)
        w1_try, err1_try, min_ov = solve_best_1body(
            data, edges, X_dec, W, brot=brot, words1_init=words1, gauge=gauge, n_sweeps=6
        )
        m_old = evaluate_dfthc_angle_words(
            np.vstack([words1, words2]), w, W, data["S"], data["beta1"], data["ref"],
            brot=brot, tree_edges=edges, energy_upper=UPPER_ENERGY,
        )
        if err1_try < m_old["error_1"]:
            words1 = w1_try
    else:
        min_ov = 1.0

    words_all = np.vstack([words1, words2])
    m0 = evaluate_dfthc_angle_words(
        words_all, w, W, data["S"], data["beta1"], data["ref"],
        brot=brot, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    print(
        f"[FAST-REFIT INIT] ({R},{B},{C}) | e1={m0['error_1']*1e3:.4f} (min_ov={min_ov:.4f}) "
        f"e2={m0['error_2']*1e3:.4f} mHa | Lam={m0['Lambda']:.3f} E_gap={m0['E_gap']:.7f} "
        f"lam_eff={m0['lambda_eff']:.5f} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    best_lam = m0["lambda_eff"] if (
        m0["error_1"] <= 0.020 and m0["error_2"] <= 0.020 and m0["E_gap"] > E_GAP_FLOOR
    ) else math.inf
    best_state = (words1.copy(), w.copy(), W.copy(), m0)

    for rd in range(rounds):
        u_all = decode_batch_fast(edges, words_all, brot=brot)

        def official_fn(w_in, W_in, wa=words_all):
            return evaluate_dfthc_angle_words(
                wa, w_in, W_in, data["S"], data["beta1"], data["ref"],
                brot=brot, tree_edges=edges, energy_upper=UPPER_ENERGY,
            )

        P = dr.Problem(
            u_all, w, W + np.sum(w, axis=1), data["S"], data["beta1"],
            data["ref"]["oei"], data["ref"]["tei"], data["ref"]["electrons"],
            data["ref"]["ecore"], UPPER_ENERGY, official_fn,
        )
        y = P.y0()
        o_cur = P.official(y)
        q_cur = P.evaluate(np.where(np.abs(y) >= dr.ZERO_HOLD, y, 0.0))

        e2m = q_cur["e2"] + (e2_target_mHa - o_cur["error_2"] * 1e3)
        gapm = q_cur["gap"] + (E_GAP_FLOOR + gap_margin - o_cur["E_gap"])
        e1m = None
        if o_cur["error_1"] * 1e3 > 19.5:
            e1m = q_cur["e1"] + (19.5 - o_cur["error_1"] * 1e3)

        rf = dr.refit(P, y, (e1m, e2m, gapm), max_evals=max_evals)
        y_res = rf["y"]
        stop_str = rf["stop"]
        ev_cnt = rf["evals"]
        if y_res is None:
            # Robust penalty_refit fallback!
            pr = pw.penalty_refit(P, y, e2_mHa=e2m, gap_Ha=gapm, e1_cap_mHa=19.8, max_evals=max_evals, rho=2e-3)
            y_res = pr["y"]
            stop_str = f"pen:{pr['stop']}"
            ev_cnt = pr["evals"]

        if y_res is not None:
            w_new, wB_new = P.split(y_res)
            w, W = w_new, wB_new - np.sum(w_new, axis=1)

        if not keep_words1_fixed:
            X_dec = reconstruct_x(U_dec, w)
            X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)
            w1_new, err1_new, min_ov = solve_best_1body(
                data, edges, X_dec, W, brot=brot, words1_init=words1, gauge=gauge, n_sweeps=6
            )
            m_old1 = evaluate_dfthc_angle_words(
                np.vstack([words1, words2]), w, W, data["S"], data["beta1"], data["ref"],
                brot=brot, tree_edges=edges, energy_upper=UPPER_ENERGY,
            )
            if err1_new < m_old1["error_1"]:
                words1 = w1_new
        words_all = np.vstack([words1, words2])

        m = evaluate_dfthc_angle_words(
            words_all, w, W, data["S"], data["beta1"], data["ref"],
            brot=brot, tree_edges=edges, energy_upper=UPPER_ENERGY,
        )
        ok = bool(
            m["error_1"] <= 0.020 and m["error_2"] <= 0.020
            and m["gap_in_domain"] and m["E_gap"] > E_GAP_FLOOR and m["Lambda"] > 49.0
        )
        print(
            f"[FAST-REFIT rd {rd+1}/{rounds}] stop={stop_str:16s} evals={ev_cnt:3d} | "
            f"e1={m['error_1']*1e3:6.4f} e2={m['error_2']*1e3:6.4f} mHa | "
            f"Lam={m['Lambda']:7.3f} E_gap={m['E_gap']:.7f} lam_eff={m['lambda_eff']:.5f} "
            f"ok={ok} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        if ok and m["lambda_eff"] < best_lam:
            best_lam = m["lambda_eff"]
            best_state = (words1.copy(), w.copy(), W.copy(), m)

    w1_b, w_b, W_b, m_b = best_state
    words_all_b = np.vstack([w1_b, words2])
    H2_I_b = W_b + np.sum(w_b, axis=1)
    np.savez(
        out_path,
        U=U_dec.astype(np.float64),
        W=w_b.astype(np.float64),
        H2_I=H2_I_b.astype(np.float64),
        H1_I=data["H1_I"],
        Hsym_lower=data["Hsym_lower"],
        tree_edges=edges.astype(np.int64),
        angle_words=words_all_b.astype(np.int64),
        words1=w1_b.astype(np.int32),
        words2=words2.astype(np.int32),
        brot=np.int64(brot),
        gauge=gauge,
    )
    print(f"[SAVED] {out_path} | lam_eff={m_b['lambda_eff']:.6f} e1={m_b['error_1']*1e3:.4f} e2={m_b['error_2']*1e3:.4f}", flush=True)
    return {"out": str(out_path), "metrics": m_b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-evals", type=int, default=350)
    ap.add_argument("--e2-target", type=float, default=19.995)
    ap.add_argument("--keep-words1-fixed", action="store_true")
    args = ap.parse_args()
    run_fast_refit(
        args.ckpt, args.out, rounds=args.rounds, max_evals=args.max_evals,
        e2_target_mHa=args.e2_target, keep_words1_fixed=args.keep_words1_fixed,
    )


if __name__ == "__main__":
    main()
