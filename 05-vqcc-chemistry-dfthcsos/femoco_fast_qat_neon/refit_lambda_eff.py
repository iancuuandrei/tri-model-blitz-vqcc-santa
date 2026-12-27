# SPDX-License-Identifier: Apache-2.0
"""Constrained lambda_eff minimizer for feasible brot=7 FeMoCo checkpoints.

Alternates:
  1. Exact O(C) Jacobi + smoothed-L1 orthogonal gauge sweeps (zero error change, cuts Lambda).
  2. Constrained projected L-BFGS + Gauss-Newton retraction on (w, w_B) minimizing log(lambda_eff)
     subject to error_2 <= e2_target (default 19.995 mHa), E_gap >= 3.914902 Ha, error_1 <= 19.990 mHa.
  3. libfemoco_fast.so exact 1-body discrete CD + 2-edge pair flips (Gauge A [0..63]) to keep
     error_1 strictly non-binding (<< 19.9 mHa) and assignment separation safe!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
MANWITHACAT = Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/tools/dfthc-refit")
sys.path.insert(0, str(BASE / "data/official/verifiers"))
sys.path.insert(0, str(MANWITHACAT))
sys.path.insert(0, str(HERE))

import dfthc_refit as dr
from dfthcsos.scoreinfra.dfthc_math import (
    build_h1_prime,
    evaluate_dfthc_angle_words,
    h1_thc_reconstruction_error,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from femoco_fast import decode_batch_fast, optimize_1body_fast
from gpu_qat_crack import encode_gauge_a, encode_signed_gauge, load_femoco_data, signed_theta_to_words

N = 76
E_GAP_FLOOR = 3.914898


def optimize_W_initial(data: dict, X_dec: np.ndarray, w: np.ndarray, W0: np.ndarray,
                       gap_target: float = 3.9155, maxiter: int = 250) -> np.ndarray:
    """Convex L-BFGS-B initialization of W (R, C) minimizing lambda_eff subject to E_gap >= gap_target."""
    R, B, C = w.shape
    Xf = X_dec.reshape(R * C, N, N)
    wsum = w.sum(axis=1).ravel()
    wl1 = np.abs(w).sum(axis=1).ravel()
    trX = np.einsum("mii->m", Xf)
    h1_base = data["h1_base"]
    c0_gap = float(UPPER_ENERGY - data["ref"]["ecore"] + data["ref"]["electrons"] * data["beta1"])

    def fun(Wf: np.ndarray):
        h1p = h1_base - np.tensordot(Wf, Xf, axes=(0, 0))
        h1p = 0.5 * (h1p + h1p.T)
        ev, V = np.linalg.eigh(h1p)
        abs_ev = np.sqrt(ev * ev + 1e-12)
        sgn_ev = ev / abs_ev
        lam1 = float(np.sum(abs_ev))
        tr1 = float(np.sum(ev))
        wB = Wf + wsum
        a = np.sqrt(wB * wB + 1e-12)
        lam2 = 0.25 * float(np.sum((a + wl1) ** 2))
        Lam = lam1 + lam2
        gap = c0_gap + (lam1 - tr1) + 0.5 * float(np.sum(Wf * Wf))
        rad = max(1e-8, gap * (2.0 * Lam - gap))
        leff = math.sqrt(rad)

        Ps = (V * sgn_ev[None, :]) @ V.T
        dlam1 = -np.einsum("mij,ij->m", Xf, Ps)
        dlam2 = 0.5 * (a + wl1) * (wB / a)
        dLam = dlam1 + dlam2
        dgap = dlam1 + trX + Wf  # since gap = c0 + lam1 - tr(h1p) + 0.5|W|^2, d(-tr(h1p))/dW = +trX
        g = (dgap * (Lam - gap) + gap * dLam) / leff

        pen = 0.0
        if gap < gap_target:
            d = gap_target - gap
            pen += 2e4 * d * d
            g = g - 4e4 * d * dgap
        if Lam < 49.5:
            d = 49.5 - Lam
            pen += 1e3 * d * d
            g = g - 2e3 * d * dLam
        return float(leff + pen), g

    res = minimize(fun, W0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "maxcor": 30})
    return res.x.reshape(R, C)


def solve_best_1body(data: dict, edges: np.ndarray, X_dec: np.ndarray, W: np.ndarray,
                     brot: int = 7, words1_init: np.ndarray | None = None,
                     gauge: str = "signed", n_sweeps: int = 8) -> tuple[np.ndarray, float, float]:
    """Optimize 1-body words1 with libfemoco_fast.so (exhaustive + 2-edge pair flips)."""
    h1p = build_h1_prime(
        data["ref"]["h1_thc"], data["S"], data["beta1"], data["ref"]["electrons"], W, X_dec
    )
    h1p = 0.5 * (h1p + h1p.T)
    ev, V = np.linalg.eigh(h1p)
    gmode = 2 if gauge == "signed" else 1
    if words1_init is None:
        if gauge == "signed":
            th1, _ = encode_signed_gauge(V.T, edges)
            words1_init = signed_theta_to_words(th1, brot=brot)
        else:
            th1, _ = encode_gauge_a(V.T, edges)
            max_w = (1 << (brot - 1)) - 1
            words1_init = np.clip(np.rint(th1 * (1 << (brot - 1)) / math.pi).astype(np.int32), 0, max_w)
    w1, u1, _, _ = optimize_1body_fast(
        edges, h1p, ev, words1_init, brot=brot, gauge_mode=gmode,
        n_sweeps=n_sweeps, exhaustive=True, do_pair_flips=True,
    )
    err1 = h1_thc_reconstruction_error(
        u1, data["ref"]["h1_thc"], data["S"], data["beta1"], data["ref"]["electrons"], W, X_dec
    )
    # Also check assignment separation margin (minimum gap to nearest alternative cycle)
    ov = np.abs(u1 @ V)
    ri, ci = linear_sum_assignment(-ov)
    min_diag = float(np.min(ov[ri, ci]))
    return w1, float(err1), min_diag


def full_refit_pipeline(
    ckpt_path: Path,
    out_path: Path,
    *,
    rounds: int = 4,
    max_evals_per_round: int = 450,
    e2_target_mHa: float = 19.995,
    gap_margin: float = 5e-6,
    gauge_seed: int = 0,
) -> dict:
    t0 = time.time()
    torch.set_num_threads(3)
    data = load_femoco_data()
    z = np.load(ckpt_path, allow_pickle=False)
    words2 = np.asarray(z["words2"], dtype=np.int32)
    w = np.asarray(z["w"], dtype=np.float64)
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    brot = int(z["brot"]) if "brot" in z.files else 7
    gauge = str(z["gauge"]) if "gauge" in z.files else "signed"
    R, B, C = w.shape

    U_dec = decode_batch_fast(edges, words2, brot=brot).reshape(R, B, N)
    X_dec = reconstruct_x(U_dec, w)
    X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)

    # Step 1: Initial O(C) Jacobi gauge + convex W init!
    W = np.asarray(z["W"], dtype=np.float64) if "W" in z.files else (-np.sum(w, axis=1))
    W = optimize_W_initial(data, X_dec, w, W, gap_target=E_GAP_FLOOR + 0.002, maxiter=250)
    wB = W + np.sum(w, axis=1)
    w, wB, _, ginfo = dr.gauge(w, wB, seed=gauge_seed, kappas=(0.01, 0.05), procs=1, kicks_on=True)
    W = wB - np.sum(w, axis=1)
    X_dec = reconstruct_x(U_dec, w)
    X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)
    W = optimize_W_initial(data, X_dec, w, W, gap_target=E_GAP_FLOOR + 0.0005, maxiter=250)
    wB = W + np.sum(w, axis=1)

    words1, err1, min_ov = solve_best_1body(data, edges, X_dec, W, brot=brot, gauge=gauge, n_sweeps=8)
    words_all = np.vstack([words1, words2])
    m0 = evaluate_dfthc_angle_words(
        words_all, w, W, data["S"], data["beta1"], data["ref"],
        brot=brot, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    print(
        f"[REFIT INIT] ({R},{B},{C}) b={brot} | e1={m0['error_1']*1e3:.4f} (min_ov={min_ov:.4f}) "
        f"e2={m0['error_2']*1e3:.4f} mHa | Lam={m0['Lambda']:.3f} E_gap={m0['E_gap']:.6f} "
        f"lam_eff={m0['lambda_eff']:.5f} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    best_lam = m0["lambda_eff"] if (m0["error_1"] <= 0.020 and m0["error_2"] <= 0.020 and m0["E_gap"] > E_GAP_FLOOR) else math.inf
    best_state = (words1.copy(), w.copy(), W.copy(), m0)

    # Step 2: Alternating constrained projected L-BFGS refit <-> O(C) Jacobi gauge <-> 1-body CD!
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

        # Target e2 = e2_target_mHa, gap = E_GAP_FLOOR + gap_margin, e1 free (or capped if > 19.9 mHa)
        e2m = q_cur["e2"] + (e2_target_mHa - o_cur["error_2"] * 1e3)
        gapm = q_cur["gap"] + (E_GAP_FLOOR + gap_margin - o_cur["E_gap"])
        e1m = None
        if o_cur["error_1"] * 1e3 > 19.5:
            e1m = q_cur["e1"] + (19.5 - o_cur["error_1"] * 1e3)

        rf = dr.refit(P, y, (e1m, e2m, gapm), max_evals=max_evals_per_round)
        if rf["y"] is not None:
            w_new, wB_new = P.split(rf["y"])
            # Gauge step on (w_new, wB_new)
            w_g, wB_g, _, _ = dr.gauge(
                w_new, wB_new, seed=gauge_seed + rd + 1, kappas=(0.01, 0.05), procs=1, kicks_on=(rd == 0)
            )
            w, W = w_g, wB_g - np.sum(w_g, axis=1)
        else:
            # Fallback: pure W + gauge step if retraction stalled
            X_dec = reconstruct_x(U_dec, w)
            X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)
            W = optimize_W_initial(data, X_dec, w, W, gap_target=E_GAP_FLOOR + gap_margin * 2, maxiter=250)

        # Re-optimize 1-body words1 against updated h1_prime!
        X_dec = reconstruct_x(U_dec, w)
        X_dec = np.tril(X_dec) + np.swapaxes(np.tril(X_dec, k=-1), -1, -2)
        words1_new, err1_new, min_ov = solve_best_1body(
            data, edges, X_dec, W, brot=brot, words1_init=None, gauge=gauge, n_sweeps=8
        )
        # Keep old words1 if somehow better
        err1_old = h1_thc_reconstruction_error(
            decode_batch_fast(edges, words1, brot=brot),
            data["ref"]["h1_thc"], data["S"], data["beta1"], data["ref"]["electrons"], W, X_dec,
        )
        if err1_new <= err1_old:
            words1 = words1_new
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
            f"[REFIT rd {rd+1}/{rounds}] stop={rf['stop']:18s} evals={rf['evals']:3d} | "
            f"e1={m['error_1']*1e3:6.4f} e2={m['error_2']*1e3:6.4f} mHa | "
            f"Lam={m['Lambda']:7.3f} E_gap={m['E_gap']:.7f} lam_eff={m['lambda_eff']:.5f} ok={ok} ({time.time()-t0:.1f}s)",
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
    print(f"[SAVED REFIT] {out_path} | lam_eff={m_b['lambda_eff']:.6f} e1={m_b['error_1']*1e3:.4f} e2={m_b['error_2']*1e3:.4f}", flush=True)
    return {
        "out": str(out_path),
        "R": R, "B": B, "C": C, "brot": brot,
        "metrics": m_b,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--max-evals", type=int, default=450)
    ap.add_argument("--e2-target", type=float, default=19.995)
    ap.add_argument("--gap-margin", type=float, default=5e-6)
    args = ap.parse_args()
    res = full_refit_pipeline(
        args.ckpt, args.out, rounds=args.rounds, max_evals_per_round=args.max_evals,
        e2_target_mHa=args.e2_target, gap_margin=args.gap_margin,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
