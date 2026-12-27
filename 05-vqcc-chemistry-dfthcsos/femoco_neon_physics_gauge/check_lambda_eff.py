# SPDX-License-Identifier: Apache-2.0
"""Exact CPU W-Pareto lambda_eff evaluation on our nuclear-norm-steered R9 and R8 checkpoints!"""
from __future__ import annotations

import math
import os
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

HERE = Path(__file__).resolve().parent
ref = np.load(HERE / "ref_femoco.npz")
G = ref["G_target"].astype(np.float64)
rows = ref["rows"].astype(np.int64)
cols = ref["cols"].astype(np.int64)
sc = ref["scale_pair"].astype(np.float64)
h1_base = ref["h1_base"].astype(np.float64)
const_gap = float(ref["const_gap"])
N = 76
P = len(rows)


def jacobi_oc(w: np.ndarray, W: np.ndarray, sweeps: int = 8) -> tuple[np.ndarray, np.ndarray]:
    w = w.copy(); W = W.copy()
    R, B, C = w.shape
    grid = np.linspace(-0.25 * math.pi, 0.25 * math.pi, 33)
    cs, sn = np.cos(grid), np.sin(grid)
    for r in range(R):
        wr, Wr = w[r], W[r]
        wB = Wr + wr.sum(axis=0)
        for _ in range(sweeps):
            imp = 0.0
            for i in range(C):
                for j in range(i + 1, C):
                    ai, aj = wr[:, i], wr[:, j]
                    bi, bj = wB[i], wB[j]
                    cur = (float(np.abs(ai).sum()) + abs(bi)) ** 2 + (float(np.abs(aj).sum()) + abs(bj)) ** 2
                    ui = cs[None, :] * ai[:, None] - sn[None, :] * aj[:, None]
                    uj = sn[None, :] * ai[:, None] + cs[None, :] * aj[:, None]
                    vbi = cs * bi - sn * bj
                    vbj = sn * bi + cs * bj
                    vals = (np.abs(ui).sum(axis=0) + np.abs(vbi)) ** 2 + (np.abs(uj).sum(axis=0) + np.abs(vbj)) ** 2
                    k = int(np.argmin(vals))
                    if vals[k] < cur - 1e-8:
                        imp += cur - float(vals[k])
                        wr[:, i], wr[:, j] = ui[:, k], uj[:, k]
                        wB[i], wB[j] = vbi[k], vbj[k]
                        Wi, Wj = Wr[i], Wr[j]
                        Wr[i] = cs[k] * Wi - sn[k] * Wj
                        Wr[j] = sn[k] * Wi + cs[k] * Wj
            if imp < 1e-5:
                break
        w[r], W[r] = wr, Wr
    return w, W


def solve_W_pareto(U: np.ndarray, w: np.ndarray, rounds: int = 3) -> dict:
    R, B, C = w.shape
    K = R * C
    U = U / np.linalg.norm(U, axis=-1, keepdims=True)
    Phi = U[..., rows] * U[..., cols] * sc
    X = np.einsum("rbc,rbp->rcp", w, Phi).reshape(K, P)
    W = np.zeros((R, C), dtype=np.float64)

    for rnd in range(rounds):
        w, W = jacobi_oc(w, W, sweeps=6)
        X = np.einsum("rbc,rbp->rcp", w, Phi).reshape(K, P)
        w_sum = w.sum(axis=1).ravel()
        w_l1 = np.abs(w).sum(axis=1).ravel()

        def eval_W(W_flat: np.ndarray):
            hx = W_flat @ X
            h1_sub = np.zeros((N, N), dtype=np.float64)
            h1_sub[rows, cols] = hx / sc
            h1_sub[cols, rows] = hx / sc
            H1p = h1_base - h1_sub
            ev, V = np.linalg.eigh(H1p)
            eps = 1e-12
            abs_ev = np.sqrt(ev * ev + eps)
            lam1 = float(abs_ev.sum())
            tr1 = float(ev.sum())
            dlam1_dev = ev / abs_ev
            G_lam1 = (V * dlam1_dev[None, :]) @ V.T
            G_egap_h1 = (V * (dlam1_dev - 1.0)[None, :]) @ V.T
            g_hx_lam1 = -(G_lam1[rows, cols] * sc)
            g_hx_egap = -(G_egap_h1[rows, cols] * sc)
            gW_lam1 = X @ g_hx_lam1
            gW_egap = X @ g_hx_egap + W_flat

            wB = W_flat + w_sum
            abs_wB = np.sqrt(wB * wB + 1e-12)
            t = w_l1 + abs_wB
            lam2 = 0.25 * float((t * t).sum())
            gW_lam2 = 0.5 * t * (wB / abs_wB)

            Lam = lam1 + lam2
            Egap = const_gap + (lam1 - tr1) + 0.5 * float((W_flat * W_flat).sum())
            gW_Lam = gW_lam1 + gW_lam2

            gap_floor = 3.914898 + 5e-5
            if Egap > 0.0 and 2.0 * Lam > Egap:
                rad = Egap * (2.0 * Lam - Egap)
                leff = math.sqrt(rad)
                dleff_dE = (Lam - Egap) / leff
                dleff_dL = Egap / leff
                gW_leff = dleff_dE * gW_egap + dleff_dL * gW_Lam
            else:
                leff = 1e4
                gW_leff = np.zeros_like(W_flat)

            # Smooth penalty for Egap < gap_floor
            pen_w = 5e3 if rnd == 0 else 1e5
            viol = max(0.0, gap_floor - Egap)
            obj = leff + pen_w * viol * viol
            gW = gW_leff - 2.0 * pen_w * viol * gW_egap
            return obj, gW, dict(Lam=Lam, lam1=lam1, lam2=lam2, Egap=Egap, leff=leff)

        res = minimize(lambda x: eval_W(x)[:2], W.ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=200, maxcor=25))
        W = res.x.reshape(R, C)

    _, _, st = eval_W(W.ravel())
    return st


if __name__ == "__main__":
    for name in ("fadam_R9_B127_C45.npz", "fadam_R9_B127_C45_deep.npz", "fadam_R8_B127_C54.npz", "orbcl_R9_B127_C45.npz"):
        p = HERE / "nuc_runs" / name
        if not p.exists():
            continue
        d = np.load(p)
        st = solve_W_pareto(d["U"].astype(np.float64), d["w"].astype(np.float64), rounds=3)
        print(f">>> {name:28s} (e2={1e3*float(d['error_2']):6.3f} mHa): "
              f"lambda_eff = {st['leff']:.4f}!! | Lam = {st['Lam']:.2f} (lam1={st['lam1']:.2f}, lam2={st['lam2']:.2f}) | Egap = {st['Egap']:.6f}")
