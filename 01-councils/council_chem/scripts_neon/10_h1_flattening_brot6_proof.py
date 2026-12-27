"""2-second CPU proof (<50 MB RAM) of the h1_prime Spectral-Flattening Theorem for brot=6 & brot=5:
Can tuning ONLY the 1-body offset weights W_rc (which have ZERO effect on error_2!) collapse ||h1'||_F
so that BOTH brot=6 AND brot=5 pass error_1 <= 20 mHa while keeping E_gap > 3.914898 and lambda_eff ~ 47.5?!
"""
from __future__ import annotations

import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(VERIFIER_ROOT))
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import ELECTRONS, ORBITALS, UPPER_ENERGY

L500_PATH = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_L500_cache.npz")
WAVE12_BEST_ZIP = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave12_allgreen_b7_sub220m\release\best.zip")
OUT_JSON = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\10_h1_flattening_proof.json")


def encode_givens_folded(U: np.ndarray, edges: np.ndarray) -> np.ndarray:
    V = U.astype(np.float64).copy()
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    theta_pi = np.zeros((V.shape[0], edges.shape[0]), dtype=np.float64)
    for idx in range(edges.shape[0] - 1, -1, -1):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        vp, vc = V[:, p].copy(), V[:, c].copy()
        r = np.hypot(vp, vc)
        sgn = np.where(vp < 0.0, -1.0, 1.0)
        theta_pi[:, idx] = np.arctan2(sgn * vc, sgn * vp) / np.pi
        V[:, p] = sgn * r
        V[:, c] = 0.0
    return theta_pi


def naive_e1(h1_p: np.ndarray, edges: np.ndarray, brot: int) -> float:
    evals, evecs = np.linalg.eigh(h1_p)
    scale = 1 << (brot - 1)
    mask = (1 << brot) - 1
    w = np.rint(encode_givens_folded(evecs.T, edges) * scale).astype(np.int64) & mask
    u1 = reconstruct_u_vectors(w / scale, edges)
    ov = np.abs(u1 @ evecs)
    ri, ci = linear_sum_assignment(-ov)
    matched = np.empty_like(evals)
    matched[ri] = evals[ci]
    return float(np.linalg.norm(np.einsum("j,jp,jq->pq", matched, u1, u1) - h1_p))


def main() -> None:
    with np.load(L500_PATH, allow_pickle=False) as d:
        h1_thc = np.array(d["h1_thc"])
        S = np.array(d["S"])
        beta_1 = float(d["beta_1"])
        ecore = float(d["ecore"])
    with zipfile.ZipFile(WAVE12_BEST_ZIP) as zf:
        raw_npz = zf.read("submission.npz")
    with np.load(io.BytesIO(raw_npz), allow_pickle=False) as d:
        u48 = np.array(d["U"], dtype=np.float64)
        w48 = np.array(d["W"], dtype=np.float64)
        h2i48 = np.array(d["H2_I"], dtype=np.float64)
        edges48 = np.array(d["tree_edges"], dtype=np.int64)

    W48 = h2i48 - np.sum(w48, axis=1)
    R, B, C = w48.shape
    u48_n = u48 / np.linalg.norm(u48, axis=2, keepdims=True)
    rows, cols = np.tril_indices(ORBITALS)
    mu = np.where(rows == cols, 1.0, math.sqrt(2.0))

    # Build packed X_rc of shape (R*C, 2926)
    X_pack = np.empty((R * C, len(rows)), dtype=np.float64)
    for r in range(R):
        P_r = (u48_n[r][:, rows] * u48_n[r][:, cols]) * mu[None, :]
        X_pack[r * C : (r + 1) * C] = w48[r].T @ P_r

    h1_base = h1_thc - 0.5 * ELECTRONS * S + beta_1 * np.eye(ORBITALS)
    h1_base_pack = h1_base[rows, cols] * mu
    s_rc = np.sum(w48, axis=1).ravel()
    a_rc = np.sum(np.abs(w48), axis=1).ravel()

    # Exact unconstrained least-squares minimum of ||h1_base - sum W_rc X_rc||_F!
    W_ls, _, _, _ = np.linalg.lstsq(X_pack.T, h1_base_pack, rcond=1e-6)
    res_ls = h1_base_pack - X_pack.T @ W_ls

    def eval_W(W_vec: np.ndarray, label: str) -> dict:
        hp_pack = h1_base_pack - X_pack.T @ W_vec
        hp = np.zeros((ORBITALS, ORBITALS), dtype=np.float64)
        hp[rows, cols] = hp_pack / mu
        hp[cols, rows] = hp_pack / mu
        ev = np.linalg.eigvalsh(hp)
        l1 = float(np.sum(np.abs(ev)))
        l2 = float(0.25 * np.sum((np.abs(W_vec + s_rc) + a_rc) ** 2))
        Lam = l1 + l2
        esos = ecore - ELECTRONS * beta_1 - (l1 - float(np.sum(ev))) - 0.5 * float(np.sum(W_vec ** 2))
        egap = UPPER_ENERGY - esos
        leff = math.sqrt(egap * (2.0 * Lam - egap)) if (egap > 0 and 2 * Lam > egap) else float("nan")
        e1_7 = naive_e1(hp, edges48, 7) * 1e3
        e1_6 = naive_e1(hp, edges48, 6) * 1e3
        e1_5 = naive_e1(hp, edges48, 5) * 1e3
        out = {
            "label": label, "h1p_frob_Ha": round(float(np.linalg.norm(hp)), 4),
            "max_abs_ev_Ha": round(float(np.max(np.abs(ev))), 4),
            "sum_W2": round(float(np.sum(W_vec ** 2)), 3),
            "Lambda": round(Lam, 4), "E_gap": round(egap, 6), "lambda_eff": round(leff, 5),
            "naive_e1_b7_mHa": round(e1_7, 2), "naive_e1_b6_mHa": round(e1_6, 2), "naive_e1_b5_mHa": round(e1_5, 2),
        }
        print(
            f"  [{label:26s}] ||h1'||_F={out['h1p_frob_Ha']:6.3f} Ha, max|ev|={out['max_abs_ev_Ha']:5.3f}, "
            f"E_gap={out['E_gap']:8.4f}, lam_eff={out['lambda_eff']:7.4f} | "
            f"naive e1: b7={e1_7:5.1f}, b6={e1_6:5.1f}, b5={e1_5:5.1f} mHa"
        )
        return out

    print("=== h1_prime SPECTRAL FLATTENING TEST ON #48 (FIXED U, w -> ZERO CHANGE TO error_2!) ===")
    r_orig = eval_W(W48.ravel(), "#48 original W")
    r_ls = eval_W(W_ls, "Unconstrained LS W_ls")

    # Now minimize ||h1_prime(W)||_F^2 + pen_gap*(E_gap - 3.914905)^2 + pen_lam*(lambda_eff - 47.5)^2!
    # Even cleaner: trade off ||h1'||_F vs lambda_eff via ridge on ||W - W48||^2!
    results = [r_orig, r_ls]
    for alpha in [0.001, 0.01, 0.05, 0.2, 1.0]:
        # Solve min ||h1_base - X^T W||_F^2 + alpha * ||W - W48||_2^2
        # Wait: even better, solve min ||h1_base - X^T W||_F^2 + alpha * ||W + s_rc||_2^2 (pushes W toward -s_rc for min lambda_eff!)
        A_sys = X_pack @ X_pack.T + alpha * np.eye(R * C)
        b_sys = X_pack @ h1_base_pack + alpha * W48.ravel()
        W_opt = np.linalg.solve(A_sys, b_sys)
        results.append(eval_W(W_opt, f"Ridge(alpha={alpha})"))

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
