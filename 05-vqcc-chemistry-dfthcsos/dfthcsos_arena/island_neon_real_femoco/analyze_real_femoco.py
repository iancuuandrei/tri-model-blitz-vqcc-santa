"""Analyze FeMoCo76o113e H2_s eigenmodes, exact SOS-W floor, and (R,B,C,beta,J) cost Pareto frontier."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["OMP_NUM_THREADS"] = "8"

import numpy as np
from scipy.optimize import minimize

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
sys.path.insert(0, str(BASE / "data/official/verifiers"))
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.reference import UPPER_ENERGY

def heuristic_costs(N: int, R: int, B: int, C: int, brot: int) -> dict[str, int]:
    m = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    oq, iq = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
    return {
        "toffoli": int(m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations()),
        "persistent_qubits": int(oq["persistent"] + iq["persistent"]),
        "temporary_qubits": int(max(oq["temporary"], iq["temporary"])),
    }

OUT_DIR = BASE / "dfthcsos_arena/island_neon_real_femoco"
SAMPLE_NPZ = BASE / "data/official/sample_submission/dfthcsos/submission.npz"


def unpack_sym(vec_packed: np.ndarray, rows: np.ndarray, cols: np.ndarray, scale_pair: np.ndarray, N: int = 76) -> np.ndarray:
    """Convert packed scaled vector(s) (..., 2926) -> symmetric (..., N, N)."""
    raw = vec_packed / scale_pair
    out = np.zeros(vec_packed.shape[:-1] + (N, N), dtype=np.float64)
    out[..., rows, cols] = raw
    out[..., cols, rows] = raw
    return out


def main():
    t0 = time.time()
    cache = np.load(OUT_DIR / "femoco_ref_cache.npz")
    eigs_data = np.load(OUT_DIR / "femoco_h2s_eigs.npz")

    N = int(cache["orbitals"])
    eta = int(cache["electrons"])
    ecore = float(cache["ecore"])
    h1_thc = cache["h1_thc"]
    S = cache["S"]
    beta_1 = float(cache["beta_1"])
    rows = cache["rows"]
    cols = cache["cols"]
    scale_pair = cache["scale_pair"]

    eigs = eigs_data["eigs"]  # descending positive eigenvalues of H2_s
    vecs = eigs_data["vecs"].astype(np.float64)  # (2926, M_pos)

    print(f"Loaded cache in {time.time() - t0:.2f}s", flush=True)

    # 1. Inspect the 76x76 matrix rank and Lambda_2 of the top L exact Cholesky/eigenmodes!
    print("\n=== 1. Structure of top L=400 exact H2_s eigenmodes L_m = sqrt(mu_m) V_m ===", flush=True)
    L_check = 400
    F_packed = (np.sqrt(eigs[:L_check])[None, :] * vecs[:, :L_check]).T  # (L, 2926)
    F_mats = unpack_sym(F_packed, rows, cols, scale_pair, N)  # (L, 76, 76)

    # Diagonalize each F_m to see its rank and exact Pure-DF Lambda_h2!
    f_ranks_1e3 = []
    f_ranks_1e2 = []
    f_l1_norms = []
    f_traces = []
    for m in range(L_check):
        ev = np.linalg.eigvalsh(F_mats[m])
        f_ranks_1e3.append(int(np.sum(np.abs(ev) > 1e-3)))
        f_ranks_1e2.append(int(np.sum(np.abs(ev) > 1e-2)))
        f_l1_norms.append(float(np.sum(np.abs(ev))))
        f_traces.append(float(np.sum(ev)))
    f_l1_norms = np.array(f_l1_norms)
    f_traces = np.array(f_traces)
    print(f"  Eigenmode 76x76 rank (|ev|>1e-2): min={min(f_ranks_1e2)}, median={np.median(f_ranks_1e2):.1f}, max={max(f_ranks_1e2)}, mean={np.mean(f_ranks_1e2):.1f}", flush=True)
    print(f"  Eigenmode 76x76 rank (|ev|>1e-3): min={min(f_ranks_1e3)}, median={np.median(f_ranks_1e3):.1f}, max={max(f_ranks_1e3)}, mean={np.mean(f_ranks_1e3):.1f}", flush=True)
    print(f"  Top-10 mode ranks (>1e-2): {f_ranks_1e2[:10]}", flush=True)
    print(f"  Mode 50..60 ranks (>1e-2): {f_ranks_1e2[50:60]}", flush=True)
    print(f"  Mode 200..210 ranks (>1e-2): {f_ranks_1e2[200:210]}", flush=True)
    print(f"  Mode 300..310 ranks (>1e-2): {f_ranks_1e2[300:310]}", flush=True)

    # Exact optimal W for the top L=350 eigenmodes (pure SOS optimization on exact eigenmodes!)
    # Compare against baseline's W!
    h1_base = h1_thc - 0.5 * eta * S + beta_1 * np.eye(N)
    print(f"\n=== 2. Exact SOS W-optimization on top L=350 eigenmodes ===", flush=True)
    print(f"  h1_base eig range: [{np.linalg.eigvalsh(h1_base).min():.4f}, {np.linalg.eigvalsh(h1_base).max():.4f}], ||h1_base||_* = {np.sum(np.abs(np.linalg.eigvalsh(h1_base))):.4f}", flush=True)

    # Project baseline's sum_{rc} W_rc X_rc onto F_mats[:350] to initialize W!
    with np.load(SAMPLE_NPZ, allow_pickle=False) as d:
        U_base = np.array(d["U"], dtype=np.float64)
        w_base = np.array(d["W"], dtype=np.float64)
        W_base = np.array(d["H2_I"], dtype=np.float64) - np.sum(w_base, axis=1)
    U_norm = U_base / np.linalg.norm(U_base, axis=2, keepdims=True)
    X_base = np.einsum("tjp,tjq,tjl->tlpq", U_norm, U_norm, w_base, optimize=True)
    WX_base = np.einsum("rc,rcpq->pq", W_base, X_base, optimize=True)
    WX_base_packed = WX_base[rows, cols] * scale_pair  # (2926,)
    # Wait: if X = Q F (with Q^T Q = I), then sum W_rc X_rc = w_F^T F => W_init = F_packed^+ WX_base_packed!
    # Since rows of F_packed are orthogonal with norms sqrt(eigs[:L]):
    L_sos = 350
    w_F_init = (F_packed[:L_sos] @ WX_base_packed) / eigs[:L_sos]
    # Check E_SOS & Lambda_1 & Lambda_2 at w_F_init!
    def eval_F_W(w_F: np.ndarray, L_use: int = L_sos):
        wx = np.tensordot(w_F, F_mats[:L_use], axes=(0, 0))
        h1p = h1_base - wx
        ev = np.linalg.eigvalsh(h1p)
        lam1 = float(np.sum(np.abs(ev)))
        tr1 = float(np.sum(ev))
        e_sos = ecore - eta * beta_1 - (lam1 - tr1) - 0.5 * float(np.sum(w_F**2))
        e_gap = UPPER_ENERGY - e_sos
        # Pure-DF Lambda_h2 with these exact eigenmodes (no rotation):
        w_B = w_F + f_traces[:L_use]
        lam2 = 0.25 * float(np.sum((np.abs(w_B) + f_l1_norms[:L_use])**2))
        lam = lam1 + lam2
        leff = float(np.sqrt(e_gap * (2 * lam - e_gap))) if 0 < e_gap < 2 * lam else float("nan")
        return dict(lam1=lam1, lam2=lam2, lam=lam, e_sos=e_sos, e_gap=e_gap, leff=leff, half_W2=0.5*float(np.sum(w_F**2)))

    r_init = eval_F_W(w_F_init)
    print(f"  Projected baseline W onto top-350 eigenmodes (unrotated!):", flush=True)
    for k, v in r_init.items():
        print(f"    {k}: {v:.6f}", flush=True)

    # Optimize w_F to minimize E_gap (and separately minimize lambda_eff) on top-350 eigenmodes!
    def obj_egap(w_F):
        wx = np.tensordot(w_F, F_mats[:L_sos], axes=(0, 0))
        h1p = h1_base - wx
        ev, V = np.linalg.eigh(h1p)
        neg = ev < 0
        # E_gap = const + (lam1 - tr1) + 0.5 * sum(w_F^2)
        # d(lam1 - tr1)/dh1p = -2 * sum_{neg} v_j v_j^T
        # dh1p / dw_F[m] = -F_mats[m]
        # So dE_gap / dw_F[m] = +2 * sum_{neg} v_j^T F_m v_j + w_F[m]
        lam1_m_tr = float(np.sum(np.abs(ev)) - np.sum(ev))
        e_gap = UPPER_ENERGY - (ecore - eta * beta_1 - lam1_m_tr - 0.5 * float(np.sum(w_F**2)))
        Vneg = V[:, neg]
        Pneg = Vneg @ Vneg.T  # (N, N)
        grad = 2.0 * np.tensordot(F_mats[:L_sos], Pneg, axes=([1, 2], [0, 1])) + w_F
        return e_gap, grad

    res_eg = minimize(obj_egap, w_F_init, jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-12})
    r_eg = eval_F_W(res_eg.x)
    print(f"  Min-E_gap W on top-350 eigenmodes (converged={res_eg.success}, nit={res_eg.nit}):", flush=True)
    for k, v in r_eg.items():
        print(f"    {k}: {v:.6f}", flush=True)

    # Also test optimizing W ONLY on the baseline's own X_base (0 change to U, w, error_2!)
    print("\n=== 3. Exact W-optimization on baseline's own X_base (keeping U, w fixed) ===", flush=True)
    w_sum_base = np.sum(w_base, axis=1).ravel()  # (R*C,)
    w_l1_base = np.sum(np.abs(w_base), axis=1).ravel()  # (R*C,)
    X_flat = X_base.reshape(-1, N, N)

    def obj_leff_baseW(W_flat):
        wx = np.tensordot(W_flat, X_flat, axes=(0, 0))
        h1p = h1_base - wx
        ev, V = np.linalg.eigh(h1p)
        lam1 = float(np.sum(np.abs(ev)))
        tr1 = float(np.sum(ev))
        w_B = W_flat + w_sum_base
        # Smooth abs for gradient stability
        abs_wB = np.sqrt(w_B**2 + 1e-12)
        lam2 = 0.25 * float(np.sum((abs_wB + w_l1_base)**2))
        lam = lam1 + lam2
        e_sos = ecore - eta * beta_1 - (lam1 - tr1) - 0.5 * float(np.sum(W_flat**2))
        e_gap = UPPER_ENERGY - e_sos
        # Target: minimize lambda_eff with soft barrier above E_gap > 3.920
        val = np.sqrt(max(1e-6, e_gap * (2.0 * lam - e_gap)))
        # Exact gradients
        sgn = np.sign(ev)
        P_lam1 = (V * sgn) @ V.T
        P_neg = (V * (sgn - 1.0)) @ V.T  # -2 on neg
        dlam1_dW = -np.tensordot(X_flat, P_lam1, axes=([1, 2], [0, 1]))
        dlam2_dW = 0.5 * (abs_wB + w_l1_base) * (w_B / abs_wB)
        dlam_dW = dlam1_dW + dlam2_dW
        degap_dW = -np.tensordot(X_flat, P_neg, axes=([1, 2], [0, 1])) + W_flat
        # d(sqrt(g*(2L - g))) = (1 / (2*val)) * ( (2L - 2g) dg + 2g dL )
        grad = ((lam - e_gap) * degap_dW + e_gap * dlam_dW) / val
        if e_gap < 3.925:
            pen = 1e4 * (3.925 - e_gap)**2
            val += pen
            grad += -2e4 * (3.925 - e_gap) * degap_dW
        return float(val), grad

    res_bw = minimize(obj_leff_baseW, W_base.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 100})
    W_opt = res_bw.x
    wx_opt = np.tensordot(W_opt, X_flat, axes=(0, 0))
    ev_opt = np.linalg.eigvalsh(h1_base - wx_opt)
    lam1_o = float(np.sum(np.abs(ev_opt)))
    lam2_o = 0.25 * float(np.sum((np.abs(W_opt + w_sum_base) + w_l1_base)**2))
    eg_o = UPPER_ENERGY - (ecore - eta * beta_1 - (lam1_o - float(np.sum(ev_opt))) - 0.5 * float(np.sum(W_opt**2)))
    leff_o = float(np.sqrt(eg_o * (2 * (lam1_o + lam2_o) - eg_o)))
    print(f"  Baseline W-only opt: Lambda_1={lam1_o:.4f}, Lambda_2={lam2_o:.4f}, Lambda={lam1_o+lam2_o:.4f}, E_gap={eg_o:.6f}, lambda_eff={leff_o:.4f} (was 49.2547)", flush=True)

    # 4. Sweep SpinFreeData_V1 + QROAM cost across ALL promising (R, B, C, beta, J) with R*min(B,C) >= 300!
    print("\n=== 4. Exact SpinFreeData_V1 + QROAM Pareto Frontier (R*min(B,C) >= 300) ===", flush=True)
    best_list = []
    for beta in [8, 9, 10, 11]:
        for R in [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 50, 65]:
            for B in [16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 56, 60, 64, 76, 96, 128, 160, 200, 250, 320, 360, 400]:
                # Minimum C so R * min(B, C) >= 305
                if R * B < 305:
                    continue
                C_min = (305 + R - 1) // R
                for C in sorted(set([C_min, min(B, C_min + 2), min(B, C_min + 5), B])):
                    if C > B or R * C < 305 or R * C > 800:
                        continue
                    A = N + R * B
                    n_sel = (A - 1).bit_length()
                    try:
                        hc = heuristic_costs(N, R, B, C, beta)
                    except Exception:
                        continue
                    # Pick best J in [1..14] with unary or clean_2swap inside Q<=128
                    best_tq = 10**18
                    best_cfg = None
                    for J in range(1, 15):
                        if n_sel + J * beta + max(0, n_sel - 1) > 128:
                            continue
                        K = (75 + J - 1) // J
                        # Unary estimate
                        t_ang = 2 * K * max(0, A - 2)
                        ang_temp = max(0, n_sel - 1)
                        # Also check clean_2swap with alpha=0.80 (MSB=0 + LSB drop)
                        w_eff = max(1, int(0.80 * J * beta))
                        for ell in [1, 2, 3]:
                            lam = 1 << ell
                            n_hi = max(0, n_sel - ell)
                            t_anc = (lam - 1) * w_eff + max(0, n_hi - 1)
                            if n_sel + J * beta + t_anc <= 128:
                                M = (A + lam - 1) // lam
                                t_cand = 2 * K * (max(0, M - 2) + 2 * (lam - 1) * w_eff + int(2.0 * (A**0.5)))
                                if t_cand < t_ang:
                                    t_ang = t_cand
                                    ang_temp = t_anc
                        t_tot = t_ang + hc["toffoli"]
                        q_tot = hc["persistent_qubits"] + J * beta + max(hc["temporary_qubits"], ang_temp)
                        tq = t_tot * q_tot
                        if tq < best_tq:
                            best_tq = tq
                            best_cfg = (R, B, C, A, R*C, R*B*C, beta, J, t_ang, hc["toffoli"], t_tot, hc["temporary_qubits"], q_tot, tq)
                    if best_cfg is not None:
                        best_list.append(best_cfg)

    best_list.sort(key=lambda x: x[-1])
    base_tq = 93237 * 730
    print(f"{'R':>3} {'B':>3} {'C':>3} {'A':>4} {'RC':>4} {'RBC':>6} {'b':>2} {'J':>2} | {'T_ang':>6} {'T_hr':>5} {'T_tot':>6} | {'Q_ht':>4} {'Q_tot':>5} | {'T*Q':>10} {'vs_base':>7}", flush=True)
    seen = set()
    shown = 0
    for row in best_list:
        key = (row[0], row[1], row[6])
        if key in seen:
            continue
        seen.add(key)
        R, B, C, A, RC, RBC, beta, J, ta, th, tt, qht, qt, tq = row
        print(f"{R:3d} {B:3d} {C:3d} {A:4d} {RC:4d} {RBC:6d} {beta:2d} {J:2d} | {ta:6d} {th:5d} {tt:6d} | {qht:4d} {qt:5d} | {tq:10,d} {base_tq/tq:6.2f}x", flush=True)
        shown += 1
        if shown >= 35:
            break


if __name__ == "__main__":
    main()
