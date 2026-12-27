# SPDX-License-Identifier: Apache-2.0
"""Multi-Basin Exact FP64 GPU Trainer for Real FeMoCo (N=76).

Compares two 100% clean-room Apache-2.0 initializations:
  - Init A ('fresh'): Non-orthogonal Cholesky-pivoted eigenmode + column THC initialization
    directly from G_target's top K=R*C eigenmodes (tests genuinely new global basins!).
  - Init B ('merge'): Spectral-overlap-clustered merge of Google's official Apache-2.0
    sample factorization (65, 60, 60) -> (R, B, C) via pair-space leverage selection + SVD.

Optimizes directly in exact FP64 on CUDA (RTX 5050) so strong-Wolfe L-BFGS never hits
FP32 cancellation below 50 mHa, driving error_2 well below 10 mHa cleanly!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

import numpy as np
import torch

torch.set_num_threads(3)

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SAMPLE_NPZ = PROJECT / "data/official/sample_submission/dfthcsos/submission.npz"
sys.path.insert(0, str(HERE))
import gpu_physics_optimizer as gpo  # noqa: E402

N = 76
P = N * (N + 1) // 2
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def init_sample_overlap_merge(
    ref: dict[str, np.ndarray],
    R: int,
    B: int,
    C: int,
    seed: int = 0,
    ridge: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge Google's official Apache-2.0 sample (65, 60, 60) into (R, B, C) by
    clustering the 65 groups by pair-space subspace similarity, taking top-C SVD of each
    merged cluster's X, and selecting the B highest-leverage THC vectors via pivoted QR!
    """
    rng = np.random.default_rng(seed)
    samp = np.load(SAMPLE_NPZ)
    U_s = samp["U"].astype(np.float64)
    U_s /= np.linalg.norm(U_s, axis=2, keepdims=True)
    w_s = samp["W"].astype(np.float64)
    rows, cols, sc = ref["rows"], ref["cols"], ref["scale_pair"]

    Phi_s = U_s[..., rows] * U_s[..., cols] * sc  # (65, 60, P)
    X_s = np.einsum("rbc,rbp->rcp", w_s, Phi_s)  # (65, 60, P)
    G_e = np.sum(X_s * X_s, axis=(1, 2))  # (65,) group Frobenius energies

    # Compute orbital-density profile of each of the 65 groups
    # Weight each vector u_{r,b} by ||w_{r,b}||^2
    vec_imp = np.sum(w_s * w_s, axis=2)  # (65, 60)
    orb_prof = np.einsum("rb,rbp->rp", vec_imp, U_s * U_s)  # (65, 76)
    orb_prof /= np.linalg.norm(orb_prof, axis=1, keepdims=True) + 1e-15

    # Balanced clustering of 65 groups into R clusters (balancing total energy & similarity!)
    # First seed R cluster centers by top-R highest-energy groups
    top_r = np.argsort(-G_e)
    centers = orb_prof[top_r[:R]].copy()
    clusters: list[list[int]] = [[] for _ in range(R)]
    # Target cluster sizes (65 distributed evenly)
    cap = [65 // R + (1 if i < 65 % R else 0) for i in range(R)]
    # Sort groups by descending energy; assign each to most similar cluster with capacity
    # (Wait: putting the top R energy groups in SEPARATE clusters guarantees balanced rank!)
    for i in range(R):
        g_idx = int(top_r[i])
        clusters[i].append(g_idx)
    for g_idx in top_r[R:]:
        g_idx = int(g_idx)
        sims = orb_prof[g_idx] @ centers.T
        best_r = -1
        best_score = -1e18
        for r in range(R):
            if len(clusters[r]) < cap[r]:
                if sims[r] > best_score:
                    best_score = sims[r]
                    best_r = r
        clusters[best_r].append(g_idx)
        # Update center
        c_vec = sum(G_e[m] * orb_prof[m] for m in clusters[best_r])
        centers[best_r] = c_vec / (np.linalg.norm(c_vec) + 1e-15)

    U_out = np.zeros((R, B, N), dtype=np.float64)
    w_out = np.zeros((R, B, C), dtype=np.float64)

    for r in range(R):
        grp_ids = clusters[r]
        # Stack all X copies from merged groups: (len(grp)*60, P)
        X_cat = X_s[grp_ids].reshape(-1, P)
        # Top-C SVD of X_cat!
        # Since X_cat is (M, 2926) with M <= 600, SVD of X_cat @ X_cat.T is instant!
        gram = X_cat @ X_cat.T
        gram = 0.5 * (gram + gram.T)
        ev, vec = np.linalg.eigh(gram)
        ord_e = np.argsort(ev)[::-1][:C]
        # Singular values s_c = sqrt(max(ev, 0)), right singular vectors V_c = (vec^T @ X_cat) / s_c
        V_target = np.zeros((C, P), dtype=np.float64)
        for ci, idx_e in enumerate(ord_e):
            val = max(float(ev[idx_e]), 0.0)
            if val > 1e-15:
                v_row = vec[:, idx_e] @ X_cat
                # v_row has norm sqrt(val), which IS sigma_c * right_singular_vec!
                V_target[ci] = v_row

        # Candidate THC vectors = all vectors from merged groups (len(grp)*60, 76)
        U_cand = U_s[grp_ids].reshape(-1, N)
        Phi_cand = Phi_s[grp_ids].reshape(-1, P)  # (M_cand, P)
        # Cholesky-pivoted selection of B vectors maximizing captured energy of V_target!
        M_cand = len(U_cand)
        if M_cand <= B:
            # Take all candidates + jittered copies
            Ub = np.zeros((B, N), dtype=np.float64)
            Ub[:M_cand] = U_cand
            for k in range(M_cand, B):
                v_new = U_cand[k % M_cand] + 0.05 * rng.standard_normal(N)
                Ub[k] = v_new / np.linalg.norm(v_new)
        else:
            # Fast pivoted residual energy selection (exact Gram-Schmidt in pair space!)
            R_pk = V_target.copy()  # (C, P)
            Phi_res = Phi_cand.copy()  # (M_cand, P)
            chosen = []
            used = np.zeros(M_cand, dtype=bool)
            for _ in range(B):
                norms2 = np.sum(Phi_res * Phi_res, axis=1)
                proj = R_pk @ Phi_res.T  # (C, M_cand)
                scores = np.sum(proj * proj, axis=0) / (norms2 + 1e-10)
                scores[used] = -1.0
                scores[norms2 < 1e-10] = -1.0
                best_i = int(np.argmax(scores))
                if scores[best_i] <= 0:
                    rem = np.flatnonzero(~used)
                    best_i = int(rem[0])
                used[best_i] = True
                chosen.append(U_cand[best_i])
                nrm = math.sqrt(max(float(norms2[best_i]), 1e-15))
                q_new = Phi_res[best_i] / nrm
                R_pk -= np.outer(R_pk @ q_new, q_new)
                Phi_res -= np.outer(Phi_res @ q_new, q_new)
            Ub = np.array(chosen, dtype=np.float64)

        Ub /= np.linalg.norm(Ub, axis=1, keepdims=True)
        Phi_r = Ub[:, rows] * Ub[:, cols] * sc
        wr = np.linalg.solve(Phi_r @ Phi_r.T + ridge * np.eye(B), Phi_r @ V_target.T)
        U_out[r] = Ub
        w_out[r] = wr

    return U_out, w_out


def init_fresh_nonorthogonal_cholesky(
    ref: dict[str, np.ndarray],
    R: int,
    B: int,
    C: int,
    seed: int = 0,
    ridge: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """100% Fresh clean-room non-orthogonal Cholesky-pivoted eigenmode THC initialization!

    Key fix vs orthogonal-covariance trap: pools the top eigenvectors of EVERY INDIVIDUAL
    eigenmode M_c in cluster rho (which are mutually non-orthogonal and hence span off-diagonal
    entries of Sym(76) cleanly!) and selects B vectors via pair-space pivoted Gram-Schmidt!
    """
    rng = np.random.default_rng(seed)
    evals, evecs = ref["evals"], ref["evecs"]
    rows, cols, sc = ref["rows"], ref["cols"], ref["scale_pair"]
    K = R * C

    sig = np.maximum(evals[:K], 0.0)
    M_pk = (np.sqrt(sig)[None, :] * evecs[:, :K]).T  # (K, P)
    M_mat = np.zeros((K, N, N), dtype=np.float64)
    for k in range(K):
        mat = np.zeros((N, N), dtype=np.float64)
        mat[rows, cols] = M_pk[k] / sc
        mat[cols, rows] = M_pk[k] / sc
        M_mat[k] = mat

    # Spectral orbital-density clustering into R balanced clusters of size C
    dens = np.sum(M_mat * M_mat, axis=2)
    dens_n = dens / (np.linalg.norm(dens, axis=1, keepdims=True) + 1e-15)
    order_k = np.argsort(-sig)
    centers = dens_n[order_k[:R]].copy()
    clusters: list[list[int]] = [[int(order_k[r])] for r in range(R)]
    for k in order_k[R:]:
        k = int(k)
        sims = dens_n[k] @ centers.T
        best_r = max((r for r in range(R) if len(clusters[r]) < C), key=lambda r: float(sims[r]))
        clusters[best_r].append(k)
        c_vec = sum((sig[m] + 1e-6) * dens_n[m] for m in clusters[best_r])
        centers[best_r] = c_vec / (np.linalg.norm(c_vec) + 1e-15)

    U_out = np.zeros((R, B, N), dtype=np.float64)
    w_out = np.zeros((R, B, C), dtype=np.float64)

    for r in range(R):
        members = clusters[r]
        Mr = M_mat[members]  # (C, N, N)
        Mr_pk = M_pk[members]  # (C, P)

        # Pool top 16 eigenvectors of EVERY individual mode M_c (non-orthogonal!)
        cand_vecs = []
        for ci in range(C):
            ev_m, vec_m = np.linalg.eigh(Mr[ci])
            top_m = np.argsort(-np.abs(ev_m))[:16]
            for idx_m in top_m:
                cand_vecs.append(vec_m[:, idx_m])
        # Add orbital unit vectors e_0..e_75 too (directly captures Coulomb diagonal!)
        for o in range(N):
            e_o = np.zeros(N, dtype=np.float64)
            e_o[o] = 1.0
            cand_vecs.append(e_o)
        U_cand = np.array(cand_vecs, dtype=np.float64)
        U_cand /= np.linalg.norm(U_cand, axis=1, keepdims=True)
        Phi_cand = U_cand[:, rows] * U_cand[:, cols] * sc  # (M_cand, P)

        # Pivoted residual energy selection of ALL B vectors directly from non-orthogonal pool!
        R_pk = Mr_pk.copy()
        Phi_res = Phi_cand.copy()
        used = np.zeros(len(U_cand), dtype=bool)
        chosen = []
        for _ in range(B):
            norms2 = np.sum(Phi_res * Phi_res, axis=1)
            proj = R_pk @ Phi_res.T
            scores = np.sum(proj * proj, axis=0) / (norms2 + 1e-8)
            scores[used] = -1.0
            scores[norms2 < 1e-8] = -1.0
            best_i = int(np.argmax(scores))
            if scores[best_i] <= 0:
                v_r = rng.standard_normal(N)
                chosen.append(v_r / np.linalg.norm(v_r))
                continue
            used[best_i] = True
            chosen.append(U_cand[best_i])
            q_new = Phi_res[best_i] / math.sqrt(float(norms2[best_i]))
            R_pk -= np.outer(R_pk @ q_new, q_new)
            Phi_res -= np.outer(Phi_res @ q_new, q_new)

        Ub = np.array(chosen, dtype=np.float64)
        Ub /= np.linalg.norm(Ub, axis=1, keepdims=True)
        Phi_r = Ub[:, rows] * Ub[:, cols] * sc
        wr = np.linalg.solve(Phi_r @ Phi_r.T + ridge * np.eye(B), Phi_r @ Mr_pk.T)
        U_out[r] = Ub
        w_out[r] = wr

    return U_out, w_out


def fit_fp64_gpu(
    ref: dict[str, np.ndarray],
    U0: np.ndarray,
    w0: np.ndarray,
    iters_fp32: int = 300,
    iters_fp64: int = 1200,
    gamma_nuc: float = 0.0,
    log_every: int = 200,
    label: str = "",
) -> tuple[float, np.ndarray, np.ndarray]:
    """Warm-start in FP32 if needed, then polish in EXACT FP64 on RTX 5050 CUDA!"""
    t0 = time.time()
    U_cur, w_cur = U0.astype(np.float64).copy(), w0.astype(np.float64).copy()

    if iters_fp32 > 0:
        tgt32 = gpo.GpuFeMoCoTarget(ref, dtype=torch.float32)
        e32, U_cur, w_cur = gpo.fit_continuous_gpu(
            tgt32, U_cur, w_cur, iters=iters_fp32, gamma_nuc=gamma_nuc,
            log_every=iters_fp32, label=f"{label}:fp32",
        )
        del tgt32
        torch.cuda.empty_cache()

    # Exact FP64 GPU L-BFGS!
    tgt64 = gpo.GpuFeMoCoTarget(ref, dtype=torch.float64)
    U = torch.tensor(U_cur, dtype=torch.float64, device=DEV, requires_grad=True)
    w = torch.tensor(w_cur, dtype=torch.float64, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS(
        [U, w],
        lr=1.0,
        max_iter=50,
        history_size=25,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-13,
        tolerance_change=1e-16,
    )
    best_e2 = tgt64.exact_error2(U, w)
    best_U, best_w = U_cur.copy(), w_cur.copy()

    def closure():
        opt.zero_grad()
        Un = U / U.norm(dim=-1, keepdim=True)
        L = tgt64.loss_e2sq(Un, w)
        if gamma_nuc > 0.0:
            l1 = torch.sqrt(w * w + 1e-10).sum(dim=1)
            L = L + gamma_nuc * 0.25 * (l1 * l1).sum()
        L.backward()
        return L

    n_outer = max(1, iters_fp64 // 50)
    for k in range(n_outer):
        opt.step(closure)
        if (k + 1) % max(1, log_every // 50) == 0 or k == n_outer - 1:
            e2 = tgt64.exact_error2(U, w)
            if e2 < best_e2:
                best_e2 = e2
                with torch.no_grad():
                    Un = U / U.norm(dim=-1, keepdim=True)
                best_U = Un.detach().cpu().numpy()
                best_w = w.detach().cpu().numpy()
            lam2_l1 = float(0.25 * np.sum(np.sum(np.abs(best_w), axis=1) ** 2))
            print(
                f"  [{label}:fp64] iter {(k+1)*50:4d}/{iters_fp64}: e2={1e3*e2:6.3f} mHa "
                f"(best {1e3*best_e2:6.3f}) lam2_l1={lam2_l1:6.1f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
    del tgt64
    torch.cuda.empty_cache()
    return best_e2, best_U, best_w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["8,127,54", "7,127,62", "8,118,54", "8,127,50", "9,127,45"])
    ap.add_argument("--init", choices=["merge", "fresh", "both"], default="merge")
    ap.add_argument("--fp32", type=int, default=300)
    ap.add_argument("--fp64", type=int, default=1200)
    ap.add_argument("--gamma-nuc", type=float, default=0.0)
    ap.add_argument("--out-dir", type=str, default=str(HERE / "basin_runs"))
    args = ap.parse_args()

    ref = gpo.load_ref()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_tree = gpo.make_log_tree()
    tgt_eval = gpo.GpuFeMoCoTarget(ref, dtype=torch.float64)

    modes = ["merge", "fresh"] if args.init == "both" else [args.init]
    summary = []
    for sh in args.shapes:
        R, B, C = map(int, sh.split(","))
        for mode in modes:
            tag = f"{mode}_R{R}_B{B}_C{C}"
            print(f"\n================ {tag} (RC={R*C}, A={N+R*B}, sel={(N+R*B-1).bit_length()}) ================", flush=True)
            t0 = time.time()
            if mode == "merge":
                U0, w0 = init_sample_overlap_merge(ref, R, B, C, seed=0)
            else:
                U0, w0 = init_fresh_nonorthogonal_cholesky(ref, R, B, C, seed=0)
            e0 = tgt_eval.exact_error2(torch.tensor(U0, device=DEV), torch.tensor(w0, device=DEV))
            l0 = float(0.25 * np.sum(np.sum(np.abs(w0), axis=1) ** 2))
            print(f"  [{tag}] init: e2={1e3*e0:.3f} mHa, lam2_l1={l0:.1f} ({time.time()-t0:.1f}s)", flush=True)

            e_best, U_b, w_b = fit_fp64_gpu(
                ref, U0, w0, iters_fp32=args.fp32, iters_fp64=args.fp64,
                gamma_nuc=args.gamma_nuc, log_every=200, label=tag,
            )
            rec = dict(
                tag=tag, mode=mode, R=R, B=B, C=C, RC=R * C, A=N + R * B,
                sel=(N + R * B - 1).bit_length(),
                init_e2_mHa=round(1e3 * e0, 3),
                cont_e2_mHa=round(1e3 * e_best, 3),
                lam2_l1=round(float(0.25 * np.sum(np.sum(np.abs(w_b), axis=1) ** 2)), 2),
                seconds=round(time.time() - t0, 1),
            )
            if e_best < 0.022:
                sol = gpo.solve_optimal_W_and_onebody(ref, U_b, w_b, log_tree, brot=7, outer_rounds=2, w_iters=150)
                rec.update(
                    cont_lambda_eff=round(sol["lambda_eff"], 4),
                    cont_Lambda=round(sol["Lambda"], 3),
                    cont_E_gap=round(sol["E_gap"], 6),
                    cont_e1_br7_mHa=round(1e3 * sol["error_1"], 3),
                )
                w_b, W_b = sol["w"], sol["W"]
            else:
                W_b = -0.5 * w_b.sum(axis=1)
            np.savez(out_dir / f"{tag}.npz", U=U_b, w=w_b, W=W_b, tree_edges=log_tree, error_2=e_best)
            print(f"  >>> SAVED {tag}: {json.dumps(rec)}", flush=True)
            summary.append(rec)

    (out_dir / "basin_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== BASIN SUMMARY ===")
    for r in summary:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
