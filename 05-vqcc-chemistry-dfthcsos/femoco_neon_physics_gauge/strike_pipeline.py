# SPDX-License-Identifier: Apache-2.0
"""End-to-End Physics-Gauge QAT + RM Block-Coding + O(C)/W-Pareto + Shared-Kernel Full-XOR Strike Pipeline.

Takes a converged continuous checkpoint `(U, w)` for shape `(R, B, C)` and executes:
  Stage 1: Tree construction (`hub_8` or `log_orig`) + Physics-Gauge Givens QAT on GPU
           (signed gauge `bit6==bit5`, optional mixed-precision `bit0=0` on leaf edges,
            optional zero-angle sparsity & `|theta| <= 15*pi/64` range clamping).
  Stage 2: Legal S_76 x S_R x (S_B)^R address-permutation gauge alignment (clusters similar
           vectors into 16-row high blocks).
  Stage 3: Adaptive weighted-error RM(0,4) / RM(1,4) bit-plane projection on `bit 0` (and
           selected low-Jacobian `bit 1` columns) + subspace-preserving discrete polish +
           exact FP64 GPU `w`-refit!
  Stage 4: Exact O(C) Jacobi copy-mixing gauge + globally convex W-Pareto optimization +
           exact 1-body Givens encoding & greedy coordinate polish (matching RM codes on
           1-body rows too!) + final `w` + `W` joint L1-shrinking polish inside the 20 mHa ball!
  Stage 5: Shared-Kernel v2 Full-XOR `.kmb` compilation + formal symbolic Full-XOR certification!
  Stage 6: Official unmodified Google `dfthcsos/verify.py` verification!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

torch.set_num_threads(3)

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
VERIFIERS = PROJECT / "data/official/verifiers"
KICKMIX_FAST = Path("/home/andrei/opus55_kickmix")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(VERIFIERS))
if KICKMIX_FAST.exists():
    sys.path.insert(0, str(KICKMIX_FAST))
else:
    sys.path.insert(0, str(PROJECT / "data/official/kickmix"))

import gpu_physics_optimizer as gpo  # noqa: E402
import rm_block_coder as rmb  # noqa: E402
import shared_kernel_compiler as skc  # noqa: E402
import test_hub_trees as tht  # noqa: E402

N = 76
P = N * (N + 1) // 2
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_orb_energy(ref: dict[str, np.ndarray]) -> np.ndarray:
    evals, evecs = ref["evals"], ref["evecs"]
    rows, cols, sc = ref["rows"], ref["cols"], ref["scale_pair"]
    pair_aff = np.zeros((N, N), dtype=np.float64)
    for k in range(min(400, evecs.shape[1])):
        lam = max(float(evals[k]), 0.0)
        if lam <= 0.0:
            continue
        mat = np.zeros((N, N), dtype=np.float64)
        mat[rows, cols] = evecs[:, k] / sc
        mat[cols, rows] = evecs[:, k] / sc
        pair_aff += lam * (mat * mat)
    return np.diag(pair_aff).copy()


def build_tree(ref: dict[str, np.ndarray], tree_name: str) -> tuple[np.ndarray, list[int]]:
    """Return (tree_edges, bottom_leaf_cols_indices)."""
    if tree_name == "log_orig":
        edges = gpo.make_log_tree()
        # Last 45 edges (batches 6..14) are span=16/32/64 low-Jacobian leaves!
        leaf_cols = list(range(30, 75))
        return edges, leaf_cols
    if tree_name == "hub_8":
        orb_e = get_orb_energy(ref)
        edges = tht.make_heavy_hub_tree(orb_e, n_hubs=8)
        leaf_cols = list(range(15, 75))
        return edges, leaf_cols
    if tree_name == "hub_8_tail":
        orb_e = get_orb_energy(ref)
        edges = tht.make_heavy_hub_tree(orb_e, n_hubs=8)
        # Keep the 7 hub edges first, reverse the 68 leaf edges so weakest/sparsest leaves sit at tail!
        edges = np.vstack([edges[:7], edges[7:][::-1]])
        leaf_cols = list(range(30, 75))
        return edges, leaf_cols
    if tree_name == "hub_16":
        orb_e = get_orb_energy(ref)
        edges = tht.make_heavy_hub_tree(orb_e, n_hubs=16)
        leaf_cols = list(range(20, 75))
        return edges, leaf_cols
    raise ValueError(f"Unknown tree_name: {tree_name}")


def polish_onebody_constrained(
    H1p: np.ndarray,
    ev: np.ndarray,
    words_1b: np.ndarray,
    edges: np.ndarray,
    step_size: np.ndarray,
    brot: int = 7,
    sweeps: int = 3,
) -> tuple[np.ndarray, float]:
    """Greedy single-word polish on 1-body rows preserving coded lower bits (via `step_size[col]`)."""
    half = float(1 << (brot - 1))
    mod = 1 << brot
    q_max = 1 << (brot - 2)
    w_cur = words_1b.copy()
    u = gpo.decode_np(w_cur * (math.pi / half), edges)
    # Match eigenvalues initially
    _, V = np.linalg.eigh(H1p)
    ov = np.abs(u @ V)
    qi, ii = linear_sum_assignment(-ov)
    m_ev = np.empty(N, dtype=np.float64)
    m_ev[qi] = ev[ii]

    R1 = np.einsum("j,jp,jq->pq", m_ev, u, u) - H1p
    e1_sq = float(np.sum(R1 * R1))
    order = np.argsort(-np.abs(m_ev))

    for _ in range(sweeps):
        changed = False
        for j in order:
            ej = float(m_ev[j])
            if abs(ej) < 1e-4:
                continue
            R_m = R1 - ej * np.outer(u[j], u[j])
            for col in range(N - 1):
                st_c = int(step_size[col])
                ow = int(w_cur[j, col])
                so = ow - mod if ow >= half else ow
                best_w, best_sq, best_u = ow, e1_sq, u[j]
                for delta_s in (-st_c, st_c):
                    sn = so + delta_s
                    if sn < -q_max or sn >= q_max:
                        continue
                    cw = sn % mod
                    tr = w_cur[j].copy()
                    tr[col] = cw
                    uc = gpo.decode_np(tr * (math.pi / half), edges)
                    dsq = 2.0 * ej * (float(uc @ (R_m @ uc)) - float(u[j] @ (R_m @ u[j])))
                    if e1_sq + dsq < best_sq - 1e-13:
                        best_sq, best_w, best_u = e1_sq + dsq, cw, uc
                if best_w != ow:
                    w_cur[j, col] = best_w
                    u[j] = best_u
                    R1 = R_m + ej * np.outer(best_u, best_u)
                    e1_sq = best_sq
                    changed = True
        if not changed:
            break

    ov = np.abs(u @ V)
    qi, ii = linear_sum_assignment(-ov)
    m_ev = np.empty(N, dtype=np.float64)
    m_ev[qi] = ev[ii]
    e1_final = float(np.linalg.norm(np.einsum("j,jp,jq->pq", m_ev, u, u) - H1p))
    return w_cur, e1_final


def optimize_w_lambda_constrained_gpu(
    ref: dict[str, np.ndarray],
    U_fixed: np.ndarray,
    w_init: np.ndarray,
    W_init: np.ndarray,
    e2_cap: float = 0.01985,
    gap_floor: float = 3.914898 + 2e-6,
    iters: int = 300,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Joint constrained FP64 GPU refit of (w, W) at FIXED quantized U to directly minimize
    lambda_eff while keeping error_2 <= e2_cap and E_gap >= gap_floor!
    """
    R, B, C = w_init.shape
    rows = torch.tensor(ref["rows"], dtype=torch.long, device=DEV)
    cols = torch.tensor(ref["cols"], dtype=torch.long, device=DEV)
    sc = torch.tensor(ref["scale_pair"], dtype=torch.float64, device=DEV)
    H64 = torch.tensor(ref["G_target"], dtype=torch.float64, device=DEV)
    h1_base = torch.tensor(ref["h1_base"], dtype=torch.float64, device=DEV)
    const_gap = float(ref["const_gap"])

    U64 = torch.tensor(U_fixed, dtype=torch.float64, device=DEV)
    U64 = U64 / U64.norm(dim=-1, keepdim=True)
    Phi = U64[..., rows] * U64[..., cols] * sc  # (R, B, P)

    w = torch.tensor(w_init, dtype=torch.float64, device=DEV, requires_grad=True)
    W = torch.tensor(W_init, dtype=torch.float64, device=DEV, requires_grad=True)

    # First build index scatter map from packed P -> (N, N)
    idx_mat = np.zeros((N, N), dtype=np.int64)
    r_np, c_np = ref["rows"], ref["cols"]
    idx_mat[r_np, c_np] = np.arange(P)
    idx_mat[c_np, r_np] = np.arange(P)
    idx_t = torch.tensor(idx_mat, dtype=torch.long, device=DEV)
    sc_inv_mat = np.zeros((N, N), dtype=np.float64)
    sc_inv_mat[r_np, c_np] = 1.0 / ref["scale_pair"]
    sc_inv_mat[c_np, r_np] = 1.0 / ref["scale_pair"]
    sc_inv_t = torch.tensor(sc_inv_mat, dtype=torch.float64, device=DEV)

    best = None

    def eval_exact(w_t: torch.Tensor, W_t: torch.Tensor) -> dict:
        with torch.no_grad():
            X = torch.einsum("rbc,rbp->rcp", w_t, Phi).reshape(R * C, P)
            E = X.T @ X - H64
            e2 = float(torch.sqrt((E * E).sum()).item())
            hx = W_t.reshape(-1) @ X
            H1p = h1_base - hx[idx_t] * sc_inv_t
            ev = torch.linalg.eigvalsh(H1p)
            lam_h1 = float(ev.abs().sum().item())
            tr_h1 = float(ev.sum().item())
            l1_w = w_t.abs().sum(dim=1)
            wB = W_t + w_t.sum(dim=1)
            lam_h2 = float((0.25 * (l1_w + wB.abs()) ** 2).sum().item())
            Lam = lam_h1 + lam_h2
            Egap = const_gap + (lam_h1 - tr_h1) + 0.5 * float((W_t * W_t).sum().item())
            lam_eff = math.sqrt(Egap * (2.0 * Lam - Egap)) if (0 < Egap < 2 * Lam) else math.inf
            return dict(e2=e2, Lam=Lam, Egap=Egap, lam_eff=lam_eff, H1p=H1p.cpu().numpy(), ev=ev.cpu().numpy())

    # Continuation on penalty weights for e2_cap and gap_floor
    for rho_e2, rho_gap in ((1e5, 1e3), (1e7, 1e5), (1e9, 1e7)):
        opt = torch.optim.LBFGS(
            [w, W], lr=1.0, max_iter=50, history_size=25,
            line_search_fn="strong_wolfe", tolerance_grad=1e-13, tolerance_change=1e-16,
        )

        def closure():
            opt.zero_grad()
            X = torch.einsum("rbc,rbp->rcp", w, Phi).reshape(R * C, P)
            E = X.T @ X - H64
            e2_sq = (E * E).sum()
            hx = W.reshape(-1) @ X
            H1p = h1_base - hx[idx_t] * sc_inv_t
            ev = torch.linalg.eigvalsh(H1p)
            abs_ev = torch.sqrt(ev * ev + 1e-16)
            lam_h1 = abs_ev.sum()
            tr_h1 = ev.sum()
            l1_w = torch.sqrt(w * w + 1e-14).sum(dim=1)
            wB = W + w.sum(dim=1)
            abs_wB = torch.sqrt(wB * wB + 1e-14)
            lam_h2 = 0.25 * ((l1_w + abs_wB) ** 2).sum()
            Lam = lam_h1 + lam_h2
            Egap = const_gap + (lam_h1 - tr_h1) + 0.5 * (W * W).sum()
            rad = torch.clamp(Egap * (2.0 * Lam - Egap), min=1.0)
            lam_eff = torch.sqrt(rad)
            v_e2 = torch.relu(e2_sq - e2_cap * e2_cap)
            v_gap = torch.relu(gap_floor - Egap)
            L = lam_eff + rho_e2 * (v_e2 * v_e2) + rho_gap * (v_gap * v_gap)
            L.backward()
            return L

        for _ in range(max(1, iters // 150)):
            opt.step(closure)
            st = eval_exact(w, W)
            if st["e2"] <= 0.01995 and st["Egap"] > 3.91489801 and st["Lam"] > 49.0:
                if best is None or st["lam_eff"] < best[2]["lam_eff"]:
                    best = (w.detach().cpu().numpy().copy(), W.detach().cpu().numpy().copy(), st)

    if best is None:
        st = eval_exact(w, W)
        return w.detach().cpu().numpy(), W.detach().cpu().numpy(), st
    return best


def run_strike(
    ckpt_path: Path,
    out_dir: Path,
    tree_name: str = "hub_8",
    brot: int = 7,
    J: int = 5,
    qat_stages: int = 6,
    qat_iters: int = 300,
    rm_mode: str = "tiered",
    range_weight: float = 0.0,
    sparse_weight: float = 0.0,
) -> dict:
    t0 = time.time()
    ref = gpo.load_ref()
    d = np.load(ckpt_path)
    U0 = d["U"].astype(np.float64)
    w0 = d["w"].astype(np.float64)
    R, B, C = w0.shape
    A = N + R * B
    edges, leaf_cols = build_tree(ref, tree_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== STRIKE: ({R},{B},{C}) A={A} tree={tree_name} rm={rm_mode} brot={brot} J={J} ===", flush=True)

    # Stage 1: Physics-Gauge Givens QAT on GPU
    tgt = gpo.GpuFeMoCoTarget(ref, dtype=torch.float32)
    step_div = np.ones(N - 1, dtype=np.float64)
    # Note: keep QAT at 7-bit grid first, then apply RM(0,4)/RM(1,4) weighted-error block coding
    # (which is strictly BETTER than freezing bit0=0 everywhere because RM(0,4)/RM(1,4) lets every
    # 16-row block choose its best constant/affine parity at ZERO/2 CCX!)
    range_cols = np.array(leaf_cols, dtype=np.int64) if range_weight > 0.0 else None
    e_qat, words_2b, w_qat, _ = gpo.fit_qat_physics_gpu(
        tgt, U0, w0, edges, brot=brot, step_div=step_div,
        stages=qat_stages, iters_per_stage=qat_iters,
        mu0=2e-4, mu1=2e-1,
        sparse_weight=sparse_weight,
        range_cols=range_cols, range_weight=range_weight,
        label=f"qat_{tree_name}",
    )
    del tgt
    torch.cuda.empty_cache()

    half = float(1 << (brot - 1))
    U_q = gpo.decode_np(words_2b * (math.pi / half), edges).reshape(R, B, N)

    # Initial W + O(C) Jacobi + 1-body solve
    sol0 = gpo.solve_optimal_W_and_onebody(ref, U_q, w_qat, edges, brot=brot, outer_rounds=2, w_iters=150)
    w_cur, W_cur = sol0["w"], sol0["W"]
    words_1b = sol0["words_1b"]
    print(f"  [post-QAT] e2={1e3*e_qat:.3f} mHa | e1={1e3*sol0['error_1']:.3f} mHa | lam_eff={sol0['lambda_eff']:.4f}", flush=True)

    # Stage 2: Legal S_76 x S_R x (S_B)^R address-permutation alignment!
    words_1b, words_2b, w_cur, W_cur = rmb.align_rows_within_groups(words_1b, words_2b, w_cur, W_cur, brot=brot)
    words_all = np.vstack([words_1b, words_2b])

    # Stage 3: Adaptive RM(0,4) / RM(1,4) weighted-error block coding + subspace-preserving polish!
    pricer = rmb.FastWordPricer(ref, words_all, w_cur, W_cur, edges, brot=brot)
    print(f"  [pre-RM]  e2={1e3*pricer.error_2:.3f} mHa | e1={1e3*pricer.error_1:.3f} mHa", flush=True)

    # Decide per-column bit coding plan (aligned to batch boundaries J=5 so delta[k] stays in RM subspace!)
    # Tiered plan:
    #   - ALL 75 columns: bit 0 in RM(1,4) (or RM(0,4) on bottom batches if error budget allows!)
    #   - Bottom batches (e.g. cols 30..74 or 35..74): try RM(0,4) on bit 0 AND RM(1,4) on bit 1!
    step_preserve = np.full(N - 1, 2, dtype=np.int64)  # default preserves bit 0
    if rm_mode != "none":
        # Score every batch k = 0..14 by its predicted RM(0,4) bit-0 cost and RM(1,4) bit-1 cost
        K = math.ceil((N - 1) / J)
        b0_rm1_costs = []
        b0_rm0_costs = []
        b1_rm1_costs = []
        for col in range(N - 1):
            _, c1 = pricer.project_column_to_codebook(col, 0, "rm1", e1_weight=2.0)
            _, c0 = pricer.project_column_to_codebook(col, 0, "rm0", e1_weight=2.0)
            _, c1_b1 = pricer.project_column_to_codebook(col, 1, "rm1", e1_weight=2.0)
            b0_rm1_costs.append(c1)
            b0_rm0_costs.append(c0)
            b1_rm1_costs.append(c1_b1)

        # Always apply RM(1,4) on bit 0 across ALL 75 columns first (tiny error, huge CCX win!)
        for col in range(N - 1):
            new_col, _ = pricer.project_column_to_codebook(col, 0, "rm1", e1_weight=2.0)
            pricer.words[:, col] = new_col
        pricer.rebuild()
        print(f"  [after RM(1,4) bit0 all 75] e2={1e3*pricer.error_2:.3f} mHa | e1={1e3*pricer.error_1:.3f} mHa", flush=True)

        # Subspace-preserving polish + FP64 w refit!
        acc = pricer.polish_2body_preserve_bits(step_preserve, sweeps=2, rep=2)
        tgt64 = gpo.GpuFeMoCoTarget(ref, dtype=torch.float64)
        U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
        e2_rf, w_rf = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=200)
        pricer.w = w_rf
        pricer.rebuild()
        print(f"  [after RM1 polish+refit (acc={acc})] e2={1e3*pricer.error_2:.3f} mHa | e1={1e3*pricer.error_1:.3f} mHa", flush=True)

        if rm_mode == "tiered":
            # Greedily upgrade cheapest batches (whole batch of J=5 cols at a time, contiguous from tail!)
            # to bit0=RM(0,4) AND bit1=RM(1,4), accepting each batch only if e2 stays <= 19.3 mHa after w-refit!
            batch_order = sorted(
                range(K),
                key=lambda k: sum(b0_rm0_costs[c] + b1_rm1_costs[c] for c in range(k * J, min(N - 1, (k + 1) * J))),
            )
            upgraded_batches = []
            for bk in batch_order:
                cols_k = list(range(bk * J, min(N - 1, (bk + 1) * J)))
                saved_words = pricer.words.copy()
                saved_w = pricer.w.copy()
                saved_step = step_preserve.copy()
                for col in cols_k:
                    nc0, _ = pricer.project_column_to_codebook(col, 0, "rm0", e1_weight=2.0)
                    pricer.words[:, col] = nc0
                pricer.rebuild()
                for col in cols_k:
                    nc1, _ = pricer.project_column_to_codebook(col, 1, "rm1", e1_weight=2.0)
                    pricer.words[:, col] = nc1
                pricer.rebuild()
                step_preserve[cols_k] = 4
                U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
                e2_try, w_try = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=150)
                if e2_try <= 0.0192:
                    pricer.w = w_try
                    pricer.rebuild()
                    upgraded_batches.append(bk)
                    print(f"    + Upgraded batch {bk:2d} to (RM0 b0, RM1 b1): e2={1e3*e2_try:.3f} mHa", flush=True)
                else:
                    pricer.words = saved_words
                    pricer.w = saved_w
                    step_preserve = saved_step
                    pricer.rebuild()
                    # Try JUST RM(0,4) on bit 0 for this batch!
                    for col in cols_k:
                        nc0, _ = pricer.project_column_to_codebook(col, 0, "rm0", e1_weight=2.0)
                        pricer.words[:, col] = nc0
                    U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
                    e2_try0, w_try0 = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=150)
                    if e2_try0 <= 0.0192:
                        pricer.w = w_try0
                        pricer.rebuild()
                        print(f"    + Upgraded batch {bk:2d} to (RM0 b0 only): e2={1e3*e2_try0:.3f} mHa", flush=True)
                    else:
                        pricer.words = saved_words
                        pricer.w = saved_w
                        pricer.rebuild()
            # One final subspace-preserving polish + refit!
            acc2 = pricer.polish_2body_preserve_bits(step_preserve, sweeps=2, rep=2)
            U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
            _, pricer.w = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=200)
            pricer.rebuild()
            print(f"  [post-tiered (acc={acc2})] e2={1e3*pricer.error_2:.3f} mHa", flush=True)
        del tgt64
        torch.cuda.empty_cache()

    # Stage 4: Exact O(C) Jacobi + Joint Constrained FP64 (w, W) lambda_eff minimization!
    U_final = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
    sol_W = gpo.solve_optimal_W_and_onebody(ref, U_final, pricer.w, edges, brot=brot, W_init=pricer.W, outer_rounds=3, w_iters=200)
    w_opt, W_opt, st_opt = optimize_w_lambda_constrained_gpu(
        ref, U_final, sol_W["w"], sol_W["W"], e2_cap=0.01985, gap_floor=3.914898 + 2e-6, iters=300
    )
    # Final O(C) Jacobi polish + exact W polish
    w_opt, W_opt = gpo.jacobi_oc_reduce(w_opt, W_opt, sweeps=10)
    sol_final = gpo.solve_optimal_W_and_onebody(ref, U_final, w_opt, edges, brot=brot, W_init=W_opt, outer_rounds=2, w_iters=200)
    w_opt, W_opt = sol_final["w"], sol_final["W"]

    # Polish 1-body rows while PRESERVING any RM(0,4)/RM(1,4) codes on bit 0 / bit 1!
    words_1b_pol, e1_pol = polish_onebody_constrained(
        sol_final["H1p"], sol_final["ev"], pricer.words[:N], edges, step_preserve, brot=brot, sweeps=4
    )
    if e1_pol > 0.0198:
        # If constrained 1-body exceeded 19.8 mHa, allow unconstrained 1-body (only touches 5 high blocks!)
        print(f"  [note] constrained e1={1e3*e1_pol:.3f} mHa > 19.8; refining 1-body rows freely (low rank impact)", flush=True)
        words_1b_pol = sol_final["words_1b"]
        e1_pol = sol_final["error_1"]

    words_final = np.vstack([words_1b_pol, pricer.words[N:]])

    # Build official submission.npz arrays
    sub_arrays = dict(
        U=U_final.astype(np.float64),
        W=w_opt.astype(np.float64),
        H2_I=(W_opt + w_opt.sum(axis=1)).astype(np.float64),
        H1_I=ref["H1_I"],
        Hsym_lower=ref["Hsym_lower"],
        tree_edges=edges.astype(np.int64),
        angle_words=words_final.astype(np.int64),
    )

    # Stage 5: Shared-Kernel v2 Full-XOR Compilation + Symbolic Certification!
    print("\n=== COMPILING SHARED-KERNEL V2 FULL-XOR .KMB CIRCUITS ===", flush=True)
    comp_sum = skc.compile_shared_kernel_family(
        words_final, brot=brot, J=J, out_dir=out_dir, submission_arrays=sub_arrays, verify_symbolic=True
    )
    print(f"  Compiled {comp_sum['K']} Full-XOR circuits: {comp_sum['ccx_per_pass']} CCX/pass (Q_max={comp_sum['max_qubits']})", flush=True)

    # Stage 6: Run UNMODIFIED official Google dfthcsos/verify.py!
    print("\n=== RUNNING UNMODIFIED OFFICIAL dfthcsos/verify.py ===", flush=True)
    from dfthcsos import verify as official_verify  # noqa: E402
    receipt = official_verify.verify(out_dir)
    (out_dir / "official_verify_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"\n>>> OFFICIAL PASS! Score = {receipt['score']:,.2f} ({3355599588.3155375 / receipt['score']:.3f}x) | "
        f"lam_eff={receipt['lambda_eff']:.4f} | T={receipt['toffoli_count']:.0f} "
        f"(ang/pass={receipt['resources']['angles_toffoli_per_pass']:.0f}) | Q={receipt['num_qubits']} | "
        f"e1={1e3*receipt['metrics']['error_1']:.3f} mHa | e2={1e3*receipt['metrics']['error_2']:.3f} mHa | "
        f"total time={time.time()-t0:.1f}s",
        flush=True,
    )
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--tree", default="hub_8", choices=["log_orig", "hub_8", "hub_16"])
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--J", type=int, default=5)
    ap.add_argument("--qat-stages", type=int, default=6)
    ap.add_argument("--qat-iters", type=int, default=300)
    ap.add_argument("--rm-mode", default="tiered", choices=["none", "rm1", "tiered"])
    ap.add_argument("--range-weight", type=float, default=0.0)
    ap.add_argument("--sparse-weight", type=float, default=0.0)
    args = ap.parse_args()
    run_strike(
        args.ckpt, args.out_dir, tree_name=args.tree, brot=args.brot, J=args.J,
        qat_stages=args.qat_stages, qat_iters=args.qat_iters, rm_mode=args.rm_mode,
        range_weight=args.range_weight, sparse_weight=args.sparse_weight,
    )


if __name__ == "__main__":
    main()
