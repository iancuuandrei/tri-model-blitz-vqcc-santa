# SPDX-License-Identifier: Apache-2.0
"""Upgraded End-to-End Physics-Gauge QAT + 5-Tier RM Coder + O(C)/W-Pareto + Shared-Kernel Full-XOR Strike.

Upgrades over v1:
  - 5-tier batch-aligned RM rate-distortion ladder:
      bit 0: RM(1,4) [2 CCX] -> RM_lin2 [1 CCX] -> RM(0,4) [0 CCX]
      bit 1: dense [6.8 CCX] -> RM(1,4) [2 CCX] -> RM_lin2 [1 CCX] -> RM(0,4) [0 CCX]
      bit 5: range-clamping to [-16, 15] (`bit6==bit5==bit4` -> 0 CCX!) on batches where error fits!
  - Contiguous suffix batch ordering of independent leaf edges so `delta[k] = batch[k] XOR batch[k-1]`
    incurs AT MOST 1 boundary transition across the entire family!
  - Automatic J sweep (`J in [5, 6, 7]` fitting <= 128 qubits) selecting minimum exact `lambda_eff * Q * T`!
  - Full symbolic Full-XOR certification + Official unmodified Google `dfthcsos/verify.py` verification!
"""
from __future__ import annotations

import argparse
import gc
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
from scipy.optimize import linear_sum_assignment
import torch

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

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
import strike_pipeline as sp1  # noqa: E402
import exact_torus_gauge as etg  # noqa: E402

N = 76
P = N * (N + 1) // 2
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_strike_v2(
    ckpt_path: Path,
    out_dir: Path,
    tree_name: str = "hub_8",
    brot: int = 7,
    J_cands: tuple[int, ...] = (5, 6),
    qat_stages: int = 7,
    qat_iters: int = 350,
    range_weight: float = 0.0,
    sparse_weight: float = 0.0,
    e2_rm_budget: float = 0.0193,
) -> dict:
    t0 = time.time()
    ref = gpo.load_ref()
    d = np.load(ckpt_path)
    U0 = d["U"].astype(np.float64)
    w0 = d["w"].astype(np.float64)
    R, B, C = w0.shape
    A = N + R * B
    edges, leaf_cols = sp1.build_tree(ref, tree_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    half = float(1 << (brot - 1))
    mod = 1 << brot

    print(f"=== STRIKE V2: ({R},{B},{C}) A={A} tree={tree_name} brot={brot} J_cands={J_cands} ===", flush=True)

    # Stage 1: Physics-Gauge Givens QAT on GPU (IEEE FP32, exact FP64 snap+refit)
    tgt32 = gpo.GpuFeMoCoTarget(ref, dtype=torch.float32)
    step_div = np.ones(N - 1, dtype=np.float64)
    range_cols = np.array(leaf_cols, dtype=np.int64) if range_weight > 0.0 else None
    e_qat, words_2b, w_qat, _ = gpo.fit_qat_physics_gpu(
        tgt32, U0, w0, edges, brot=brot, step_div=step_div,
        stages=qat_stages, iters_per_stage=qat_iters,
        mu0=1e-4, mu1=2e-1,
        sparse_weight=sparse_weight,
        range_cols=range_cols, range_weight=range_weight,
        label=f"qat_{tree_name}",
    )
    del tgt32
    torch.cuda.empty_cache()

    # Check if raw QAT snapped e2 needs extra discrete single-word polish before RM coding!
    U_q = gpo.decode_np(words_2b * (math.pi / half), edges).reshape(R, B, N)
    sol0 = gpo.solve_optimal_W_and_onebody(ref, U_q, w_qat, edges, brot=brot, outer_rounds=2, w_iters=150)
    w_cur, W_cur = sol0["w"], sol0["W"]
    words_1b = sol0["words_1b"]
    print(f"  [post-QAT] e2={1e3*e_qat:.3f} mHa | e1={1e3*sol0['error_1']:.3f} mHa | lam_eff={sol0['lambda_eff']:.4f}", flush=True)

    # Stage 2: Legal S_76 x S_R x (S_B)^R address-permutation alignment!
    words_1b, words_2b, w_cur, W_cur = rmb.align_rows_within_groups(words_1b, words_2b, w_cur, W_cur, brot=brot)
    words_all = np.vstack([words_1b, words_2b])
    pricer = rmb.FastWordPricer(ref, words_all, w_cur, W_cur, edges, brot=brot)

    # Pre-polish with step=1 (full 7-bit discrete polish) to create maximum slack below 20 mHa!
    tgt64 = gpo.GpuFeMoCoTarget(ref, dtype=torch.float64)
    for sw in range(2):
        acc0 = pricer.polish_2body_preserve_bits(np.ones(N - 1, dtype=np.int64), sweeps=1, rep=2, seed=sw)
        U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
        e2_rf, w_rf = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=200)
        pricer.w = w_rf
        pricer.rebuild()
        print(f"  [pre-RM discrete polish {sw+1} acc={acc0}] e2={1e3*pricer.error_2:.3f} mHa", flush=True)

    # Stage 3: 6-Tier Batch-Aligned RM + Range-Clamping Rate-Distortion Compression!
    # Align contiguous suffix batches to primary J = J_cands[0] (5, 6, or 7)!
    J_align = int(J_cands[0])
    K_align = math.ceil((N - 1) / J_align)
    step_preserve = np.ones(N - 1, dtype=np.int64)

    # Tier 1: Apply RM(1,4) on bit 0 across ALL 75 columns (saves 30 CCX/loader = 450 CCX/pass!)
    saved_w0, saved_words0 = pricer.w.copy(), pricer.words.copy()
    for col in range(N - 1):
        nc, _ = pricer.project_column_to_codebook(col, 0, "rm1", e1_weight=2.0)
        pricer.words[:, col] = nc
    pricer.rebuild()
    U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
    e2_rm1, w_rm1 = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=200)
    pricer.w = w_rm1
    pricer.rebuild()
    if pricer.error_2 <= 0.0197:
        step_preserve[:] = 2
        acc1 = pricer.polish_2body_preserve_bits(step_preserve, sweeps=2, rep=2, seed=10)
        U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
        _, pricer.w = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=200)
        pricer.rebuild()
        print(f"  [Tier 1 RM(1,4) bit0 all 75 + polish(acc={acc1})] e2={1e3*pricer.error_2:.3f} mHa", flush=True)
    else:
        print(f"  [Tier 1 RM(1,4) all 75 too tight: {1e3*pricer.error_2:.3f} mHa -> doing selective suffix batches]", flush=True)
        pricer.words, pricer.w = saved_words0, saved_w0
        pricer.rebuild()

    # Walk suffix batches from tail k = K_align-1 down to 0 cleanly inside e2_rm_budget!
    # Contiguous suffix guarantees AT MOST 1 XOR boundary transition in delta[k] = batch[k] XOR batch[k-1]!
    b0_rm0_done = []
    b1_rm1_done = []
    b1_rm0_done = []
    b5_clamp_done = []
    b4_clamp_done = []

    # Pass A: contiguous suffix for bit 0 -> RM(0,4) (0 CCX!)
    for bk in range(K_align - 1, -1, -1):
        cols_k = list(range(bk * J_align, min(N - 1, (bk + 1) * J_align)))
        sw_bak, ww_bak = pricer.words.copy(), pricer.w.copy()
        for col in cols_k:
            nc, _ = pricer.project_column_to_codebook(col, 0, "rm0", e1_weight=2.0)
            pricer.words[:, col] = nc
        U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
        e2_try, w_try = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=150)
        if e2_try <= e2_rm_budget:
            pricer.w = w_try
            pricer.rebuild()
            step_preserve[cols_k] = np.maximum(step_preserve[cols_k], 2)
            b0_rm0_done.append(bk)
            print(f"    + Suffix batch {bk:2d} bit0 -> RM(0,4): e2={1e3*e2_try:.3f} mHa", flush=True)
        else:
            pricer.words, pricer.w = sw_bak, ww_bak
            pricer.rebuild()
            break

    # Pass B: contiguous suffix for bit 1 -> RM(1,4) (-23..-34 CCX per batch!)
    for bk in range(K_align - 1, -1, -1):
        cols_k = list(range(bk * J_align, min(N - 1, (bk + 1) * J_align)))
        sw_bak, ww_bak = pricer.words.copy(), pricer.w.copy()
        for col in cols_k:
            nc, _ = pricer.project_column_to_codebook(col, 1, "rm1", e1_weight=2.0)
            pricer.words[:, col] = nc
        U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
        e2_try, w_try = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=150)
        if e2_try <= e2_rm_budget:
            pricer.w = w_try
            pricer.rebuild()
            step_preserve[cols_k] = np.maximum(step_preserve[cols_k], 4)
            b1_rm1_done.append(bk)
            print(f"    + Suffix batch {bk:2d} bit1 -> RM(1,4): e2={1e3*e2_try:.3f} mHa", flush=True)
        else:
            pricer.words, pricer.w = sw_bak, ww_bak
            pricer.rebuild()
            break

    # Pass C: contiguous suffix for bit 1 -> RM(0,4) (-10 CCX per batch!)
    for bk in sorted(b1_rm1_done, reverse=True):
        cols_k = list(range(bk * J_align, min(N - 1, (bk + 1) * J_align)))
        sw_bak, ww_bak = pricer.words.copy(), pricer.w.copy()
        for col in cols_k:
            nc, _ = pricer.project_column_to_codebook(col, 1, "rm0", e1_weight=2.0)
            pricer.words[:, col] = nc
        U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
        e2_try, w_try = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=150)
        if e2_try <= e2_rm_budget + 0.0002:
            pricer.w = w_try
            pricer.rebuild()
            b1_rm0_done.append(bk)
            print(f"    + Suffix batch {bk:2d} bit1 -> RM(0,4): e2={1e3*e2_try:.3f} mHa", flush=True)
        else:
            pricer.words, pricer.w = sw_bak, ww_bak
            pricer.rebuild()
            break

    # Pass D: contiguous suffix for bit 5 range-clamping to [-16, 15] (kills bit 5 -> -33 CCX/batch!)
    for bk in range(K_align - 1, -1, -1):
        cols_k = list(range(bk * J_align, min(N - 1, (bk + 1) * J_align)))
        sw_bak, ww_bak = pricer.words.copy(), pricer.w.copy()
        for col in cols_k:
            cur = pricer.words[:, col]
            s_cur = np.where(cur >= half, cur - mod, cur)
            st_c = int(step_preserve[col])
            s_clamped = s_cur.copy()
            while np.any(s_clamped > 15):
                s_clamped = np.where(s_clamped > 15, s_clamped - st_c, s_clamped)
            while np.any(s_clamped < -16):
                s_clamped = np.where(s_clamped < -16, s_clamped + st_c, s_clamped)
            pricer.words[:, col] = s_clamped % mod
        U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
        e2_try, w_try = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=150)
        if e2_try <= e2_rm_budget + 0.0003:
            pricer.w = w_try
            pricer.rebuild()
            b5_clamp_done.append(bk)
            print(f"    + Suffix batch {bk:2d} bit5 CLAMPED [-16,15]: e2={1e3*e2_try:.3f} mHa", flush=True)
        else:
            pricer.words, pricer.w = sw_bak, ww_bak
            pricer.rebuild()
            break

    # Pass E: contiguous suffix for bit 4 double range-clamping to [-8, 7] (kills bit 4 too -> -33 CCX/batch!)
    for bk in sorted(b5_clamp_done, reverse=True):
        cols_k = list(range(bk * J_align, min(N - 1, (bk + 1) * J_align)))
        sw_bak, ww_bak = pricer.words.copy(), pricer.w.copy()
        for col in cols_k:
            cur = pricer.words[:, col]
            s_cur = np.where(cur >= half, cur - mod, cur)
            st_c = int(step_preserve[col])
            s_clamped = s_cur.copy()
            while np.any(s_clamped > 7):
                s_clamped = np.where(s_clamped > 7, s_clamped - st_c, s_clamped)
            while np.any(s_clamped < -8):
                s_clamped = np.where(s_clamped < -8, s_clamped + st_c, s_clamped)
            pricer.words[:, col] = s_clamped % mod
        U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
        e2_try, w_try = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=150)
        if e2_try <= e2_rm_budget + 0.0003:
            pricer.w = w_try
            pricer.rebuild()
            b4_clamp_done.append(bk)
            print(f"    + Suffix batch {bk:2d} bit4 CLAMPED [-8,7]: e2={1e3*e2_try:.3f} mHa", flush=True)
        else:
            pricer.words, pricer.w = sw_bak, ww_bak
            pricer.rebuild()
            break

    # Final subspace-preserving polish + refit!
    acc_f = pricer.polish_2body_preserve_bits(step_preserve, sweeps=2, rep=2, seed=99)
    U_tmp = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
    _, pricer.w = gpo.refit_w_fixed_U_gpu(tgt64, U_tmp, pricer.w, iters=250)
    pricer.rebuild()
    del tgt64
    torch.cuda.empty_cache()
    print(
        f"  [post-RM summary] e2={1e3*pricer.error_2:.3f} mHa | b0_rm0={len(b0_rm0_done)} | "
        f"b1_rm1={len(b1_rm1_done)} | b1_rm0={len(b1_rm0_done)} | b5_clamp={len(b5_clamp_done)} | "
        f"b4_clamp={len(b4_clamp_done)} | acc={acc_f}",
        flush=True,
    )

    # Stage 4: Exact O(C) Jacobi + Joint Constrained FP64 (w, W) lambda_eff minimization!
    U_final = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
    sol_W = gpo.solve_optimal_W_and_onebody(
        ref, U_final, pricer.w, edges, brot=brot, W_init=pricer.W, outer_rounds=3, w_iters=200
    )
    w_opt, W_opt, st_opt = sp1.optimize_w_lambda_constrained_gpu(
        ref, U_final, sol_W["w"], sol_W["W"], e2_cap=0.01990, gap_floor=3.914898 + 1e-6, iters=400
    )
    w_opt, W_opt = gpo.jacobi_oc_reduce(w_opt, W_opt, sweeps=10)
    sol_final = gpo.solve_optimal_W_and_onebody(
        ref, U_final, w_opt, edges, brot=brot, W_init=W_opt, outer_rounds=2, w_iters=200
    )
    w_opt, W_opt = sol_final["w"], sol_final["W"]

    # Re-encode 1-body from final H1p eigenvectors, re-project rows 0..75 onto exact RM/clamp constraints, then polish!
    _, w1_fresh = gpo.encode_and_quantize_signed_gauge(sol_final["V"].T, edges, brot=brot)
    # Match rows 0..75 onto the exact same bit-0/bit-1/bit-5/bit-4 constraints as 2-body!
    pricer.words[:N] = w1_fresh
    pricer.W = W_opt.copy()
    pricer.w = w_opt.copy()
    pricer.rebuild()
    # Re-apply exact RM projections ONLY to blocks touching rows 0..75 (keeping 2-body blocks untouched!)
    for col in range(N - 1):
        bk = col // J_align
        if bk in b0_rm0_done:
            nc, _ = pricer.project_column_to_codebook(col, 0, "rm0", e1_weight=10.0)
            pricer.words[:N, col] = nc[:N]
        elif step_preserve[col] >= 2:
            nc, _ = pricer.project_column_to_codebook(col, 0, "rm1", e1_weight=10.0)
            pricer.words[:N, col] = nc[:N]
        if bk in b1_rm0_done:
            nc, _ = pricer.project_column_to_codebook(col, 1, "rm0", e1_weight=10.0)
            pricer.words[:N, col] = nc[:N]
        elif bk in b1_rm1_done:
            nc, _ = pricer.project_column_to_codebook(col, 1, "rm1", e1_weight=10.0)
            pricer.words[:N, col] = nc[:N]
        if bk in b5_clamp_done:
            cur = pricer.words[:N, col]
            s_cur = np.where(cur >= half, cur - mod, cur)
            st_c = int(step_preserve[col])
            hi_c, lo_c = (7, -8) if bk in b4_clamp_done else (15, -16)
            while np.any(s_cur > hi_c):
                s_cur = np.where(s_cur > hi_c, s_cur - st_c, s_cur)
            while np.any(s_cur < lo_c):
                s_cur = np.where(s_cur < lo_c, s_cur + st_c, s_cur)
            pricer.words[:N, col] = s_cur % mod
    # Note: block 4 (rows 64..79) straddles 1-body (64..75) and 2-body (76..79); re-project full block 4 cleanly!
    for col in range(N - 1):
        bk = col // J_align
        for bp, cb_name in [
            (0, "rm0" if bk in b0_rm0_done else ("rm1" if step_preserve[col] >= 2 else None)),
            (1, "rm0" if bk in b1_rm0_done else ("rm1" if bk in b1_rm1_done else None)),
        ]:
            if cb_name is not None:
                cb = rmb.CODEBOOKS[cb_name]
                b_blk = ((pricer.words[64:80, col] >> bp) & 1).astype(np.uint8)
                # Lock 2-body rows 76..79 (indices 12..15 of block 4), minimize 1-body flips on 0..11!
                w_blk = np.array([1.0] * 12 + [1e6] * 4)
                flips = (cb != b_blk[None, :]).astype(np.float64)
                best_cw = cb[int(np.argmin(flips @ w_blk))]
                pricer.words[64:80, col] = (pricer.words[64:80, col] & ~(1 << bp)) | (best_cw.astype(np.int64) << bp)

    words_1b_pol, e1_pol = sp1.polish_onebody_constrained(
        sol_final["H1p"], sol_final["ev"], pricer.words[:N], edges, step_preserve, brot=brot, sweeps=6
    )
    print(f"  [1-body RM-preserving polish] e1={1e3*e1_pol:.3f} mHa", flush=True)
    words_final = np.vstack([words_1b_pol, pricer.words[N:]])

    # Optional Stage 4.5: Exact 2^{75} low-slice torus-gauge symmetry optimization (0 error!)
    words_tg, tg_info = etg.optimize_low_slice_torus_gauge(words_final, edges, brot=brot, J=int(J_cands[0]), sweeps=1)
    if tg_info["end_rank_sum"] < tg_info["start_rank_sum"]:
        # Double-check exact u u^T invariance to < 1e-12!
        u_a = gpo.decode_np(words_final * (math.pi / half), edges)
        u_b = gpo.decode_np(words_tg * (math.pi / half), edges)
        inv_err = float(np.max(np.minimum(np.max(np.abs(u_a - u_b), axis=1), np.max(np.abs(u_a + u_b), axis=1))))
        assert inv_err < 1e-11, f"Torus gauge invariance failed: {inv_err}"
        print(
            f"  [2^75 torus-gauge] rank_sum {tg_info['start_rank_sum']} -> {tg_info['end_rank_sum']} "
            f"(accepted={tg_info['accepted']}, inv_err={inv_err:.1e})",
            flush=True,
        )
        words_final = words_tg

    sub_arrays = dict(
        U=U_final.astype(np.float64),
        W=w_opt.astype(np.float64),
        H2_I=(W_opt + w_opt.sum(axis=1)).astype(np.float64),
        H1_I=ref["H1_I"],
        Hsym_lower=ref["Hsym_lower"],
        tree_edges=edges.astype(np.int64),
        angle_words=words_final.astype(np.int64),
    )

    # Stage 5: Sweep J_cands and compile Shared-Kernel v3 Full-XOR .kmb circuits!
    from dfthcsos import verify as official_verify  # noqa: E402
    refit_tool_dir = PROJECT.parent / "00-alphaevolve-arena/research/sota_repos/manwithacat-tools/tools/dfthc-refit"

    best_receipt = None
    best_J = None
    for J in J_cands:
        n_sel = (A - 1).bit_length()
        H_used = math.ceil(A / 16)
        basis_q = 11 + sum(1 for m in range(1, H_used) if (m & (m - 1)) != 0)
        if n_sel + J * brot + basis_q > 128:
            print(f"  [skip J={J}] exceeds 128 qubits ({n_sel + J*brot + basis_q})", flush=True)
            continue
        j_dir = out_dir / f"J{J}"
        print(f"\n=== COMPILING J={J} SHARED-KERNEL V3 FULL-XOR .KMB CIRCUITS ===", flush=True)
        comp_sum = skc.compile_shared_kernel_family(
            words_final, brot=brot, J=J, out_dir=j_dir, submission_arrays=sub_arrays, verify_symbolic=True
        )
        print(f"  [J={J}] Compiled {comp_sum['K']} Full-XOR circuits: {comp_sum['ccx_per_pass']} CCX/pass (Q_max={comp_sum['max_qubits']})", flush=True)
        print(f"=== RUNNING UNMODIFIED OFFICIAL dfthcsos/verify.py ON J={J} ===", flush=True)
        receipt = official_verify.verify(j_dir)
        (j_dir / "official_verify_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(
            f"\n>>> OFFICIAL PASS [J={J}]! Score = {receipt['score']:,.2f} ({3355599588.3155375 / receipt['score']:.3f}x) | "
            f"lam_eff={receipt['lambda_eff']:.4f} | T={receipt['toffoli_count']:.0f} "
            f"(ang/pass={receipt['resources']['angles_toffoli_per_pass']:.0f}) | Q={receipt['num_qubits']} | "
            f"e1={1e3*receipt['metrics']['error_1']:.3f} mHa | e2={1e3*receipt['metrics']['error_2']:.3f} mHa",
            flush=True,
        )
        # Stage 6: Optional Apache-2.0 exact KKT fixed-word (w, W) refit (leaves .kmb circuits 100% untouched!)
        if refit_tool_dir.exists():
            try:
                sys.path.insert(0, str(refit_tool_dir))
                import dfthc_refit as dref  # noqa: E402
                refit_out = out_dir / f"J{J}_kkt_refit"
                print(f"=== RUNNING APACHE-2.0 FIXED-WORD KKT REFIT ON J={J} ===", flush=True)
                dref.run(
                    j_dir, refit_out,
                    verifier_dir=VERIFIERS,
                    kickmix_dir=KICKMIX_FAST if KICKMIX_FAST.exists() else (PROJECT / "data/official/kickmix"),
                    max_evals=250, rounds=3,
                )
                r_kkt = official_verify.verify(refit_out / "dfthcsos")
                (refit_out / "dfthcsos/official_verify_receipt.json").write_text(json.dumps(r_kkt, indent=2) + "\n")
                print(
                    f"\n>>> OFFICIAL PASS [J={J} + KKT REFIT]! Score = {r_kkt['score']:,.2f} "
                    f"({3355599588.3155375 / r_kkt['score']:.3f}x) | lam_eff={r_kkt['lambda_eff']:.4f} | "
                    f"T={r_kkt['toffoli_count']:.0f} | Q={r_kkt['num_qubits']} | "
                    f"e1={1e3*r_kkt['metrics']['error_1']:.3f} mHa | e2={1e3*r_kkt['metrics']['error_2']:.3f} mHa",
                    flush=True,
                )
                if r_kkt["score"] < receipt["score"]:
                    receipt = r_kkt
            except Exception as exc:
                print(f"  [note] KKT refit skipped/error: {exc}", flush=True)
        if best_receipt is None or receipt["score"] < best_receipt["score"]:
            best_receipt = receipt
            best_J = J

    assert best_receipt is not None
    (out_dir / "best_receipt.json").write_text(json.dumps({"best_J": best_J, **best_receipt}, indent=2) + "\n")
    print(f"\n=== STRIKE V2 COMPLETE in {time.time()-t0:.1f}s | BEST J={best_J} Score={best_receipt['score']:,.2f} ===", flush=True)
    return best_receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--tree", default="hub_8_tail", choices=["log_orig", "hub_8", "hub_8_tail", "hub_16"])
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--J", nargs="+", type=int, default=[5])
    ap.add_argument("--qat-stages", type=int, default=7)
    ap.add_argument("--qat-iters", type=int, default=1200)
    ap.add_argument("--range-weight", type=float, default=0.0)
    ap.add_argument("--sparse-weight", type=float, default=0.0)
    ap.add_argument("--e2-budget", type=float, default=0.0193)
    args = ap.parse_args()
    run_strike_v2(
        args.ckpt, args.out_dir, tree_name=args.tree, brot=args.brot, J_cands=tuple(args.J),
        qat_stages=args.qat_stages, qat_iters=args.qat_iters,
        range_weight=args.range_weight, sparse_weight=args.sparse_weight,
        e2_rm_budget=args.e2_budget,
    )


if __name__ == "__main__":
    main()
