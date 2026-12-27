# SPDX-License-Identifier: Apache-2.0
"""GPU-Recovered Discrete-Start Physics-Gauge Full-XOR Strike Engine (100% Apache-2.0).

Takes ANY exact 7-bit discrete checkpoint (`words_2b`, `w`, `edges`, `brot=7`) and runs:
  1. Exact legal S_76 x S_R x (S_B)^R cross-row gauge alignment.
  2. GPU-accelerated multi-tier batch-aligned compression with instant subspace-preserving
     discrete slack recovery (GradGlobalDisc + GradRowPol) after EVERY tier:
       - Tier 1: bit 0 -> RM(0,4) [0 CCX] (all 75 cols if fits, else RM(1,4) + suffix RM(0,4))
       - Tier 2: bit 5 range-clamping [-16, 15] (`bit6==bit5==bit4`, -32.5 CCX/batch!)
       - Tier 3: bit 1 -> RM(0,4) / RM(1,4) on suffix batches (-22..-32.5 CCX/batch!)
       - Tier 4: bit 4 double-clamping [-8, 7] on tail batches (-32.5 CCX/batch!)
  3. Exact O(C) Jacobi + joint constrained FP64 (w, W) lambda_eff optimization + RM/clamp-preserving
     1-body polish (strictly locking 2-body rows 76..79 in straddling block 4).
  4. Shared-Kernel v3 Full-XOR `.kmb` compilation + formal symbolic arbitrary-|z> certification.
  5. Verification on Google's UNMODIFIED official `dfthcsos/verify.py` + Apache-2.0 fixed-word
     KKT `dfthc_refit` + re-verification on Google's UNMODIFIED official `dfthcsos/verify.py`.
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

import fast_gpu_discrete as fgd  # noqa: E402
import gpu_physics_optimizer as gpo  # noqa: E402
import rm_block_coder as rmb  # noqa: E402
import shared_kernel_compiler as skc  # noqa: E402
import strike_pipeline as sp1  # noqa: E402

N = 76
P = N * (N + 1) // 2
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _clamp_preserving_step(words_col: np.ndarray, lo: int, hi: int, step: int, brot: int) -> np.ndarray:
    half = 1 << (brot - 1)
    mod = 1 << brot
    s = np.where(words_col >= half, words_col - mod, words_col).copy()
    while np.any(s > hi):
        s = np.where(s > hi, s - step, s)
    while np.any(s < lo):
        s = np.where(s < lo, s + step, s)
    return (s % mod).astype(np.int64)


def run_discrete_strike(
    ckpt_path: Path,
    out_dir: Path,
    J: int = 5,
    e2_budget: float = 0.0193,
    recover_global_steps: int = 120,
    recover_row_rounds: int = 2,
    skip_rm: bool = False,
) -> dict:
    t0 = time.time()
    ref = gpo.load_ref()
    d = np.load(ckpt_path)
    words_2b = d["words_2b"].astype(np.int64)
    w_cur = d["w"].astype(np.float64)
    edges = d["edges"].astype(np.int64)
    brot = int(d["brot"]) if "brot" in d else 7
    R, B, C = w_cur.shape
    A = N + R * B
    half = float(1 << (brot - 1))
    mod = 1 << brot
    q_max = 1 << (brot - 2)
    K_align = math.ceil((N - 1) / J)
    out_dir.mkdir(parents=True, exist_ok=True)

    tgt64 = gpo.GpuFeMoCoTarget(ref, dtype=torch.float64)

    U_q0 = gpo.decode_np(words_2b * (math.pi / half), edges).reshape(R, B, N)
    sol0 = gpo.solve_optimal_W_and_onebody(ref, U_q0, w_cur, edges, brot=brot, outer_rounds=2, w_iters=160)
    w_cur, W_cur, words_1b = sol0["w"], sol0["W"], sol0["words_1b"]
    print(
        f"=== DISCRETE STRIKE ({R},{B},{C}) A={A} brot={brot} J={J} | "
        f"START e2={1e3*sol0['error_2']:.3f} mHa | e1={1e3*sol0['error_1']:.3f} mHa | "
        f"lam_eff={sol0['lambda_eff']:.4f} ===",
        flush=True,
    )

    # Stage 1: Exact legal S_76 x S_R x (S_B)^R alignment!
    words_1b, words_2b, w_cur, W_cur = rmb.align_rows_within_groups(words_1b, words_2b, w_cur, W_cur, brot=brot)
    words_all = np.vstack([words_1b, words_2b])
    pricer = rmb.FastWordPricer(ref, words_all, w_cur, W_cur, edges, brot=brot)

    step_preserve = np.ones(N - 1, dtype=np.int64)
    lo_lim = np.full(N - 1, -q_max, dtype=np.int64)
    hi_lim = np.full(N - 1, q_max - 1, dtype=np.int64)

    b0_rm0_done: list[int] = []
    b0_rm1_done: list[int] = []
    b1_rm0_done: list[int] = []
    b1_rm1_done: list[int] = []
    b5_clamp_done: list[int] = []
    b4_clamp_done: list[int] = []

    pol = fgd.FastFactoredGpuPolisher(tgt64, edges, pricer.words[N:], pricer.w, brot=brot)

    def gpu_recover(words_2b_try: np.ndarray, w_try: np.ndarray, st: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                    g_steps: int, r_rounds: int, budget: float) -> tuple[np.ndarray, np.ndarray, float]:
        # First fast w-refit!
        U_t = gpo.decode_np(words_2b_try * (math.pi / half), edges).reshape(R, B, N)
        e2_w, w_r = gpo.refit_w_fixed_U_gpu(tgt64, U_t, w_try, iters=120)
        if e2_w <= budget - 0.0004:
            return words_2b_try, w_r, e2_w
        if e2_w > budget + 0.015 or r_rounds <= 0:
            return words_2b_try, w_r, e2_w
        pol.words_2b = words_2b_try.copy()
        pol.w = w_r.copy()
        pol.rebuild()
        for rr in range(r_rounds):
            pol.sweep(step_size=st, lo_lim=lo, hi_lim=hi, rep=1, batch_ks=(1, 2, 4), seed=rr)
            U_p = gpo.decode_np(pol.words_2b * (math.pi / half), edges).reshape(R, B, N)
            e2_p, w_p = gpo.refit_w_fixed_U_gpu(tgt64, U_p, pol.w, iters=100)
            pol.w = w_p
            pol.rebuild()
            if e2_p <= budget - 0.0003:
                return pol.words_2b.copy(), pol.w.copy(), e2_p
        return pol.words_2b.copy(), pol.w.copy(), pol.error_2

    if not skip_rm:
        # ---- TIER 1: bit 0 -> RM(0,4) all 75 cols (0 CCX!), fallback RM(1,4) all 75 + suffix RM(0,4) ----
        bak_words, bak_w = pricer.words.copy(), pricer.w.copy()
        for col in range(N - 1):
            nc, _ = pricer.project_column_to_codebook(col, 0, "rm0", e1_weight=2.0)
            pricer.words[:, col] = nc
        st_try = np.full(N - 1, 2, dtype=np.int64)
        w2_r, w_r, e2_r = gpu_recover(pricer.words[N:], pricer.w, st_try, lo_lim, hi_lim,
                                      recover_global_steps * 2, recover_row_rounds + 1, e2_budget)
        if e2_r <= e2_budget:
            pricer.words[N:] = w2_r
            pricer.w = w_r
            pricer.rebuild()
            step_preserve[:] = 2
            b0_rm0_done = list(range(K_align))
            print(f"  [Tier 1 ALL 75 bit0 -> RM(0,4)!] e2={1e3*pricer.error_2:.3f} mHa", flush=True)
        else:
            print(f"  [Tier 1 ALL bit0->RM0 was {1e3*e2_r:.3f} mHa -> trying ALL bit0->RM(1,4) + suffix RM(0,4)]", flush=True)
            pricer.words, pricer.w = bak_words.copy(), bak_w.copy()
            pricer.rebuild()
            for col in range(N - 1):
                nc, _ = pricer.project_column_to_codebook(col, 0, "rm1", e1_weight=2.0)
                pricer.words[:, col] = nc
            w2_r, w_r, e2_r = gpu_recover(pricer.words[N:], pricer.w, st_try, lo_lim, hi_lim,
                                          recover_global_steps * 2, recover_row_rounds + 1, e2_budget + 0.0002)
            if e2_r <= e2_budget + 0.0002:
                pricer.words[N:] = w2_r
                pricer.w = w_r
                pricer.rebuild()
                step_preserve[:] = 2
                b0_rm1_done = list(range(K_align))
                print(f"  [Tier 1 ALL 75 bit0 -> RM(1,4)!] e2={1e3*pricer.error_2:.3f} mHa", flush=True)
            else:
                pricer.words, pricer.w = bak_words.copy(), bak_w.copy()
                pricer.rebuild()
                # Walk suffix batches for bit0 -> RM(1,4)
                for bk in range(K_align - 1, -1, -1):
                    cols_k = list(range(bk * J, min(N - 1, (bk + 1) * J)))
                    bw, bww = pricer.words.copy(), pricer.w.copy()
                    for col in cols_k:
                        nc, _ = pricer.project_column_to_codebook(col, 0, "rm1", e1_weight=2.0)
                        pricer.words[:, col] = nc
                    st_t = step_preserve.copy(); st_t[cols_k] = np.maximum(st_t[cols_k], 2)
                    w2_r, w_r, e2_r = gpu_recover(pricer.words[N:], pricer.w, st_t, lo_lim, hi_lim,
                                                  recover_global_steps, recover_row_rounds, e2_budget)
                    if e2_r <= e2_budget:
                        pricer.words[N:] = w2_r; pricer.w = w_r; pricer.rebuild()
                        step_preserve = st_t
                        b0_rm1_done.append(bk)
                        print(f"    + batch {bk:2d} bit0 -> RM(1,4): e2={1e3*e2_r:.3f} mHa", flush=True)
                    else:
                        pricer.words, pricer.w = bw, bww; pricer.rebuild()
                        break

            # Upgrade suffix batches bit0 -> RM(0,4)
            for bk in sorted(b0_rm1_done, reverse=True):
                cols_k = list(range(bk * J, min(N - 1, (bk + 1) * J)))
                bw, bww = pricer.words.copy(), pricer.w.copy()
                for col in cols_k:
                    nc, _ = pricer.project_column_to_codebook(col, 0, "rm0", e1_weight=2.0)
                    pricer.words[:, col] = nc
                w2_r, w_r, e2_r = gpu_recover(pricer.words[N:], pricer.w, step_preserve, lo_lim, hi_lim,
                                              recover_global_steps, recover_row_rounds, e2_budget)
                if e2_r <= e2_budget:
                    pricer.words[N:] = w2_r; pricer.w = w_r; pricer.rebuild()
                    b0_rm0_done.append(bk)
                    print(f"    + batch {bk:2d} bit0 -> RM(0,4): e2={1e3*e2_r:.3f} mHa", flush=True)
                else:
                    pricer.words, pricer.w = bw, bww; pricer.rebuild()
                    break

        # ---- TIER 2: bit 5 range-clamping [-16, 15] on contiguous suffix (-32.5 CCX/batch!) ----
        for bk in range(K_align - 1, -1, -1):
            cols_k = list(range(bk * J, min(N - 1, (bk + 1) * J)))
            bw, bww = pricer.words.copy(), pricer.w.copy()
            lo_t, hi_t = lo_lim.copy(), hi_lim.copy()
            for col in cols_k:
                pricer.words[:, col] = _clamp_preserving_step(pricer.words[:, col], -16, 15, int(step_preserve[col]), brot)
                lo_t[col] = max(lo_t[col], -16)
                hi_t[col] = min(hi_t[col], 15)
            w2_r, w_r, e2_r = gpu_recover(pricer.words[N:], pricer.w, step_preserve, lo_t, hi_t,
                                          recover_global_steps, recover_row_rounds, e2_budget + 0.0001)
            if e2_r <= e2_budget + 0.0001:
                pricer.words[N:] = w2_r; pricer.w = w_r; pricer.rebuild()
                lo_lim, hi_lim = lo_t, hi_t
                b5_clamp_done.append(bk)
                print(f"    + batch {bk:2d} bit5 CLAMPED [-16,15]: e2={1e3*e2_r:.3f} mHa", flush=True)
            else:
                pricer.words, pricer.w = bw, bww; pricer.rebuild()
                break

        # ---- TIER 3: bit 1 -> RM(0,4) or RM(1,4) on contiguous suffix (-22..-32.5 CCX/batch!) ----
        for bk in range(K_align - 1, -1, -1):
            cols_k = list(range(bk * J, min(N - 1, (bk + 1) * J)))
            bw, bww = pricer.words.copy(), pricer.w.copy()
            st_t = step_preserve.copy(); st_t[cols_k] = np.maximum(st_t[cols_k], 4)
            # First try RM(0,4) directly!
            for col in cols_k:
                nc, _ = pricer.project_column_to_codebook(col, 1, "rm0", e1_weight=2.0)
                pricer.words[:, col] = nc
            w2_r, w_r, e2_r = gpu_recover(pricer.words[N:], pricer.w, st_t, lo_lim, hi_lim,
                                          recover_global_steps, recover_row_rounds, e2_budget + 0.0002)
            if e2_r <= e2_budget + 0.0002:
                pricer.words[N:] = w2_r; pricer.w = w_r; pricer.rebuild()
                step_preserve = st_t
                b1_rm0_done.append(bk)
                print(f"    + batch {bk:2d} bit1 -> RM(0,4): e2={1e3*e2_r:.3f} mHa", flush=True)
                continue
            # Fallback to RM(1,4)!
            pricer.words, pricer.w = bw.copy(), bww.copy(); pricer.rebuild()
            for col in cols_k:
                nc, _ = pricer.project_column_to_codebook(col, 1, "rm1", e1_weight=2.0)
                pricer.words[:, col] = nc
            w2_r, w_r, e2_r = gpu_recover(pricer.words[N:], pricer.w, st_t, lo_lim, hi_lim,
                                          recover_global_steps, recover_row_rounds, e2_budget + 0.0002)
            if e2_r <= e2_budget + 0.0002:
                pricer.words[N:] = w2_r; pricer.w = w_r; pricer.rebuild()
                step_preserve = st_t
                b1_rm1_done.append(bk)
                print(f"    + batch {bk:2d} bit1 -> RM(1,4): e2={1e3*e2_r:.3f} mHa", flush=True)
            else:
                pricer.words, pricer.w = bw, bww; pricer.rebuild()
                break

        # ---- TIER 4: bit 4 double-clamping [-8, 7] on tail batches inside b5_clamp_done! ----
        for bk in sorted(b5_clamp_done, reverse=True):
            cols_k = list(range(bk * J, min(N - 1, (bk + 1) * J)))
            bw, bww = pricer.words.copy(), pricer.w.copy()
            lo_t, hi_t = lo_lim.copy(), hi_lim.copy()
            for col in cols_k:
                pricer.words[:, col] = _clamp_preserving_step(pricer.words[:, col], -8, 7, int(step_preserve[col]), brot)
                lo_t[col] = max(lo_t[col], -8)
                hi_t[col] = min(hi_t[col], 7)
            w2_r, w_r, e2_r = gpu_recover(pricer.words[N:], pricer.w, step_preserve, lo_t, hi_t,
                                          recover_global_steps, recover_row_rounds, e2_budget + 0.0002)
            if e2_r <= e2_budget + 0.0002:
                pricer.words[N:] = w2_r; pricer.w = w_r; pricer.rebuild()
                lo_lim, hi_lim = lo_t, hi_t
                b4_clamp_done.append(bk)
                print(f"    + batch {bk:2d} bit4 CLAMPED [-8,7]: e2={1e3*e2_r:.3f} mHa", flush=True)
            else:
                pricer.words, pricer.w = bw, bww; pricer.rebuild()
                break

        # Final subspace-preserving GPU polish to maximize slack for lambda_eff minimization!
        pol.words_2b = pricer.words[N:].copy()
        pol.w = pricer.w.copy()
        pol.rebuild()
        for rr in range(3):
            nc, nf = pol.sweep(step_size=step_preserve, lo_lim=lo_lim, hi_lim=hi_lim, rep=2, batch_ks=(1, 2, 4), seed=50 + rr)
            U_p = gpo.decode_np(pol.words_2b * (math.pi / half), edges).reshape(R, B, N)
            e2_p, w_p = gpo.refit_w_fixed_U_gpu(tgt64, U_p, pol.w, iters=140)
            pol.w = w_p
            pol.rebuild()
            print(f"  [final subspace polish {rr+1}/3] com={nc} flips={nf} e2={1e3*pol.error_2:.3f} mHa", flush=True)
            if nc < 10:
                break
        pricer.words[N:] = pol.words_2b.copy()
        pricer.w = pol.w.copy()
        pricer.rebuild()

    del pol, tgt64
    torch.cuda.empty_cache()
    print(
        f"  [post-compression] e2={1e3*pricer.error_2:.3f} mHa | b0_rm0={len(b0_rm0_done)} | "
        f"b0_rm1={len(b0_rm1_done)} | b5_clamp={len(b5_clamp_done)} | b1_rm0={len(b1_rm0_done)} | "
        f"b1_rm1={len(b1_rm1_done)} | b4_clamp={len(b4_clamp_done)}",
        flush=True,
    )

    # Stage 3: Exact O(C) Jacobi + Joint Constrained FP64 (w, W) lambda_eff optimization!
    U_final = gpo.decode_np(pricer.words[N:] * (math.pi / half), edges).reshape(R, B, N)
    sol_W = gpo.solve_optimal_W_and_onebody(
        ref, U_final, pricer.w, edges, brot=brot, W_init=pricer.W, outer_rounds=3, w_iters=200
    )
    w_opt, W_opt, _ = sp1.optimize_w_lambda_constrained_gpu(
        ref, U_final, sol_W["w"], sol_W["W"], e2_cap=0.01992, gap_floor=3.914898 + 1e-6, iters=450
    )
    w_opt, W_opt = gpo.jacobi_oc_reduce(w_opt, W_opt, sweeps=10)
    sol_final = gpo.solve_optimal_W_and_onebody(
        ref, U_final, w_opt, edges, brot=brot, W_init=W_opt, outer_rounds=2, w_iters=200
    )
    w_opt, W_opt = sol_final["w"], sol_final["W"]

    # Re-encode 1-body rows 0..75 strictly matching all RM + clamping constraints (locking 2-body rows 76..79!)
    _, w1_fresh = gpo.encode_and_quantize_signed_gauge(sol_final["V"].T, edges, brot=brot)
    pricer.words[:N] = w1_fresh
    pricer.W = W_opt.copy()
    pricer.w = w_opt.copy()
    pricer.rebuild()

    for col in range(N - 1):
        bk = col // J
        if bk in b0_rm0_done:
            nc, _ = pricer.project_column_to_codebook(col, 0, "rm0", e1_weight=10.0)
            pricer.words[:N, col] = nc[:N]
        elif bk in b0_rm1_done:
            nc, _ = pricer.project_column_to_codebook(col, 0, "rm1", e1_weight=10.0)
            pricer.words[:N, col] = nc[:N]
        if bk in b1_rm0_done:
            nc, _ = pricer.project_column_to_codebook(col, 1, "rm0", e1_weight=10.0)
            pricer.words[:N, col] = nc[:N]
        elif bk in b1_rm1_done:
            nc, _ = pricer.project_column_to_codebook(col, 1, "rm1", e1_weight=10.0)
            pricer.words[:N, col] = nc[:N]
        if bk in b5_clamp_done:
            hi_c, lo_c = (7, -8) if bk in b4_clamp_done else (15, -16)
            pricer.words[:N, col] = _clamp_preserving_step(pricer.words[:N, col], lo_c, hi_c, int(step_preserve[col]), brot)
        # Lock 2-body rows 76..79 inside straddling block 4 (rows 64..79)!
        for bp, cb_name in [
            (0, "rm0" if bk in b0_rm0_done else ("rm1" if bk in b0_rm1_done else None)),
            (1, "rm0" if bk in b1_rm0_done else ("rm1" if bk in b1_rm1_done else None)),
        ]:
            if cb_name is not None:
                cb = rmb.CODEBOOKS[cb_name]
                b_blk = ((pricer.words[64:80, col] >> bp) & 1).astype(np.uint8)
                w_blk = np.array([1.0] * 12 + [1e6] * 4)
                flips = (cb != b_blk[None, :]).astype(np.float64)
                best_cw = cb[int(np.argmin(flips @ w_blk))]
                pricer.words[64:80, col] = (pricer.words[64:80, col] & ~(1 << bp)) | (best_cw.astype(np.int64) << bp)

    # Polish 1-body rows 0..75 strictly preserving step_preserve AND lo_lim/hi_lim!
    words_1b_pol = pricer.words[:N].copy()
    # Clamp-aware constrained 1-body polish
    e1_pol = 1e9
    H1p, ev1 = sol_final["H1p"], sol_final["ev"]
    from scipy.optimize import linear_sum_assignment
    u1 = gpo.decode_np(words_1b_pol * (math.pi / half), edges)
    ov = np.abs(u1 @ sol_final["V"])
    qi, ii = linear_sum_assignment(-ov)
    matched_ev = np.empty(N, dtype=np.float64)
    matched_ev[qi] = ev1[ii]
    R1 = np.einsum("j,jp,jq->pq", matched_ev, u1, u1) - H1p
    F1 = float(np.sum(R1 * R1))
    j_idx = np.arange(N - 1)
    for sw in range(8):
        acc1 = 0
        for row in range(N):
            lam_j = float(matched_ev[row])
            cur = words_1b_pol[row]
            s_cur = np.where(cur >= half, cur - mod, cur)
            sp_c = s_cur + step_preserve
            sm_c = s_cur - step_preserve
            ok_p = (sp_c >= lo_lim) & (sp_c <= hi_lim)
            ok_m = (sm_c >= lo_lim) & (sm_c <= hi_lim)
            cand = np.repeat(cur[None, :], 2 * (N - 1), axis=0)
            cand[j_idx, j_idx] = np.where(ok_p, sp_c % mod, cur)
            cand[N - 1 + j_idx, j_idx] = np.where(ok_m, sm_c % mod, cur)
            uc = gpo.decode_np(cand * (math.pi / half), edges)
            dot = uc @ u1[row]
            ip_old = float(u1[row] @ R1 @ u1[row])
            ip_new = np.einsum("kp,pq,kq->k", uc, R1, uc)
            dF = 2.0 * lam_j * (ip_new - ip_old) + (lam_j * lam_j) * (2.0 - 2.0 * dot * dot)
            dF[np.concatenate([~ok_p, ~ok_m])] = 0.0
            kb = int(np.argmin(dF))
            if dF[kb] < -1e-12:
                R1 += lam_j * (np.outer(uc[kb], uc[kb]) - np.outer(u1[row], u1[row]))
                u1[row] = uc[kb]
                words_1b_pol[row] = cand[kb]
                F1 = max(0.0, F1 + float(dF[kb]))
                acc1 += 1
        if acc1 == 0:
            break
    e1_pol = math.sqrt(max(0.0, F1))
    print(f"  [1-body RM+clamp-preserving polish] e1={1e3*e1_pol:.3f} mHa", flush=True)
    words_final = np.vstack([words_1b_pol, pricer.words[N:]])

    sub_arrays = dict(
        U=U_final.astype(np.float64),
        W=w_opt.astype(np.float64),
        H2_I=(W_opt + w_opt.sum(axis=1)).astype(np.float64),
        H1_I=ref["H1_I"],
        Hsym_lower=ref["Hsym_lower"],
        tree_edges=edges.astype(np.int64),
        angle_words=words_final.astype(np.int64),
    )

    # Stage 4: Compile Shared-Kernel v3 Full-XOR .kmb circuits + Symbolic Certification!
    from dfthcsos import verify as official_verify  # noqa: E402
    j_dir = out_dir / f"J{J}"
    print(f"\n=== COMPILING J={J} SHARED-KERNEL V3 FULL-XOR .KMB CIRCUITS ===", flush=True)
    comp_sum = skc.compile_shared_kernel_family(
        words_final, brot=brot, J=J, out_dir=j_dir, submission_arrays=sub_arrays, verify_symbolic=True
    )
    print(
        f"  [J={J}] Compiled {comp_sum['K']} Full-XOR circuits: {comp_sum['ccx_per_pass']} CCX/pass (Q_max={comp_sum['max_qubits']})",
        flush=True,
    )

    # Stage 5: Run UNMODIFIED Official dfthcsos/verify.py!
    print(f"=== RUNNING UNMODIFIED OFFICIAL dfthcsos/verify.py ON {j_dir.name} ===", flush=True)
    receipt = official_verify.verify(j_dir)
    (j_dir / "official_verify_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"\n>>> OFFICIAL VERIFY [{j_dir.name}]: status={receipt['status']} | "
        f"Score={receipt['score']:,.2f} ({3355599588.3155375 / receipt['score']:.3f}x) | "
        f"lam_eff={receipt['lambda_eff']:.4f} | T={receipt['toffoli_count']:.0f} "
        f"(ang/pass={receipt['resources']['angles_toffoli_per_pass']:.0f}) | Q={receipt['num_qubits']} | "
        f"e1={1e3*receipt['metrics']['error_1']:.3f} mHa | e2={1e3*receipt['metrics']['error_2']:.3f} mHa",
        flush=True,
    )

    # Stage 6: Apache-2.0 Fixed-Word Exact KKT Refit + Re-Verify on UNMODIFIED Official Verifier!
    refit_tool_dir = PROJECT.parent / "00-alphaevolve-arena/research/sota_repos/manwithacat-tools/tools/dfthc-refit"
    best_receipt = receipt
    if refit_tool_dir.exists():
        try:
            sys.path.insert(0, str(refit_tool_dir))
            import dfthc_refit as dref  # noqa: E402
            refit_out = out_dir / f"J{J}_kkt_refit"
            print(f"=== RUNNING APACHE-2.0 FIXED-WORD KKT REFIT ON {j_dir.name} ===", flush=True)
            dref.run(
                j_dir, refit_out,
                verifier_dir=VERIFIERS,
                kickmix_dir=KICKMIX_FAST if KICKMIX_FAST.exists() else (PROJECT / "data/official/kickmix"),
                max_evals=300, rounds=3,
            )
            r_kkt = official_verify.verify(refit_out / "dfthcsos")
            (refit_out / "dfthcsos/official_verify_receipt.json").write_text(json.dumps(r_kkt, indent=2) + "\n")
            print(
                f"\n>>> OFFICIAL VERIFY [KKT REFIT]: status={r_kkt['status']} | "
                f"Score={r_kkt['score']:,.2f} ({3355599588.3155375 / r_kkt['score']:.3f}x) | "
                f"lam_eff={r_kkt['lambda_eff']:.4f} | T={r_kkt['toffoli_count']:.0f} | Q={r_kkt['num_qubits']} | "
                f"e1={1e3*r_kkt['metrics']['error_1']:.3f} mHa | e2={1e3*r_kkt['metrics']['error_2']:.3f} mHa",
                flush=True,
            )
            if r_kkt["score"] < best_receipt["score"]:
                best_receipt = r_kkt
        except Exception as exc:
            print(f"  [note] KKT refit error: {exc}", flush=True)

    (out_dir / "best_receipt.json").write_text(json.dumps(best_receipt, indent=2) + "\n")
    print(f"\n=== DISCRETE STRIKE COMPLETE in {time.time()-t0:.1f}s | BEST Score={best_receipt['score']:,.2f} ===", flush=True)
    return best_receipt


def run_planted_strike(
    ckpt_path: Path,
    out_dir: Path,
    J: int = 5,
    polish_2b_rounds: int = 0,
) -> dict:
    """End-to-end Full-XOR Strike from a Staged-Rounded Planted-Separable-Relation 7-Bit Checkpoint!

    Strictly preserves ALL planted separable XOR-delta relations (res_2b/mod_2b, res_ob/mod_ob)
    and range bounds (lo_col/hi_col), optimizes 1-body rows 0..75 via:
      1. Exact S_76 Hungarian eigenvector-to-row assignment minimizing residue-constrained error,
      2. Residue- & clamp-preserving exact rank-1 greedy polish (steps +- mod_ob[row, col]),
    compiles Shared-Kernel v3 Full-XOR .kmb circuits + symbolic arbitrary-|z> certification,
    verifies on Google's UNMODIFIED official dfthcsos/verify.py, runs Apache-2.0 fixed-word
    KKT dfthc_refit, and re-verifies on Google's UNMODIFIED official dfthcsos/verify.py!
    """
    from scipy.optimize import linear_sum_assignment

    t0 = time.time()
    ref = gpo.load_ref()
    d = np.load(ckpt_path)
    words_2b = d["words_2b"].astype(np.int64)
    w_cur = d["w"].astype(np.float64)
    edges = d["edges"].astype(np.int64)
    brot = int(d["brot"]) if "brot" in d else 7
    res_ob = d["res_ob"].astype(np.int64) if "res_ob" in d else np.full((N, N - 1), -1, dtype=np.int64)
    mod_ob = d["mod_ob"].astype(np.int64) if "mod_ob" in d else np.ones((N, N - 1), dtype=np.int64)
    res_2b = d["res_2b"].astype(np.int64) if "res_2b" in d else None
    mod_2b = d["mod_2b"].astype(np.int64) if "mod_2b" in d else np.ones_like(words_2b)
    q_max = 1 << (brot - 2)
    lo_col = d["lo_col"].astype(np.int64) if "lo_col" in d else np.full(N - 1, -q_max, dtype=np.int64)
    hi_col = d["hi_col"].astype(np.int64) if "hi_col" in d else np.full(N - 1, q_max - 1, dtype=np.int64)

    R, B, C = w_cur.shape
    A = N + R * B
    half = float(1 << (brot - 1))
    mod_full = 1 << brot
    step_rad = math.pi / half
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional residue- & clamp-preserving 2-body discrete polish (if e2 needs extra margin!)
    if polish_2b_rounds > 0:
        tgt64 = gpo.GpuFeMoCoTarget(ref, dtype=torch.float64)
        st_2b = np.max(mod_2b, axis=0).astype(np.int64)
        pol = fgd.FastFactoredGpuPolisher(tgt64, edges, words_2b, w_cur, brot=brot)
        print(f"  [pre-polish 2b] START e2={1e3*pol.error_2:.3f} mHa (steps={np.unique(st_2b).tolist()})", flush=True)
        for rr in range(polish_2b_rounds):
            nc, nf = pol.sweep(step_size=st_2b, lo_lim=lo_col, hi_lim=hi_col, rep=1, batch_ks=(1, 2, 4), seed=rr)
            U_p = gpo.decode_np(pol.words_2b * step_rad, edges).reshape(R, B, N)
            e2_p, w_p = gpo.refit_w_fixed_U_gpu(tgt64, U_p, pol.w, iters=120)
            pol.w = np.maximum(w_p, 0.0) if np.all(w_cur >= 0) else w_p
            pol.rebuild()
            print(f"  [2b polish {rr+1}/{polish_2b_rounds}] com={nc} flips={nf} e2={1e3*pol.error_2:.3f} mHa", flush=True)
            if nc < 10:
                break
        words_2b = pol.words_2b.copy()
        w_cur = pol.w.copy()
        del pol, tgt64
        torch.cuda.empty_cache()

    U_final = gpo.decode_np(words_2b * step_rad, edges).reshape(R, B, N)
    sol_W = gpo.solve_optimal_W_and_onebody(ref, U_final, w_cur, edges, brot=brot, outer_rounds=3, w_iters=200)
    w_opt, W_opt = sol_W["w"], sol_W["W"]
    print(
        f"=== PLANTED FULL-XOR STRIKE ({R},{B},{C}) A={A} brot={brot} J={J} | "
        f"2b e2={1e3*sol_W['error_2']:.3f} mHa | lam_eff={sol_W['lambda_eff']:.4f} ===",
        flush=True,
    )

    # Encode all 76 exact H1p eigenvectors continuously in signed gauge
    # 4xFree Staged 1-Body Angle-Sensitivity Rounder + Exact 2^{75} Torus Re-Gauge!
    # Rows 0..63 (top 64 |ev| eigenvectors, 99.994% of ||H1p||^2!) are 100% unconstrained (4xFree -> +1.75 CCX/bit);
    # Rows 64..75 (bottom 12 |ev| eigenvectors, sum ev^2 = 0.00029!) strictly obey locked g[0..15] ^ h[4] separable relations!
    from scipy.optimize import minimize
    import smooth_qat_discrete as sqd  # noqa: E402

    H1p = sol_W["H1p"]
    ev1, V1 = np.linalg.eigh(H1p)
    ord_e = np.argsort(np.abs(ev1))[::-1]
    lam_row = ev1[ord_e].copy()
    th1_cur, _ = gpo.encode_and_quantize_signed_gauge(V1[:, ord_e].T, edges, brot=brot)
    NB_1b = sqd.build_neighbour_matrix(edges)

    has_sep = ("sep_keys" in d) and ("plan_bits" in d) and (int(d["plan_bits"].max()) > 0)
    free_rows_1b = 64 if has_sep else N
    mod_ob_eff = np.ones((N, N - 1), dtype=np.int64)
    res_ob_eff = np.full((N, N - 1), -1, dtype=np.int64)
    if has_sep:
        sep_keys = d["sep_keys"].astype(np.int64)
        sep_g = d["sep_g"].astype(bool)
        sep_h = d["sep_h"].astype(bool)
        plan_bits = d["plan_bits"].astype(np.int64)
        max_b = int(plan_bits.max())
        mod_g = 1 << max_b
        K_b = plan_bits.shape[0]
        sep_map = {tuple(sep_keys[i]): (sep_g[i].copy(), sep_h[i].copy()) for i in range(len(sep_keys))}
        states = np.arange(mod_g, dtype=np.int64)
        lo76 = np.arange(N, dtype=np.int64) & 15
        hi76 = np.arange(N, dtype=np.int64) >> 4
        for k in range(K_b):
            for sl in range(J):
                cc = k * J + sl
                if cc >= N - 1:
                    continue
                bn = int(plan_bits[k, sl])
                if k + 1 < K_b and (k + 1) * J + sl < N - 1:
                    bn = max(bn, int(plan_bits[k + 1, sl]))
                if bn > 0:
                    mod_ob_eff[free_rows_1b:, cc] = 1 << bn

    def _decode_grad_1b(th_m: np.ndarray):
        M_r, ncol_r = th_m.shape
        u_m = np.zeros((M_r, N), dtype=np.float64)
        u_m[:, 0] = 1.0
        cs_m, sn_m = np.cos(th_m), np.sin(th_m)
        upn_m = np.empty((M_r, ncol_r), dtype=np.float64)
        ucn_m = np.empty((M_r, ncol_r), dtype=np.float64)
        for k_e, (p_e, c_e) in enumerate(edges):
            p_i, c_i = int(p_e), int(c_e)
            vp, vc = u_m[:, p_i].copy(), u_m[:, c_i].copy()
            aa = cs_m[:, k_e] * vp - sn_m[:, k_e] * vc
            bb = sn_m[:, k_e] * vp + cs_m[:, k_e] * vc
            upn_m[:, k_e] = aa; ucn_m[:, k_e] = bb
            u_m[:, p_i] = aa; u_m[:, c_i] = bb
        D_m = (u_m.T * lam_row) @ u_m - H1p
        f_v = 0.5 * float(np.sum(D_m * D_m))
        gU_m = 2.0 * (lam_row[:, None]) * (u_m @ D_m)
        gth_m = np.empty((M_r, ncol_r), dtype=np.float64)
        for k_e in range(ncol_r - 1, -1, -1):
            p_i, c_i = int(edges[k_e, 0]), int(edges[k_e, 1])
            gp, gc = gU_m[:, p_i].copy(), gU_m[:, c_i].copy()
            gth_m[:, k_e] = -gp * ucn_m[:, k_e] + gc * upn_m[:, k_e]
            gU_m[:, p_i] = cs_m[:, k_e] * gp + sn_m[:, k_e] * gc
            gU_m[:, c_i] = -sn_m[:, k_e] * gp + cs_m[:, k_e] * gc
        return f_v, gth_m, u_m, upn_m * upn_m + ucn_m * ucn_m

    frozen_1b = np.zeros((N, N - 1), dtype=bool)
    fixed_1b = np.zeros((N, N - 1), dtype=np.float64)

    def _assign_block4_dp(th_c: np.ndarray, mass_c: np.ndarray) -> None:
        if not has_sep:
            return
        s_c = 4.0 * ((lam_row ** 2)[:, None]) * mass_c
        x_c = th_c / step_rad
        cost = np.empty((N, N - 1, mod_g), dtype=np.float64)
        for rr in range(mod_g):
            ww = np.clip(
                mod_g * np.rint((x_c - rr) / mod_g) + rr,
                lo_col[None, :] + (rr - lo_col[None, :]) % mod_g,
                hi_col[None, :] - (hi_col[None, :] - rr) % mod_g,
            )
            cost[:, :, rr] = s_c * ((th_c - step_rad * ww) ** 2)
        if np.any(frozen_1b):
            pw = np.clip(np.rint(x_c).astype(np.int64), lo_col[None, :], hi_col[None, :]) % mod_g
            for rr in range(mod_g):
                cost[:, :, rr] = np.where(frozen_1b & (pw != rr), 1e12, cost[:, :, rr])
        res76 = np.argmin(cost, axis=2)
        ar76 = np.arange(N, dtype=np.int64)
        for sl in range(J):
            cols_s = [k * J + sl for k in range(K_b) if k * J + sl < N - 1]
            dp = cost[:, cols_s[0], :].copy()
            f0, v0 = 0, np.zeros(N, dtype=np.int64)
            for j in range(max_b):
                if (0, sl, j) in sep_map:
                    gv, hv = sep_map[(0, sl, j)]
                    f0 |= 1 << j
                    v0 |= ((gv[lo76] ^ hv[hi76]).astype(np.int64) << j)
            if f0:
                ok0 = (states[None, :] & f0) == v0[:, None]
                ok0[:free_rows_1b] = True
                dp = np.where(ok0, dp, 1e18)
            back = []
            for k in range(1, len(cols_s)):
                fx, vx = 0, np.zeros(N, dtype=np.int64)
                for j in range(max_b):
                    if (k, sl, j) in sep_map:
                        gv, hv = sep_map[(k, sl, j)]
                        fx |= 1 << j
                        vx |= ((gv[lo76] ^ hv[hi76]).astype(np.int64) << j)
                cv, cp_l = [], []
                for dd in range(mod_g):
                    if dd & fx:
                        continue
                    pr = (states[None, :] ^ dd) ^ vx[:, None]
                    cv.append(np.take_along_axis(dp, pr, axis=1))
                    cp_l.append(pr)
                vals = np.stack(cv, axis=0); preds = np.stack(cp_l, axis=0)
                ag = np.argmin(vals, axis=0)
                back.append(np.take_along_axis(preds, ag[None, :, :], axis=0)[0])
                dp = np.take_along_axis(vals, ag[None, :, :], axis=0)[0] + cost[:, cols_s[k], :]
            bx = np.argmin(dp, axis=1)
            res76[:, cols_s[-1]] = bx
            for k in range(len(cols_s) - 1, 0, -1):
                bx = back[k - 1][ar76, bx]
                res76[:, cols_s[k - 1]] = bx
        for cc in range(N - 1):
            if mod_ob_eff[free_rows_1b, cc] > 1:
                res_ob_eff[free_rows_1b:, cc] = res76[free_rows_1b:, cc] % mod_ob_eff[free_rows_1b:, cc]

    _, _, _, mass1 = _decode_grad_1b(th1_cur)
    _assign_block4_dp(th1_cur, mass1)
    stages_1b = (
        0.005, 0.012, 0.024, 0.042, 0.068, 0.10, 0.14, 0.19, 0.25, 0.32,
        0.40, 0.48, 0.56, 0.64, 0.72, 0.79, 0.85, 0.90, 0.94, 0.97, 0.99, 1.0,
    )
    for frac_1 in stages_1b:
        th_c = np.where(frozen_1b, fixed_1b, th1_cur)
        _, _, _, mass1 = _decode_grad_1b(th_c)
        x_c = th_c / step_rad
        w_leg = np.clip(np.rint(x_c), lo_col[None, :], hi_col[None, :])
        if has_sep:
            has_r = res_ob_eff >= 0
            M_r = mod_ob_eff; r_r = np.maximum(res_ob_eff, 0)
            wr = np.clip(
                M_r * np.rint((x_c - r_r) / M_r) + r_r,
                lo_col[None, :] + (r_r - lo_col[None, :]) % M_r,
                hi_col[None, :] - (hi_col[None, :] - r_r) % M_r,
            )
            w_leg = np.where(has_r, wr, w_leg)
        o_c = th_c - step_rad * w_leg
        imp_c = 4.0 * ((lam_row ** 2)[:, None]) * mass1 * (o_c * o_c)
        free_1 = ~frozen_1b
        k_add = min(int(free_1.sum()), max(0, int(round(frac_1 * th1_cur.size)) - int(frozen_1b.sum())))
        if k_add > 0:
            key = np.where(free_1, -imp_c, np.inf).ravel()
            pick = np.argpartition(key, k_add - 1)[:k_add]
            sel = np.zeros(th1_cur.size, dtype=bool); sel[pick] = True; sel = sel.reshape(th1_cur.shape)
            fixed_1b[sel] = step_rad * w_leg[sel]
            frozen_1b |= sel
        if frac_1 < 1.0:
            fi = ~frozen_1b
            def _obj_1b(xv):
                tt = fixed_1b.copy(); tt[fi] = xv
                fv, gv, _, _ = _decode_grad_1b(tt)
                return fv, gv[fi]
            res_opt = minimize(_obj_1b, th1_cur[fi].copy(), method="L-BFGS-B", jac=True, options={"maxiter": 220, "ftol": 1e-14})
            th1_cur[fi] = res_opt.x
            th_rg, _, nneg_1, _ = sqd.regauge_torus_exact(
                np.where(frozen_1b, fixed_1b, th1_cur), frozen_1b, mod_ob_eff if has_sep else None, edges, NB_1b, brot=brot
            )
            th1_cur = np.where(frozen_1b, th1_cur, th_rg)
            if nneg_1 > 0:
                fixed_1b = np.where(frozen_1b, np.rint(th_rg / step_rad) * step_rad, fixed_1b)

    q_1b = np.clip(np.rint(np.where(frozen_1b, fixed_1b, th1_cur) / step_rad).astype(np.int64), lo_col[None, :], hi_col[None, :])
    words_1b = (q_1b % mod_full).astype(np.int64)
    matched_ev = lam_row.copy()

    # 2) Residue- & clamp-preserving exact rank-1 greedy polish on 1-body rows 0..75!
    u1 = gpo.decode_np(words_1b * step_rad, edges)
    R1 = np.einsum("j,jp,jq->pq", matched_ev, u1, u1) - H1p
    F1 = float(np.sum(R1 * R1))
    print(f"  [1-body 4xFree staged rounding] e1={1e3*math.sqrt(max(0.0, F1)):.3f} mHa", flush=True)

    j_idx = np.arange(N - 1)
    for sw in range(35):
        acc1 = 0
        for row in range(N):
            lam_j = float(matched_ev[row])
            cur = words_1b[row]
            s_cur = np.where(cur >= half, cur - mod_full, cur)
            st_r = np.maximum(mod_ob_eff[row], 1)
            sp_c = s_cur + st_r
            sm_c = s_cur - st_r
            ok_p = (sp_c >= lo_col) & (sp_c <= hi_col)
            ok_m = (sm_c >= lo_col) & (sm_c <= hi_col)
            cand = np.repeat(cur[None, :], 2 * (N - 1), axis=0)
            cand[j_idx, j_idx] = np.where(ok_p, sp_c % mod_full, cur)
            cand[N - 1 + j_idx, j_idx] = np.where(ok_m, sm_c % mod_full, cur)
            uc = gpo.decode_np(cand * step_rad, edges)
            dot = uc @ u1[row]
            ip_old = float(u1[row] @ R1 @ u1[row])
            ip_new = np.einsum("kp,pq,kq->k", uc, R1, uc)
            dF = 2.0 * lam_j * (ip_new - ip_old) + (lam_j * lam_j) * (2.0 - 2.0 * dot * dot)
            dF[np.concatenate([~ok_p, ~ok_m])] = 0.0
            kb = int(np.argmin(dF))
            if dF[kb] < -1e-13:
                R1 += lam_j * (np.outer(uc[kb], uc[kb]) - np.outer(u1[row], u1[row]))
                u1[row] = uc[kb]
                words_1b[row] = cand[kb]
                F1 = max(0.0, F1 + float(dF[kb]))
                acc1 += 1
        if acc1 == 0:
            break
    # Verify exact Hungarian-matched e1!
    ov = np.abs(u1 @ V1)
    qi, ii = linear_sum_assignment(-ov)
    m_ev = np.empty(N, dtype=np.float64); m_ev[qi] = ev1[ii]
    e1_exact = float(np.linalg.norm(np.einsum("j,jp,jq->pq", m_ev, u1, u1) - H1p))
    print(f"  [1-body 4xFree polish] e1={1e3*e1_exact:.3f} mHa (sweeps={sw+1})", flush=True)

    words_final = np.vstack([words_1b, words_2b])
    assert np.all(((words_final >> (brot - 1)) & 1) == ((words_final >> (brot - 2)) & 1))

    sub_arrays = dict(
        U=U_final.astype(np.float64),
        W=w_opt.astype(np.float64),
        H2_I=(W_opt + w_opt.sum(axis=1)).astype(np.float64),
        H1_I=ref["H1_I"],
        Hsym_lower=ref["Hsym_lower"],
        tree_edges=edges.astype(np.int64),
        angle_words=words_final.astype(np.int64),
    )

    from dfthcsos import verify as official_verify  # noqa: E402
    j_dir = out_dir / f"J{J}"
    print(f"\n=== COMPILING J={J} SHARED-KERNEL V3 FULL-XOR .KMB CIRCUITS ===", flush=True)
    comp_sum = skc.compile_shared_kernel_family(
        words_final, brot=brot, J=J, out_dir=j_dir, submission_arrays=sub_arrays, verify_symbolic=True
    )
    print(
        f"  [J={J}] Compiled {comp_sum['K']} Full-XOR circuits: {comp_sum['ccx_per_pass']} CCX/pass (Q_max={comp_sum['max_qubits']})",
        flush=True,
    )

    print(f"=== RUNNING UNMODIFIED OFFICIAL dfthcsos/verify.py ON {j_dir.name} ===", flush=True)
    receipt = official_verify.verify(j_dir)
    (j_dir / "official_verify_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"\n>>> OFFICIAL VERIFY [{j_dir.name}]: status={receipt['status']} | "
        f"Score={receipt['score']:,.2f} ({3355599588.3155375 / receipt['score']:.3f}x) | "
        f"lam_eff={receipt['lambda_eff']:.4f} | T={receipt['toffoli_count']:.0f} "
        f"(ang/pass={receipt['resources']['angles_toffoli_per_pass']:.0f}) | Q={receipt['num_qubits']} | "
        f"e1={1e3*receipt['metrics']['error_1']:.3f} mHa | e2={1e3*receipt['metrics']['error_2']:.3f} mHa",
        flush=True,
    )

    refit_tool_dir = PROJECT.parent / "00-alphaevolve-arena/research/sota_repos/manwithacat-tools/tools/dfthc-refit"
    best_receipt = receipt
    if refit_tool_dir.exists():
        try:
            sys.path.insert(0, str(refit_tool_dir))
            import dfthc_refit as dref  # noqa: E402
            refit_out = out_dir / f"J{J}_kkt_refit"
            print(f"=== RUNNING APACHE-2.0 FIXED-WORD KKT REFIT ON {j_dir.name} ===", flush=True)
            dref.run(
                j_dir, refit_out,
                verifier_dir=VERIFIERS,
                kickmix_dir=KICKMIX_FAST if KICKMIX_FAST.exists() else (PROJECT / "data/official/kickmix"),
                max_evals=350, rounds=4,
            )
            r_kkt = official_verify.verify(refit_out / "dfthcsos")
            (refit_out / "dfthcsos/official_verify_receipt.json").write_text(json.dumps(r_kkt, indent=2) + "\n")
            print(
                f"\n>>> OFFICIAL VERIFY [KKT REFIT]: status={r_kkt['status']} | "
                f"Score={r_kkt['score']:,.2f} ({3355599588.3155375 / r_kkt['score']:.3f}x) | "
                f"lam_eff={r_kkt['lambda_eff']:.4f} | T={r_kkt['toffoli_count']:.0f} | Q={r_kkt['num_qubits']} | "
                f"e1={1e3*r_kkt['metrics']['error_1']:.3f} mHa | e2={1e3*r_kkt['metrics']['error_2']:.3f} mHa",
                flush=True,
            )
            if r_kkt["status"] == "PASS" and r_kkt["score"] < best_receipt["score"]:
                best_receipt = r_kkt
        except Exception as exc:
            print(f"  [note] KKT refit error: {exc}", flush=True)

    (out_dir / "best_receipt.json").write_text(json.dumps(best_receipt, indent=2) + "\n")
    print(f"\n=== PLANTED STRIKE COMPLETE in {time.time()-t0:.1f}s | BEST Score={best_receipt['score']:,.2f} ===", flush=True)
    return best_receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--J", type=int, default=5)
    ap.add_argument("--e2-budget", type=float, default=0.0193)
    ap.add_argument("--recover-global", type=int, default=120)
    ap.add_argument("--recover-row", type=int, default=2)
    ap.add_argument("--skip-rm", action="store_true")
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--polish-2b", type=int, default=0)
    args = ap.parse_args()
    if args.planted:
        run_planted_strike(args.ckpt, args.out_dir, J=args.J, polish_2b_rounds=args.polish_2b)
    else:
        run_discrete_strike(
            args.ckpt, args.out_dir, J=args.J, e2_budget=args.e2_budget,
            recover_global_steps=args.recover_global, recover_row_rounds=args.recover_row,
            skip_rm=args.skip_rm,
        )


if __name__ == "__main__":
    main()
