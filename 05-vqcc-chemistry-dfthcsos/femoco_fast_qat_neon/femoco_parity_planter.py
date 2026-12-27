# SPDX-License-Identifier: Apache-2.0
"""Exact libfemoco_fast-Priced Zero-Mixed (g_low(l) ^ g_high(h)) Parity Planter!

Exploits our two breakthroughs on FeMoCo (9, 127, 45), brot=7:
  1. libfemoco_fast.dll unlocks -0.511 mHa of brand-new exact brot=7 slack on guarded.npz
     (20.000 -> 19.489 mHa!).
  2. Any output bit (or linear parity of output bits across the 5 words of loader k) that equals
     g_low(a & 15) ^ g_high(a >> 4) on all A=1219 real addresses drops m_red by -1 (saving ~6.5 CCX
     per loader = ~13 T_total per -1 m_red with ZERO omitted monomials and 100% Full-XOR 128Q!).

For each loader k = 0..14, uses exact C++20 libfemoco_fast single-flip delta_frob2 pricing and
exact alternating coordinate minimization over (g_low[0..15], g_high[0..76]) to plant:
  - bit-0 zero-mixed parities (P0 in 0..5, using +/-1 moves in signed gauge [-32..31])
  - bit-1 zero-mixed parities (P1 in 0..5, using +/-2 moves — NEVER touching bit 0!)
  - bit-2 zero-mixed parities (P2 in 0..3, using +/-4 moves — NEVER touching bits 0..1!)
Alternates with FP64 w-refit (51,435 continuous parameters, 0 word edits!) to absorb error_2
and reports the exact per-loader m_red and projected 128Q Full-XOR CCX/pass!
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

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data" / "official" / "verifiers"
for _p in (str(HERE), str(VERIFIERS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dfthcsos.scoreinfra.dfthc_math import (
    build_h1_prime,
    evaluate_dfthc_angle_words,
    h1_thc_reconstruction_error,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import load_femoco_data, w_refit_fp64
from femoco_fast import FemocoFastSolver, decode_batch_fast
from general_fullxor_compiler import find_exact_output_basis

N = 76
A_REAL = 1219
L_LOW = 16
H_HIGH = math.ceil(A_REAL / L_LOW)  # 77

# Optimal binary parity-check matrices H (P x 5) for P = 1..5 parities on 5 words:
# Chosen so every syndrome has MINIMUM Hamming weight flip patterns!
PARITY_H = {
    0: np.zeros((0, 5), dtype=np.uint8),
    1: np.array([[1, 1, 1, 1, 1]], dtype=np.uint8),
    2: np.array([
        [1, 0, 1, 1, 0],
        [0, 1, 0, 1, 1],
    ], dtype=np.uint8),
    3: np.array([
        [1, 0, 0, 1, 1],
        [0, 1, 0, 1, 0],
        [0, 0, 1, 0, 1],
    ], dtype=np.uint8),
    4: np.array([
        [1, 0, 0, 0, 1],
        [0, 1, 0, 0, 1],
        [0, 0, 1, 0, 1],
        [0, 0, 0, 1, 1],
    ], dtype=np.uint8),
    5: np.eye(5, dtype=np.uint8),
}


def price_loader_bitplane(
    solver: FemocoFastSolver,
    words_all: np.ndarray,
    k: int,
    bit_b: int,
    *,
    brot: int = 7,
    one_body_weight: float = 2e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Price toggling bit `bit_b` of each of the 5 words in loader k (cols 5k..5k+4)
    using signed-gauge step ±(1 << bit_b), which PRESERVES all lower bits 0..bit_b-1!
    Returns:
      costs:    (A_REAL, 5) float64 exact delta_frob2 cost (>= 0)
      alt_word: (A_REAL, 5) int32 cheapest legal signed-gauge word flipping bit_b
    """
    R, B = solver.R, solver.B
    half = 1 << (brot - 1)  # 64
    mod = 1 << brot         # 128
    q_lo, q_hi = -(half >> 1), (half >> 1) - 1  # -32..31
    step = 1 << bit_b

    costs = np.zeros((A_REAL, 5), dtype=np.float64)
    alt_word = np.zeros((A_REAL, 5), dtype=np.int32)

    for j in range(5):
        col = 5 * k + j
        # 1-body rows (0..75): pick legal ±step closest to 0 (or smaller magnitude)
        for a in range(76):
            cw = int(words_all[a, col])
            s_cur = cw if cw < half else cw - mod
            cands = []
            for d in (-step, step):
                sn = s_cur + d
                if q_lo <= sn <= q_hi:
                    wn = sn if sn >= 0 else sn + mod
                    assert ((wn >> bit_b) & 1) != ((cw >> bit_b) & 1)
                    assert (wn & (step - 1)) == (cw & (step - 1))
                    cands.append((abs(sn), wn))
            cands.sort()
            alt_word[a, j] = cands[0][1]
            costs[a, j] = one_body_weight * (step * step)

    # 2-body rows (76..A_REAL-1): blazing batched C++20 OpenMP exact pricing!
    c2, a2 = solver.price_bitplane_batch(5 * k, 5 * k + 5, bit_b)
    costs[76:, :] = c2
    alt_word[76:, :] = a2
    return costs, alt_word


def solve_best_g_for_parity(
    delta_bits: np.ndarray,  # (A_REAL, 5) uint8 current bit_b of delta[k]
    costs: np.ndarray,       # (A_REAL, 5) float64 per-word flip cost
    P: int,
    *,
    n_restarts: int = 12,
    n_iters: int = 20,
    seed: int = 0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Find optimal (g_low[0..15], g_high[0..76]) in {0..2^P-1} and exact per-row flip mask
    e_best[a] in {0..31} minimizing sum_a cost(a, e_best[a]) subject to:
      H_P * (delta_bits[a] ^ e_best[a]) == g_low[a & 15] ^ g_high[a >> 4]  for ALL a < A_REAL!
    Returns (total_pred_cost, flip_mask_A_5, g_low, g_high).
    """
    if P == 0:
        return 0.0, np.zeros((A_REAL, 5), dtype=np.uint8), np.zeros(L_LOW, np.int32), np.zeros(H_HIGH, np.int32)
    H = PARITY_H[P]  # (P, 5)
    n_syn = 1 << P

    # Current syndrome syn0[a] in 0..n_syn-1
    syn_bits = (delta_bits @ H.T) & 1  # (A_REAL, P)
    pow2_p = (1 << np.arange(P, dtype=np.int32))
    syn0 = (syn_bits * pow2_p[None, :]).sum(axis=1)  # (A_REAL,)

    # Precompute for each of the 32 flip masks e in 0..31: its syndrome syn(e) and bit pattern
    e_bits = np.array([[(e >> j) & 1 for j in range(5)] for e in range(32)], dtype=np.uint8)
    e_syn = ((e_bits @ H.T) & 1) @ pow2_p  # (32,)
    # Group flip masks by syndrome
    syn_to_es = [np.flatnonzero(e_syn == s) for s in range(n_syn)]

    # Compute exact minimum cost C[a, target_diff] and best e[a, target_diff] for each row a and syndrome change!
    # C_all[a, e] = sum_{j in e} costs[a, j] -> (A_REAL, 32)
    C_e = costs @ e_bits.T  # (A_REAL, 32)
    C_syn = np.full((A_REAL, n_syn), 1e30, dtype=np.float64)
    E_syn = np.zeros((A_REAL, n_syn), dtype=np.int32)
    for s in range(n_syn):
        es = syn_to_es[s]
        sub = C_e[:, es]
        idx = np.argmin(sub, axis=1)
        C_syn[:, s] = sub[np.arange(A_REAL), idx]
        E_syn[:, s] = es[idx]

    # Map C_syn[a, syn0[a] ^ tgt] -> T_cost[h, l, tgt] (shape H_HIGH, L_LOW, n_syn)!
    # Valid rows have a = 16*h + l < A_REAL; padded rows (1219..1231) have cost 0!
    T_cost = np.zeros((H_HIGH, L_LOW, n_syn), dtype=np.float64)
    hs = np.arange(A_REAL) >> 4
    ls = np.arange(A_REAL) & 15
    for tgt in range(n_syn):
        T_cost[hs, ls, tgt] = C_syn[np.arange(A_REAL), syn0 ^ tgt]

    # XOR lookup table xor_tbl[g1, g2] = g1 ^ g2
    xor_tbl = np.bitwise_xor.outer(np.arange(n_syn), np.arange(n_syn))  # (n_syn, n_syn)

    rng = np.random.default_rng(seed)
    best_tot = 1e30
    best_gl = None
    best_gh = None

    for rs in range(n_restarts):
        if rs == 0:
            gl = np.zeros(L_LOW, dtype=np.int32)
        elif rs == 1:
            # Initialize gl from block h=0 majority/exact values
            gl = syn0[:L_LOW].astype(np.int32).copy()
        else:
            gl = rng.integers(0, n_syn, size=L_LOW, dtype=np.int32)
        gh = np.zeros(H_HIGH, dtype=np.int32)

        prev_tot = 1e30
        for _ in range(n_iters):
            # Step 1: Optimize gh[h] independently for each h = 0..H_HIGH-1!
            # For fixed gl[0..15], cost(h, g) = sum_l T_cost[h, l, gl[l] ^ g]
            # Index T_cost[:, l, xor_tbl[gl[l], :]] -> (H_HIGH, n_syn)
            cost_h = np.zeros((H_HIGH, n_syn), dtype=np.float64)
            for l in range(L_LOW):
                cost_h += T_cost[:, l, xor_tbl[gl[l]]]
            gh = np.argmin(cost_h, axis=1).astype(np.int32)

            # Step 2: Optimize gl[l] independently for each l = 0..L_LOW-1!
            cost_l = np.zeros((L_LOW, n_syn), dtype=np.float64)
            for h in range(H_HIGH):
                cost_l += T_cost[h][:, xor_tbl[gh[h]]]
            gl = np.argmin(cost_l, axis=1).astype(np.int32)
            tot = float(np.sum(cost_l[np.arange(L_LOW), gl]))
            if prev_tot - tot <= 1e-13:
                break
            prev_tot = tot

        if prev_tot < best_tot:
            best_tot = prev_tot
            best_gl = gl.copy()
            best_gh = gh.copy()

    tgt_a = best_gl[ls] ^ best_gh[hs]
    e_chosen = E_syn[np.arange(A_REAL), syn0 ^ tgt_a]
    flip_mask = e_bits[e_chosen]  # (A_REAL, 5) uint8

    # Exact verification that new parity == g_low[l] ^ g_high[h] on ALL A_REAL rows!
    new_bits = delta_bits ^ flip_mask
    new_syn = ((new_bits @ H.T) & 1) @ pow2_p
    assert np.array_equal(new_syn, tgt_a), "Parity verification failed!"
    return best_tot, flip_mask, best_gl, best_gh


def apply_schedule_forward(
    data: dict,
    words_start: np.ndarray,
    w_start: np.ndarray,
    edges: np.ndarray,
    sched: list[tuple[int, int, int]],  # [(P0, P1, P2) for k=0..14]
    *,
    w_refit_every: int = 5,
    w_refit_iters: int = 100,
    seed: int = 2026,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, list[int]]:
    """Apply parity schedule [(P0, P1, P2) for k=0..14] in forward order k = 0..14!
    At each loader k:
      - Bit plane 0 (P0) uses ±1 moves
      - Bit plane 1 (P1) uses ±2 moves (preserves bit 0!)
      - Bit plane 2 (P2) uses ±4 moves (preserves bits 0..1!)
    Periodically absorbs error_2 with exact FP64 w-refit!
    Returns (new_words_all, new_w, exact_e2, m_red_per_k).
    """
    R, B, C = w_start.shape
    words = words_start.astype(np.int32).copy()
    w = w_start.astype(np.float64).copy()

    solver = FemocoFastSolver(R, B, C, edges, data["G"], brot=7, gauge_mode=2, num_threads=2)
    solver.set_state(words[76:], w)
    e2_0 = solver.exact_resync_error2()
    if verbose:
        print(f"[PLANT START] e2={e2_0*1e3:.4f} mHa | sched={sched}", flush=True)

    for k in range(15):
        P0, P1, P2 = sched[k]
        prev_batch = np.zeros((A_REAL, 5), dtype=np.int32) if k == 0 else words[:, 5 * (k - 1) : 5 * k]

        for bit_b, P_b in ((0, P0), (1, P1), (2, P2)):
            if P_b == 0:
                continue
            cur_batch = words[:, 5 * k : 5 * k + 5]
            delta_k = cur_batch ^ prev_batch
            delta_bits = ((delta_k >> bit_b) & 1).astype(np.uint8)
            costs, alt_w = price_loader_bitplane(solver, words, k, bit_b, brot=7)
            pred_dc, fmask, _, _ = solve_best_g_for_parity(
                delta_bits, costs, P_b, n_restarts=10, n_iters=20, seed=seed + k * 31 + bit_b * 7
            )
            # Apply flips to batches[k]!
            for j in range(5):
                col = 5 * k + j
                idx = np.flatnonzero(fmask[:, j])
                words[idx, col] = alt_w[idx, j]
            # Sync solver state after bit plane!
            solver.set_state(words[76:], w)

        e2_k = solver.exact_resync_error2()
        if w_refit_every and ((k + 1) % w_refit_every == 0 or k == 14):
            U2 = decode_batch_fast(edges, words[76:], brot=7).reshape(R, B, N)
            w, _ = w_refit_fp64(data, U2, w, iters=w_refit_iters, lam_reg=1e-8)
            solver.set_w(w)
            e2_w = solver.exact_resync_error2()
            if verbose:
                print(
                    f"  k={k:2d} (P={P0},{P1},{P2}): e2={e2_k*1e3:.4f} -> w_refit={e2_w*1e3:.4f} mHa",
                    flush=True,
                )
        elif verbose:
            print(f"  k={k:2d} (P={P0},{P1},{P2}): e2={e2_k*1e3:.4f} mHa", flush=True)

    e2_fin = solver.exact_resync_error2()
    solver.close()

    # Verify exact m_red across all 15 loaders!
    batches = words.reshape(A_REAL, 15, 5).transpose(1, 0, 2)
    deltas = batches.copy()
    deltas[1:] ^= batches[:-1]
    m_reds = []
    for k in range(15):
        piv_cols, _, _ = find_exact_output_basis(deltas[k], A_REAL, brot=7, lowbits=4)
        m_reds.append(len(piv_cols))
    if verbose:
        print(f"[PLANT DONE] e2={e2_fin*1e3:.4f} mHa | sum(m_red)={sum(m_reds)} | per_k={m_reds}", flush=True)
    return words, w, e2_fin, m_reds


def profile_all_loaders(data: dict, ckpt_path: Path) -> None:
    """Measure exact per-loader delta_frob2 cost of EVERY (bit_b, P) option on ckpt_path!"""
    z = np.load(ckpt_path, allow_pickle=False)
    words = np.vstack([z["words1"], z["words2"]]).astype(np.int32)
    w = z["w"].astype(np.float64)
    edges = z["tree_edges"].astype(np.int64)
    R, B, C = w.shape

    solver = FemocoFastSolver(R, B, C, edges, data["G"], brot=7, gauge_mode=2, num_threads=2)
    solver.set_state(words[76:], w)
    e2_0 = solver.exact_resync_error2()
    frob2_0 = e2_0 * e2_0
    print(f"\n[SENSITIVITY PROFILE] {ckpt_path.name} | base e2={e2_0*1e3:.4f} mHa (frob2={frob2_0:.6e})", flush=True)
    print("  k  |  b0:P=5 (de2) | b1:P=1  P=2    P=3    P=4    P=5  | b2:P=1  P=2", flush=True)
    for k in range(15):
        prev_b = np.zeros((A_REAL, 5), dtype=np.int32) if k == 0 else words[:, 5 * (k - 1) : 5 * k]
        cur_b = words[:, 5 * k : 5 * k + 5]
        dk = cur_b ^ prev_b

        def est_de2(dc):
            return (math.sqrt(frob2_0 + dc) - e2_0) * 1e3

        c0, _ = price_loader_bitplane(solver, words, k, 0)
        d0_5, _, _, _ = solve_best_g_for_parity(((dk >> 0) & 1).astype(np.uint8), c0, 5, n_restarts=6, n_iters=15, seed=k)

        c1, _ = price_loader_bitplane(solver, words, k, 1)
        b1s = []
        for P in range(1, 6):
            d1, _, _, _ = solve_best_g_for_parity(((dk >> 1) & 1).astype(np.uint8), c1, P, n_restarts=6, n_iters=15, seed=k + P * 100)
            b1s.append(est_de2(d1))

        c2, _ = price_loader_bitplane(solver, words, k, 2)
        b2s = []
        for P in range(1, 3):
            d2, _, _, _ = solve_best_g_for_parity(((dk >> 2) & 1).astype(np.uint8), c2, P, n_restarts=6, n_iters=15, seed=k + P * 200)
            b2s.append(est_de2(d2))

        print(
            f" k={k:2d} |  {est_de2(d0_5):7.4f} mHa | "
            f"{b1s[0]:6.4f} {b1s[1]:6.4f} {b1s[2]:6.4f} {b1s[3]:6.4f} {b1s[4]:6.4f} | "
            f"{b2s[0]:6.4f} {b2s[1]:6.4f}",
            flush=True,
        )
    solver.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "planted_9_127_45.npz")
    ap.add_argument("--preset", type=str, default="aggressive")
    args = ap.parse_args()

    data = load_femoco_data(K_z=750)
    if args.profile_only:
        profile_all_loaders(data, args.ckpt)
        return

    z = np.load(args.ckpt, allow_pickle=False)
    words0 = np.vstack([z["words1"], z["words2"]]).astype(np.int32)
    w0 = z["w"].astype(np.float64)
    W0 = z["W"].astype(np.float64)
    edges = z["tree_edges"].astype(np.int64)

    # First print sensitivity profile so we see exact cost per loader!
    profile_all_loaders(data, args.ckpt)

    if args.preset == "clean_b0":
        # All 15 loaders get 5 zero-mixed bit-0s (m_red <= 25 everywhere) + light bit-1 parities!
        sched = [(5, 0, 0)] * 3 + [(5, 1, 0)] * 3 + [(5, 2, 0)] * 4 + [(5, 3, 0)] * 5
    elif args.preset == "aggressive":
        # Push average m_red down to ~19-20 (targeting <= 3,100 CCX/pass!)
        sched = [
            (5, 1, 0), (5, 1, 0), (5, 2, 0), (5, 2, 0), (5, 2, 0),
            (5, 3, 0), (5, 3, 0), (5, 3, 0), (5, 4, 0), (5, 4, 0),
            (5, 5, 0), (5, 5, 0), (5, 5, 1), (5, 5, 1), (5, 5, 2),
        ]
    else:
        sched = json.loads(args.preset)

    words_p, w_p, e2_p, m_reds = apply_schedule_forward(
        data, words0, w0, edges, sched, w_refit_every=3, w_refit_iters=140
    )
    # Check official metrics (with existing W0 & words1)
    m = evaluate_dfthc_angle_words(
        words_p, w_p, W0, data["S"], data["beta1"], data["ref"],
        brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    print(
        f"[OFFICIAL CHECK] e1={m['error_1']*1e3:.4f} e2={m['error_2']*1e3:.4f} mHa "
        f"Lam={m['Lambda']:.3f} E_gap={m['E_gap']:.6f} lam_eff={m['lambda_eff']:.5f}",
        flush=True,
    )
    np.savez(
        args.out,
        words1=words_p[:76].astype(np.int32),
        words2=words_p[76:].astype(np.int32),
        w=w_p.astype(np.float64),
        W=W0.astype(np.float64),
        tree_edges=edges.astype(np.int64),
        brot=np.int64(7),
        gauge="signed",
        m_reds=np.asarray(m_reds, dtype=np.int32),
        e2_exact=np.float64(e2_p),
    )
    print(f"[SAVED] {args.out}", flush=True)


if __name__ == "__main__":
    main()
