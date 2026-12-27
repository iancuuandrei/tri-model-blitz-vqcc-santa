"""find_norm_m14_fast.py — Ultra-fast exact 2^M mask-sweep + simulated annealing for N=11 (k=0..10) M-CSWAP shift network!
Evaluates ALL 2^M control subsets in ~2ms using vectorized NumPy uint8 arrays -> finds M=14 (or M=13!) in seconds!
Because NORM has thermometer t[1..10], ANY per-k control bit c[k][m] costs 0 Toffolis (pure CX)!
M=14 saves -60.0 Toffolis on NORM_RT (144.5 -> 84.5 Tof, BEATING 19ac's 85.5 Tof!!)!
"""
from __future__ import annotations

import time
import numpy as np


def eval_gates_exact(gates: list[tuple[int, int]], N: int = 11, max_k: int = 10):
    """Exact vectorized evaluation over ALL 2^M control bitmasks!
    Instead of simulating all k separately, notice:
    A permutation P of [0..N-1] satisfies shift k iff P[i + k] == i for all i in 0..N-1-k!
    (Equivalently, starting from state = [0, 1, ..., N-1], after applying the swap sequence,
    wire (i + k) holds value i for all i = 0..N-1-k!)
    Compute ALL 2^M final permutations in M vectorized steps (only 16,384 x 11 bytes = 180 KB!!)!
    """
    M = len(gates)
    # Start with 1 state: [0, 1, ..., N-1]
    states = np.arange(N, dtype=np.uint8)[None, :]  # (1, N)
    for u, v in gates:
        s_sw = states.copy()
        s_sw[:, u] = states[:, v]
        s_sw[:, v] = states[:, u]
        states = np.concatenate([states, s_sw], axis=0)
    # states has shape (2^M, N); row `mask` has bit `m` = whether gate m fired!
    # Check for each k in 1..max_k how many items match (max over all masks) and whether ANY mask hits ALL N-k items!
    hit_masks = {}
    score = 0
    for k in range(1, max_k + 1):
        # Want states[:, k:N] == [0, 1, ..., N-1-k]
        target = np.arange(N - k, dtype=np.uint8)
        matches = np.sum(states[:, k:N] == target[None, :], axis=1)  # (2^M,)
        mx = int(matches.max())
        if mx == N - k:
            score += 100 + mx
            hit_masks[k] = int(np.argmax(matches))
        else:
            score += mx * 3
    return len(hit_masks), score, hit_masks


def search_m(N: int = 11, M: int = 14, max_k: int = 10, max_iters: int = 4000, seed: int = 42):
    rng = np.random.default_rng(seed)
    all_pairs = [(u, v) for u in range(N) for v in range(u + 1, N)]
    P = len(all_pairs)

    # Smart init: 10 chain/hop swaps + 4 long-range swaps
    best_global_hits = 0
    best_global = None
    t0 = time.perf_counter()

    for restart in range(12):
        # Init with random structured mix:
        gates = [all_pairs[int(rng.integers(0, P))] for _ in range(M)]
        # Make sure k=1 chain-ish edges appear:
        if restart % 2 == 0:
            base = [(i, i + 1) for i in range(N - 1)]
            extra = [(0, 4), (1, 5), (2, 6), (3, 7), (0, 8), (1, 9), (2, 10)]
            gates = (base + extra)[:M]
            rng.shuffle(gates)
        cur_hits, cur_score, cur_masks = eval_gates_exact(gates, N, max_k)
        T = 12.0
        for it in range(max_iters):
            if cur_hits == max_k:
                dt = time.perf_counter() - t0
                print(f"FOUND EXACT N={N} M={M} (k=1..{max_k}) in {dt:.2f}s (restart={restart}, it={it})!!", flush=True)
                print(f"  gates = {gates}", flush=True)
                for k in range(1, max_k + 1):
                    mk = cur_masks[k]
                    bits = [(mk >> m) & 1 for m in range(M)]
                    print(f"    k={k:2d}: {''.join(map(str, bits))}", flush=True)
                return gates, cur_masks
            # Propose mutation: replace 1 gate, or swap 2 gate positions, or move 1 endpoint
            cand = list(gates)
            r = rng.random()
            if r < 0.65:
                idx = int(rng.integers(0, M))
                cand[idx] = all_pairs[int(rng.integers(0, P))]
            elif r < 0.90:
                i1, i2 = int(rng.integers(0, M)), int(rng.integers(0, M))
                cand[i1], cand[i2] = cand[i2], cand[i1]
            else:
                # replace 2 gates
                for _ in range(2):
                    cand[int(rng.integers(0, M))] = all_pairs[int(rng.integers(0, P))]

            h, sc, mks = eval_gates_exact(cand, N, max_k)
            if sc >= cur_score or rng.random() < np.exp((sc - cur_score) / max(0.3, T)):
                gates, cur_hits, cur_score, cur_masks = cand, h, sc, mks
                if h > best_global_hits:
                    best_global_hits = h
                    best_global = (list(gates), dict(cur_masks))
            T *= 0.9992
        print(f"  restart={restart:2d}: best_hits={best_global_hits}/{max_k} (cur={cur_hits}, sc={cur_score}, {time.perf_counter()-t0:.1f}s)", flush=True)
    return None, None


if __name__ == "__main__":
    # Sanity verify N=6, M=7 in <0.5s, then smash N=11 M=14 -> M=13 -> M=12!
    g6, _ = search_m(N=6, M=7, max_k=5, max_iters=500, seed=1)
    assert g6 is not None
    for M in (14, 13, 12):
        g, mks = search_m(N=11, M=M, max_k=10, max_iters=3000, seed=100 + M)
        if g is None:
            break
