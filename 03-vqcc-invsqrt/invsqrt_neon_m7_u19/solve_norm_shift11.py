"""solve_norm_shift11.py — Fast constructive + simulated-annealing / SAT finder for minimal CSWAP shift network
for N = 11 wires (e[0..10] -> e[i+k], e[11-k..10] == 0, for ALL k = 0..10!).
Wait: remember for N = 11, standard 4-stage barrel shift is 29 CSWAPs/parity (58 total).
Can we beat 14 CSWAPs/parity (<= 28 total, beating even 19ac's 28 shift Tof!!)?
"""
from __future__ import annotations

import random
import time
from typing import List, Tuple


def exact_check_fixed_gates(gates: List[Tuple[int, int]], N: int = 11) -> Tuple[int, dict]:
    """Given a fixed sequence of M pairs `gates`, check for each k=1..N-1 whether there exists
    a 0/1 control vector c[0..M-1] routing item i -> i+k for all i < N-k!
    Uses fast bitmask / DFS meet-in-the-middle for M <= 16!
    """
    M = len(gates)
    sols = {}
    ok = 0
    for k in range(1, N):
        # Target: item i (0..N-1-k) ends at position i + k!
        # Equivalently, run backwards from target positions or DFS with pruning!
        # Wait: even simpler! Run forward on tuple of positions of the (N - k) items!
        # Actually meet-in-the-middle: split M into M1 = M//2 and M2 = M - M1!
        #Wait: at most 2^(M/2) <= 2^7 = 128 states!! INSTANT!!
        M1 = M // 2
        M2 = M - M1
        n_items = N - k
        # Forward half: map tuple(pos of 0..n_items-1) -> mask1
        fwd = {}
        init = tuple(range(n_items))
        for mask in range(1 << M1):
            p = list(init)
            # Track where each item is (or track wire->item? Faster: map wire->pos? No, only n_items items!)
            for m in range(M1):
                if (mask >> m) & 1:
                    u, v = gates[m]
                    for idx in range(n_items):
                        if p[idx] == u:
                            p[idx] = v
                        elif p[idx] == v:
                            p[idx] = u
            tp = tuple(p)
            if tp not in fwd:
                fwd[tp] = mask

        # Backward half: start from target = tuple(k..N-1), apply gates[M-1..M1] in reverse!
        tgt = tuple(range(k, N))
        found = None
        for mask2 in range(1 << M2):
            p = list(tgt)
            for m in range(M2 - 1, -1, -1):
                if (mask2 >> m) & 1:
                    u, v = gates[M1 + m]
                    for idx in range(n_items):
                        if p[idx] == u:
                            p[idx] = v
                        elif p[idx] == v:
                            p[idx] = u
            tp = tuple(p)
            if tp in fwd:
                found = (fwd[tp], mask2)
                break
        if found is not None:
            m1, m2 = found
            c = [((m1 >> i) & 1) for i in range(M1)] + [((m2 >> i) & 1) for i in range(M2)]
            sols[k] = c
            ok += 1
    return ok, sols


def score_gates_fast(gates: List[Tuple[int, int]], N: int = 11) -> int:
    """Fast heuristic: how many of k=1..N-1 are EXACTLY solvable, plus partial matched items!"""
    M = len(gates)
    M1 = M // 2
    M2 = M - M1
    total_score = 0
    for k in range(1, N):
        n_items = N - k
        # Compute all 2^M1 forward states and 2^M2 backward states (packed into 64-bit ints: 4 bits/item!)
        # Even faster: just use Python tuples on small M (2^7 = 128 states -> 0.3 ms!)
        # Precompute swaps on wire array? Tracking items directly:
        fwd = set()
        # Generate by Gray code or iterative doubling!
        states = [tuple(range(n_items))]
        for m in range(M1):
            u, v = gates[m]
            new_s = []
            for p in states:
                p2 = tuple(v if x == u else (u if x == v else x) for x in p)
                new_s.append(p2)
            states.extend(new_s)
        fwd = set(states)

        states_b = [tuple(range(k, N))]
        for m in range(M - 1, M1 - 1, -1):
            u, v = gates[m]
            new_s = []
            for p in states_b:
                p2 = tuple(v if x == u else (u if x == v else x) for x in p)
                new_s.append(p2)
            states_b.extend(new_s)

        if any(p in fwd for p in states_b):
            total_score += 1000
        else:
            # Measure closest Hamming match between fwd and states_b (sampled if huge)
            best_m = 0
            # Fast: only compare first 32 vs 32 if needed
            for pb in states_b[:32]:
                for pf in states[:64]:
                    mt = sum(a == b for a, b in zip(pf, pb))
                    if mt > best_m:
                        best_m = mt
            total_score += best_m * 10
    return total_score


def main():
    N = 11
    all_pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    t0 = time.perf_counter()

    # First check our constructive guess: M=14 with (0,1)..(0,10) + (1,3),(1,5),(1,7),(1,9) and variants!
    for M in (14, 13, 12, 11):
        print(f"=== Searching N={N}, M={M} CSWAPs/parity ({2*M} total for 22 bits!) ===", flush=True)
        found_sol = None
        for restart in range(25):
            rng = random.Random(1000 * M + restart)
            # Start from a connected spanning-tree + shortcuts!
            gates = [(0, j) for j in range(1, N)] + [rng.choice(all_pairs) for _ in range(M - (N - 1))]
            rng.shuffle(gates)
            cur = score_gates_fast(gates, N)
            best_sc = cur
            best_g = list(gates)
            for step in range(400):
                if best_sc == (N - 1) * 1000:
                    break
                cand = list(gates)
                op = rng.random()
                if op < 0.65:
                    idx = rng.randrange(M)
                    cand[idx] = rng.choice(all_pairs)
                elif op < 0.9:
                    i, j = rng.sample(range(M), 2)
                    cand[i], cand[j] = cand[j], cand[i]
                else:
                    i = rng.randrange(M)
                    j = rng.randrange(M)
                    g = cand.pop(i)
                    cand.insert(j, g)
                sc = score_gates_fast(cand, N)
                if sc >= cur or (sc >= cur - 20 and rng.random() < 0.15):
                    gates = cand
                    cur = sc
                    if sc > best_sc:
                        best_sc = sc
                        best_g = list(cand)
            if best_sc == (N - 1) * 1000:
                ok, sols = exact_check_fixed_gates(best_g, N)
                assert ok == N - 1
                print(f"  *** FOUND EXACT SOLUTION N={N}, M={M} in restart {restart} ({time.perf_counter()-t0:.1f}s)!! ***", flush=True)
                print(f"  gates = {best_g}", flush=True)
                for k in range(1, N):
                    print(f"    k={k:2d}: {sols[k]}", flush=True)
                found_sol = (best_g, sols)
                break
        if found_sol is None:
            print(f"  No M={M} found in 25 restarts (best_sc={best_sc}/{(N-1)*1000})", flush=True)
            break


if __name__ == "__main__":
    main()
