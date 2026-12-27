"""solve_norm_sat_n11.py — Find exact minimal M-CSWAP zero-padded shift network for N=11 (k=0..10) using PySAT CaDiCaL!
Because t[1..10] is a thermometer, ANY per-k control bit c[k][m] costs 0 Toffolis (pure CX XOR of t[1..10])!
Even M=13..14 saves -60..-64 Toffolis on NORM_RT (beating 19ac's 85.5 Tof!).
"""
from __future__ import annotations

import itertools
import time
from pysat.solvers import Solver


def solve_shift_net_sat(N: int, M: int, fix_prefix: list[tuple[int, int]] | None = None, timeout_s: float = 30.0):
    """Exact SAT encoding:
      - Gate m in 0..M-1 picks one pair p in 0..P-1 (P = N*(N-1)//2) via one-hot g[m][p].
      - For each shift k in 1..N-1:
          - c[k][m] in {0, 1}: whether gate m fires on shift k.
          - For each item i in 0..N-1-k and step m in 0..M:
              pos[k][m][i][w] (w in 0..N-1): item i is at wire w after step m.
          - Initial: pos[k][0][i][i] = True (rest False).
          - Final:   pos[k][M][i][i+k] = True.
          - Transition for gate m = (u, v):
              if ~c[k][m]: pos[k][m+1][i][w] <-> pos[k][m][i][w]
              if c[k][m] & g[m][(u,v)]:
                 w == u -> pos[k][m+1][i][v] <-> pos[k][m][i][u]
                 w == v -> pos[k][m+1][i][u] <-> pos[k][m][i][v]
                 w not in {u,v} -> pos[k][m+1][i][w] <-> pos[k][m][i][w]
    Optimization: instead of encoding g[m][p] inside every (k,i,w), introduce per-(k,m,u,v) active flag a[k][m][p] <-> c[k][m] & g[m][p]
    Wait: even cleaner! Introduce per-(m, w) moved flag? No:
      At step m, if wire w is NOT touched by active gate (i.e. ~c[k][m] or ~inc[m][w]), then pos[k][m+1][i][w] == pos[k][m][i][w]!
      And if gate m=(u,v) is active on k, pos[k][m+1][i][v] = pos[k][m][i][u] and pos[k][m+1][i][u] = pos[k][m][i][v]!
    Let's count clauses for N=11, M=14:
      P = 55 pairs.
      items summed over k=1..10: 10+9+...+1 = 55 items!
      Per (m, item, pair): 4 clauses -> 14 * 55 * 55 * 4 = 169,400 clauses (TINY for CaDiCaL!!).
      Wait: per (m, item, wire): ~14*55*11 = 8,470 vars!
    """
    pairs = [(u, v) for u in range(N) for v in range(u + 1, N)]
    P = len(pairs)
    adj_pairs = [[] for _ in range(N)]
    for pid, (u, v) in enumerate(pairs):
        adj_pairs[u].append((pid, v))
        adj_pairs[v].append((pid, u))

    nv = 0
    def new_var():
        nonlocal nv
        nv += 1
        return nv

    # g[m][p]
    g = [[new_var() for _ in range(P)] for _ in range(M)]
    # inc[m][w] = OR_{p touching w} g[m][p]
    inc = [[new_var() for _ in range(N)] for _ in range(M)]
    # c[k][m] for k in 1..N-1
    c = {k: [new_var() for _ in range(M)] for k in range(1, N)}

    # pos[k][m][i][w] for k in 1..N-1, m in 0..M, i in 0..N-1-k, w in 0..N-1
    pos = {}
    for k in range(1, N):
        pos[k] = [[[new_var() for _ in range(N)] for _ in range(N - k)] for _ in range(M + 1)]

    cnf = []
    # Exactly-one g[m][p] (commander / pairwise since P <= 55 -> 1485 pairwise clauses per m * 14 = 20k)
    for m in range(M):
        cnf.append(g[m][:])
        for p1 in range(P):
            for p2 in range(p1 + 1, P):
                cnf.append([-g[m][p1], -g[m][p2]])
        if fix_prefix and m < len(fix_prefix):
            pid = pairs.index(fix_prefix[m])
            cnf.append([g[m][pid]])
        # inc[m][w] <-> OR_{p touching w} g[m][p]
        for w in range(N):
            ps = [pid for pid, _ in adj_pairs[w]]
            for pid in ps:
                cnf.append([-g[m][pid], inc[m][w]])
            cnf.append([-inc[m][w]] + [g[m][pid] for pid in ps])
        # Symmetry breaking: consecutive gates cannot be identical!
        if m > 0:
            for pid in range(P):
                cnf.append([-g[m - 1][pid], -g[m][pid]])

    # Boundary & transitions
    for k in range(1, N):
        for i in range(N - k):
            for w in range(N):
                cnf.append([pos[k][0][i][w]] if w == i else [-pos[k][0][i][w]])
                cnf.append([pos[k][M][i][w]] if w == i + k else [-pos[k][M][i][w]])
        # Note: since transition is bijective and initial is one-hot, pos[k][m][i] stays one-hot automatically!
        # Still, adding simple propagation clauses makes UP blazing fast:
        for m in range(M):
            ckm = c[k][m]
            for i in range(N - k):
                for w in range(N):
                    p_cur = pos[k][m][i][w]
                    p_nxt = pos[k][m + 1][i][w]
                    # If ~c[k][m]: p_nxt <-> p_cur
                    cnf.append([ckm, -p_cur, p_nxt])
                    cnf.append([ckm, p_cur, -p_nxt])
                    # If ~inc[m][w]: p_nxt <-> p_cur
                    cnf.append([inc[m][w], -p_cur, p_nxt])
                    cnf.append([inc[m][w], p_cur, -p_nxt])
                    # If c[k][m] & g[m][pid] where pid = {w, other}: p_nxt(other) <-> p_cur(w)
                    for pid, other in adj_pairs[w]:
                        cnf.append([-ckm, -g[m][pid], -p_cur, pos[k][m + 1][i][other]])
                        # Wait: reverse implication follows automatically from the symmetric w=other clause + one-hot,
                        # OR add it explicitly for stronger unit propagation:
                        cnf.append([-ckm, -g[m][pid], p_cur, -pos[k][m + 1][i][other]])

    t0 = time.perf_counter()
    with Solver(name="cadical195", bootstrap_with=cnf) as slv:
        # Use interrupt timer? CaDiCaL solve_limited with timer thread!
        import threading
        timer = threading.Timer(timeout_s, slv.interrupt)
        timer.start()
        sat = slv.solve_limited(expect_interrupt=True)
        timer.cancel()
        dt = time.perf_counter() - t0
        if sat is True:
            mod = set(v for v in slv.get_model() if v > 0)
            gates = []
            for m in range(M):
                for pid, uv in enumerate(pairs):
                    if g[m][pid] in mod:
                        gates.append(uv)
                        break
            ctrls = {k: [1 if c[k][m] in mod else 0 for m in range(M)] for k in range(1, N)}
            return True, dt, gates, ctrls
        return sat, dt, None, None


def verify_net(N, gates, ctrls):
    for k in range(1, N):
        w = [i if i < N - k else -1 for i in range(N)]
        for (u, v), ck in zip(gates, ctrls[k]):
            if ck:
                w[u], w[v] = w[v], w[u]
        for i in range(N - k):
            assert w[i + k] == i, f"FAIL k={k} i={i}: {w}"


def main():
    # First check N=6, 7, 8 to see the exact scaling M_min(N)!
    for N, Ms in [(6, [6, 7]), (7, [7, 8]), (8, [8, 9, 10]), (11, [11, 12, 13, 14, 15, 16])]:
        for M in Ms:
            sat, dt, gates, ctrls = solve_shift_net_sat(N, M, timeout_s=25.0 if N < 11 else 45.0)
            print(f"N={N:2d} M={M:2d}: sat={sat} ({dt:.2f}s)", flush=True)
            if sat is True:
                verify_net(N, gates, ctrls)
                print(f"  VERIFIED gates ({len(gates)}): {gates}", flush=True)
                for k in range(1, N):
                    print(f"    k={k:2d}: {''.join(map(str, ctrls[k]))}", flush=True)
                break


if __name__ == "__main__":
    main()
