"""find_norm_14swap.py — Find exact minimal (<= 14 CSWAP/parity = <= 28 Tof total!) shift network
for 11 wires e[0..10] shifted by k in 0..10 (where e[11-k .. 10] == 0!).
Uses exact Z3 / SAT or constructive decomposition!
"""
from __future__ import annotations

import itertools
import time


def verify_network(gates, controls_by_k, N=11):
    """gates: list of (u, v); controls_by_k[k]: list of 0/1 of len(gates).
    For every k in 0..N-1, initial wire i holds label i (for i < N - k) or -1 (zero, for i >= N - k).
    After applying active gates in order, wire (i + k) MUST hold label i for all i in 0..N-1-k!
    """
    for k in range(N):
        w = [i if i < N - k else -1 for i in range(N)]
        for (u, v), c in zip(gates, controls_by_k[k]):
            if c:
                w[u], w[v] = w[v], w[u]
        for i in range(N - k):
            if w[i + k] != i:
                return False, (k, i, w)
    return True, None


def try_binary_decomp(N=11):
    """Wait: check standard 4-stage binary shift on N=11 vs k-merged!
    Wait: in standard binary shift (8, 4, 2, 1): 3 + 7 + 9 + 10 = 29 swaps!
    Wait: WHY did 19ac only take 14 swaps per parity?!
    CHECK: what if you have 11 inputs AND 10 CLEAN ANCILLA WIRES?!
    No, wait: in 19ac UNDO, there are 28 CSWAPs (14 per parity!) and 0 ancillas used for data!
    Let's check with Z3 if 14 CSWAPs on 11 wires (NO ancillas) can shift by ALL k=0..10!
    Wait: first check N=5, 6, 7, 8, 9, 10, 11 minimum swap count!
    """
    import z3

    for n_test in (4, 5, 6):
        for M in range(n_test, 2 * n_test):
            # Test if M CSWAPs (each choosing a pair (u,v) statically, with per-k enable bit c[k][m])
            # can route ALL shifts k=1..n_test-1!
            # Actually even faster: can we test if a fixed list of M pairs works?
            # With Z3: u[m], v[m] in 0..n_test-1 (fixed across k!), state[k][m][i] = position of item i after step m!
            s = z3.Solver()
            u = [z3.Int(f"u_{m}") for m in range(M)]
            v = [z3.Int(f"v_{m}") for m in range(M)]
            for m in range(M):
                s.add(u[m] >= 0, u[m] < n_test, v[m] > u[m], v[m] < n_test)
            for k in range(1, n_test):
                c = [z3.Bool(f"c_{k}_{m}") for m in range(M)]
                for item in range(n_test - k):
                    pos = z3.IntVal(item)
                    for m in range(M):
                        nxt = z3.Int(f"p_{k}_{item}_{m}")
                        s.add(nxt == z3.If(c[m], z3.If(pos == u[m], v[m], z3.If(pos == v[m], u[m], pos)), pos))
                        pos = nxt
                    s.add(pos == item + k)
            t0 = time.perf_counter()
            res = s.check()
            dt = time.perf_counter() - t0
            print(f"N={n_test}, M={M}: {res} ({dt:.2f}s)", flush=True)
            if res == z3.sat:
                mod = s.model()
                gs = [(mod[u[m]].as_long(), mod[v[m]].as_long()) for m in range(M)]
                print(f"  gates = {gs}", flush=True)
                for k in range(1, n_test):
                    cs = [1 if z3.is_true(mod[z3.Bool(f'c_{k}_{m}')]) else 0 for m in range(M)]
                    print(f"    k={k}: {cs}", flush=True)
                break


def check_shift_by_bit_order():
    """WAIT A SECOND! Check if in 19ac, `n` is stored in REVERSED or PERMUTED wire order,
    OR if 19ac's `28` CSWAPs in NORM is `28` because each `CSWAP` is ONLY on SOME bits?
    NO! Check `N=11` with constructive shift using `e[0..10]`!
    Wait: for `N=4`, M=4 worked! For `N=5`, let's see what M works!
    """
    try_binary_decomp()


if __name__ == "__main__":
    check_shift_by_bit_order()
