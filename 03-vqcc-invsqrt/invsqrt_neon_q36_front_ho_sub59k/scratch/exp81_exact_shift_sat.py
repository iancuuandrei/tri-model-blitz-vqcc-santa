"""Test exact minimum CSWAP shift network with:
1. Arbitrary fixed output permutation pi (free wire relabeling!)
2. Arbitrary number of extra clean ancilla wires (free zero wires!)
3. Exact SAT solver (cadical195) on small L=5,6,7,8 to find true mathematical minimum M*(L, K)!!
"""
from pysat.solvers import Cadical195

def solve_shift_sat(L, K, M, allow_pi=False, extra_zero=0):
    """Exact SAT encoding: find M swaps (a_t, b_t) on W = L + extra_zero wires and per-k firing bits f_{k,t}
    such that for every k in 0..K, starting from [0..L-k-1, None..], applying swaps produces
    [None]*k + [0..L-k-1] at positions pi(0)..pi(L-1) (and None on extra_zero wires)!
    Wait: for small L <= 7, exact SAT is instant!
    """
    W = L + extra_zero
    pairs = [(a, b) for a in range(W) for b in range(a + 1, W)]
    P = len(pairs)
    # Variables:
    # sw[t][p]: swap t uses pair p (one-hot over p in 0..P-1)
    # fire[k][t]: swap t fires for class k (k in 0..K)
    # pos[k][t][w][v]: after t swaps (t=0..M), wire w holds item v (v in 0..L-k-1) for class k!
    # Wait: if allow_pi, target wire for final logical position j (j in 0..L-1) is pi_v[j][w] (permutation matrix of W x L? No, fixed pi on 0..L-1!)
    nxt_var = 1
    def newv():
        nonlocal nxt_var
        v = nxt_var; nxt_var += 1; return v

    s = Cadical195()
    sw = [[newv() for _ in range(P)] for _ in range(M)]
    for t in range(M):
        s.add_clause(sw[t])
        for i in range(P):
            for j in range(i + 1, P):
                s.add_clause([-sw[t][i], -sw[t][j]])

    if allow_pi:
        # pi[j][w] = logical output slot j (0..L-1) is placed on wire w (0..W-1)
        pi = [[newv() for _ in range(W)] for _ in range(L)]
        for j in range(L):
            s.add_clause(pi[j])
            for w1 in range(W):
                for w2 in range(w1 + 1, W):
                    s.add_clause([-pi[j][w1], -pi[j][w2]])
        for w in range(W):
            for j1 in range(L):
                for j2 in range(j1 + 1, L):
                    s.add_clause([-pi[j1][w], -pi[j2][w]])

    # Symmetry breaking: if not allow_pi, k=0 needs no swaps so fire[0][t]=0 (wait: allow fire[0] if allow_pi!)
    ks = range(0 if allow_pi else 1, K + 1)
    for k in ks:
        n_items = L - k
        fire = [newv() for _ in range(M)]
        # pos[t][item][w]: item i (0..n_items-1) is at wire w after step t
        pos = [[[newv() for _ in range(W)] for _ in range(n_items)] for _ in range(M + 1)]
        # Init t=0: item i is at wire i
        for i in range(n_items):
            for w in range(W):
                s.add_clause([pos[0][i][w]] if w == i else [-pos[0][i][w]])
        # Transitions t -> t+1
        for t in range(M):
            # Active pair variable ap[p] = sw[t][p] & fire[t]
            ap = [newv() for _ in range(P)]
            for p in range(P):
                s.add_clause([-ap[p], sw[t][p]])
                s.add_clause([-ap[p], fire[t]])
                s.add_clause([-sw[t][p], -fire[t], ap[p]])
            # For each wire w, list pairs touching w
            touch = [[] for _ in range(W)]
            for p, (a, b) in enumerate(pairs):
                touch[a].append((p, b))
                touch[b].append((p, a))
            for i in range(n_items):
                for w in range(W):
                    # If ap[p] fires with partner u: pos[t+1][i][w] <-> pos[t][i][u]
                    for p, u in touch[w]:
                        s.add_clause([-ap[p], -pos[t][i][u], pos[t + 1][i][w]])
                        s.add_clause([-ap[p], pos[t][i][u], -pos[t + 1][i][w]])
                    # If NONE of touch[w] fires: pos[t+1][i][w] <-> pos[t][i][w]
                    none_clause = [ap[p] for p, _ in touch[w]]
                    s.add_clause(none_clause + [-pos[t][i][w], pos[t + 1][i][w]])
                    s.add_clause(none_clause + [pos[t][i][w], -pos[t + 1][i][w]])
        # Final t=M: item i must be at logical position i+k
        for i in range(n_items):
            if allow_pi:
                for w in range(W):
                    s.add_clause([-pi[i + k][w], pos[M][i][w]])
                    s.add_clause([pi[i + k][w], -pos[M][i][w]])
            else:
                for w in range(W):
                    s.add_clause([pos[M][i][w]] if w == i + k else [-pos[M][i][w]])

    ok = s.solve()
    res = None
    if ok:
        mod = set(s.get_model())
        seq = [pairs[next(p for p in range(P) if sw[t][p] in mod)] for t in range(M)]
        pi_out = [next(w for w in range(W) if pi[j][w] in mod) for j in range(L)] if allow_pi else list(range(L))
        res = (seq, pi_out)
    s.delete()
    return res

for L, K, M in [(5, 4, 4), (5, 4, 5), (6, 5, 6), (6, 5, 7), (7, 6, 8)]:
    r_id = solve_shift_sat(L, K, M, allow_pi=False, extra_zero=0)
    r_pi = solve_shift_sat(L, K, M, allow_pi=True, extra_zero=0)
    r_z1 = solve_shift_sat(L, K, M, allow_pi=False, extra_zero=1)
    print(f"L={L} K={K} M={M}: id={'SAT' if r_id else 'UNSAT'} | free_pi={'SAT' if r_pi else 'UNSAT'} | +1zero={'SAT' if r_z1 else 'UNSAT'}", flush=True)
    if r_pi and not r_id:
        print("  FREE_PI WIN:", r_pi, flush=True)
    if r_z1 and not r_id:
        print("  +1ZERO WIN:", r_z1, flush=True)
