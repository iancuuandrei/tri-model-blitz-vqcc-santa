"""Fast dual probe:
1. Exact minimum CSWAP network count for L=7..11 via PySAT (Cadical195) on layered / general swap nets,
   PLUS fast check of non-butterfly 2-factorizations of shift-by-k!
2. Search over reverse NORM 5+7+5 routes to minimize (U-products + HMR CCZ repairs) — targeting -2.75 to -4.75 T!
"""
import time, itertools, random
from pysat.solvers import Solver

# First: check what happens if we factor L=11 shift by k in 0..9 using ANY non-power-of-2 / arbitrary permutation!
# Wait: let's test PySAT on L=7, K=6 for S=8 (vs butterfly=9) and L=8, K=7 for S=10,11 (vs butterfly=12)!
# Encode a sequential swap network of S swaps on L wires? Even faster: test D-stage matching network with Cadical!
def pysat_dstage(L, K, D, max_sw, timeout_conflicts=200000):
    """Test if a D-stage matching CSWAP network with <= max_sw total edges exists for (L, K)."""
    # Variables:
    # y[s][p] for s in 0..D-1, p in 0..P-1
    # act[k][s][p] for k in 1..K, s in 0..D-1, p in 0..P-1
    # pos[k][i][s][w] for k in 1..K, i in 0..L-1-k, s in 1..D-1, w in 0..L-1
    from pysat.card import CardEnc, EncType
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    pair_id = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv
        nv += 1
        return nv

    y = [[new_v() for _ in range(P)] for _ in range(D)]
    clauses = []
    # Matching constraint at each stage s and wire w: at most 1 incident edge
    for s in range(D):
        for w in range(L):
            inc = [y[s][pair_id[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            # pairwise amo (L<=11 so at most 10 vars -> 45 clauses, tiny!)
            for a_i in range(len(inc)):
                for b_i in range(a_i + 1, len(inc)):
                    clauses.append([-inc[a_i], -inc[b_i]])
    # Total switches <= max_sw
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    cnf_card = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, cnf_card.nv)
    clauses.extend(cnf_card.clauses)

    # For each k in 1..K:
    act = {}
    for k in range(1, K + 1):
        act[k] = [[new_v() for _ in range(P)] for _ in range(D)]
        for s in range(D):
            for p in range(P):
                clauses.append([-act[k][s][p], y[s][p]])
        # Routing for each live item i in 0..L-1-k
        for i in range(L - k):
            # pos[s][w] is True/False/var
            pos = [[None]*L for _ in range(D + 1)]
            for w in range(L):
                pos[0][w] = (w == i)
                pos[D][w] = (w == i + k)
            for s in range(1, D):
                for w in range(L):
                    pos[s][w] = new_v()
                # Exactly one (at least one + pairwise amo)
                clauses.append(list(pos[s]))
                for a_i in range(L):
                    for b_i in range(a_i + 1, L):
                        clauses.append([-pos[s][a_i], -pos[s][b_i]])
            # Transitions: for each s in 0..D-1 and each wire w:
            # If pos[s][w] is True (or var):
            #   - if act[k][s][pair(w, u)] -> pos[s+1][u]
            #   - if none of act[k][s][pair(w, u)] -> pos[s+1][w]
            for s in range(D):
                for w in range(L):
                    p_cur = pos[s][w]
                    if p_cur is False:
                        continue
                    touch_lits = []
                    for u in range(L):
                        if u == w:
                            continue
                        a_v = act[k][s][pair_id[(min(w, u), max(w, u))]]
                        touch_lits.append(a_v)
                        p_nxt = pos[s + 1][u]
                        if p_nxt is True:
                            continue
                        elif p_nxt is False:
                            if p_cur is True:
                                clauses.append([-a_v])
                            else:
                                clauses.append([-p_cur, -a_v])
                        else:
                            if p_cur is True:
                                clauses.append([-a_v, p_nxt])
                            else:
                                clauses.append([-p_cur, -a_v, p_nxt])
                    # Stay at w if no incident active edge:
                    p_stay = pos[s + 1][w]
                    if p_stay is True:
                        continue
                    elif p_stay is False:
                        # Must have at least one touch_lit!
                        if p_cur is True:
                            clauses.append(list(touch_lits))
                        else:
                            clauses.append([-p_cur] + touch_lits)
                    else:
                        if p_cur is True:
                            clauses.append([p_stay] + touch_lits)
                        else:
                            clauses.append([-p_cur, p_stay] + touch_lits)

    t0 = time.time()
    with Solver(name='cadical195', bootstrap_with=clauses) as slv:
        slv.conf_budget(timeout_conflicts)
        res = slv.solve_limited()
        dt = time.time() - t0
        if res is True:
            m = set(slv.get_model())
            sws = []
            for s in range(D):
                for p_idx, (a, b) in enumerate(pairs):
                    if y[s][p_idx] in m:
                        km = sum((1 << k) for k in range(1, K + 1) if act[k][s][p_idx] in m)
                        if km:
                            sws.append((s, a, b, km))
            # Verify!
            for k in range(K + 1):
                st = list(range(L - k)) + [None] * k
                for s, a, b, km in sws:
                    if (km >> k) & 1:
                        st[a], st[b] = st[b], st[a]
                assert st == [None] * k + list(range(L - k))
            return "SAT", dt, len(sws), sws
        elif res is False:
            return "UNSAT", dt, None, None
        else:
            return "TIMEOUT", dt, None, None

print("=== PySAT D-stage exact shift tests ===")
for L, K, D, bnd in [
    (7, 6, 3, 8),
    (7, 6, 4, 8),
    (8, 7, 3, 11),
    (8, 7, 4, 11),
    (8, 7, 4, 10),
    (10, 9, 4, 14),
    (11, 9, 4, 16),
]:
    st, dt, cnt, sws = pysat_dstage(L, K, D, bnd, timeout_conflicts=150000)
    print(f"L={L:2d} K={K} D={D} bnd={bnd:2d}: {st:7s} ({dt:.2f}s) cnt={cnt}", flush=True)
    if sws:
        print("  sws:", [(s, a, b, bin(m)) for s, a, b, m in sws], flush=True)
