"""Find minimum-switch D-stage matching CSWAP network for zero-supported shift (L, K) using CP-SAT!
In each stage s in 0..D-1, we pick a matching (disjoint edges) on {0..L-1},
and for each k in 1..K, each chosen edge can either swap or not swap.
Minimizing total edges used across all D stages gives exact minimum CSWAPs for depth D!"""
import time
from ortools.sat.python import cp_model

def solve_dstage(L, K, D, max_sw=None, time_limit=15.0):
    model = cp_model.CpModel()
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    pair_id = {p: i for i, p in enumerate(pairs)}
    # y[s][p] = 1 iff edge p is in stage s
    y = [[model.NewBoolVar(f"y_{s}_{p}") for p in range(P)] for s in range(D)]
    # Matching constraint: each wire touches <= 1 edge per stage!
    for s in range(D):
        for w in range(L):
            inc = [y[s][pair_id[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            model.Add(sum(inc) <= 1)
    tot_sw = sum(y[s][p] for s in range(D) for p in range(P))
    if max_sw is not None:
        model.Add(tot_sw <= max_sw)
    else:
        model.Minimize(tot_sw)

    # For each k in 1..K, route live items i in 0..L-1-k -> i+k
    act_all = {}
    for k in range(1, K + 1):
        act = [[model.NewBoolVar(f"a_{k}_{s}_{p}") for p in range(P)] for s in range(D)]
        act_all[k] = act
        for s in range(D):
            for p in range(P):
                model.Add(act[s][p] <= y[s][p])
        for i in range(L - k):
            pos = [[None]*L for _ in range(D + 1)]
            for w in range(L):
                pos[0][w] = 1 if w == i else 0
                pos[D][w] = 1 if w == i + k else 0
            for s in range(1, D):
                for w in range(L):
                    pos[s][w] = model.NewBoolVar(f"p_{k}_{i}_{s}_{w}")
                model.AddExactlyOne(pos[s])
            for s in range(D):
                for p_idx, (a, b) in enumerate(pairs):
                    av = act[s][p_idx]
                    if pos[s][b] is not pos[s+1][a]:
                        model.Add(pos[s+1][a] == pos[s][b]).OnlyEnforceIf(av)
                    if pos[s][a] is not pos[s+1][b]:
                        model.Add(pos[s+1][b] == pos[s][a]).OnlyEnforceIf(av)
                for w in range(L):
                    touch = [act[s][pair_id[(min(w, u), max(w, u))]] for u in range(L) if u != w]
                    if pos[s][w] is not pos[s+1][w]:
                        model.Add(pos[s+1][w] - pos[s][w] <= sum(touch))
                        model.Add(pos[s][w] - pos[s+1][w] <= sum(touch))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 1
    t0 = time.time()
    status = solver.Solve(model)
    dt = time.time() - t0
    name = solver.StatusName(status)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        sws = []
        for s in range(D):
            for p_idx, (a, b) in enumerate(pairs):
                if solver.Value(y[s][p_idx]):
                    mask = 0
                    for k in range(1, K + 1):
                        if solver.Value(act_all[k][s][p_idx]):
                            mask |= (1 << k)
                    if mask:
                        sws.append((s, a, b, mask))
        # Verify!
        for k in range(K + 1):
            st = list(range(L - k)) + [None] * k
            for s, a, b, m in sws:
                if (m >> k) & 1:
                    st[a], st[b] = st[b], st[a]
            assert st == [None] * k + list(range(L - k)), (k, st)
        return name, dt, len(sws), sws
    return name, dt, None, None

for L, K, D, bound in [(11, 9, 4, 16), (10, 9, 4, 14), (11, 9, 5, 15), (10, 9, 5, 13)]:
    print(f"Testing L={L}, K={K}, D={D}, max_sw={bound}...", flush=True)
    name, dt, cnt, sws = solve_dstage(L, K, D, max_sw=bound, time_limit=12.0)
    print(f"  -> {name} ({dt:.2f}s) count={cnt}", flush=True)
    if sws:
        print("  switches:", [(s, a, b, bin(m)) for s, a, b, m in sws], flush=True)
