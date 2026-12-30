"""Check exact minimum swap count and general linear-shift networks for L=11,10 and K=9,8.
Uses OR-Tools CP-SAT / PySAT and randomized local search / structured decompositions."""
import time
import random

# First check what solvers are installed
for mod in ('ortools.sat.python.cp_model', 'pysat.solvers', 'z3', 'scipy'):
    try:
        __import__(mod)
        print(f"Available: {mod}")
    except Exception as e:
        print(f"Missing {mod}: {e}")

# Let's check structured multi-stage shift networks that are NOT power-of-2 butterflies!
# IDEA 1: Cyclic / modular factorizations of shift by k in 0..K on L positions!
# Wait: consider ANY sequence of stages S_1, ..., S_m where each stage partitions {0..L-1} into disjoint pairs (a, b)
# (or cycles/trees) and we test if a depth-D swap network can realize all shifts k in 0..K!
# Wait: let's check using CP-SAT whether a swap network of S switches exists for L=11, K=9 (or L=10, K=9) with S=14, 15, 16!
# Even better: let's test the EXACT lower bound on S for smaller (L, K) first to understand the scaling!

from ortools.sat.python import cp_model

def solve_exact_cswap_net(L, K, S, time_limit=15.0, fixed_k_subset=None):
    """Test if S CSWAP gates (arbitrary pairs (a_t, b_t) and arbitrary control bits c_{t,k})
    can shift every k in 0..K from [0..L-1-k, None*k] to [None*k, 0..L-1-k].
    To make it super fast, encode positions of each live item (k, i) at step t=0..S!"""
    model = cp_model.CpModel()
    ks = list(range(1, K + 1)) if fixed_k_subset is None else fixed_k_subset
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    # Pair selection at step t: y[t, p] in {0, 1}, sum_p y[t, p] == 1
    # Better: endpoint indicators! Actually for each step t, choose pair p:
    y = [[model.NewBoolVar(f"y_{t}_{p}") for p in range(P)] for t in range(S)]
    for t in range(S):
        model.AddExactlyOne(y[t])
    # Symmetry breaking: if two consecutive steps are disjoint, order them by pair index!
    # Also step 0 can be restricted? Let's not over-constrain, just order disjoint consecutive pairs.
    # For each k, at step t, switch fires: fire[k, t] in {0, 1}
    # And combined variable: act[k, t, p] = fire[k, t] AND y[t, p]
    # Wait: even simpler! Instead of act[k, t, p], notice:
    # At step t, for each wire w in 0..L-1, touch[t, w] = sum_{p containing w} y[t, p].
    # For each k and each live item i (0 <= i < L - k):
    #   pos[k, i, t, w] in {0, 1}: item i is at wire w after step t (t=0..S).
    #   At t=0: pos[k, i, 0, i] = 1.
    #   At t=S: pos[k, i, S, i+k] = 1.
    #   Transition from t to t+1:
    #     If item is at w at step t:
    #       If wire w is NOT swapped for k at step t, it stays at w.
    #       If pair (w, u) is chosen AND fire[k, t] = 1, it moves to u!
    # Wait: that's O(K * L * S * L^2) clauses if naive — too big for L=11, S=15!
    # Let's reduce size: for each k, t, p: active[k, t, p] <= y[t, p], active[k, t, p] <= fire[k, t],
    # Wait: fire[k, t] is AUTOMATICALLY determined if we just let active[k, t, p] <= y[t, p] and
    # require that for each k, t, either sum_p active[k,t,p] == 0 or == 1!
    # WAIT A SECOND!! THAT'S HUGE!!
    # Look: if sum_p y[t, p] == 1, and active[k, t, p] <= y[t, p], then sum_p active[k, t, p] <= 1 AUTOMATICALLY,
    # AND active[k, t, p] = 1 iff pair p is chosen at step t AND switch t fires on k!!
    # No fire[k,t] variable even needed!
    # Even better: we ONLY need to track each wire's movement via edge variables, or just active[k,t,p]!
    # Wait: for each (k, i, t, w), next position w' != w is ONLY possible if pair (w, w') is active[k, t, pair_idx(w, w')]!
    # Let's count variables for L=7, K=5, S=9 first, then scale up!
    pair_id = {p: idx for idx, p in enumerate(pairs)}
    for k in ks:
        act = [[model.NewBoolVar(f"a_{k}_{t}_{p}") for p in range(P)] for t in range(S)]
        for t in range(S):
            for p in range(P):
                model.Add(act[t][p] <= y[t][p])
        for i in range(L - k):
            # pos[t][w]
            pos = [[None]*L for _ in range(S + 1)]
            for w in range(L):
                pos[0][w] = 1 if w == i else 0
                pos[S][w] = 1 if w == i + k else 0
            for t in range(1, S):
                for w in range(L):
                    pos[t][w] = model.NewBoolVar(f"p_{k}_{i}_{t}_{w}")
                model.AddExactlyOne(pos[t])
            for t in range(S):
                # Transition for every pair (a, b):
                # If act[t][p] == 1, then pos[t+1][a] == pos[t][b] and pos[t+1][b] == pos[t][a]
                # If no pair touching w is active, pos[t+1][w] == pos[t][w]
                # Equivalent compact linear/implication form:
                # For each w, let mv[w] = sum_{u != w} act[t][pair(w,u)].
                # Actually simpler: for each w, pos[t+1][w] = pos[t][w] if sum_{u!=w} act == 0,
                # and if act[t][pair(w,u)] == 1, then pos[t+1][w] == pos[t][u]!
                # Using OnlyEnforceIf:
                for p_idx, (a, b) in enumerate(pairs):
                    a_var = act[t][p_idx]
                    if pos[t][b] is not pos[t+1][a]:
                        model.Add(pos[t+1][a] == pos[t][b]).OnlyEnforceIf(a_var)
                    if pos[t][a] is not pos[t+1][b]:
                        model.Add(pos[t+1][b] == pos[t][a]).OnlyEnforceIf(a_var)
                for w in range(L):
                    touch = [act[t][pair_id[(min(w, u), max(w, u))]] for u in range(L) if u != w]
                    if pos[t][w] is not pos[t+1][w]:
                        model.Add(pos[t+1][w] - pos[t][w] <= sum(touch))
                        model.Add(pos[t][w] - pos[t+1][w] <= sum(touch))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 1
    t0 = time.time()
    status = solver.Solve(model)
    dt = time.time() - t0
    name = solver.StatusName(status)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        net = []
        for t in range(S):
            p_idx = next(p for p in range(P) if solver.Value(y[t][p]))
            net.append(pairs[p_idx])
        return name, dt, net
    return name, dt, None

# Quick sanity check on small (L, K) to see exact minimum vs butterfly!
for L, K in [(4, 3), (5, 4), (6, 4), (6, 5), (7, 5), (8, 6)]:
    # Compare with butterfly count
    # Try S starting from L-1
    found = None
    for S in range(L - 1, 2 * L):
        st, dt, net = solve_exact_cswap_net(L, K, S, time_limit=3.0)
        if st in ('OPTIMAL', 'FEASIBLE'):
            found = (S, dt, net)
            break
        elif st != 'INFEASIBLE':
            print(f"L={L} K={K} S={S}: {st} ({dt:.2f}s)")
            break
    print(f"Exact min CSWAP for L={L}, K={K}: S={found[0] if found else '?'} ({found[1]:.2f}s) net={found[2] if found else None}")
