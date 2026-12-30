"""Fast PySAT (CaDiCaL195) search for minimal D-stage CSWAP shift networks for L=9, 10, 11 (K=8, 9),
both unconstrained (for Forward NORM where P[1..9] are all free!) and span(U)-constrained (for Reverse NORM!).
Uses compact encoding + per-stage edge count symmetry breaking + progressive bounds."""
import time, json
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def encode_and_solve(L, K, D, max_sw, span_U=False, span_U6=False, max_per_stage=None,
                     conf_budget=400000, seed=1):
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
    # Matching constraint at each stage s
    for s in range(D):
        for w in range(L):
            inc = [y[s][pair_id[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            for a_i in range(len(inc)):
                for b_i in range(a_i + 1, len(inc)):
                    clauses.append([-inc[a_i], -inc[b_i]])
        if max_per_stage is not None:
            ce = CardEnc.atmost(lits=y[s], bound=max_per_stage, top_id=nv, encoding=EncType.seqcounter)
            nv = max(nv, ce.nv)
            clauses.extend(ce.clauses)
    # Total switches <= max_sw
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv)
    clauses.extend(ce.clauses)

    # Active switch variables act[k][s][p]
    act = {}
    for k in range(1, K + 1):
        act[k] = [[new_v() for _ in range(P)] for _ in range(D)]
        for s in range(D):
            for p in range(P):
                clauses.append([-act[k][s][p], y[s][p]])

    # Optional span(U) parity constraints on each (s, p)!
    # For K == 9:
    #   Check 1: xor(act[1..7]) == 0
    #   Check 2: act[9] ^ act[8] ^ act[1] == 0
    def add_xor_zero(lits):
        # Tseitin chain for XOR(lits) == 0
        if len(lits) == 1:
            clauses.append([-lits[0]])
            return
        cur = lits[0]
        for nxt in lits[1:-1]:
            aux = new_v()
            # aux <=> cur ^ nxt
            clauses.append([-cur, -nxt, -aux])
            clauses.append([-cur, nxt, aux])
            clauses.append([cur, -nxt, aux])
            clauses.append([cur, nxt, -aux])
            cur = aux
        last = lits[-1]
        # cur == last
        clauses.append([-cur, last])
        clauses.append([cur, -last])

    if span_U and K == 9:
        for s in range(D):
            for p in range(P):
                add_xor_zero([act[k][s][p] for k in range(1, 8)])
                add_xor_zero([act[9][s][p], act[8][s][p], act[1][s][p]])
                if span_U6:
                    # Drop f0&f2: act[5]^act[4]^act[1] == 0 (check: f0:1^0^1=0, f1:0^0^0=0, f2:1^1^0=0,
                    # f3:0, f0f1:0^0^0=0, f1f2:0^0^0=0, f0f2:1^0^0=1!)
                    add_xor_zero([act[5][s][p], act[4][s][p], act[1][s][p]])

    # Routing for each k in 1..K and live item i in 0..L-1-k
    for k in range(1, K + 1):
        for i in range(L - k):
            pos = [[None]*L for _ in range(D + 1)]
            for w in range(L):
                pos[0][w] = (w == i)
                pos[D][w] = (w == i + k)
            for s in range(1, D):
                for w in range(L):
                    pos[s][w] = new_v()
                clauses.append(list(pos[s]))
                for a_i in range(L):
                    for b_i in range(a_i + 1, L):
                        clauses.append([-pos[s][a_i], -pos[s][b_i]])
            for s in range(D):
                for w in range(L):
                    p_cur = pos[s][w]
                    if p_cur is False:
                        continue
                    touch = []
                    for u in range(L):
                        if u == w:
                            continue
                        av = act[k][s][pair_id[(min(w, u), max(w, u))]]
                        touch.append(av)
                        p_nxt = pos[s + 1][u]
                        if p_nxt is True:
                            continue
                        elif p_nxt is False:
                            clauses.append([-av] if p_cur is True else [-p_cur, -av])
                        else:
                            clauses.append([-av, p_nxt] if p_cur is True else [-p_cur, -av, p_nxt])
                    p_stay = pos[s + 1][w]
                    if p_stay is True:
                        continue
                    elif p_stay is False:
                        clauses.append(list(touch) if p_cur is True else [-p_cur] + touch)
                    else:
                        clauses.append([p_stay] + touch if p_cur is True else [-p_cur, p_stay] + touch)

    t0 = time.time()
    with Solver(name='cadical195', bootstrap_with=clauses) as slv:
        slv.conf_budget(conf_budget)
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
            for k in range(K + 1):
                st = list(range(L - k)) + [None] * k
                for s, a, b, km in sws:
                    if (km >> k) & 1:
                        st[a], st[b] = st[b], st[a]
                assert st == [None] * k + list(range(L - k)), (k, st)
            return "SAT", dt, len(sws), sws
        elif res is False:
            return "UNSAT", dt, None, None
        else:
            return "TIMEOUT", dt, None, None

results = {}
tests = [
    # Test L=9, K=8 (butterfly=13 -> can D=4 get 12?)
    ("L9_K8_D4_b12", 9, 8, 4, 12, False, False, None, 150000),
    # Test L=10, K=9 (butterfly=15 -> can D=5 get 14, 13?)
    ("L10_K9_D5_b14", 10, 9, 5, 14, False, False, 4, 250000),
    ("L10_K9_D5_b13", 10, 9, 5, 13, False, False, 4, 250000),
    # Test L=11, K=9 (butterfly=17 -> can D=5 get 16, 15, 14?)
    ("L11_K9_D5_b16", 11, 9, 5, 16, False, False, 4, 250000),
    ("L11_K9_D5_b15", 11, 9, 5, 15, False, False, 4, 250000),
    # Test Reverse NORM L=11, K=9 with span(U) constraint!
    ("L11_K9_D5_b16_U", 11, 9, 5, 16, True, False, 4, 250000),
    ("L11_K9_D5_b15_U", 11, 9, 5, 15, True, False, 4, 250000),
    ("L11_K9_D5_b16_U6", 11, 9, 5, 16, True, True, 4, 250000),
]

for label, L, K, D, bnd, su, su6, mps, cb in tests:
    st, dt, cnt, sws = encode_and_solve(L, K, D, bnd, span_U=su, span_U6=su6, max_per_stage=mps, conf_budget=cb)
    print(f"{label:18s}: {st:7s} ({dt:5.2f}s) cnt={cnt}", flush=True)
    if sws:
        results[label] = [(s, a, b, m) for s, a, b, m in sws]
        print("  sws:", [(s, a, b, bin(m)) for s, a, b, m in sws], flush=True)
        with open('architecture/neon58_norm/shift_found.json', 'w') as f:
            json.dump(results, f, indent=2)
