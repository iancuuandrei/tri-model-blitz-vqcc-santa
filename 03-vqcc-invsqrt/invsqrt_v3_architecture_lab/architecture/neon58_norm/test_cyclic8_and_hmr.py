"""Test if the 12-swap L=8 core inside NET11 (17) and NET10 (15) can be beaten by 11 or 10 swaps!
In NET11 (L=11, K=9):
  Stage 3 is (0,8), (1,9), (2,10).
  For each k in 1..9, what is the exact partial permutation needed on {0..7} BEFORE Stage 3?
  - Item i in 0..min(7, 10-k) wants to reach dst = (i + k) % 8!
    Wait: check if Stage 3 moves dst in {0,1,2} to {8,9,10} when i+k >= 8!
    At k=1: live items in 0..7 are 0..7 -> targets: 0->1, 1->2, ..., 6->7, 7->0 (then 0 swaps with 8 -> 8!).
      Wait: 8,9 also move: 8->9, 9->10 via (8,9),(8,10), and 10(None)->8->0!
    At k=2: live items in 0..7 are 0..7 -> targets: 0->2, 1->3, ..., 5->7, 6->0(->8), 7->1(->9)!
    At k=3: live items in 0..7 are 0..7 -> targets: 0->3..4->7, 5->0(->8), 6->1(->9), 7->2(->10)!
    At k=4: live items in 0..7 are 0..6 (7 is None!) -> 0->4..3->7, 4->0(->8), 5->1(->9), 6->2(->10)!
    At k=5: live 0..5 -> 0->5,1->6,2->7,3->0,4->1,5->2!
    At k=6: live 0..4 -> 0->6,1->7,2->0,3->1,4->2!
    At k=7: live 0..3 -> 0->7,1->0,2->1,3->2!
    At k=8: live 0..2 -> 0->0,1->1,2->2 (IDENTITY! 0 swaps!)
    At k=9: live 0..1 -> 0->1(->9), 1->2(->10)!!
  Check NET10 (L=10, K=9):
    Stage 3 is (0,8), (1,9).
    At k=1: live 0..7 -> 0->1..6->7, 7->0(->8)!
    At k=2: live 0..7 -> 0->2..5->7, 6->0(->8), 7->1(->9)!
    At k=3: live 0..6 (7 is None!) -> 0->3..4->7, 5->0(->8), 6->1(->9)!
    At k=4: live 0..5 -> 0->4..3->7, 4->0, 5->1!
    At k=5: live 0..4 -> 0->5..2->7, 3->0, 4->1!
    At k=6: live 0..3 -> 0->6,1->7,2->0,3->1!
    At k=7: live 0..2 -> 0->7,1->0,2->1!
    At k=8: live 0..1 -> 0->0,1->1 (IDENTITY!)
    At k=9: live 0..0 -> 0->1(->9)!!
Let's solve BOTH cores with CaDiCaL195 at D=4 (and D=5) for max_sw = 11, 10, 9!
"""
import time, json
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def solve_core8(mode, D, max_sw, span_U=False, conf_budget=300000):
    L = 8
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
    for s in range(D):
        for w in range(L):
            inc = [y[s][pair_id[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            for a_i in range(len(inc)):
                for b_i in range(a_i + 1, len(inc)):
                    clauses.append([-inc[a_i], -inc[b_i]])
    all_y = [y[s][p] for s in range(D) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv)
    clauses.extend(ce.clauses)

    # Determine required mappings for each k
    if mode == 'cyclic8':
        # Full cyclic shift by k in 1..7 on all 8 elements!
        reqs = {k: [(i, (i + k) % 8) for i in range(8)] for k in range(1, 8)}
    elif mode == 'net11_core':
        reqs = {}
        for k in range(1, 10):
            if k == 8:
                continue  # identity!
            n_live = min(8, 11 - k)
            reqs[k] = [(i, (i + k) % 8) for i in range(n_live)]
    elif mode == 'net10_core':
        reqs = {}
        for k in range(1, 10):
            if k == 8:
                continue
            n_live = min(8, 10 - k)
            reqs[k] = [(i, (i + k) % 8) for i in range(n_live)]
    elif mode == 'net10_core_k8':
        # Even better: what if Stage 3 for NET10 is (0,8),(1,9) and k=9 just swaps (0,1)->(1,9),
        # AND wait: what if for NET11, Stage 3 has DIFFERENT target slots (e.g. (5,8),(6,9),(7,10))?!
        # That's symmetric under relabeling 0..7! Wait: not if Stage 0 also interacts!
        pass

    ks = sorted(reqs.keys())
    act = {}
    for k in ks:
        act[k] = [[new_v() for _ in range(P)] for _ in range(D)]
        for s in range(D):
            for p in range(P):
                clauses.append([-act[k][s][p], y[s][p]])

    for k in ks:
        for src, dst in reqs[k]:
            pos = [[None]*L for _ in range(D + 1)]
            for w in range(L):
                pos[0][w] = (w == src)
                pos[D][w] = (w == dst)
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
                        km = sum((1 << k) for k in ks if act[k][s][p_idx] in m)
                        if km:
                            sws.append((s, a, b, km))
            # Verify!
            for k in ks:
                st = list(range(L))
                for s, a, b, km in sws:
                    if (km >> k) & 1:
                        st[a], st[b] = st[b], st[a]
                for src, dst in reqs[k]:
                    assert st[dst] == src, (k, src, dst, st)
            return "SAT", dt, len(sws), sws
        elif res is False:
            return "UNSAT", dt, None, None
        else:
            return "TIMEOUT", dt, None, None

found = {}
for mode in ('net10_core', 'net11_core', 'cyclic8'):
    for D, bnd in [(4, 11), (4, 10), (5, 11), (5, 10)]:
        st, dt, cnt, sws = solve_core8(mode, D, bnd, conf_budget=250000)
        print(f"{mode:12s} D={D} bnd={bnd:2d}: {st:7s} ({dt:5.2f}s) cnt={cnt}", flush=True)
        if sws:
            found[f"{mode}_D{D}_b{bnd}"] = sws
            print("  sws:", [(s, a, b, bin(m)) for s, a, b, m in sws], flush=True)
            with open('architecture/neon58_norm/core8_found.json', 'w') as f:
                json.dump(found, f, indent=2)
            if bnd == 11:
                continue  # try 10!
        if st == "SAT" and bnd == 10:
            break
