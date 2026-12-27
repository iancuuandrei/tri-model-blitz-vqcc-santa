#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""(v2: commuting-neighbour symmetry breaking + rank lower bounds)
SAT search for a minimum controlled-swap network that left-shifts L positions by k (zero fill),
k in 0..K, when every switch may be controlled by an arbitrary function of k.
usage: netsat.py L K n [timeout_s] [classes_csv]"""
import sys, time, itertools, json
from pysat.solvers import Cadical153
from pysat.formula import IDPool

def build(L, K, n, classes=None, seed=0):
    import random
    pool = IDPool()
    pairs = list(itertools.combinations(range(L), 2))
    random.Random(seed).shuffle(pairs)
    cl = []
    sel = [[pool.id(('s', t, e)) for e in range(len(pairs))] for t in range(n)]
    for t in range(n):
        cl.append(sel[t][:])
        # at most one via sequential pairwise on a commander split
        for a, b in itertools.combinations(sel[t], 2):
            cl.append([-a, -b])
    classes = list(range(1, K + 1)) if classes is None else classes
    # symmetry breaking: two neighbouring switches on disjoint wires commute -> keep them sorted;
    # two neighbouring switches on the same wires merge into one.
    order = {p: i for i, p in enumerate(sorted(pairs))}
    for t in range(n - 1):
        for e, p in enumerate(pairs):
            cl.append([-sel[t][e], -sel[t + 1][e]])
            for e2, p2 in enumerate(pairs):
                if not set(p) & set(p2) and order[p2] < order[p]:
                    cl.append([-sel[t][e], -sel[t + 1][e2]])
    from pysat.card import CardEnc, EncType
    for k in classes:
        fire = [pool.id(('f', k, t)) for t in range(n)]
        enc = CardEnc.atleast(lits=fire, bound=L - k, vpool=pool, encoding=EncType.seqcounter)
        cl.extend(enc.clauses)
    for k in classes:
        fire = [pool.id(('f', k, t)) for t in range(n)]
        for i in range(L - k):
            pos = [[pool.id(('p', k, i, t, p)) for p in range(L)] for t in range(n + 1)]
            for p in range(L):
                cl.append([pos[0][p]] if p == i else [-pos[0][p]])
                cl.append([pos[n][p]] if p == i + k else [-pos[n][p]])
            for t in range(n):
                f = fire[t]
                for p in range(L):
                    cl.append([f, -pos[t][p], pos[t + 1][p]])
                for e, (a, b) in enumerate(pairs):
                    s = sel[t][e]
                    cl.append([-f, -s, -pos[t][a], pos[t + 1][b]])
                    cl.append([-f, -s, -pos[t][b], pos[t + 1][a]])
                    for p in range(L):
                        if p not in (a, b):
                            cl.append([-f, -s, -pos[t][p], pos[t + 1][p]])
                # at most one position
                for p, q in itertools.combinations(range(L), 2):
                    cl.append([-pos[t + 1][p], -pos[t + 1][q]])
    if seed:
        random.Random(seed + 1).shuffle(cl)
    return pool, pairs, sel, cl, classes

def main():
    L, K, n = map(int, sys.argv[1:4])
    tmo = float(sys.argv[4]) if len(sys.argv) > 4 else 600
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    solver_name = sys.argv[6] if len(sys.argv) > 6 else 'cadical153'
    classes = None
    pool, pairs, sel, cl, classes = build(L, K, n, classes, seed)
    print('vars', pool.top, 'clauses', len(cl), flush=True)
    from pysat.solvers import Solver
    s = Solver(name=solver_name, bootstrap_with=cl)
    t0 = time.time()
    import threading
    timer = threading.Timer(tmo, lambda: s.interrupt())
    timer.start()
    r = s.solve_limited(expect_interrupt=True)
    timer.cancel()
    print('result', r, 'time', round(time.time() - t0, 1), flush=True)
    if r:
        m = set(x for x in s.get_model() if x > 0)
        net = []
        for t in range(n):
            e = next(e for e in range(len(pairs)) if sel[t][e] in m)
            fires = [k for k in classes if pool.id(('f', k, t)) in m]
            net.append((pairs[e], fires))
        print(json.dumps(net))
        open(f'net_{L}_{K}_{n}.json', 'w').write(json.dumps(net))

main()
