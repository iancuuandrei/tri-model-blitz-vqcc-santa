#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SAT search for a controlled-swap network realising a family of partial routings.
usage: netsat_gen.py spec.json n timeout seed solver
spec = {"L": slots, "classes": {"name": [[src, dst], ...], ...}}"""
import sys, time, itertools, json, random, threading
from pysat.solvers import Solver
from pysat.formula import IDPool

def main():
    spec = json.load(open(sys.argv[1]))
    n = int(sys.argv[2]); tmo = float(sys.argv[3]); seed = int(sys.argv[4]); name = sys.argv[5]
    L = spec['L']
    pool = IDPool()
    pairs = list(itertools.combinations(range(L), 2))
    random.Random(seed).shuffle(pairs)
    cl = []
    sel = [[pool.id(('s', t, e)) for e in range(len(pairs))] for t in range(n)]
    for t in range(n):
        cl.append(sel[t][:])
        for a, b in itertools.combinations(sel[t], 2):
            cl.append([-a, -b])
    classes = sorted(spec['classes'])
    for k in classes:
        fire = [pool.id(('f', k, t)) for t in range(n)]
        for i, (src, dst) in enumerate(spec['classes'][k]):
            pos = [[pool.id(('p', k, i, t, p)) for p in range(L)] for t in range(n + 1)]
            for p in range(L):
                cl.append([pos[0][p]] if p == src else [-pos[0][p]])
                cl.append([pos[n][p]] if p == dst else [-pos[n][p]])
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
                for p, q in itertools.combinations(range(L), 2):
                    cl.append([-pos[t + 1][p], -pos[t + 1][q]])
    if seed:
        random.Random(seed + 1).shuffle(cl)
    print('vars', pool.top, 'clauses', len(cl), flush=True)
    s = Solver(name=name, bootstrap_with=cl)
    t0 = time.time()
    if name.startswith('kissat') or name.startswith('cadical3'):
        r = s.solve()
    else:
        timer = threading.Timer(tmo, lambda: s.interrupt()); timer.start()
        r = s.solve_limited(expect_interrupt=True)
        timer.cancel()
    print('result', r, 'time', round(time.time() - t0, 1), flush=True)
    if r:
        m = set(x for x in s.get_model() if x > 0)
        net = []
        for t in range(n):
            e = next(e for e in range(len(pairs)) if sel[t][e] in m)
            net.append((pairs[e], [k for k in classes if pool.id(('f', k, t)) in m]))
        print(json.dumps(net))
        open(sys.argv[1].replace('.json', f'_n{n}_s{seed}.net.json'), 'w').write(json.dumps(net))

main()
