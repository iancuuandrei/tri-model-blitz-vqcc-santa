#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compact SAT encoding for minimum controlled-swap shift networks (partner variables).
usage: netsat3.py L K n seed solver [fixlast]"""
import sys, time, itertools, json, random
from pysat.solvers import Solver
from pysat.formula import IDPool

def main():
    L, K, n = map(int, sys.argv[1:4])
    seed = int(sys.argv[4]); name = sys.argv[5]
    pool = IDPool(); cl = []
    # partner[t][p][q] (p != q) symmetric: switch t exchanges p and q
    par = [[[None] * L for _ in range(L)] for _ in range(n)]
    for t in range(n):
        lits = []
        for p, q in itertools.combinations(range(L), 2):
            v = pool.id(('s', t, p, q)); par[t][p][q] = par[t][q][p] = v; lits.append(v)
        cl.append(lits)
        for a, b in itertools.combinations(lits, 2):
            cl.append([-a, -b])
    touch = [[pool.id(('u', t, p)) for p in range(L)] for t in range(n)]
    for t in range(n):
        for p in range(L):
            ps = [par[t][p][q] for q in range(L) if q != p]
            cl.append([-touch[t][p]] + ps)
            for v in ps:
                cl.append([touch[t][p], -v])
    for k in range(1, K + 1):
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
                    cl.append([touch[t][p], -pos[t][p], pos[t + 1][p]])
                    for q in range(L):
                        if q != p:
                            cl.append([-f, -par[t][p][q], -pos[t][p], pos[t + 1][q]])
                cl.append(pos[t + 1][:])
                for p, q in itertools.combinations(range(L), 2):
                    cl.append([-pos[t + 1][p], -pos[t + 1][q]])
        # two items never share a slot
        for t in range(1, n):
            for p in range(L):
                vs = [pool.id(('p', k, i, t, p)) for i in range(L - k)]
                for a, b in itertools.combinations(vs, 2):
                    cl.append([-a, -b])
    if seed:
        random.Random(seed).shuffle(cl)
    print('vars', pool.top, 'clauses', len(cl), flush=True)
    s = Solver(name=name, bootstrap_with=cl)
    t0 = time.time()
    r = s.solve()
    print('result', r, 'time', round(time.time() - t0, 1), flush=True)
    if r:
        m = set(x for x in s.get_model() if x > 0)
        net = []
        for t in range(n):
            pq = next((p, q) for p, q in itertools.combinations(range(L), 2) if par[t][p][q] in m)
            net.append((pq, [k for k in range(1, K + 1) if pool.id(('f', k, t)) in m]))
        print(json.dumps(net))
        open(f'net3_{L}_{K}_{n}_s{seed}.json', 'w').write(json.dumps(net))

main()
