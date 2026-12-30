import os, sys, time, random
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from itertools import combinations
from prefix import solve
from pysat.solvers import Cadical153

v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d_arr = 257 + 2 * v_arr
use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
bits = {f"q{15+i}": (v_arr >> i) & 1 for i in range(7)}
acc = (1 << 27) + u_arr
for t in range(18, 8, -1):
    bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

def check_displacement_lb(in_names, out_name):
    """Exact displacement-space lower bound as in diagnostic-invsqrt.md!
    Find max dim D of subspace of GF(2)^n such that every nonzero displacement delta in V
    has two legal pairs (x, x^delta) and (y, y^delta) with opposite output differences!
    Then min products >= ceil(D / 2).
    """
    keys = np.zeros(len(v_arr), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm] << j
    mp = {}
    for k, val in zip(keys, bits[out_name]):
        mp[int(k)] = int(val)
    pts = sorted(mp.keys())
    n = len(in_names)
    # For each nonzero delta in 1..(1<<n)-1, check if BOTH diff=0 and diff=1 occur!
    good_deltas = set()
    for d in range(1, 1 << n):
        s0 = False; s1 = False
        for p in pts:
            q = p ^ d
            if q in mp:
                if mp[p] == mp[q]: s0 = True
                else: s1 = True
                if s0 and s1:
                    good_deltas.add(d)
                    break
    # Check if ALL 2^n - 1 nonzero deltas are good!
    print(f"  {out_name} on {in_names} (cares={len(pts)}): good_deltas = {len(good_deltas)} / {(1<<n)-1}")
    # Find largest subspace contained in good_deltas U {0} (greedy/exact check for dim n, n-1, ...)
    if len(good_deltas) == (1 << n) - 1:
        print(f"    FULL {n}-dim displacement space! => min products >= {(n+1)//2} (strictly > {(n-1)//2})!")
        return n
    # Find max dim subspace via simple backtracking up to dim n-1
    best_basis = []
    def search(basis, span):
        nonlocal best_basis
        if len(basis) > len(best_basis):
            best_basis = list(basis)
        start = basis[-1] + 1 if basis else 1
        # Only need to find dim up to n-1; sample candidates
        for d in range(start, 1 << n):
            if d not in good_deltas or d in span: continue
            if all((d ^ s) in good_deltas for s in span if s):
                new_span = span | {d ^ s for s in span}
                search(basis + [d], new_span)
                if len(best_basis) >= n - 1:
                    return
    search([], {0})
    dim = len(best_basis)
    print(f"    Max displacement subspace dim >= {dim} => min products >= {(dim+1)//2}!")
    return dim

print("=== 1. Displacement-space lower bounds ===")
check_displacement_lb(["q16","w19","w20","w21","w22","w23","w24","w25"], "q17")
check_displacement_lb(["q16","q18","w19","w20","w21","w22","w23","w24","w25"], "q17")
check_displacement_lb(["q15","q16","q17","q18","q19","q20","q21","w20"], "w21")

print("\n=== 2. Check q17 slice complexity by (w25, w24) ===")
for w25 in (0, 1):
    for w24 in (0, 1):
        m = (bits["w25"] == w25) & (bits["w24"] == w24)
        if not np.any(m): continue
        in6 = ["q16","w19","w20","w21","w22","w23"]
        keys = np.zeros(int(m.sum()), dtype=np.int64)
        for j, nm in enumerate(in6): keys |= bits[nm][m] << j
        mp = {int(k): int(val) for k, val in zip(keys, bits["q17"][m])}
        pts = sorted(mp.keys()); mm = len(pts); one = (1 << mm) - 1
        cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(6)]
        tt = sum(mp[pt] << i for i, pt in enumerate(pts))
        cols_all = []
        for deg in range(7):
            for comb in combinations(range(6), deg):
                vv = one
                for j in comb: vv &= cs[j]
                cols_all.append(vv)
            if solve(cols_all, tt) is not None:
                print(f"  q17 | w25={w25},w24={w24}: cares={mm:2d}, min_deg={deg}")
                break
