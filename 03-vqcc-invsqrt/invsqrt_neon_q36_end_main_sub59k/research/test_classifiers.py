# SPDX-License-Identifier: Apache-2.0
"""Test lower-Toffoli classifiers for PRE and POST (k>=8 on x=1..255)."""
import numpy as np, random
from itertools import combinations
from newproj import signals, rank2
from scale import projection
from class_opt import one_product
from prefix import solve

k, pre, post = signals()
aux = one_product([w[:63] for w in pre], np.arange(1, 64) > 3)
pre_full = pre + [projection(pre, aux)]
target = (k >= 8).astype(int)

def pack(a):
    return int.from_bytes(np.packbits(np.asarray(a, dtype=np.uint8), bitorder='little'), 'little')

def test_conjunction(name, bits, y, n_trials=4000):
    """Search Q1 (r1 products) & Q2 (r2 products) where Q1=1 on all 63 ones, Q2 separates remaining."""
    b = [pack(c) for c in bits]
    n = len(b)
    y_m = pack(y)
    one = (1 << len(y)) - 1
    zeros = one ^ y_m
    rng = random.Random(42)

    # First: check how many zeros a 1-product or 2-product Q1 (with Q1=1 on all 63 ones) can kill!
    # Wait: if Q1 = A ^ L1*R1 ^ L2*R2, fixing L1, L2 gives a linear system on the 63 ones + chosen zeros!
    # Even better: we want Q1 & y_m == y_m, i.e., Q1 = 1 on all 63 ones, and Q1 = 0 on as many zeros as possible!
    for r1 in (1, 2, 3):
        best_rem = 999
        best_q1 = None
        for t in range(n_trials):
            Ls = []
            for _ in range(r1):
                m = rng.getrandbits(n)
                v = 0
                for i in range(n):
                    if m >> i & 1: v ^= b[i]
                if rng.getrandbits(1): v ^= one
                Ls.append(v)
            # Basis columns: [one] + b + [L & c for L in Ls for c in b]
            cols = [one] + b + [L & c for L in Ls for c in b]
            # Restrict to 63 ones + random subset of zeros!
            z_idx = [i for i in range(len(y)) if not y[i]]
            rng.shuffle(z_idx)
            # Try to force as many zeros as possible to 0 while all 63 ones are 1
            # Do incremental Gaussian elimination on rows (points) or simply pick target_z zeros!
            # Actually, solve() does column-basis! Let's pack only the selected points.
            nz = min(len(z_idx), len(cols) - 63 - 2)
            if nz < 0: continue
            sel_z = z_idx[:nz]
            sel = [i for i in range(len(y)) if y[i]] + sel_z
            mask_sel = sum(1 << i for i in sel)
            # Compress cols to mask_sel? No, solve() works on arbitrary bitmasks!
            c_sub = [c & mask_sel for c in cols]
            sol = solve(c_sub, y_m)
            if sol is None: continue
            q1 = 0
            for j, c in enumerate(cols):
                if sol >> j & 1: q1 ^= c
            assert (q1 & y_m) == y_m
            rem = (q1 & zeros).bit_count()
            if rem < best_rem:
                best_rem = rem
                best_q1 = (Ls, sol, q1)
        print(f'{name} r1={r1}: best surviving zeros = {best_rem} (total active = {63 + best_rem})', flush=True)
        if best_q1 is not None:
            # Test how many products r2 are needed on the surviving (63 + best_rem) points!
            q1 = best_q1[2]
            active_mask = q1 # includes all 63 ones and best_rem zeros
            for r2 in (1, 2, 3):
                found = False
                for t in range(3000):
                    Ls2 = []
                    for _ in range(r2):
                        m = rng.getrandbits(n)
                        v = 0
                        for i in range(n):
                            if m >> i & 1: v ^= b[i]
                        if rng.getrandbits(1): v ^= one
                        Ls2.append(v)
                    cols2 = [(one & active_mask)] + [c & active_mask for c in b] + [(L & c) & active_mask for L in Ls2 for c in b]
                    sol2 = solve(cols2, y_m)
                    if sol2 is not None:
                        print(f'  -> FOUND {name} Q1({r1}) & Q2({r2})! Total Q1+Q2={r1+r2} (+1 AND = {r1+r2+1})!', flush=True)
                        found = True
                        break
                if found:
                    break

def test_lowrank_quad(name, bits, y, n_trials=2000):
    """Test direct low-rank quadratic with random r fixed L's."""
    b = [pack(c) for c in bits]
    n = len(b)
    y_m = pack(y)
    one = (1 << len(y)) - 1
    rng = random.Random(123)
    for r in (6, 7):
        for t in range(n_trials):
            Ls = []
            for _ in range(r):
                m = rng.getrandbits(n)
                v = 0
                for i in range(n):
                    if m >> i & 1: v ^= b[i]
                Ls.append(v)
            cols = [one] + b + [L & c for L in Ls for c in b]
            sol = solve(cols, y_m)
            if sol is not None:
                print(f'{name} direct quadratic r={r}: FOUND at trial {t}!', flush=True)
                break
        else:
            print(f'{name} direct quadratic r={r}: not found in {n_trials}', flush=True)

test_conjunction('POST', post, target, n_trials=1500)
test_conjunction('PRE', pre_full, target, n_trials=1500)
test_lowrank_quad('POST', post, target, n_trials=500)
test_lowrank_quad('PRE', pre_full, target, n_trials=500)
