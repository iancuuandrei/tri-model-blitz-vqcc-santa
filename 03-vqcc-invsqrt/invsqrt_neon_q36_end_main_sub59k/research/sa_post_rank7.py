# SPDX-License-Identifier: Apache-2.0
"""1. Extract exact reproducible seed/witness for PRE_plus2 = Q1(2) & Q2(3) (saves -2 T in FOLD_K rev!).
2. Simulated annealing for SINGLE rank-7 (or rank-6!) quadratic POST (saves -1..-2 T in unscale with 0 extra wires!).
3. Also search for Q1(2) & Q2(2) via greedy zero-minimization on POST & PRE_plus2!
"""
import numpy as np, random, time
from itertools import combinations
from newproj import signals, rank2
from scale import projection
from class_opt import one_product
from prefix import solve
from logic import factors

k, pre, post = signals()
aux = one_product([w[:63] for w in pre], np.arange(1, 64) > 3)
fi = one_product([w[:63] for w in pre], (k[:63] != 9).astype(int))
pre_plus2 = pre + [projection(pre, aux), projection(pre, fi)]
target = (k >= 8).astype(int)

def pack(a):
    return int.from_bytes(np.packbits(np.asarray(a, dtype=np.uint8), bitorder='little'), 'little')

# --- Part 1: Fast bilinear SA for SINGLE r-product quadratic POST (r=7, n=30)! ---
# Model: y = c0 ^ sum_i a_i x_i ^ sum_{p=1}^r L_p(x) * R_p(x), where L_p is a linear form (n+1 bits).
# Given L_1..L_r, solve linear system [1, x_0..x_{n-1}, L_p & x_j] for c0, a, R_p!
# How to score L_1..L_r smoothly?
# Build the 255 x M matrix (over GF(2)) as 255 rows of M-bit integers (actually M=241 cols of 255-bit ints).
# Better: row-reduce the 255 rows -> find max subset of consistent rows?
# EVEN FASTER: solve on the first `rank` independent rows (via column pivot elimination on 255-bit ints!),
# wait: if we eliminate columns (255-bit ints), each pivot b corresponds to a row bit b!
# When we reduce y against all pivots:
#   y_rem = residual on non-pivot bits!
#   Wait: y_rem == 0 IFF the system is 100% CONSISTENT (EXACT SOLUTION FOUND!!)!
#   And `y_rem.bit_count()` IS THE EXACT NUMBER OF ERRORS ON THE NON-PIVOT ROWS (0 .. 35)!
#   To make it even smoother & unbiased, shuffle row order OR take min Hamming distance!
#   Actually just `y_rem.bit_count()` on a FIXED row order (wait: pivot rows depend on L, so `y_rem.bit_count()`
#   is exact Hamming error of the particular solution `x` produced by setting free variables to 0 -> wait:
#   there are NO free row-residuals, wait: `cols` has ~220 pivots out of 255 rows, so `y_rem` has at most 35 bits set,
#   and `y_rem == 0` iff solvable!).

def sa_single_quad(name, bits, y, r=7, steps=4000, seed=42):
    b = [pack(c) for c in bits]
    n = len(b); y_m = pack(y); one = (1 << len(y)) - 1
    base = [one] + b
    # Pre-eliminate base (31 pivots):
    base_piv = {}
    for j, col in enumerate(base):
        v = col
        while v:
            bit = v.bit_length() - 1
            if bit in base_piv: v ^= base_piv[bit]
            else: base_piv[bit] = v; break
    # Reduce y_m against base_piv:
    y_red = y_m
    while y_red:
        bit = y_red.bit_length() - 1
        if bit in base_piv: y_red ^= base_piv[bit]
        else: break
    # Actually reduce ALL bits of y_m against base_piv (top-down!):
    def reduce_vec(v, piv):
        # Note: piv keys are bit positions; reduce top-down
        x = v
        # Fast loop over set bits of x from MSB to LSB? Better: iterate sorted piv keys?
        # Wait: bit_length() only checks highest set bit; we want residual on ALL non-pivot bits!
        res = 0
        while x:
            bit = x.bit_length() - 1
            if bit in piv:
                x ^= piv[bit]
            else:
                res |= 1 << bit
                x ^= 1 << bit
        return res

    # Reduce base_piv to RREF so reducing any col is fast, or just keep top-down dict
    def eval_L(L_masks):
        # Compute L vectors
        Ls = []
        for m, p in L_masks:
            v = one if p else 0
            mm = m
            while mm:
                j = (mm & -mm).bit_length() - 1; v ^= b[j]; mm ^= 1 << j
            Ls.append(v)
        # Incremental pivot insertion starting from base_piv!
        piv = dict(base_piv)
        for L in Ls:
            for c in b:
                v = L & c
                while v:
                    bit = v.bit_length() - 1
                    if bit in piv: v ^= piv[bit]
                    else: piv[bit] = v; break
        rem = reduce_vec(y_m, piv)
        return rem.bit_count(), len(piv)

    rng = random.Random(seed)
    L_masks = [(rng.getrandbits(n), rng.getrandbits(1)) for _ in range(r)]
    cur_err, cur_rk = eval_L(L_masks)
    best_err = cur_err; best_L = list(L_masks)
    t0 = time.time()
    print(f'SA {name} r={r}: init err={cur_err} (rank={cur_rk}/255)', flush=True)
    for step in range(1, steps + 1):
        # Mutate 1 bit of 1 L_i
        idx = rng.randrange(r)
        m, p = L_masks[idx]
        bit = rng.randrange(n + 1)
        if bit == n: nm, np_ = m, p ^ 1
        else: nm, np_ = m ^ (1 << bit), p
        old = L_masks[idx]
        L_masks[idx] = (nm, np_)
        err, rk = eval_L(L_masks)
        # Accept if better or equal, or with small SA temperature
        T = max(0.3, 3.0 * (1.0 - step / steps))
        if err <= cur_err or rng.random() < np.exp((cur_err - err) / T):
            cur_err = err
            if err < best_err:
                best_err = err; best_L = list(L_masks)
                print(f'  step={step:4d} ({time.time()-t0:.1f}s): NEW BEST err={best_err} (rank={rk})', flush=True)
                if best_err == 0:
                    print(f'  >>> FOUND EXACT {r}-PRODUCT {name}!! L={best_L}', flush=True)
                    return best_L
        else:
            L_masks[idx] = old
    print(f'SA {name} r={r} done ({time.time()-t0:.1f}s): best_err={best_err}', flush=True)
    return None

sa_single_quad('POST', post, target, r=7, steps=3000, seed=42)
sa_single_quad('POST', post, target, r=7, steps=3000, seed=99)
sa_single_quad('PRE_plus2', pre_plus2, target, r=7, steps=3000, seed=42)
