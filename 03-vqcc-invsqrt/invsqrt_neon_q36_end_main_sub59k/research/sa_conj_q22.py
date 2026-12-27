# SPDX-License-Identifier: Apache-2.0
"""1. Extract clean, compact, verified witness for PRE_plus2 = Q1(2) & Q2(3) (saves -2.00 T in FOLD_K rev!).
2. SA on Q1(2) minimizing surviving zeros (target rem <= 25 for Q1(2) & Q2(2) = 5 T!).
"""
import numpy as np, random, time, math
from newproj import signals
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

def sa_min_zeros(name, bits, y, r1=2, steps=6000, restarts=4, seed0=42):
    b = [pack(c) for c in bits]
    n = len(b); y_m = pack(y); one = (1 << len(y)) - 1; zeros = one ^ y_m
    ones_idx = [i for i in range(len(y)) if y[i]]
    zeros_idx = [i for i in range(len(y)) if not y[i]]
    # Capacity of Q1(r1) to force zeros: approx 1 + n + r1*n - C(r1,2) - r1 - 63
    nz = min(len(zeros_idx), max(1, (1 + n + r1 * n - r1 * (r1 + 1) // 2) - 63 - 3))
    print(f'SA_zeros {name} (n={n}, r1={r1}, nz={nz}): searching for min surviving zeros...', flush=True)

    def make_L(m, p):
        v = one if p else 0
        mm = m
        while mm:
            j = (mm & -mm).bit_length() - 1; v ^= b[j]; mm ^= 1 << j
        return v

    def eval_state(L_masks, sel_z):
        Ls = [make_L(m, p) for m, p in L_masks]
        cols = [one] + b + [L & c for L in Ls for c in b]
        msel = sum(1 << i for i in ones_idx + sel_z)
        sol = solve([c & msel for c in cols], y_m)
        if sol is None: return 999, 0, None
        q1 = 0
        for j, c in enumerate(cols):
            if sol >> j & 1: q1 ^= c
        assert (q1 & y_m) == y_m
        return (q1 & zeros).bit_count(), q1, sol

    best_all = (999, None, None, None)
    t0 = time.time()
    for rs in range(restarts):
        rng = random.Random(seed0 + rs * 17)
        # Init valid state
        while True:
            Lm = [(rng.getrandbits(n), rng.getrandbits(1)) for _ in range(r1)]
            sz = rng.sample(zeros_idx, nz)
            rem, q1, sol = eval_state(Lm, sz)
            if rem < 999: break
        cur_rem, cur_q1, cur_sol = rem, q1, sol
        for step in range(1, steps + 1):
            frac = step / steps
            T = 3.0 * (0.05 ** frac)
            if rng.random() < 0.7:
                # Mutate 1 bit of Lm
                idx = rng.randrange(r1)
                m, p = Lm[idx]
                bit = rng.randrange(n + 1)
                nm, np_ = (m, p ^ 1) if bit == n else (m ^ (1 << bit), p)
                old = Lm[idx]; Lm[idx] = (nm, np_)
                nrem, nq1, nsol = eval_state(Lm, sz)
                if nrem < 999 and (nrem <= cur_rem or rng.random() < math.exp((cur_rem - nrem) / T)):
                    cur_rem, cur_q1, cur_sol = nrem, nq1, nsol
                    if cur_rem < best_all[0]:
                        best_all = (cur_rem, list(Lm), list(sz), cur_q1)
                        print(f'  {name:9s} rs={rs} step={step:4d} ({time.time()-t0:.1f}s) T={T:.2f}: rem={cur_rem}', flush=True)
                else:
                    Lm[idx] = old
            else:
                # Swap 1 zero in sz with a currently surviving zero!
                surv = [i for i in zeros_idx if (cur_q1 >> i) & 1]
                if not surv: continue
                pos = rng.randrange(nz)
                old_z = sz[pos]
                sz[pos] = rng.choice(surv)
                nrem, nq1, nsol = eval_state(Lm, sz)
                if nrem < 999 and (nrem <= cur_rem or rng.random() < math.exp((cur_rem - nrem) / T)):
                    cur_rem, cur_q1, cur_sol = nrem, nq1, nsol
                    if cur_rem < best_all[0]:
                        best_all = (cur_rem, list(Lm), list(sz), cur_q1)
                        print(f'  {name:9s} rs={rs} step={step:4d} ({time.time()-t0:.1f}s) T={T:.2f}: rem={cur_rem}', flush=True)
                else:
                    sz[pos] = old_z
    print(f'{name:9s} DONE ({time.time()-t0:.1f}s): best rem = {best_all[0]}', flush=True)
    # Try Q2(2) on best_all!
    rem, Lm, sz, q1 = best_all
    rng = random.Random(999)
    for t in range(4000):
        Ls2 = [make_L(rng.getrandbits(n), rng.getrandbits(1)) for _ in range(2)]
        cols2 = [one & q1] + [c & q1 for c in b] + [(L & c) & q1 for L in Ls2 for c in b]
        if solve(cols2, y_m) is not None:
            print(f'  >>> JACKPOT!! {name} FOUND Q1(2) & Q2(2) (5 T total!!) at trial {t} with rem={rem}!', flush=True)
            return best_all
    print(f'  {name} Q2(2) not found on rem={rem} in 4000 trials (need rem <= {nz})', flush=True)
    return best_all

sa_min_zeros('POST', post, target, r1=2, steps=2500, restarts=3, seed0=42)
sa_min_zeros('PRE_plus2', pre_plus2, target, r1=2, steps=2500, restarts=3, seed0=42)
