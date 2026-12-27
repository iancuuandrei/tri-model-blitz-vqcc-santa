# SPDX-License-Identifier: Apache-2.0
"""Fast search for Q1(1) & Q2(r) conjunctions on pre_ext (FOLD_K) and post (unscale)."""
import random, time
import numpy as np
from oracle import words
from rare import cols
from class_opt import one_product
from scale import projection
from prefix import solve
from logic import factors

def pack(a):
    return int.from_bytes(np.packbits(a.astype(np.uint8), bitorder='little'), 'little')

def build_signals():
    x = np.arange(1, 256, dtype=np.int64)
    k, q, P, u, y, r = words(x, 'root')
    v = q - 128
    pre = cols(P, 19) + cols(v, 7)
    fj = one_product([w[:63] for w in pre], (x[:63] > 3).astype(int))
    pre_ext = pre + [projection(pre, fj)]
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    return k, pre_ext, post

def find_best_q1_1(bits, n_trials=40000, seed=101):
    """Return top Q1(1) forms (L0 ^ (A & (L0 ^ L1))) = 1 on all 63 ones, killing max zeros."""
    n = len(bits)
    bp = [pack(w) for w in bits]
    one255 = (1 << 255) - 1
    ones_mask = (1 << 63) - 1
    zeros_mask = one255 ^ ones_mask
    rows = []
    for i in range(63):
        rv = 1
        for j in range(n):
            if bits[j][i]: rv |= 1 << (j + 1)
        rows.append(rv)

    def null_vecs(idxs):
        # Exact RREF over GF(2) on (n+1)-bit rows
        piv = {}
        for i in idxs:
            v0 = rows[i]
            for kb in sorted(piv, reverse=True):
                if (v0 >> kb) & 1:
                    v0 ^= piv[kb]
            if v0:
                b = v0.bit_length() - 1
                for kb in list(piv):
                    if (piv[kb] >> b) & 1:
                        piv[kb] ^= v0
                piv[b] = v0
        fvs = [j for j in range(n + 1) if j not in piv]
        out = []
        for fv in fvs:
            vec = 1 << fv
            for b, rv in piv.items():
                if (rv >> fv) & 1: vec |= 1 << b
            out.append(vec)
        return out

    def eval_vec(vec):
        val = one255 if (vec & 1) else 0
        for j in range(n):
            if (vec >> (j + 1)) & 1: val ^= bp[j]
        return val

    rng = random.Random(seed)
    top = []  # (killed, A_mask, L0_vec, L1_vec, q1_val)
    seen_q1 = set()
    min_top = 0

    for trial in range(n_trials):
        m = rng.getrandbits(n)
        if not m: continue
        A_val = 0
        mm = m
        while mm:
            j = (mm & -mm).bit_length() - 1
            A_val ^= bp[j]
            mm ^= 1 << j
        # Count ones in A_val & ones_mask
        a_ones = A_val & ones_mask
        c1 = a_ones.bit_count()
        c0 = 63 - c1
        # Need BOTH c0 and c1 small enough to likely have nullspace (< n+1 = 28 or 31),
        # or actually check rank when c0 <= n+3 and c1 <= n+3
        if c0 == 0 or c1 == 0: continue
        s0 = [i for i in range(63) if not ((a_ones >> i) & 1)]
        s1 = [i for i in range(63) if (a_ones >> i) & 1]
        nv0 = null_vecs(s0)
        nv1 = null_vecs(s1)
        if not nv0 and not nv1: continue
        # Include 0 vector (trivial branch) when the other side has null vectors
        l0_cands = [0] + nv0[:4] + ([nv0[0] ^ nv0[1]] if len(nv0) >= 2 else [])
        l1_cands = [0] + nv1[:4] + ([nv1[0] ^ nv1[1]] if len(nv1) >= 2 else [])
        notA = one255 ^ A_val
        for L0v in l0_cands:
            L0_val = eval_vec(L0v)
            k0 = (notA & L0_val & zeros_mask)
            for L1v in l1_cands:
                if L0v == 0 and L1v == 0: continue
                L1_val = eval_vec(L1v)
                neg = k0 | (A_val & L1_val & zeros_mask)
                killed = neg.bit_count()
                if killed > min_top:
                    q1_val = one255 ^ ((notA & L0_val) | (A_val & L1_val))
                    assert (q1_val & ones_mask) == ones_mask
                    if q1_val not in seen_q1:
                        seen_q1.add(q1_val)
                        top.append((killed, m, L0v, L1v, q1_val))
                        top.sort(key=lambda t: -t[0])
                        if len(top) > 15:
                            top.pop()
                            min_top = top[-1][0]
    return top

def search_q2(bits, q1_val, r_target, n_trials=4000, seed=7):
    """Given q1_val (1 on all 63 ones), search for r_target-product Q2 matching y_m on q1_val."""
    n = len(bits)
    bp = [pack(w) for w in bits]
    one255 = (1 << 255) - 1
    y_m = (1 << 63) - 1
    surv_zeros = (q1_val & ~y_m).bit_count()
    rng = random.Random(seed)
    base_cols = [one255 & q1_val] + [c & q1_val for c in bp]
    for trial in range(n_trials):
        masks = [(rng.getrandbits(n), rng.getrandbits(1)) for _ in range(r_target)]
        cols_q = list(base_cols)
        for m, p in masks:
            L = one255 if p else 0
            mm = m
            while mm:
                j = (mm & -mm).bit_length() - 1
                L ^= bp[j]
                mm ^= 1 << j
            Lq = L & q1_val
            for c in bp:
                cols_q.append(Lq & c)
        sol = solve(cols_q, y_m)
        if sol is not None:
            return masks, sol, trial + 1
    return None

def search_q2_1(bits, q1_val, n_trials=10000, seed=7):
    """Exact 1-product Q2 on the surviving rows of q1_val (like class_opt.one_product)."""
    n = len(bits)
    bp = [pack(w) for w in bits]
    one255 = (1 << 255) - 1
    y_m = (1 << 63) - 1
    rng = random.Random(seed)
    for trial in range(n_trials):
        m = rng.getrandbits(n)
        if not m: continue
        L = 0
        mm = m
        while mm:
            j = (mm & -mm).bit_length() - 1
            L ^= bp[j]
            mm ^= 1 << j
        m0 = q1_val & (one255 ^ L)
        m1 = q1_val & L
        if not m0 or not m1: continue
        b0 = solve([m0] + [c & m0 for c in bp], y_m & m0)
        if b0 is None: continue
        b1 = solve([m1] + [c & m1 for c in bp], y_m & m1)
        if b1 is None: continue
        return m, b0, b1, trial + 1
    return None

def main():
    t0 = time.time()
    k, pre_ext, post = build_signals()
    for name, bits in [('pre_ext', pre_ext), ('post', post)]:
        print(f"\n=== {name} (n={len(bits)}) ===", flush=True)
        top = find_best_q1_1(bits, n_trials=25000, seed=123)
        for idx, (killed, m, L0v, L1v, q1_val) in enumerate(top[:8]):
            surv = 192 - killed
            print(f"  top[{idx}]: killed={killed}/192 (surv={surv}, rows={63+surv}) A={m} L0={L0v} L1={L1v}", flush=True)
        # Try Q2(1), Q2(2), Q2(3) on top Q1(1) candidates!
        for r_try in (1, 2, 3, 4):
            found = False
            for idx, (killed, m, L0v, L1v, q1_val) in enumerate(top[:5]):
                if r_try == 1:
                    res = search_q2_1(bits, q1_val, n_trials=8000, seed=7+idx)
                    if res is not None:
                        print(f"  *** FOUND {name} Q1(1) & Q2(1) on top[{idx}] (surv={192-killed}) in {res[3]} trials! ***", flush=True)
                        print(f"      Q1=(A={m}, L0={L0v}, L1={L1v}) Q2_mask={res[0]}", flush=True)
                        found = True
                        break
                else:
                    n_tr = 4000 if r_try == 2 else (1500 if r_try == 3 else 200)
                    res = search_q2(bits, q1_val, r_try, n_trials=n_tr, seed=17+idx)
                    if res is not None:
                        print(f"  *** FOUND {name} Q1(1) & Q2({r_try}) on top[{idx}] (surv={192-killed}) in {res[2]} trials! ***", flush=True)
                        print(f"      Q1=(A={m}, L0={L0v}, L1={L1v}) Q2_masks={res[0]}", flush=True)
                        found = True
                        break
            if found and r_try <= 2:
                break
    print(f"\nElapsed: {time.time()-t0:.2f}s", flush=True)

if __name__ == '__main__':
    main()
