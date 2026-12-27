# SPDX-License-Identifier: Apache-2.0
"""Separable max-weight nullspace search for Q1(1) & Q2(r) on pre_ext and post,
plus 3-way Q1(1) & Q2(1) & Q3(1) on pre_ext!"""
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

def max_weight_in_span(vecs_eval, mask, max_enum=10):
    """Find combo of vecs_eval maximizing (val & mask).bit_count()."""
    d = len(vecs_eval)
    if d == 0:
        return 0, 0, 0
    # Masked versions
    mv = [v & mask for v in vecs_eval]
    best_c = 0
    best_idx = 0
    best_val = 0
    if d <= max_enum:
        # Gray code enumeration of all 2^d - 1 combos!
        cur_m = 0
        cur_v = 0
        cur_code = 0
        for g in range(1, 1 << d):
            bit = (g & -g).bit_length() - 1
            cur_code ^= 1 << bit
            cur_m ^= mv[bit]
            cur_v ^= vecs_eval[bit]
            c = cur_m.bit_count()
            if c > best_c:
                best_c = c
                best_idx = cur_code
                best_val = cur_v
    else:
        # Random sample + greedy hill climb
        rng = random.Random(1)
        for _ in range(1 << max_enum):
            code = rng.getrandbits(d)
            if not code: continue
            cm = 0; cv = 0; cc = code
            while cc:
                b = (cc & -cc).bit_length() - 1
                cm ^= mv[b]; cv ^= vecs_eval[b]; cc ^= 1 << b
            c = cm.bit_count()
            if c > best_c:
                best_c = c; best_idx = code; best_val = cv
        # Greedy 1-bit polish
        cm = best_val & mask
        improved = True
        while improved:
            improved = False
            for b in range(d):
                nm = cm ^ mv[b]
                c = nm.bit_count()
                if c > best_c:
                    best_c = c; cm = nm; best_idx ^= 1 << b; best_val ^= vecs_eval[b]
                    improved = True
    return best_c, best_idx, best_val

def find_strong_q1(bits, n_trials=40000, seed=2026):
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
        piv = {}
        for i in idxs:
            v0 = rows[i]
            for kb in sorted(piv, reverse=True):
                if (v0 >> kb) & 1: v0 ^= piv[kb]
            if v0:
                b = v0.bit_length() - 1
                for kb in list(piv):
                    if (piv[kb] >> b) & 1: piv[kb] ^= v0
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

    def combine_vecs(nvs, code):
        v = 0
        for b, nv in enumerate(nvs):
            if (code >> b) & 1: v ^= nv
        return v

    rng = random.Random(seed)
    top = []
    seen = set()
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
        a_ones = A_val & ones_mask
        c1 = a_ones.bit_count()
        c0 = 63 - c1
        if c0 == 0 or c1 == 0: continue
        # Favor splits where BOTH sides have nullspace (c0, c1 near 31, or asymmetric)
        s0 = [i for i in range(63) if not ((a_ones >> i) & 1)]
        s1 = [i for i in range(63) if (a_ones >> i) & 1]
        nv0 = null_vecs(s0)
        nv1 = null_vecs(s1)
        if not nv0 and not nv1: continue
        notA = one255 ^ A_val
        ev0 = [eval_vec(v) for v in nv0]
        ev1 = [eval_vec(v) for v in nv1]
        k0, idx0, val0 = max_weight_in_span(ev0, notA & zeros_mask, max_enum=8)
        k1, idx1, val1 = max_weight_in_span(ev1, A_val & zeros_mask, max_enum=8)
        killed = k0 + k1
        if killed > min_top:
            q1_val = one255 ^ ((notA & val0) | (A_val & val1))
            assert (q1_val & ones_mask) == ones_mask
            assert (q1_val & zeros_mask).bit_count() == 192 - killed
            if q1_val not in seen:
                seen.add(q1_val)
                L0v = combine_vecs(nv0, idx0)
                L1v = combine_vecs(nv1, idx1)
                top.append((killed, m, L0v, L1v, q1_val))
                top.sort(key=lambda t: -t[0])
                if len(top) > 100:
                    top.pop()
                    min_top = top[-1][0]
    return top

def search_q2(bits, q1_val, r_target, n_trials=2000, seed=7):
    n = len(bits)
    bp = [pack(w) for w in bits]
    one255 = (1 << 255) - 1
    y_m = (1 << 63) - 1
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

def main():
    t0 = time.time()
    k, pre_ext, post = build_signals()
    one255 = (1 << 255) - 1
    ones_mask = (1 << 63) - 1
    zeros_mask = one255 ^ ones_mask

    for name, bits in [('post', post), ('pre_ext', pre_ext)]:
        print(f"\n=== {name} (n={len(bits)}) ===", flush=True)
        top = find_strong_q1(bits, n_trials=30000, seed=2026)
        for idx, (killed, m, L0v, L1v, q1_val) in enumerate(top[:8]):
            print(f"  top[{idx}]: killed={killed}/192 (surv={192-killed}, rows={63+192-killed}) A={m} L0={L0v} L1={L1v}", flush=True)

        # Check pairs and triples of Q1(1)s!
        best_pair = (999, None)
        for i in range(len(top)):
            qi = top[i][4] & zeros_mask
            for j in range(i + 1, len(top)):
                rem = (qi & top[j][4]).bit_count()
                if rem < best_pair[0]:
                    best_pair = (rem, (i, j))
        print(f"  Best pair of Q1(1): surv={best_pair[0]} zeros, idxs={best_pair[1]}", flush=True)

        # Check greedy 3rd Q1(1) from pool
        bi, bj = best_pair[1]
        rem2 = top[bi][4] & top[bj][4] & zeros_mask
        best_tri = (999, None)
        for t in range(len(top)):
            rem = (rem2 & top[t][4]).bit_count()
            if rem < best_tri[0]:
                best_tri = (rem, (bi, bj, t))
        print(f"  Best triple of Q1(1): surv={best_tri[0]} zeros, idxs={best_tri[1]}", flush=True)

        # Try Q2(r) for r = 2, 3, 4 on best single Q1(1)
        for r_try in (2, 3, 4):
            found = False
            for idx in range(min(8, len(top))):
                killed, m, L0v, L1v, q1_val = top[idx]
                n_tr = 1500 if r_try == 2 else (500 if r_try == 3 else 50)
                res = search_q2(bits, q1_val, r_try, n_trials=n_tr, seed=100+idx)
                if res is not None:
                    print(f"  *** FOUND {name} Q1(1) & Q2({r_try}) on top[{idx}] (surv={192-killed}) in {res[2]} trials! ***", flush=True)
                    print(f"      Q1=(A={m}, L0={L0v}, L1={L1v})", flush=True)
                    print(f"      Q2_masks={res[0]}", flush=True)
                    found = True
                    break
            if found:
                break

        # Also check Q2(1) on top pair (for pre_ext 3-way Q1(1) & Q2(1) & Q3(1))
        if name == 'pre_ext':
            q12 = top[bi][4] & top[bj][4]
            res = search_q2(bits, q12, 1, n_trials=2000, seed=55)
            if res is not None:
                print(f"  *** FOUND pre_ext Q1(1)&Q2(1)&Q3(1) in {res[2]} trials! ***", flush=True)
                print(f"      Q1={top[bi][1:4]}", flush=True)
                print(f"      Q2={top[bj][1:4]}", flush=True)
                print(f"      Q3_masks={res[0]}", flush=True)

    print(f"\nElapsed: {time.time()-t0:.2f}s", flush=True)

if __name__ == '__main__':
    main()
