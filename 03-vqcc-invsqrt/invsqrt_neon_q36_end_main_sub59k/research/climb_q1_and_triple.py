# SPDX-License-Identifier: Apache-2.0
"""1) Find exact Q1(1)&Q2(1)&Q3(1) on pre (26b) and pre_ext (27b).
2) Hill-climb A for Q1(1) on post (30b) and pre_ext (27b) to hit Q1(1)&Q2(3)!"""
import random, time
import numpy as np
from oracle import words
from rare import cols
from class_opt import one_product
from scale import projection
from prefix import solve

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
    return k, pre, pre_ext, post

def make_helper(bits):
    n = len(bits)
    bp = [pack(w) for w in bits]
    one255 = (1 << 255) - 1
    ones_mask = (1 << 63) - 1
    zeros_mask = one255 ^ ones_mask
    rows = [1 | sum((1 << (j + 1)) for j in range(n) if bits[j][i]) for i in range(63)]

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
        return [(1 << fv) | sum((1 << b) for b, rv in piv.items() if (rv >> fv) & 1) for fv in fvs]

    def eval_vec(vec):
        val = one255 if (vec & 1) else 0
        for j in range(n):
            if (vec >> (j + 1)) & 1: val ^= bp[j]
        return val

    def max_in_span(nvs, mask, max_enum=10):
        d = len(nvs)
        if d == 0: return 0, 0, 0
        ev = [eval_vec(v) for v in nvs]
        mv = [v & mask for v in ev]
        best_c, best_code, best_val = 0, 0, 0
        if d <= max_enum:
            cm = cv = code = 0
            for g in range(1, 1 << d):
                b = (g & -g).bit_length() - 1
                code ^= 1 << b; cm ^= mv[b]; cv ^= ev[b]
                c = cm.bit_count()
                if c > best_c: best_c, best_code, best_val = c, code, cv
        else:
            rng = random.Random(1)
            for _ in range(1 << max_enum):
                code = rng.getrandbits(d)
                if not code: continue
                cm = cv = 0; cc = code
                while cc:
                    b = (cc & -cc).bit_length() - 1; cm ^= mv[b]; cv ^= ev[b]; cc ^= 1 << b
                c = cm.bit_count()
                if c > best_c: best_c, best_code, best_val = c, code, cv
            cm = best_val & mask
            imp = True
            while imp:
                imp = False
                for b in range(d):
                    nm = cm ^ mv[b]; c = nm.bit_count()
                    if c > best_c:
                        best_c, cm, best_code, best_val = c, nm, best_code ^ (1 << b), best_val ^ ev[b]
                        imp = True
        Lv = 0
        for b, nv in enumerate(nvs):
            if (best_code >> b) & 1: Lv ^= nv
        return best_c, Lv, best_val

    def eval_A(m, target_zeros):
        A_val = 0; mm = m
        while mm:
            j = (mm & -mm).bit_length() - 1; A_val ^= bp[j]; mm ^= 1 << j
        a_ones = A_val & ones_mask
        c1 = a_ones.bit_count()
        if c1 == 0 or c1 == 63: return 0, 0, 0, one255
        s0 = [i for i in range(63) if not ((a_ones >> i) & 1)]
        s1 = [i for i in range(63) if (a_ones >> i) & 1]
        nv0 = null_vecs(s0)
        nv1 = null_vecs(s1)
        if not nv0 and not nv1: return 0, 0, 0, one255
        notA = one255 ^ A_val
        k0, L0v, val0 = max_in_span(nv0, notA & target_zeros, max_enum=9)
        k1, L1v, val1 = max_in_span(nv1, A_val & target_zeros, max_enum=9)
        q1_val = one255 ^ ((notA & val0) | (A_val & val1))
        assert (q1_val & ones_mask) == ones_mask
        return k0 + k1, L0v, L1v, q1_val

    return n, bp, one255, ones_mask, zeros_mask, eval_A

def search_q2(bits, q1_val, r_target, n_trials=1500, seed=7):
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
                j = (mm & -mm).bit_length() - 1; L ^= bp[j]; mm ^= 1 << j
            Lq = L & q1_val
            for c in bp: cols_q.append(Lq & c)
        sol = solve(cols_q, y_m)
        if sol is not None:
            return masks, sol, trial + 1
    return None

def hill_climb_q1(bits, target_zeros, n_restarts=80, max_steps=60, seed=42):
    n, bp, one255, ones_mask, zeros_mask, eval_A = make_helper(bits)
    rng = random.Random(seed)
    tgt_cnt = target_zeros.bit_count()
    best_all = (-1, None)
    for r in range(n_restarts):
        # Start from best of 30 random seeds
        cur_m = 0; cur_k = -1; cur_info = None
        for _ in range(30):
            m = rng.getrandbits(n)
            if not m: continue
            kk, L0, L1, qv = eval_A(m, target_zeros)
            if kk > cur_k:
                cur_k, cur_m, cur_info = kk, m, (m, L0, L1, qv)
        # 1-bit flip hill climb
        for step in range(max_steps):
            if cur_k == tgt_cnt: break
            improved = False
            order = list(range(n))
            rng.shuffle(order)
            for b in order:
                nm = cur_m ^ (1 << b)
                if not nm: continue
                kk, L0, L1, qv = eval_A(nm, target_zeros)
                if kk > cur_k:
                    cur_k, cur_m, cur_info = kk, nm, (nm, L0, L1, qv)
                    improved = True
                    break
            if not improved:
                break
        if cur_k > best_all[0]:
            best_all = (cur_k, cur_info)
            if cur_k == tgt_cnt:
                return best_all
    return best_all

def main():
    t0 = time.time()
    k, pre, pre_ext, post = build_signals()
    one255 = (1 << 255) - 1
    zeros_mask = one255 ^ ((1 << 63) - 1)

    # 1. Hill climb Q1(1) on post (30b) to kill >= 132/192 zeros -> Q1(1) & Q2(3)!!
    print("=== 1. Hill-climb Q1(1) on POST (30b) ===", flush=True)
    best_k, info = hill_climb_q1(post, zeros_mask, n_restarts=100, seed=101)
    m, L0, L1, qv = info
    surv = 192 - best_k
    print(f"POST best Q1(1): killed={best_k}/192 (surv={surv}, rows={63+surv}) A={m} L0={L0} L1={L1}", flush=True)
    for r_try in (2, 3):
        res = search_q2(post, qv, r_try, n_trials=2000 if r_try == 3 else 500, seed=7)
        if res is not None:
            print(f"*** FOUND POST Q1(1) & Q2({r_try}) in {res[2]} trials! ***", flush=True)
            print(f"    Q1=({m}, {L0}, {L1}) Q2_masks={res[0]}", flush=True)
            break

    # 2. Hill climb Q1(1) on PRE_EXT (27b) to hit Q1(1) & Q2(3)!!
    print("\n=== 2. Hill-climb Q1(1) on PRE_EXT (27b) ===", flush=True)
    best_k2, info2 = hill_climb_q1(pre_ext, zeros_mask, n_restarts=100, seed=202)
    m2, L02, L12, qv2 = info2
    surv2 = 192 - best_k2
    print(f"PRE_EXT best Q1(1): killed={best_k2}/192 (surv={surv2}, rows={63+surv2}) A={m2} L0={L02} L1={L12}", flush=True)
    res2 = search_q2(pre_ext, qv2, 3, n_trials=2000, seed=7)
    if res2 is not None:
        print(f"*** FOUND PRE_EXT Q1(1) & Q2(3) in {res2[2]} trials! ***", flush=True)
        print(f"    Q1=({m2}, {L02}, {L12}) Q2_masks={res2[0]}", flush=True)

    # 3. Greedy 3-way Q1(1) & Q2(1) & Q3(1) on PRE (26b)!
    print("\n=== 3. Greedy Q1(1)&Q2(1)&Q3(1) on PRE (26b) ===", flush=True)
    k1, i1 = hill_climb_q1(pre, zeros_mask, n_restarts=40, seed=301)
    rem1 = i1[3] & zeros_mask
    print(f"  Q1 killed {k1}/192, rem={rem1.bit_count()}", flush=True)
    k2, i2 = hill_climb_q1(pre, rem1, n_restarts=40, seed=302)
    rem2 = rem1 & i2[3]
    print(f"  Q2 killed {k2}/{rem1.bit_count()}, rem={rem2.bit_count()}", flush=True)
    k3, i3 = hill_climb_q1(pre, rem2, n_restarts=60, seed=303)
    rem3 = rem2 & i3[3]
    print(f"  Q3 killed {k3}/{rem2.bit_count()}, rem={rem3.bit_count()}", flush=True)
    if rem3 == 0:
        print(f"*** FOUND EXACT PRE (26b) Q1(1)&Q2(1)&Q3(1)!! ***", flush=True)
        print("  Q1:", i1[:3], flush=True)
        print("  Q2:", i2[:3], flush=True)
        print("  Q3:", i3[:3], flush=True)
    print(f"\nElapsed: {time.time()-t0:.2f}s", flush=True)

if __name__ == '__main__':
    main()
