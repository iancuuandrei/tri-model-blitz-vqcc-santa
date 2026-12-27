# SPDX-License-Identifier: Apache-2.0
"""Flipped-order search for [k>=8] = Q_small(rank=1) & Q_big(rank=2 or 3) -> 10.50 T or 11.50 T in unscale()!"""
import numpy as np, random, time
from exception import adjust_pre_div2
from folded import correction
from numeric import main
from rare import cols

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = main(q_in, u)
v = q_in - 128
post = cols(y, 25) + cols(v, 3) + cols(r, 2)
one255 = (1 << 255) - 1
C = [one255]
for col in post:
    m = 0
    for i, b in enumerate(col):
        if int(b):
            m |= 1 << i
    C.append(m)

def eval_lin(mask):
    res = 0; m = mask
    while m:
        lsb = m & -m
        res ^= C[lsb.bit_length() - 1]
        m ^= lsb
    return res

ones = [int(i) for i in np.flatnonzero(k_orig >= 8)]
ones_m = sum(1 << i for i in ones)
zeros_m = one255 ^ ones_m
C_ones = [sum((1 << ri) for ri, idx in enumerate(ones) if (cf >> idx) & 1) for cf in C]
t_ones = (1 << len(ones)) - 1

def find_q_small(surv_zeros_m, rng, trials=2000):
    """Find Q_small(rank=1) = L0 ^ (A & B) that is 1 on ones_m and 0 on surv_zeros_m!"""
    rows = ones + [i for i in range(255) if (surv_zeros_m >> i) & 1]
    C_sub = [sum((1 << ri) for ri, idx in enumerate(rows) if (cf >> idx) & 1) for cf in C]
    t_sub = (1 << len(ones)) - 1  # 1 on ones, 0 on surv_zeros!
    # Wait: pick random A, solve L0 ^ (A & B) == t_sub on rows (62 unknowns vs len(rows) eqs)!
    # If len(rows) <= 62 (wait: ones=63, so len(rows) = 63 + surv_z >= 64!),
    # 62 unknowns vs (63 + surv_z) eqs has success prob 2^(-(1 + surv_z)) per random A!!
    # So for surv_z <= 12, 2^13 = 8192 trials solves in ~0.5s!!
    base_piv = {}
    for j in range(31):
        w = C_sub[j]; m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in base_piv: base_piv[p] = (w, m); break
            w ^= base_piv[p][0]; m ^= base_piv[p][1]
    for tr in range(trials):
        A_m = rng.randrange(1, 1 << 31)
        A_sub = 0; mm = A_m
        while mm:
            lsb = mm & -mm; A_sub ^= C_sub[lsb.bit_length() - 1]; mm ^= lsb
        piv = dict(base_piv)
        for j in range(31):
            w = A_sub & C_sub[j]
            if not w: continue
            m = 1 << (31 + j)
            while w:
                p = w.bit_length() - 1
                if p not in piv: piv[p] = (w, m); break
                w ^= piv[p][0]; m ^= piv[p][1]
        z = t_sub; sol = 0; ok = True
        while z:
            p = z.bit_length() - 1
            if p not in piv: ok = False; break
            z ^= piv[p][0]; sol ^= piv[p][1]
        if ok:
            L0_m = sol & ((1 << 31) - 1); B_m = sol >> 31
            q_val = eval_lin(L0_m) ^ (eval_lin(A_m) & eval_lin(B_m))
            assert (q_val & ones_m) == ones_m and (q_val & surv_zeros_m) == 0
            return tr + 1, L0_m, A_m, B_m
    return None

def search_q_big_first(rk_big, max_sec=8.0, seed=7):
    rng = random.Random(seed)
    t0 = time.time()
    best_s = 999
    best_data = None
    it = 0
    while time.time() - t0 < max_sec:
        it += 1
        Us = [rng.randrange(1, 1 << 31) for _ in range(rk_big)]
        piv = {}; nulls = []
        # 31*(1+rk_big) unknowns vs 63 eqs on ones!
        cols_ones = list(C_ones)
        U_fulls = [eval_lin(um) for um in Us]
        for um in Us:
            uv = 0; mm = um
            while mm:
                lsb = mm & -mm; uv ^= C_ones[lsb.bit_length() - 1]; mm ^= lsb
            for j in range(31):
                cols_ones.append(uv & C_ones[j])
        for j, w in enumerate(cols_ones):
            m = 1 << j
            while w:
                p = w.bit_length() - 1
                if p not in piv: piv[p] = (w, m); break
                w ^= piv[p][0]; m ^= piv[p][1]
            else:
                nulls.append(m)
        z = t_ones; sol = 0; ok = True
        while z:
            p = z.bit_length() - 1
            if p not in piv: ok = False; break
            z ^= piv[p][0]; sol ^= piv[p][1]
        if not ok: continue
        # Build zero-row evaluation for sol and nulls
        def eval_sol_zeros(s):
            q = eval_lin(s & ((1 << 31) - 1))
            for ui, uf in enumerate(U_fulls):
                vm = (s >> (31 * (ui + 1))) & ((1 << 31) - 1)
                q ^= uf & eval_lin(vm)
            return q & zeros_m
        q_base = eval_sol_zeros(sol)
        nvecs = []
        for nv in nulls:
            qn = eval_sol_zeros(nv)
            if qn: nvecs.append((qn, nv))
        # Fast greedy + 2-opt descent on nullspace!
        for _ in range(4):
            q_run = q_base; s_run = sol
            for qn, nv in nvecs:
                if rng.getrandbits(1): q_run ^= qn; s_run ^= nv
            imp = True
            while imp:
                imp = False
                for qn, nv in nvecs:
                    if (q_run ^ qn).bit_count() < q_run.bit_count():
                        q_run ^= qn; s_run ^= nv; imp = True
            cnt = q_run.bit_count()
            if cnt < best_s:
                best_s = cnt
                best_data = (Us, s_run, q_run)
                print(f"  [rk_big={rk_big}] it={it} t={time.time()-t0:.2f}s surv={cnt}/192 (null_dim={len(nvecs)})", flush=True)
                if cnt <= (10 if rk_big == 3 else 18):
                    res = find_q_small(q_run, rng, trials=15000 if cnt <= 10 else 4000)
                    if res is not None:
                        tr, l0, am, bm = res
                        q_big_l0 = s_run & ((1 << 31) - 1)
                        Vs = [(s_run >> (31 * (ui + 1))) & ((1 << 31) - 1) for ui in range(rk_big)]
                        print(f"  >>> SOLVED [k>=8] = Q_small(1) & Q_big({rk_big})!! ({tr} trials, {time.time()-t0:.2f}s)", flush=True)
                        print(f"      Q_small = (L0={l0}, A={am}, B={bm})", flush=True)
                        print(f"      Q_big   = (L0={q_big_l0}, Us={Us}, Vs={Vs})", flush=True)
                        return True
    print(f"[rk_big={rk_big}] finished {it} iters, best surv={best_s}", flush=True)
    if best_data and best_s <= 14:
        Us, s_run, q_run = best_data
        res = find_q_small(q_run, rng, trials=30000)
        if res is not None:
            tr, l0, am, bm = res
            q_big_l0 = s_run & ((1 << 31) - 1)
            Vs = [(s_run >> (31 * (ui + 1))) & ((1 << 31) - 1) for ui in range(rk_big)]
            print(f"  >>> SOLVED [k>=8] = Q_small(1) & Q_big({rk_big})!! ({tr} trials)", flush=True)
            print(f"      Q_small = (L0={l0}, A={am}, B={bm})", flush=True)
            print(f"      Q_big   = (L0={q_big_l0}, Us={Us}, Vs={Vs})", flush=True)
            return True
    return False

search_q_big_first(3, max_sec=8.0, seed=7)
search_q_big_first(2, max_sec=10.0, seed=9)
