# SPDX-License-Identifier: Apache-2.0
"""Search Q1(1)&Q2(3/2) for [k>=8] (11.50/10.50 T vs 13.00 T) and [k==8]+[k==9] in unscale()."""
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
post = cols(y, 25) + cols(v, 3) + cols(r, 2)  # 30 cols
one255 = (1 << 255) - 1
C = [one255]
for col in post:
    m = 0
    for i, b in enumerate(col):
        if int(b):
            m |= 1 << i
    C.append(m)

def eval_lin(mask):
    res = 0
    m = mask
    while m:
        lsb = m & -m
        res ^= C[lsb.bit_length() - 1]
        m ^= lsb
    return res

def test_q2(ones_m, active_m, rk, rng, trials=800):
    rows = [i for i in range(255) if (active_m >> i) & 1]
    C_sub = [sum((1 << ri) for ri, idx in enumerate(rows) if (cf >> idx) & 1) for cf in C]
    t_sub = sum((1 << ri) for ri, idx in enumerate(rows) if (ones_m >> idx) & 1)
    base_piv = {}
    for j in range(31):
        w = C_sub[j]; m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in base_piv:
                base_piv[p] = (w, m)
                break
            w ^= base_piv[p][0]; m ^= base_piv[p][1]
    for tr in range(trials):
        Us = [rng.randrange(1, 1 << 31) for _ in range(rk)]
        piv = dict(base_piv)
        ci = 31
        for um in Us:
            uv = 0; mm = um
            while mm:
                lsb = mm & -mm
                uv ^= C_sub[lsb.bit_length() - 1]
                mm ^= lsb
            for j in range(31):
                w = uv & C_sub[j]
                if not w:
                    ci += 1
                    continue
                m = 1 << ci
                while w:
                    p = w.bit_length() - 1
                    if p not in piv:
                        piv[p] = (w, m)
                        break
                    w ^= piv[p][0]; m ^= piv[p][1]
                ci += 1
        z = t_sub; sol = 0; ok = True
        while z:
            p = z.bit_length() - 1
            if p not in piv:
                ok = False
                break
            z ^= piv[p][0]; sol ^= piv[p][1]
        if ok:
            # Verify on active_m!
            L0_m = sol & ((1 << 31) - 1)
            q2_val = eval_lin(L0_m)
            Vs = []
            for ui, um in enumerate(Us):
                vm = (sol >> (31 * (ui + 1))) & ((1 << 31) - 1)
                Vs.append(vm)
                q2_val ^= eval_lin(um) & eval_lin(vm)
            assert (q2_val & active_m) == (ones_m & active_m)
            return tr + 1, L0_m, Us, Vs
    return None

def hill_climb_q1(name, ones_idx, target_surv, max_sec=10.0, seed=123):
    ones_rows = [int(i) for i in ones_idx]
    ones_m = 0
    for i in ones_rows:
        ones_m |= 1 << i
    zeros_m = one255 ^ ones_m
    C_ones = [sum((1 << ri) for ri, idx in enumerate(ones_rows) if (cf >> idx) & 1) for cf in C]
    ones_target = (1 << len(ones_rows)) - 1
    rng = random.Random(seed)

    def eval_A(A_m):
        A_ones = 0; mm = A_m
        while mm:
            lsb = mm & -mm
            A_ones ^= C_ones[lsb.bit_length() - 1]
            mm ^= lsb
        piv = {}; nulls = []
        for j in range(62):
            w = C_ones[j] if j < 31 else (A_ones & C_ones[j - 31])
            m = 1 << j
            while w:
                p = w.bit_length() - 1
                if p not in piv:
                    piv[p] = (w, m)
                    break
                w ^= piv[p][0]; m ^= piv[p][1]
            else:
                nulls.append(m)
        z = ones_target; sol = 0
        while z:
            p = z.bit_length() - 1
            if p not in piv:
                return None
            z ^= piv[p][0]; sol ^= piv[p][1]
        A_full = eval_lin(A_m)
        L0_b = sol & ((1 << 31) - 1); B_b = sol >> 31
        q_base = (eval_lin(L0_b) ^ (A_full & eval_lin(B_b))) & zeros_m
        nvecs = []
        for nv in nulls:
            L0_n = nv & ((1 << 31) - 1); B_n = nv >> 31
            qn = (eval_lin(L0_n) ^ (A_full & eval_lin(B_n))) & zeros_m
            if qn:
                nvecs.append((qn, nv))
        if len(nvecs) <= 10:
            best_s = q_base.bit_count(); best_sol = sol
            q_run = q_base; s_run = sol
            for g in range(1, 1 << len(nvecs)):
                bit = (g & -g).bit_length() - 1
                q_run ^= nvecs[bit][0]; s_run ^= nvecs[bit][1]
                cnt = q_run.bit_count()
                if cnt < best_s:
                    best_s = cnt; best_sol = s_run
            return best_s, best_sol
        else:
            best_s = q_base.bit_count(); best_sol = sol
            for _ in range(8):
                q_run = q_base; s_run = sol
                for qn, nv in nvecs:
                    if rng.getrandbits(1):
                        q_run ^= qn; s_run ^= nv
                improved = True
                while improved:
                    improved = False
                    for qn, nv in nvecs:
                        if (q_run ^ qn).bit_count() < q_run.bit_count():
                            q_run ^= qn; s_run ^= nv; improved = True
                if q_run.bit_count() < best_s:
                    best_s = q_run.bit_count(); best_sol = s_run
            return best_s, best_sol

    t0 = time.time()
    best = (999, None, None)
    restarts = 0
    while time.time() - t0 < max_sec:
        restarts += 1
        A_m = rng.randrange(1, 1 << 31)
        res = eval_A(A_m)
        if res is None:
            continue
        cur_s, cur_sol = res
        while time.time() - t0 < max_sec:
            improved = False
            bits = list(range(31))
            rng.shuffle(bits)
            for b in bits:
                A2 = A_m ^ (1 << b)
                if not A2:
                    continue
                r2 = eval_A(A2)
                if r2 is not None and r2[0] < cur_s:
                    cur_s, cur_sol = r2; A_m = A2; improved = True
                    if cur_s < best[0]:
                        best = (cur_s, A_m, cur_sol)
                        print(f"  [{name}] t={time.time()-t0:.2f}s surv={cur_s} (total={len(ones_rows)+cur_s})", flush=True)
                    if cur_s <= target_surv:
                        break
            if not improved or cur_s <= target_surv:
                break
        if cur_s < best[0]:
            best = (cur_s, A_m, cur_sol)
            print(f"  [{name}] t={time.time()-t0:.2f}s surv={cur_s} (total={len(ones_rows)+cur_s})", flush=True)
        if best[0] <= target_surv:
            break
    cur_s, A_m, cur_sol = best
    L0_m = cur_sol & ((1 << 31) - 1); B_m = cur_sol >> 31
    q1_val = eval_lin(L0_m) ^ (eval_lin(A_m) & eval_lin(B_m))
    assert (q1_val & ones_m) == ones_m
    print(f"[{name}] DONE ({restarts} restarts, {time.time()-t0:.2f}s): surv={cur_s}, total={len(ones_rows)+cur_s}", flush=True)
    print(f"  Q1 = (L0={L0_m}, A={A_m}, B={B_m})", flush=True)
    for rk in (2, 3, 4):
        res = test_q2(ones_m, q1_val, rk, rng, trials=500)
        if res is not None:
            tr, q2_l0, Us, Vs = res
            print(f"  >>> [{name}] Q2(rank={rk}) SOLVED in {tr} trials!! L0={q2_l0}, Us={Us}, Vs={Vs}", flush=True)
            break
        else:
            print(f"  [{name}] Q2(rank={rk}): none in 500 trials", flush=True)

hill_climb_q1("k>=8", np.flatnonzero(k_orig >= 8), target_surv=56, max_sec=10.0, seed=123)
hill_climb_q1("k==8", np.flatnonzero(k_orig == 8), target_surv=39, max_sec=10.0, seed=456)
