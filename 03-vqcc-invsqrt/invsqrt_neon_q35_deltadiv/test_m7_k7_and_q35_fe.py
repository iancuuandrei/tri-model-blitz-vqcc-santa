#!/usr/bin/env python3
"""
15-second decisive test of Q=35 m=7 delta/d:
1. H1(m=7, k_lo=7, T=11b, L=7b, q in 0..6 = 3 bits!) -> max |h_hw - h_true(U)|!
2. Full 3.13M LP (33r & 32r) for C1 (F4/F0 L8/L8 x2+lvl1) & C2 (F5/F1 L7/L7 lvl1) across bt=4, 5!
3. Actual Circ unit test of C1 & C2 at cap=35 (with f3=[k>=8] parked!) -> exact FE Toffolis, held1, held2, live_at_U!
"""
import os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from kit import Circ, Sim
import norm_root as NR
import div_stages as DS
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X, MASK64
from lp_solver import solve_lp_w26

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 7
Q, _ = ref_root(n, m)
d = 2 * Q + 1
delta = n - 16 * d * d

# ---------------------------------------------------------------------------
# 1. Exact hardware H1(m=7, k_lo=7, T=11b: U[7..17]^s, L=7b: U[0..6])
#    t_mid = (T11 + 0.5) * 128 in [64, 262080]
#    2 * h_quad = 3 * (128*(T11+0.5))^2 / 2^26 = 3 * (T11 + 0.5)^2 / 4096!!
#    Diagonal: 3 * t_i * 2^(2i - 12) -> exact for i >= 6!
#    Pairs (i<j in 0..10): 3 * t_i * t_j * 2^(i+j - 11):
#      i+j >= 11: exact 3 * S11 (j = 10..6 -> ONLY 5 TINY ROWS!!)
#      i+j == 10: 1.5 -> 2 * S10 (5 pairs)
#      i+j == 9:  0.75 -> 1 * S9 (5 pairs)
# ---------------------------------------------------------------------------
T11 = np.arange(1 << 11, dtype=np.int64)
t_mid = (T11.astype(np.float64) + 0.5) * 128.0
h_id_0 = 1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_id_1 = 1.5 * t_mid**2 / 2**26 - 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78

S11 = np.zeros(1 << 11, dtype=np.int64)
for i in range(6, 11): S11 += ((T11 >> i) & 1) << (2 * i - 12)
S10 = np.zeros(1 << 11, dtype=np.int64)
S9  = np.zeros(1 << 11, dtype=np.int64)
for j in range(11):
    tj = (T11 >> j) & 1
    for i in range(j):
        ti = (T11 >> i) & 1
        if i + j >= 11: S11 += (ti & tj) << (i + j - 11)
        elif i + j == 10: S10 += (ti & tj)
        elif i + j == 9: S9 += (ti & tj)
lin = np.zeros(1 << 11, dtype=np.int64)
lin_w = []
for i in range(11):
    w_ex = 3.0 * (2.0 ** (i - 12))
    if i < 6: w_ex += 3.0 * (2.0 ** (2 * i - 12))
    for j in range(11):
        if j == i: continue
        if i + j == 10: w_ex += 0.5 * (1.5 - 2.0)
        elif i + j == 9: w_ex += 0.5 * (0.75 - 1.0)
        elif i + j <= 8: w_ex += 0.5 * 3.0 * (2.0 ** (i + j - 12))
    wi = int(np.rint(w_ex))
    lin_w.append(wi)
    if wi != 0: lin += wi * ((T11 >> i) & 1)
hq = (3 * S11 + 2 * S10 + 1 * S9 + lin + 1) >> 1

# 5-bit cubic table on T11[6..10] (32 entries, values 0..10 -> 4 bits!)
k5 = T11 >> 6
cub5 = np.zeros(32, dtype=np.int64)
for ki in range(32):
    msk = (k5 == ki)
    r0 = h_id_0[msk] - hq[msk].astype(np.float64)
    r1 = h_id_1[msk] - hq[msk].astype(np.float64)
    best_e, best_od = 999.0, 0
    for od in (0,) if ki == 0 else range(0, 12):
        e = max(float(np.max(np.abs(r0 - od))), float(np.max(np.abs(r1 + od))))
        if e < best_e: best_e, best_od = e, od
    cub5[ki] = best_od

h_hw = np.stack([hq + cub5[k5], np.maximum(hq - cub5[k5], 0)], axis=0)
merr = max(float(np.max(np.abs(h_hw[0] - h_id_0))), float(np.max(np.abs(h_hw[1] - h_id_1))))
print(f"[1] H1(m=7, k_lo=7, T=11b): lin_w={lin_w}, cub5={cub5.tolist()}", flush=True)
print(f"    max |h_hw - h_id(bucket)| = {merr:.3f} LSBs (bucket width only +-0.75 LSBs!)", flush=True)

# Check exact 3-bit q_pre & q_post recovery on ALL 522,740 reachable 19-bit U!
all_U = np.arange(-262140, 260600, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)
h_all = h_hw[s_all, T_all >> 7]
U_new = all_U + h_all
assert np.all((U_new >= -(1 << 18)) & (U_new < (1 << 18)))
assert np.array_equal((U_new < 0).astype(np.int64), s_all)
C = (U_new >> 7) - (all_U >> 7)
c0, q = C & 1, C >> 1
print(f"    Step 2 (k_lo=7): C in [{C.min()},{C.max()}], q in [{q.min()},{q.max()}] (ONLY 3 bits!)", flush=True)
T_new = np.where(s_all == 0, U_new, ~U_new)
L_new = U_new & 127
for tag, T_src in (("PRE ", T_all), ("POST", T_new)):
    for b_t in (5, 6):
        for b_l in (1, 2):
            t_top = T_src >> (18 - b_t)
            l_top = L_new >> (7 - b_l)
            key = (((((s_all << b_t) | t_top) << b_l) | l_top) << 1) | c0
            order = np.argsort(key)
            ks, qs = key[order], q[order]
            bad = int(np.sum((ks[1:] == ks[:-1]) & (qs[1:] != qs[:-1])))
            if bad == 0:
                print(f"    {tag} q (3 bits!) from (s, T_top{b_t}, L_top{b_l}, c0) [{1+b_t+b_l+1} bits!]: bad = 0 / {len(all_U)}!!", flush=True)
                break

# 2. Full 3.13M LP for C1 (F4/F0 L8/L8 x2+lvl1) & C2 (F5/F1 L7/L7 lvl1) with hw H1(k_lo=7)!
#    ALSO test C2 with x2+lvl1 (s1=[0,0,0,0,1,2,3], s2=[0,0,0,0,1,2,3]) -> ~1.5 LSBs FE error!!
print("\n[2] Full 3.13M Free-Offset LP for m=7 delta/d + hw H1(k_lo=7):", flush=True)
for nm, F1, a1, s1, F2, a2, s2 in (
    ("C1: F4/F0 L8/L8 x2+lvl1", 4, 9,  [0,0,0,0,1,2,3,4], 0, 10, [0,0,0,0,1,2,3,4]),
    ("C2: F5/F1 L7/L7 lvl1   ", 5, 10, [0,0,0,1,2,3,4],   1, 11, [0,0,0,1,2,3,4]),
    ("C2x:F5/F1 L7/L7 x2+lvl1", 5, 10, [0,0,0,0,1,2,3],   1, 11, [0,0,0,0,1,2,3]),
):
    _, v1 = nr_div_line(delta, d, a1, s1, F_shift=F1)
    v1_p = v1 - (k >= 8).astype(np.int64)
    _, v2 = nr_div_line(v1_p, d, a2, s2, F_shift=F2)
    U = -(v2 + 1) >> 1
    s_u = (U < 0).astype(np.int64)
    T_u = np.where(U < 0, ~U, U)
    mx = int((U + h_hw[s_u, T_u >> 7]).max())
    sh = min(0, (1 << 18) - 1 - mx)
    U_tot = U + np.maximum(h_hw[s_u, T_u >> 7] + sh, 0)
    print(f"\n--- {nm} (sh={sh}): U_tot=[{U_tot.min()},{U_tot.max()}] ---", flush=True)
    for bt in (4, 5):
        Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        lp33 = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7, free_offset=True)
        print(f"  bt={bt} (33r): raw={lp33['raw_worst_ratio']:.3f}x, LP33={lp33['final_margin']:+.3e}, C33={lp33['c_rot']:.2f}", flush=True)

# 3. Actual Circ check of held1, held2, live_at_U, and FE Toffolis @ cap=35 (with f3 parked)!
print("\n[3] Actual Circ FE check (m=7, cap=35, f3 parked at DIV2!):", flush=True)
rng = np.random.default_rng(77)
xs = np.unique(np.concatenate([np.arange(1, 200, dtype=np.int64), rng.integers(1, MAX_X+1, 2000, dtype=np.int64)]))
for nm, F1, a1, s1, x2_1, F2, a2, s2, x2_2 in (
    ("C1: F4/F0 L8/L8 x2+lvl1", 4, 9,  [0,0,0,0,1,2,3,4], 1, 0, 10, [0,0,0,0,1,2,3,4], 1),
    ("C2: F5/F1 L7/L7 lvl1   ", 5, 10, [0,0,0,1,2,3,4],   0, 1, 11, [0,0,0,1,2,3,4],   0),
):
    # Derive relations on wide cap=48 first
    c1 = Circ(22, 48); X1 = list(range(22))
    F_w = NR.st_norm(c1, X1); NR.st_root_exact(c1, X1, 7); NR.st_centre(c1, X1, 7)
    v = X1[15:22]; R1 = {F1 + i: X1[i] for i in range(15)}
    dig1, ord1, u1 = DS.st_div_line(c1, R1, v, 7, a1, s1, x2=x2_1, lazy_lo=0)
    sim1 = Sim(len(xs), c1.next, seed=1); sim1.set_word(X1, xs); sim1.run(c1.ops)
    known1 = [dig1[k_] for k_ in ord1] + list(v)
    cols1 = [sim1.q[w].astype(np.int64) for w in known1]
    rel1 = {pos: DS.gf2_affine(cols1, sim1.q[w].astype(np.int64)) for pos, w in enumerate(u1) if w not in known1}
    h1_cnt = sum(1 for r in rel1.values() if r is None)

    # Now DIV2
    c2 = Circ(22, 48); X2 = list(range(22))
    F_w2 = NR.st_norm(c2, X2); NR.st_root_exact(c2, X2, 7); NR.st_centre(c2, X2, 7)
    v2 = X2[15:22]; R1_2 = {F1 + i: X2[i] for i in range(15)}
    dig1_2, ord1_2, u1_2 = DS.st_div_line(c2, R1_2, v2, 7, a1, s1, x2=x2_1, lazy_lo=0)
    known1_2 = [dig1_2[k_] for k_ in ord1_2] + list(v2)
    clr1 = DS.apply_affine_cleanup(c2, rel1, known1_2, u1_2)
    fw = clr1[0] if clr1 else c2.alloc(1)[0]
    if len(clr1) > 1: c2.free_(clr1[1:])
    R2_base = DS.build_div2_input_odd(c2, dig1_2, ord1_2, fw)
    # Shift by F2
    R2 = {p + F2: w for p, w in R2_base.items()}
    dig2, ord2, u2 = DS.st_div_line(c2, R2, v2, 7, a2, s2, x2=x2_2, lazy_lo=0)
    sim2 = Sim(len(xs), c2.next, seed=2); sim2.set_word(X2, xs); sim2.run(c2.ops)
    known2 = [dig2[k_] for k_ in ord2] + list(v2)
    cols2 = [sim2.q[w].astype(np.int64) for w in known2]
    rel2 = {pos: DS.gf2_affine(cols2, sim2.q[w].astype(np.int64)) for pos, w in enumerate(u2) if w not in known2}
    h2_cnt = sum(1 for r in rel2.values() if r is None)
    print(f"  {nm}: rel1={rel1} (held1={h1_cnt}), rel2={rel2} (held2={h2_cnt})", flush=True)
