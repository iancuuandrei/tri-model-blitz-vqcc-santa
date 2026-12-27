#!/usr/bin/env python3
"""
10-second check of ZERO-HELD-WIRE m=7 delta/d:
  1. F4_L8_L8 lvl1 (s=[0,0,0,1,2,3,4,5]) -> ALREADY held1=0, held2=0 in div_stages.py!
  2. F4_L8_L8 lvl2 (s=[0,0,0,0,1,2,3,4]) -> 2x smaller tail error!
  with hw H1 (k_lo=7, 3-bit q) AND exact Circ FE Toffoli count @ cap=35!
  3. Also check BM_init (m=7) signs, w[21..24], v7[6..1] cascade, and f3=[k>=8] unparking!
"""
import os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from kit import Circ, Sim
import norm_root as NR
import div_stages as DS
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
from lp_solver import solve_lp_w26

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 7
Q, _ = ref_root(n, m)
d = 2 * Q + 1
v7 = Q - 128
delta = n - 16 * d * d
eps = delta.astype(np.float64) / (16.0 * d.astype(np.float64) ** 2)
u_lin_ex = -0.5 * eps * (2.0 ** 26)

# Hardware H1(m=7, k_lo=7, T=11b): 3*S11 + 2*S10 + 1*S9 + t5 + cub5 (4 bits!)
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
hq = (3 * S11 + 2 * S10 + 1 * S9 + ((T11 >> 5) & 1) + 1) >> 1
k5 = T11 >> 6
cub5 = np.array([0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,2,2,2,3,3,3,4,5,5,6,6,7,8,9,9], dtype=np.int64)
h_hw = np.stack([hq + cub5[k5], np.maximum(hq - cub5[k5], 0)], axis=0)

for nm, s1, s2 in (
    ("F4_L8_L8 lvl1 (held=0!)", [0,0,0,1,2,3,4,5], [0,0,0,1,2,3,4,5]),
    ("F4_L8_L8 lvl2 (2x acc!)", [0,0,0,0,1,2,3,4], [0,0,0,0,1,2,3,4]),
    ("F4_L8_L8 mix12         ", [0,0,0,0,1,2,3,4], [0,0,0,1,2,3,4,5]),
):
    _, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
    v1_p = v1 - (k >= 8).astype(np.int64)
    _, v2 = nr_div_line(v1_p, d, 10, s2, F_shift=0)
    U = -(v2 + 1) >> 1
    eU = np.abs(U.astype(np.float64) - u_lin_ex)
    s_u = (U < 0).astype(np.int64)
    T_u = np.where(U < 0, ~U, U)
    mx = int((U + h_hw[s_u, T_u >> 7]).max())
    sh = min(0, (1 << 18) - 1 - mx)
    U_tot = U + np.maximum(h_hw[s_u, T_u >> 7] + sh, 0)
    print(f"\n--- {nm}: max|U-u_lin|={eU.max():.3f}, sh={sh}, U_tot=[{U_tot.min()},{U_tot.max()}] ---", flush=True)
    for bt in (4, 5):
        Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        lp33 = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7, free_offset=True)
        print(f"  bt={bt} (33r): raw={lp33['raw_worst_ratio']:.3f}x, LP33={lp33['final_margin']:+.3e}, C33={lp33['c_rot']:.2f}", flush=True)

# Verify actual Circ F4_L8_L8 lvl1 at cap=35 (BOTH without AND with f3 parked at DIV2!)
print("\n=== Actual Circ F4_L8_L8 lvl1 (m=7, cap=35) ===", flush=True)
rng = np.random.default_rng(77)
xs = np.unique(np.concatenate([np.arange(1, 200, dtype=np.int64), rng.integers(1, MAX_X+1, 2000, dtype=np.int64)]))
s1 = [0, 0, 0, 1, 2, 3, 4, 5]
s2 = [0, 0, 0, 1, 2, 3, 4, 5]
rel1, rel2 = DS.derive_f4_lvl1_relations(m=7, F1=4, a1=9, s1=s1, a2=10, s2=s2)
print("  relations:", rel1, rel2, flush=True)

n_ref, k_ref = ref_norm(xs)
Q_ref, _ = ref_root(n_ref, 7)
d_ref = 2 * Q_ref + 1
delta_ref = n_ref - 16 * d_ref * d_ref
_, v1_r = nr_div_line(delta_ref, d_ref, 9, s1, F_shift=4)
_, v2_r = nr_div_line(v1_r, d_ref, 10, s2, F_shift=0)
U_r = -(v2_r + 1) >> 1

for park_f3 in (False, True):
    c = Circ(n_fixed=22, cap=35)
    X = list(range(22))
    c.tag("NORM")
    F_w = NR.st_norm(c, X)
    c.tag("ROOT")
    NR.st_root_exact(c, X, 7)
    c.tag("CENTRE")
    NR.st_centre(c, X, 7)
    v = X[15:22]
    c.tag("DIV1")
    R1 = {4 + i: X[i] for i in range(15)}
    dig1, ord1, u1 = DS.st_div_line(c, R1, v, 7, 9, s1, x2=0, lazy_lo=0)
    known1 = [dig1[k_] for k_ in ord1] + list(v)
    clr1 = DS.apply_affine_cleanup(c, rel1, known1, u1)
    c.tag("DIV2")
    fw = clr1[0]
    if len(clr1) > 1: c.free_(clr1[1:])
    R2 = DS.build_div2_input_odd(c, dig1, ord1, fw)
    if park_f3:
        # Park f3 = [k >= 8] into R2[0] (just test wire/toffoli impact; f3 freed during DIV2!)
        c.cx(F_w[3], R2[0])
        c.free_([F_w[3]])  # placeholder for HMR(f3)
    dig2, ord2, u2 = DS.st_div_line(c, R2, v, 7, 10, s2, x2=0, lazy_lo=0)
    known2 = [dig2[k_] for k_ in ord2] + list(v)
    clr2 = DS.apply_affine_cleanup(c, rel2, known2, u2)
    c.free_(clr2)
    n2 = len(ord2)
    U_full = [dig2[ord2[n2 - 1 - j]] for j in range(n2)]
    c.x(U_full[n2 - 1])
    c.cx(U_full[n2 - 2], U_full[n2 - 1])
    c.free_([U_full[n2 - 1]])
    live_u = c.live
    fwd = list(c.ops)
    c.tag("UNDO")
    c.ops.extend(Circ.mirror_blocks(fwd, c.blocks))
    if not park_f3:
        sim = Sim(len(xs), c.next, seed=5)
        sim.set_word(X, xs)
        sim.run(fwd)
        assert np.array_equal(sim.get_word(U_full[:-1], signed=True), U_r)
        sim.run(c.ops, start=len(fwd))
        assert np.array_equal(sim.get_word(X), xs)
        assert not sim.sign.any()
    print(f"  park_f3={str(park_f3):5s}: peak={c.peak}q, live_at_U={live_u} ({35-live_u} clean for H1!), "
          f"total_FE={c.toffolis_exp():.1f}, stages={c.stage_counts()}, peaks={c.stage_peaks}", flush=True)
