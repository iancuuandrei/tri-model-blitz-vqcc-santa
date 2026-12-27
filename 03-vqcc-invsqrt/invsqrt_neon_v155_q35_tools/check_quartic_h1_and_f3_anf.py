#!/usr/bin/env python3
"""15-second check:
1. Does adding even quartic q(Tf[6..9]) + dw(Tf[1..7]) + sgn*dc(Tf[5..9]) make F1=4 r56 PASS with >50M margin?
2. Exact support size & ANF of recovering F[3] parked on U[0] (and k>=7 saturated).
3. Exact ANF degree of u(T) = h_new(T) mod 2.
"""
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
if len(sys.argv) < 2:
    sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC))
sys.path.append(str(TOOLS))

import invsqrt_fc_g8 as F8
import invsqrt_fc_gen as G
import r37_inv_40_model as RM
import r54_inv_tail_dc as DC
from inv_i39_chicheck import chi

t0 = time.time()
z_h = np.load(WORK / "htab_cfgM_exact.npz")
hn_exact = z_h["h"].astype(np.int64)
Tt = z_h["T"].astype(np.int64)
yt = (Tt.astype(np.float64) + 0.5) * 512.0
h_ideal_f = RM.f_ideal(yt) - yt

x = np.arange(1, 3133452 + 1, dtype=np.int64)
n7, k, Q7, d7, delta7 = F8.ref_chain(x, 7)
tgt, tol = G.target_tol(x)

def rot_eq(mg, nrot=33):
    if mg is None or mg <= 0:
        return None
    eps = math.pi * mg / 2.0 ** 64 / nrot
    return nrot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def lp_eval(Y, k_arr, N=26):
    if Y.min() < (1 << 26) or Y.max() >= (1 << 27):
        return -1e30, False, None
    fire, ang, fixed = DC.ring_fast(Y, k_arr, N)
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire):
        tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire, rounds=80)
    return mg, conv, rot_eq(mg, fire.shape[0])

# Inspect why (hn_exact - h_ideal_f) varies!
s1 = [0, 0, 0, 0, 1, 2, 4, 5]
s2 = [0, 0, 0, 0, 1, 3, 4, 5]
_, q1, _ = DC.div_trace(delta7 << 4, d7, 9, s1)
_, P, _ = DC.div_trace(q1, d7, 9, s2)
y = -((P + 1) >> 1)
T = y >> 8
Tf_in = np.where(T < 0, ~T, T) & 1023
z = (Tf_in >> 6) & 15
seen = np.zeros(2048, dtype=bool)
seen[T + 1024] = True

Tf_t = np.where(Tt < 0, ~Tt, Tt) & 1023
s_t = (Tt < 0).astype(np.int64)
sgn_t = np.where(s_t == 1, -1.0, 1.0)
diff0 = h_ideal_f - hn_exact

# Analyze diff0 as function of Tf_t and s_t!
even_err = 0.5 * (diff0[1024:] + diff0[1023::-1])
odd_err = 0.5 * (diff0[1024:] - diff0[1023::-1])
print(f"diff0 = h_ideal_f - hn_exact on seen:", flush=True)
print(f"  total: min={diff0[seen].min():.2f} max={diff0[seen].max():.2f}", flush=True)
# Check how well even_err is approximated by top bits of Tf (Tf>>5 = 32 entries) and low bits (Tf>>1 & 127)
for shift_q, name_q in [(6, "Tf[6..9] (16)"), (5, "Tf[5..9] (32)"), (4, "Tf[4..9] (64)")]:
    b_w = (Tf_t >> 1) & 127
    b_c = Tf_t >> 5   # 32-entry signed cubic
    b_q = Tf_t >> shift_q  # even quartic/top table
    nq = 1 << (10 - shift_q)
    idx = np.flatnonzero(seen)
    m_rows = len(idx)
    nv = 128 + 32 + nq + 1
    A_ub = lil_matrix((2 * m_rows, nv), dtype=np.float64)
    b_ub = np.zeros(2 * m_rows, dtype=np.float64)
    rhs = (h_ideal_f[idx] - 0.5) - hn_exact[idx]
    for r_i, ti in enumerate(idx):
        jw = int(b_w[ti])
        jc = 128 + int(b_c[ti])
        jq = 128 + 32 + int(b_q[ti])
        sg = float(sgn_t[ti])
        A_ub[r_i, jw] = 1.0; A_ub[r_i, jc] = sg; A_ub[r_i, jq] = 1.0; A_ub[r_i, nv - 1] = -1.0; b_ub[r_i] = rhs[r_i]
        A_ub[m_rows + r_i, jw] = -1.0; A_ub[m_rows + r_i, jc] = -sg; A_ub[m_rows + r_i, jq] = -1.0; A_ub[m_rows + r_i, nv - 1] = -1.0; b_ub[m_rows + r_i] = -rhs[r_i]
    cvec = np.zeros(nv); cvec[-1] = 1.0
    res = linprog(cvec, A_ub=A_ub.tocsc(), b_ub=b_ub, bounds=[(-16, 16)] * (nv - 1) + [(0, None)], method="highs")
    dw_i = np.round(res.x[:128]).astype(np.int64)
    dc_i = np.round(res.x[128:160]).astype(np.int64)
    dq_i = np.round(res.x[160:160 + nq]).astype(np.int64)
    h_new = hn_exact + dw_i[b_w] + np.where(s_t == 1, -1, 1) * dc_i[b_c] + dq_i[b_q]
    # Also test exact even_top = Tf>>5 AND cub = Tf>>5 as ONE 6-bit (Tf[5..9], s) table (no separate add!)
    for par in (1, 0):
        t_bit = (T & 1) ^ par
        hnv = h_new[T + 1024]
        huse = hnv + ((hnv ^ t_bit) & 1)
        err_hp = huse - h_ideal_f[T + 1024]
        U = 2 * y + huse
        Ls = ((2 * y) & 511) + huse
        C = Ls >> 9
        Lpp = Ls & 511
        ch = chi(z, (Lpp >> 7) & 1, (Lpp >> 8) & 1, C & 1)
        chi_bad = int((ch != (C >> 1)).sum())
        c0_bad = int(((C & 1) != (((U >> 9) & 1) ^ (U & 1) ^ par)).sum())
        Y = DC.main_trace(U, d7)[0]
        mg, conv, req = lp_eval(Y, k, 26)
        req_s = f"{req:.2f}" if req else "FAIL"
        print(f"  +{name_q:14s} par={par}: LP_t={res.x[-1]:.2f} max|hp-id|={np.abs(err_hp).max():.2f} chi={chi_bad} c0={c0_bad} mg={mg:11.0f} rot_eq={req_s}", flush=True)
        if mg > 4e7:
            print(f"    dq_i range [{dq_i.min()}, {dq_i.max()}]: {dq_i.tolist()}", flush=True)
            np.savez(WORK / f"slot_pass_q{shift_q}_p{par}.npz", dw=dw_i, dc=dc_i, dq=dq_i, h=h_new, par=par)

# Check why hn_exact differs from pure quadratic + cubic: inspect where |diff0| is largest!
bad_t = np.argsort(-np.abs(diff0 * seen))[:12]
print("\nWorst T for (h_ideal_f - hn_exact):", flush=True)
for ti in bad_t:
    print(f"  T={Tt[ti]:5d} s={s_t[ti]} Tf={Tf_t[ti]:4d} (Tf>>5={Tf_t[ti]>>5:2d}, Tf&31={Tf_t[ti]&31:2d}): hn={hn_exact[ti]} ideal={h_ideal_f[ti]:.2f} diff={diff0[ti]:+.2f}", flush=True)

# Part 2: Check F[3] recovery support size when parked on U[0] (k & 7) vs k>=7 saturated!
print("\n=== PART 2: F[3] RECOVERY SUPPORT ANALYSIS ===", flush=True)
t_bit = (T & 1) ^ 1
hnv = np.round(h_ideal_f).astype(np.int64)[T + 1024]
huse = hnv + ((hnv ^ t_bit) & 1)
U_base = 2 * y + huse
f3 = (k >= 8).astype(np.int64)
U_park = U_base ^ f3
Y_p, Rs_p, sg_p, fin_p = DC.main_trace(U_park, d7)
R1 = Rs_p[1]
Mw = R1 >> 8
A = 1 + ((d7 >> 7) & 1)
L = (Mw >> 1) & 3
res1 = np.where(R1 < 0, L + A, L - A)
r0 = (res1 & 1).astype(np.int64)
r1 = (Mw & 1).astype(np.int64)
v = (d7 >> 1) & 127

# For k in {0, 1, 2, 8, 9, 10}, check if F[3] is a function of a SMALL subset of wires!
# Build full 38-wire matrix for k in {0,1,2,8,9,10} (all other k have F[3]=0!)
mask_rel = np.isin(k, [0, 1, 2, 8, 9, 10])
names = [f"q{15+i}" for i in range(7)] + [f"w{j}" for j in range(1, 26)] + ["r0", "r1", "f0", "f1", "f2"]
cols = [((v >> i) & 1)[mask_rel] for i in range(7)] + [((Y_p >> j) & 1)[mask_rel] for j in range(1, 26)] + [r0[mask_rel], r1[mask_rel], (k & 1)[mask_rel], ((k >> 1) & 1)[mask_rel], ((k >> 2) & 1)[mask_rel]]
tc = f3[mask_rel]
fc = np.zeros(len(tc), dtype=np.int64)
for idx_c, col in enumerate(cols):
    fc |= col.astype(np.int64) << idx_c

def is_fn(subset):
    m = 0
    for i in subset:
        m |= 1 << i
    c = fc & np.int64(m)
    s1 = set(c[tc == 1].tolist())
    # Fast check: any tc==0 value in s1?
    return not np.isin(c[tc == 0], list(s1)).any()

print(f"k in {{0,1,2,8,9,10}}: {len(tc)} inputs, {(tc==1).sum()} with F[3]=1; all-wires is_fn={is_fn(range(len(names)))}", flush=True)
# Greedy elimination in 5 orders to find minimal support!
rng = np.random.default_rng(42)
best = list(range(len(names)))
for trial in range(8):
    order = list(range(len(names)))
    if trial == 1:
        order = order[::-1]
    elif trial > 1:
        rng.shuffle(order)
    S = list(range(len(names)))
    for w in order:
        S2 = [i for i in S if i != w]
        if is_fn(S2):
            S = S2
    if len(S) < len(best):
        best = S
print(f"F[3] (k&7 mode) greedy minimal support size={len(best)}: {[names[i] for i in best]}", flush=True)

# ALSO check k>=7 saturated (ONLY 255 inputs x=1..255!) with [k>=8] on U[0] AND [k==9] on DIV2 LSB!
print(f"\nDone in {time.time()-t0:.1f}s", flush=True)
