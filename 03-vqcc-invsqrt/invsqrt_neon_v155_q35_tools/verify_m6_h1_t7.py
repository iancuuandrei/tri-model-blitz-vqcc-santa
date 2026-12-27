#!/usr/bin/env python3
"""Verify algebraic H1_m6 (nb=12, L=8) with 7-bit cubic table (t7 = Tf>>5) for BOTH:
  (A) m=6 F1=5 std (ZERO level rows, c0 held)
  (B) m=6 F1=4 ex  (parity slot -> ZERO held c0!)
Also check chi(C >> 1) determinism (in & out) and u(T) degree for (B)!
"""
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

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

t0 = time.time()
x = np.arange(1, 3133452 + 1, dtype=np.int64)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)
tgt, tol = G.target_tol(x)

def rot_eq(mg, nrot=33):
    if mg is None or mg <= 0:
        return None
    eps = math.pi * mg / 2.0 ** 64 / nrot
    return nrot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def lp_eval(Y, k_arr, N=26, drop_lsb=False):
    if Y.min() < (1 << 26) or Y.max() >= (1 << 27):
        return -1e30, False, None
    fire, ang, fixed = DC.ring_fast(Y, k_arr, N)
    if drop_lsb:
        fire = fire[1:]
        ang = ang[1:]
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire):
        tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire, rounds=80)
    return mg, conv, rot_eq(mg, fire.shape[0])

def build_h_alg(T_all, Lbits=8, nb=12, pcut=10, cbits=7):
    """Exact algebraic A(Tf)>>1 + (1-2s)*cub_tab(Tf>>(nb-cbits)) + quart_tab(Tf>>(nb-5))."""
    Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
    s = (Tt < 0).astype(np.int64)
    Tf = np.where(s == 1, ~Tt, Tt) & ((1 << nb) - 1)
    yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
    h_id = RM.f_ideal(yt) - yt

    lin_mul = 3 << (Lbits - 7)
    sh_pair = 27 - 2 * Lbits
    A = lin_mul * Tf
    npairs = 0
    for j in range(nb):
        for i in range(j):
            if i + j >= sh_pair:
                w = 3 << (i + j - sh_pair)
                A = A - w * (((Tf >> i) ^ (Tf >> j)) & 1)
                npairs += 1
            elif i + j >= pcut:
                A = A - (((Tf >> i) ^ (Tf >> j)) & 1)
                npairs += 1
    h_quad = A >> 1
    # Residual = h_id - h_quad = even_res(Tf) + (1 - 2s) * odd_res(Tf)
    # Wait: even_res is tiny quartic + dropped pairs; odd_res is cubic (5*y^3/2^55)!
    # Compute odd_res & even_res on Tt >= 0 vs Tt < 0 (same Tf):
    idx_p = (1 << nb) + Tf
    idx_n = (1 << nb) - 1 - Tf
    res = h_id - h_quad
    odd_f = 0.5 * (res[idx_p] - res[idx_n])   # function of Tf only (for T>=0)!
    even_f = 0.5 * (res[idx_p] + res[idx_n])  # function of Tf only!
    # Quantize odd_f onto cbits (Tf >> (nb - cbits)) and even_f onto 5 bits (Tf >> (nb - 5))!
    nc = 1 << cbits
    tc = Tf >> (nb - cbits)
    tq = Tf >> (nb - 5)
    seen = np.zeros(len(Tt), dtype=bool)
    seen[T_all + (1 << nb)] = True
    cub_tab = np.zeros(nc, dtype=np.int64)
    for ci in range(nc):
        m = seen & (tc == ci)
        if m.any():
            cub_tab[ci] = int(round(odd_f[m].mean()))
    q_tab = np.zeros(32, dtype=np.int64)
    for qi in range(32):
        m = seen & (tq == qi)
        if m.any():
            q_tab[qi] = int(round(even_f[m].mean()))
    h_alg = h_quad + np.where(s == 1, -1, 1) * cub_tab[tc] + q_tab[tq]
    err_seen = (h_alg - h_id)[seen]
    return h_alg, npairs, cub_tab, q_tab, float(np.abs(err_seen).max())

def check_chi(T, Tp, Lpp, c0, C, Lbits, nb):
    s_in = (T < 0).astype(np.int64)
    Tf_in = np.where(s_in == 1, ~T, T) & ((1 << nb) - 1)
    s_out = (Tp < 0).astype(np.int64)
    Tf_out = np.where(s_out == 1, ~Tp, Tp) & ((1 << nb) - 1)
    ch_tgt = C >> 1
    l_top2 = Lpp >> (Lbits - 2)
    def conf(keys, vals):
        u, inv = np.unique(keys, return_inverse=True)
        mx = np.full(len(u), -1, dtype=np.int64); mn = np.full(len(u), 999, dtype=np.int64)
        np.maximum.at(mx, inv, vals); np.minimum.at(mn, inv, vals)
        return int((mx != mn).sum())
    out = []
    for ktop in (5, 6, 7):
        z_in = Tf_in >> (nb - ktop)
        z_out = Tf_out >> (nb - ktop)
        key_in = (z_in << 3) | (l_top2 << 1) | c0
        key_out = (z_out << 3) | (l_top2 << 1) | c0
        ci = conf(key_in, ch_tgt)
        co = conf(key_out, ch_tgt)
        cb = conf(np.concatenate([key_in, key_out]), np.concatenate([ch_tgt, ch_tgt]))
        out.append(f"k={ktop}:({ci},{co},{cb})")
    return " ".join(out)

# (A) m=6 F1=5 std (ZERO level rows, c0 held)
s1_5 = [0, 0, 1, 2, 3, 4, 5]
_, q1_5, _ = DC.div_trace(delta6 << 5, d6, 12, s1_5)
_, P5, _ = DC.div_trace(q1_5, d6, 12, s1_5)
y5 = -((P5 + 1) >> 1)

print("=== (A) m=6 F1=5 std (NO level rows, NO slot) ===", flush=True)
for Lbits, nb, pcut, cbits in [(8, 12, 10, 7), (8, 12, 11, 7), (8, 12, 10, 6), (7, 13, 12, 7)]:
    T = y5 >> Lbits
    L_in = y5 & ((1 << Lbits) - 1)
    h_tab, npairs, cub_tab, q_tab, maxe = build_h_alg(T, Lbits, nb, pcut, cbits)
    h_v = h_tab[T + (1 << nb)]
    U = y5 + h_v
    Ls = L_in + h_v
    C = Ls >> Lbits
    Lpp = Ls & ((1 << Lbits) - 1)
    c0 = C & 1
    Tp = U >> Lbits
    inj = len(np.unique(U)) == len(np.unique(y5))
    Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
    mg33, _, r33 = lp_eval(Y, k6, 26, False)
    mg32, _, r32 = lp_eval(Y, k6, 26, True)
    s33 = f"{r33:.2f}" if r33 else "FAIL"
    s32 = f"{r32:.2f}" if r32 else "FAIL"
    chi_s = check_chi(T, Tp, Lpp, c0, C, Lbits, nb)
    print(f"  L={Lbits} nb={nb} pcut={pcut} cbits={cbits} (np={npairs}, cub=[{cub_tab.min()},{cub_tab.max()}], q=[{q_tab.min()},{q_tab.max()}], maxe={maxe:.2f}): C=[{C.min()},{C.max()}] inj={inj}", flush=True)
    print(f"    33r mg={mg33:11.0f} ({s33}) | 32r mg={mg32:11.0f} ({s32}) | chi {chi_s}", flush=True)

# (B) m=6 F1=4 ex ([0,0,0,0,1,2,3], parity slot -> ZERO held c0!)
s1_ex = [0, 0, 0, 0, 1, 2, 3]
_, q1_ex, _ = DC.div_trace(delta6 << 4, d6, 11, s1_ex)
_, Pex, _ = DC.div_trace(q1_ex, d6, 11, s1_ex)
yex = -((Pex + 1) >> 1)

print("\n=== (B) m=6 F1=4 ex (PARITY SLOT -> ZERO HELD c0!) ===", flush=True)
for Lbits, nb, pcut, cbits in [(8, 12, 10, 7), (7, 13, 12, 7)]:
    T = yex >> (Lbits - 1)
    L_in = (2 * yex) & ((1 << Lbits) - 1)
    h_tab, npairs, cub_tab, q_tab, maxe = build_h_alg(T, Lbits, nb, pcut, cbits)
    hnv = h_tab[T + (1 << nb)]
    t_bit = (T & 1) ^ 1
    hp = hnv + ((hnv ^ t_bit) & 1)
    U = 2 * yex + hp
    Ls = L_in + hp
    C = Ls >> Lbits
    Lpp = Ls & ((1 << Lbits) - 1)
    c0 = C & 1
    Tp = U >> Lbits
    c0_bad = int((c0 != ((Tp & 1) ^ (U & 1) ^ 1)).sum())
    inj = len(np.unique(U)) == len(np.unique(yex))
    Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
    mg33, _, r33 = lp_eval(Y, k6, 26, False)
    mg32, _, r32 = lp_eval(Y, k6, 26, True)
    s33 = f"{r33:.2f}" if r33 else "FAIL"
    s32 = f"{r32:.2f}" if r32 else "FAIL"
    chi_s = check_chi(T, Tp, Lpp, c0, C, Lbits, nb)
    print(f"  L={Lbits} nb={nb} pcut={pcut} cbits={cbits} (np={npairs}, maxe={maxe:.2f}): C=[{C.min()},{C.max()}] c0_bad={c0_bad} inj={inj}", flush=True)
    print(f"    33r mg={mg33:11.0f} ({s33}) | 32r mg={mg32:11.0f} ({s32}) | chi {chi_s}", flush=True)

print(f"\nDone in {time.time()-t0:.1f}s", flush=True)
