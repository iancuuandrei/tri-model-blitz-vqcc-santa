#!/usr/bin/env python3
"""Design m=6 H1 (nb=12 L=8 and nb=11 L=9) with REAL algebraic quadratic+cubic formula (matching invsqrt_fc2_patch_h1c),
check chi exactness (in & out) and exact 3.13M LP margin, AND check ANF complexity of m=6 retire functions!"""
import json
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

# Generate m=6 F1=5 std (ZERO level rows!)
s1_5 = [0, 0, 1, 2, 3, 4, 5]
_, q1_5, _ = DC.div_trace(delta6 << 5, d6, 12, s1_5)
_, P5, _ = DC.div_trace(q1_5, d6, 12, s1_5)
y5 = -((P5 + 1) >> 1)  # 21-bit signed!

print("=== PART 1: EXACT ALGEBRAIC H1 FORMULA AT m=6 F1=5 std (L=8, nb=12 AND L=9, nb=11) ===", flush=True)
# Exact formula for h(y) = 3 * y^2 / 2^28 + 5 * y^3 / 2^55 + 35 * y^4 / 2^81 (in units of U)!
# For L=8: y = 256*T + L, T in [-4096, 4095], s = (T < 0), Tf = (s ? ~T : T) & 4095 (nb = 12 bits: Tf[0..11])
# Note: (T + 0.5)^2 = (Tf + 0.5)^2!
# In units of U: 3 * (256*(Tf + 0.5))^2 / 2^28 = 3 * (Tf + 0.5)^2 / 2^12
# In HALF-UNITS (*2): 3 * (Tf + 0.5)^2 / 2^11 = 3 * (sum_i 2^{2i} Tf_i + 2 sum_{i<j} 2^{i+j} Tf_i Tf_j + Tf + 0.25) / 2^11
# Using 2 Tf_i Tf_j = Tf_i + Tf_j - (Tf_i ^ Tf_j):
#   sum_{i<j} 2^{i+j} (Tf_i + Tf_j) = sum_i (2^{12} - 1 - 2^i) 2^i Tf_i
#   So linear term in Tf_i = 3 * 2^{12} * 2^i / 2^11 * Tf_i = 6 * 2^i Tf_i = 6 * Tf (HALF-UNITS)!!
#   And pair term = - sum_{i<j} (3 * 2^{i+j-11}) (Tf_i ^ Tf_j) (HALF-UNITS)!!
# WHOA!! CHECK THAT WEIGHT FORMULA:
#   i+j >= 11: 3 * 2^{i+j-11} = 2^{i+j-11} + 2^{i+j-10}  (EXACT INTEGER HALF-UNITS!)
#   i+j == 10: 1.5 half-units (approx as 1 or 2!)
#   i+j == 9 : 0.75 half-units (approx as 1!)
#   i+j <= 8 : <= 0.375 half-units (drop!)
for Lbits, nb, pcut in [(8, 12, 10), (8, 12, 11), (9, 11, 8), (9, 11, 9)]:
    T = y5 >> Lbits
    L_in = y5 & ((1 << Lbits) - 1)
    s = (T < 0).astype(np.int64)
    Tf = np.where(s == 1, ~T, T) & ((1 << nb) - 1)
    yt = (T.astype(np.float64) + 0.5) * float(1 << Lbits)
    h_id = RM.f_ideal(yt) - yt
    # Exact algebraic half-unit quadratic A(Tf):
    # Scale factor: 3 * 2^{2*Lbits} / 2^27 (in half-units) = 3 * 2^{2*Lbits - 27}
    # Since nb + Lbits = 20: 2*Lbits - 27 + nb = Lbits - 7 -> lin = 3 * 2^{Lbits - 7} * Tf!
    # Wait: for L=8: 2*8 - 27 + 12 = +1 -> lin = 6 * Tf!
    #       for L=9: 2*9 - 27 + 11 = +2 -> lin = 12 * Tf!
    lin_mul = 3 << (Lbits - 7)
    sh_pair = 27 - 2 * Lbits  # L=8 -> 11; L=9 -> 9
    A = lin_mul * Tf
    npairs = 0
    for j in range(nb):
        for i in range(j):
            if i + j >= sh_pair:
                w = 3 << (i + j - sh_pair)
                A = A - w * (((Tf >> i) ^ (Tf >> j)) & 1)
                npairs += 1
            elif i + j >= pcut:
                # 1.5 -> 1 (or 2 for top half)
                w = 1
                A = A - w * (((Tf >> i) ^ (Tf >> j)) & 1)
                npairs += 1
    # Cubic + quartic table on top 5 bits of Tf (32 entries!) + sign s (5 bits + s!)
    t5 = Tf >> (nb - 5)
    # Build ideal residual table on (t5, s) = 64 entries (5-bit or 6-bit unsigned!)
    h_quad = A >> 1
    res_f = h_id - h_quad
    tab = np.zeros((2, 32), dtype=np.int64)
    for si in (0, 1):
        for ti in range(32):
            m = (s == si) & (t5 == ti)
            if m.any():
                tab[si, ti] = int(round(res_f[m].mean()))
    h_alg = h_quad + tab[s, t5]
    err_alg = h_alg - h_id
    U = y5 + h_alg
    Ls = L_in + h_alg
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
    print(f"  L={Lbits} nb={nb} pcut={pcut} (npairs={npairs:2d}, tab=[{tab.min()},{tab.max()}]): max|h-id|={np.abs(err_alg).max():.2f} C=[{C.min()},{C.max()}] inj={inj} | 33r mg={mg33:11.0f} ({s33}) | 32r mg={mg32:11.0f} ({s32})", flush=True)

    # Check chi(C >> 1) exactness on (top k bits of Tf, top 2 bits of Lpp, c0) BOTH in and out!
    if mg33 > 0:
        s_out = (Tp < 0).astype(np.int64)
        Tf_out = np.where(s_out == 1, ~Tp, Tp) & ((1 << nb) - 1)
        ch_tgt = C >> 1
        l_top2 = Lpp >> (Lbits - 2)
        for ktop in (5, 6, 7):
            z_in = Tf >> (nb - ktop)
            z_out = Tf_out >> (nb - ktop)
            key_in = (z_in << 3) | (l_top2 << 1) | c0
            key_out = (z_out << 3) | (l_top2 << 1) | c0
            def conf(keys, vals):
                u, inv = np.unique(keys, return_inverse=True)
                mx = np.full(len(u), -1, dtype=np.int64); mn = np.full(len(u), 999, dtype=np.int64)
                np.maximum.at(mx, inv, vals); np.minimum.at(mn, inv, vals)
                return int((mx != mn).sum())
            print(f"    chi ktop={ktop} ({ktop+3}b -> {int(ch_tgt.max()).bit_length()}b): conf_in={conf(key_in, ch_tgt)} conf_out={conf(key_out, ch_tgt)} conf_both={conf(np.concatenate([key_in, key_out]), np.concatenate([ch_tgt, ch_tgt]))}", flush=True)

print("\n=== PART 2: EXACT ANF OF m=6 RETIRE FUNCTIONS (w24, w23, w22, q21, q20, q19, q18) ===", flush=True)
# Using L=8 pcut=10 Y (or exact ideal Y5)
T5 = y5 >> 8
yt5 = (T5.astype(np.float64) + 0.5) * 256.0
U5 = y5 + np.round(RM.f_ideal(yt5) - yt5).astype(np.int64)
Y5 = RM.main_rows(U5, d6, 6, 5, 1, "zero")
v6 = (d6 >> 1) & 63

def anf_stats(in_bits, target, in_names):
    r = len(in_bits)
    code = np.zeros(len(target), dtype=np.int64)
    for i, b in enumerate(in_bits):
        code |= b.astype(np.int64) << i
    u, idx = np.unique(code, return_index=True)
    # Check conflict
    mx = np.zeros(len(u), dtype=np.int64); mn = np.ones(len(u), dtype=np.int64)
    _, inv = np.unique(code, return_inverse=True)
    np.maximum.at(mx, inv, target); np.minimum.at(mn, inv, target)
    if (mx != mn).any():
        return f"CONFLICT({int((mx!=mn).sum())})"
    # Minimal support by greedy drop
    keep = list(range(r))
    for i in range(r):
        cand = [j for j in keep if j != i]
        c2 = np.zeros(len(u), dtype=np.int64)
        for p, j in enumerate(cand):
            c2 |= ((u >> j) & 1) << p
        u2, inv2 = np.unique(c2, return_inverse=True)
        mx2 = np.zeros(len(u2), dtype=np.int64); mn2 = np.ones(len(u2), dtype=np.int64)
        np.maximum.at(mx2, inv2, mx); np.minimum.at(mn2, inv2, mx)
        if not (mx2 != mn2).any():
            keep = cand
    # Compute ANF degree (with unseen entries = 0, AND check minimum degree via GF(2)!)
    rk = len(keep)
    c2 = np.zeros(len(u), dtype=np.int64)
    for p, j in enumerate(keep):
        c2 |= ((u >> j) & 1) << p
    u2, idx2 = np.unique(c2, return_index=True)
    y2 = mx[idx2]
    # Find min ANF degree over don't-cares!
    import itertools
    min_deg = rk
    for deg in range(1, rk + 1):
        mons = [()] + [cmb for d_ in range(1, deg + 1) for cmb in itertools.combinations(range(rk), d_)]
        M = np.zeros((len(u2), len(mons) + 1), dtype=np.uint8)
        for j, ms in enumerate(mons):
            col = np.ones(len(u2), dtype=np.uint8)
            for q in ms:
                col &= ((u2 >> q) & 1).astype(np.uint8)
            M[:, j] = col
        M[:, -1] = y2.astype(np.uint8)
        piv = 0
        for col in range(len(mons)):
            sel = np.flatnonzero(M[piv:, col]) + piv
            if not len(sel): continue
            M[[piv, sel[0]]] = M[[sel[0], piv]]
            oth = np.flatnonzero(M[:, col]); oth = oth[oth != piv]
            M[oth] ^= M[piv]
            piv += 1
            if piv == M.shape[0]: break
        if not ((M[:, :-1].sum(axis=1) == 0) & (M[:, -1] == 1)).any():
            min_deg = deg
            break
    return f"support({rk})={[in_names[j] for j in keep]} pats={len(u2)}/{1<<rk} min_deg={min_deg}"

v_cols = [((v6 >> i) & 1) for i in range(6)]
v_names = [f"q{16+i}" for i in range(6)]
w_cols = {b: ((Y5 >> b) & 1) for b in range(19, 26)}

for wb in (25, 24, 23, 22):
    print(f"  w{wb}: " + anf_stats(v_cols + [w_cols[wb - 1]], w_cols[wb], v_names + [f"w{wb-1}"]), flush=True)
for qi in (5, 4, 3, 2, 1):
    # q(16+qi) from w20..w25 and lower v (q16..q(15+qi))
    ins = [w_cols[b] for b in range(20, 26)] + v_cols[:qi]
    inm = [f"w{b}" for b in range(20, 26)] + v_names[:qi]
    print(f"  q{16+qi}: " + anf_stats(ins, v_cols[qi], inm), flush=True)

print(f"\nDone in {time.time()-t0:.1f}s", flush=True)
