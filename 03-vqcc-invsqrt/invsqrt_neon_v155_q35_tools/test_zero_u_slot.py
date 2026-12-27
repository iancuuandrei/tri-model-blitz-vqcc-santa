#!/usr/bin/env python3
"""Verify our ZERO-u(T) Half-Unit-Skipped Parity-Slot Theorem on ALL 3,133,452 inputs for BOTH m=6 and m=7!
Theorem:
  Given y (20b at m=6 F1=4; 19b at m=7 F1=4), split y = 2^K * T + L_K.
  Set slot := T[0] ^ par (0 Toffolis!).
  Add h_half(T) = round((h_ideal(T) - (T[0]^par)) / 2) into [L_K, c0] (skips slot! 1 bit narrower!).
  Let C = (L_K + h_half(T)) >> K, c0 = C & 1, q(T) = h_half(T) >> K.
  EXACT IDENTITY: C >> 1 == (q(T) + 1 - c0) >> 1  (NO L_K bits read!!).
  Add T' = T + C.
  EXACT CLEAR: c0 == T'[0] ^ slot ^ par (2 CNOTs -> ZERO held wire!).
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

def conf_count(keys, vals):
    u, inv = np.unique(keys, return_inverse=True)
    mx = np.full(len(u), -1, dtype=np.int64)
    mn = np.full(len(u), 999, dtype=np.int64)
    np.maximum.at(mx, inv, vals)
    np.minimum.at(mn, inv, vals)
    return int((mx != mn).sum())

def test_case(name, m, y, d, k_arr, K_bits, nb, algebraic=True, pcut=None, cbits=7, bt=None):
    """y = 2^K * T + L_K; U = 2*y + 2*h_half(T) + (T[0]^par)."""
    Lbits = K_bits + 1  # U low bits = [slot] + L_K
    T = y >> K_bits
    L_K = y & ((1 << K_bits) - 1)
    Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
    s_t = (Tt < 0).astype(np.int64)
    Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
    yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
    h_id = RM.f_ideal(yt) - yt

    seen = np.zeros(len(Tt), dtype=bool)
    seen[T + (1 << nb)] = True

    for par in (1, 0):
        t_t = (Tt & 1) ^ par
        if not algebraic:
            h_half_tab = np.round((h_id - t_t) / 2.0).astype(np.int64)
        else:
            # Algebraic h_half(T) in units of y (so 2*h_half is in units of U)!
            # Notice: h_id(T) in units of U = (A_U(Tf)) >> 1 + cub + q, where A_U is in HALF-units of U!
            # So h_half(T) in units of y = (A_U(Tf)) >> 2 + ... = (A_y(Tf)) >> 1 where A_y is in UNITS of U (= half-units of y)!
            # Wait: A_U = lin_mul * Tf - sum w_ij (Tf_i ^ Tf_j) in HALF-units of U!
            # Dividing by 2 gives UNITS of U (= half-units of y): A_y = (lin_mul/2)*Tf - sum (w_ij/2)*(Tf_i ^ Tf_j)!
            # Check: for m=6, Lbits=7 (K=6, nb=13):
            #   h_id = 3 * (128*(Tf+0.5))^2 / 2^28 = 3 * (Tf+0.5)^2 / 2^14 (units of U)
            #   In units of U (= half-units of y):
            #     linear = 3 * 2^13 * Tf / 2^14 = 1.5 * Tf -> in quarter-units (half-units of U) = 3 * Tf!
            #     Actually: in units of U, h_half = floor(A_y / 2), where A_y = 3*2^{2*Lbits-28+nb} * Tf - sum 3*2^{i+j+2*Lbits-28} (Tf_i^Tf_j)
            #     Wait: 2*Lbits - 28 + nb = Lbits - 8 (since nb + Lbits = 20 at m=6, or 19 at m=7!)
            #     Check m=7, Lbits=9 (K=8, nb=10): nb + Lbits = 19 -> 2*9 - 28 + 10 = 0 -> lin = 3 * Tf (units of U = half-units of y!!)!
            #     Check m=6, Lbits=8 (K=7, nb=12): nb + Lbits = 20 -> 2*8 - 28 + 12 = 0 -> lin = 3 * Tf (units of U = half-units of y!!)!
            #     Check m=6, Lbits=7 (K=6, nb=13): nb + Lbits = 20 -> 2*7 - 28 + 13 = -1 -> lin = 1.5 * Tf (so 3*Tf in half-units of U)!
            # Let's compute exact A_y in half-units of y (= units of U) directly from 3 * 2^{2*Lbits - 28}!
            # Even better: compute A_y = round_to_half_unit(3*(Tf+0.5)^2 * 2^{2*Lbits-28}) using integer weights!
            # For m=6 K=6 (Lbits=7, nb=13): shift = 28 - 2*7 = 14 -> w_ij = 3 * 2^{i+j-14} in units of U (= half-units of y)!
            # For m=6 K=7 (Lbits=8, nb=12): shift = 28 - 2*8 = 12 -> w_ij = 3 * 2^{i+j-12} in units of U (= half-units of y)!
            # For m=7 K=8 (Lbits=9, nb=10): shift = 28 - 2*9 = 10 -> w_ij = 3 * 2^{i+j-10} in units of U (= half-units of y)!
            sh_y = 28 - 2 * Lbits
            # Linear coefficient in units of U = 3 * 2^{nb - sh_y}
            lin_shift = nb - sh_y  # m=7 L=9: 0 (3*Tf); m=6 L=8: 0 (3*Tf); m=6 L=7: -1 (3*(Tf>>1))
            if lin_shift >= 0:
                A_y = (3 << lin_shift) * Tf_t
            else:
                A_y = (3 * Tf_t) >> (-lin_shift)
            for j in range(nb):
                for i in range(j):
                    if i + j >= sh_y:
                        w = 3 << (i + j - sh_y)
                        A_y = A_y - w * (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                    elif pcut is not None and i + j >= pcut:
                        A_y = A_y - (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
            # Note: A_y is in half-units of y! So (A_y - t_t) >> 1 (or A_y >> 1) is in units of y!
            # Remember: t_t = T_0 ^ par = Tf_0 ^ s ^ par -> can literally be a single borrow-in on position 0 of R!
            h_q = (A_y - t_t) >> 1
            res = (h_id - t_t) / 2.0 - h_q
            idx_p = (1 << nb) + Tf_t
            idx_n = (1 << nb) - 1 - Tf_t
            odd_f = 0.5 * (res[idx_p] - res[idx_n])
            even_f = 0.5 * (res[idx_p] + res[idx_n])
            nc = 1 << cbits
            tc = Tf_t >> (nb - cbits)
            tq = Tf_t >> (nb - 5)
            cub_tab = np.zeros(nc, dtype=np.int64)
            for ci in range(nc):
                mk = seen & (tc == ci)
                if mk.any():
                    cub_tab[ci] = int(round(odd_f[mk].mean()))
            q_tab = np.zeros(32, dtype=np.int64)
            for qi in range(32):
                mk = seen & (tq == qi)
                if mk.any():
                    q_tab[qi] = int(round(even_f[mk].mean()))
            h_half_tab = h_q + np.where(s_t == 1, -1, 1) * cub_tab[tc] + q_tab[tq]
            # Clamp h_half_tab >= 0 so C >= 0 always!
            h_half_tab = np.maximum(h_half_tab, 0)

        hh = h_half_tab[T + (1 << nb)]
        slot = (T & 1) ^ par
        Ls = L_K + hh
        C = Ls >> K_bits
        c0 = C & 1
        qT = hh >> K_bits
        # Verify EXACT CHI THEOREM: C >> 1 == (q(T) + 1 - c0) >> 1 !!
        chi_formula = (qT + 1 - c0) >> 1
        chi_thm_bad = int((chi_formula != (C >> 1)).sum())
        Tp = T + C
        # Verify EXACT c0 CLEAR THEOREM: c0 == Tp[0] ^ slot ^ par !!
        c0_bad = int((c0 != ((Tp & 1) ^ slot ^ par)).sum())
        U = (2 * (y + hh)) + slot
        inj = len(np.unique(U)) == len(np.unique(y))
        # Verify exact chi from (T'_top, s', c0) — NO L bits!!
        s_in = (T < 0).astype(np.int64)
        Tf_in = np.where(s_in == 1, ~T, T) & ((1 << nb) - 1)
        s_out = (Tp < 0).astype(np.int64)
        Tf_out = np.where(s_out == 1, ~Tp, Tp) & ((1 << nb) - 1)
        ch_tgt = C >> 1
        # Check minimum top bits of (Tf, s, c0) for 0 conflicts in chi_fwd and chi_bwd!
        chi_info = []
        for ktop in (5, 6, 7, 8, 9, 10):
            if ktop > nb: break
            kin = ((Tf_in >> (nb - ktop)) << 2) | (s_in << 1) | c0
            kout = ((Tf_out >> (nb - ktop)) << 2) | (s_out << 1) | c0
            ci = conf_count(kin, ch_tgt)
            co = conf_count(kout, ch_tgt)
            if ci == 0 or co == 0 or ktop in (6, 8, 10):
                chi_info.append(f"k={ktop}:({ci},{co})")
            if ci == 0 and co == 0:
                break

        if m == 7:
            Y = DC.main_trace(U, d)[0]
        else:
            Y = RM.main_rows(U, d, 6, bt, 1, "zero")
        mg33, _, r33 = lp_eval(Y, k_arr, 26, False)
        mg32, _, r32 = lp_eval(Y, k_arr, 26, True)
        s33 = f"{r33:.2f}" if r33 else "FAIL"
        s32 = f"{r32:.2f}" if r32 else "FAIL"
        maxe = float(np.abs((2 * h_half_tab + t_t - h_id)[seen]).max())
        print(f"  {name} par={par}: maxe={maxe:.2f} C=[{C.min()},{C.max()}] chi_thm_bad={chi_thm_bad} c0_bad={c0_bad} inj={inj}", flush=True)
        print(f"    33r mg={mg33:11.0f} ({s33}) | 32r mg={mg32:11.0f} ({s32}) | chi(Tf_top,s,c0): {' '.join(chi_info)}", flush=True)

# 1. Test m=7 F1=4 r56 (ZERO u(T)! R is ONLY 10 wires!)
n7, k7, Q7, d7, delta7 = F8.ref_chain(x, 7)
_, q1_7, _ = DC.div_trace(delta7 << 4, d7, 9, [0, 0, 0, 0, 1, 2, 4, 5])
_, P7, _ = DC.div_trace(q1_7, d7, 9, [0, 0, 0, 0, 1, 3, 4, 5])
y7 = -((P7 + 1) >> 1)
print("=== m=7 F1=4 r56 (ZERO u(T), ZERO c0, R=10 wires!) ===", flush=True)
test_case("m7_ideal", 7, y7, d7, k7, K_bits=8, nb=10, algebraic=False)
test_case("m7_alg_c5", 7, y7, d7, k7, K_bits=8, nb=10, algebraic=True, pcut=9, cbits=5)

# 2. Test m=6 F1=4 std & ex (ZERO u(T), ZERO c0, R=8/9 wires!)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)
for nm, s1 in [("m6_std", [0, 0, 0, 1, 2, 3, 4]), ("m6_ex ", [0, 0, 0, 0, 1, 2, 3])]:
    _, q1_6, _ = DC.div_trace(delta6 << 4, d6, 11, s1)
    _, P6, _ = DC.div_trace(q1_6, d6, 11, s1)
    y6 = -((P6 + 1) >> 1)
    print(f"\n=== {nm} F1=4 (ZERO u(T), ZERO c0!) ===", flush=True)
    test_case(f"{nm}_K6_id ", 6, y6, d6, k6, K_bits=6, nb=13, algebraic=False, bt=5)
    test_case(f"{nm}_K6_alg", 6, y6, d6, k6, K_bits=6, nb=13, algebraic=True, pcut=13, cbits=7, bt=5)
    test_case(f"{nm}_K7_alg", 6, y6, d6, k6, K_bits=7, nb=12, algebraic=True, pcut=11, cbits=7, bt=5)

print(f"\nDone in {time.time()-t0:.1f}s", flush=True)
