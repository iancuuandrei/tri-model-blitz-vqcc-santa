#!/usr/bin/env python3
"""
5-second breakthrough test of BIT-11 TWO-PHASE H1(m=6):
  Phase A: h_cross(T8, T5) = 3 * T8 * T5 / 512 (0..46 LSBs!) -> added into [U[0..5], c6]!
           (U[6..18] = T8, T5 is 100% UNCHANGED!)
  Phase B: h_coarse(T8, s) (0..6080, reads ONLY T8 = U[11..18]^s and s!) + 64*c6 -> added into [U[0..10], c11, c12]!
           Then U[11..18] += [c11, c12]!
Check over ALL 1,040,468 reachable U (both s=0 and s=1):
  1. Does (U_new, c11) uniquely determine c12 via a tiny 7-8 bit Boolean function (0 errors!)?
  2. Does (U_new, c11) uniquely determine c6 (so ONLY 1 wire c11 is held!!)?
  3. OR does (U_new, c6) uniquely determine BOTH c11 and c12 (so ONLY 1 wire c6 is held!!)?
  4. ALSO test: if we do Phase B (h_coarse) FIRST (holding c11, uncomputing c12 in ~3 Tof!),
     does Phase A (R_res) on U_mid work with 0 extra held wires?
  5. Check exact precision of h_coarse(T8, s) + h_cross(T8, T5) vs exact h(T, s) and LP margin!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, solve_lp_w26, MAX_X

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 6
Q, _ = ref_root(n, m)
d = 2 * Q + 1
delta = n - 64 * d * d

s1 = [0, 0, 0, 1, 2, 3, 4]
s2 = [0, 0, 0, 1, 2, 3, 4]
_, v1 = nr_div_line(delta, d, 11, s1, F_shift=4)
_, v2 = nr_div_line(v1, d, 12, s2, F_shift=0)
U = -(v2 + 1) >> 1

u_lo, u_hi = int(U.min()) - 50, int(U.max()) + 1
all_U = np.arange(u_lo, u_hi + 1, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)
T8 = T_all >> 11             # 8 bits: 0..255
T5 = (T_all >> 6) & 31       # 5 bits: 0..31

# Exact ideal h_coarse(T8, s) evaluated at T5 = 0 (midpoint of bit 0..5, i.e. t_base = T8*2048 + 32):
t_base = T8.astype(np.float64) * 2048.0 + 32.0
u_base = np.where(s_all == 0, t_base, -t_base)
h_coarse = np.rint(1.5 * u_base**2 / 2**26 + 2.5 * u_base**3 / 2**52 + 4.375 * u_base**4 / 2**78).astype(np.int64)
# Wait: also include the cubic cross-term? At T8=255, T5=31, d(cub)/dT * 2048 = 240/256 * 1 = 0.94 LSBs (tiny!)
# Exact h_cross(T8, T5) = round(3 * T8 * T5 / 512) in [0, 46]!
h_cross = np.rint(3.0 * T8.astype(np.float64) * T5.astype(np.float64) / 512.0).astype(np.int64)
h_tot = h_coarse + h_cross

# Check accuracy vs exact h_id(T_all, s_all)!
t_ex = ((T_all >> 6).astype(np.float64) + 0.5) * 64.0
u_ex = np.where(s_all == 0, t_ex, -t_ex)
h_id = 1.5 * u_ex**2 / 2**26 + 2.5 * u_ex**3 / 2**52 + 4.375 * u_ex**4 / 2**78
print(f"h_coarse + h_cross vs exact h_id: max err = {np.max(np.abs(h_tot - h_id)):.3f} LSBs "
      f"(range [{(h_tot - h_id).min():+.3f}, {(h_tot - h_id).max():+.3f}]), "
      f"h_cross in [{h_cross.min()}, {h_cross.max()}]", flush=True)

# Simulate Phase A + Phase B:
L6 = all_U & 63
sA = L6 + h_cross
U_mid_lo6 = sA & 63
c6 = sA >> 6                      # in {0, 1}!

L11_after_A = U_mid_lo6 + (((all_U >> 6) & 31) << 6)
sB = L11_after_A + h_coarse + (c6 << 6)
U_new_lo11 = sB & 2047
c_hi = sB >> 11                   # in {0, 1, 2, 3}!
c11 = c_hi & 1
c12 = c_hi >> 1
U_new = ((all_U >> 11) + c_hi) * 2048 + U_new_lo11
assert np.array_equal(U_new, all_U + h_tot), "Arithmetic bug!"
print(f"c6 in [{c6.min()},{c6.max()}], c_hi in [{c_hi.min()},{c_hi.max()}], "
      f"U_new in [{U_new.min()}, {U_new.max()}]", flush=True)

def check_uniq(keys, vals, label):
    order = np.argsort(keys)
    ks, vs = keys[order], vals[order]
    bad = int(np.sum((ks[1:] == ks[:-1]) & (vs[1:] != vs[:-1])))
    print(f"  {label:52s}: bad = {bad:6d} / {len(vals)}", flush=True)

U_u = U_new + (1 << 19)  # 20-bit unsigned [0..2^20-1]
print("\n=== Uniqueness checks on ALL 1,040,468 U ===", flush=True)
check_uniq(U_u, c_hi, "U_new ALONE -> c_hi (0 held wires?!)")
check_uniq(U_u, c11,  "U_new ALONE -> c11")
check_uniq(U_u, c12,  "U_new ALONE -> c12")
check_uniq(U_u, c6,   "U_new ALONE -> c6")
check_uniq((U_u << 1) | c11, c12, "(U_new, c11) -> c12")
check_uniq((U_u << 1) | c11, c6,  "(U_new, c11) -> c6")
check_uniq((U_u << 1) | c6, c_hi, "(U_new, c6)  -> c_hi (both c11 & c12!)")

# Check TINY-SUPPORT recovery of c12 from (U_new[14..18], U_new[9..10], c11, s)!
T_new = np.where(s_all == 0, U_new, ~U_new)
for b_t in (3, 4, 5):
    for b_l in (1, 2, 3):
        t_top = T_new >> (19 - b_t)
        l_top = (U_new & 2047) >> (11 - b_l)
        key = (((((s_all << b_t) | t_top) << b_l) | l_top) << 1) | c11
        check_uniq(key, c12, f"c12 from (s, T_new_top{b_t}, U_new_lo11_top{b_l}, c11)")

# Also check Phase 1 ONLY (U_mid = U_old + h_coarse(T8_old, s)) uniqueness!
U_mid1 = all_U + h_coarse
c_hi1 = (U_mid1 >> 11) - (all_U >> 11)
c11_1 = c_hi1 & 1
c12_1 = c_hi1 >> 1
Um_u = U_mid1 + (1 << 19)
print("\n=== Phase 1 ONLY (U_mid1 = U_old + h_coarse(T8_old, s)) ===", flush=True)
check_uniq(Um_u, c_hi1, "U_mid1 ALONE -> c_hi1 (0 held wires?!)")
check_uniq((Um_u << 1) | c11_1, c12_1, "(U_mid1, c11_1) -> c12_1")
# Check tiny-support recovery of c12_1 (and c_hi1 if bad==0!)
Tm1 = np.where(s_all == 0, U_mid1, ~U_mid1)
for b_t in (3, 4, 5):
    for b_l in (1, 2, 3):
        t_top = Tm1 >> (19 - b_t)
        l_top = (U_mid1 & 2047) >> (11 - b_l)
        key = (((((s_all << b_t) | t_top) << b_l) | l_top) << 1) | c11_1
        check_uniq(key, c12_1, f"c12_1 from (s, Tm1_top{b_t}, Um1_lo11_top{b_l}, c11_1)")

# Quick check: what if U_mid = U_old + h_coarse(T8_old, s) (centered at T5 = 15.5!)?
# Check how much c_hi1 collisions exist for s=0 vs s=1!
for sv in (0, 1):
    msk = (s_all == sv)
    check_uniq(Um_u[msk], c_hi1[msk], f"s={sv} ONLY: U_mid1 ALONE -> c_hi1")
    check_uniq(U_u[msk], c_hi[msk], f"s={sv} ONLY: U_new ALONE -> c_hi")
    check_uniq(U_u[msk], c6[msk], f"s={sv} ONLY: U_new ALONE -> c6")
