#!/usr/bin/env python3
"""
5-second check of the TWO clean routes for Q=35, m=7:
  Route 1 (ZERO f3 parking! 4 F wires live all the way!):
    Check if BM_init can run at 35 qubits by:
      (a) checking if (v7, R21[0..8], s21) determines sig[20], OR
      (b) checking if s23, s22, s21 are determined by (v7, z_hi) directly!
          WAIT A SECOND!! z_hi IS ONLY 6 BITS (U_new[13..18])!!
          CHECK IF s23, s22, s21 ARE FUNCTIONS OF (v7, U_new[13..18]) —
          AND EVEN MORE INSANE: BEFORE WE ALLOCATE R_top[6..9], WE HAVE **4 CLEAN WIRES**!!
          COMPUTE s23, s22, s21 FIRST? NO, COMPUTE R21[0..9] DIRECTLY FROM (v7, U_new[13..18])!!
          HOLD EVERYTHING!! COUNT THE WIRES:
            Live entering MAIN: 31 (4 clean wires!).
            If we allocate ONLY 3 wires (s23, s22, s21)? Wait: R_top needs 4 new wires (r6..r9)!
            Wait: M = 24 + 4*(1-2*s23) + 2*(1-2*s22) + (1-2*s21) ONLY DEPENDS ON (v7, z_hi)!!
            AND WE ONLY NEED TO SUBTRACT M * d FROM z_hi (4 wires r6..r9)!!
  Route 2 (f3 parked into U[1] with k>=8 coded as F_code=7, ONLY 255 inputs x=1..255!):
    Check exact AND-count of f3 (and k9, k10) recovery from (w, v7)!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
import bool_synth as BS

x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 7
Q, _ = ref_root(n, m)
d = 2 * Q + 1
v7 = Q - 128
delta = n - 16 * d * d

s1 = [0, 0, 0, 0, 1, 2, 3, 4]  # mix12
s2 = [0, 0, 0, 1, 2, 3, 4, 5]
_, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
_, v2 = nr_div_line(v1, d, 10, s2, F_shift=0)
U = -(v2 + 1) >> 1

T11 = np.arange(1 << 11, dtype=np.int64)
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
cub5 = np.array([0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,2,2,2,3,3,3,4,5,5,6,6,7,8,9,9], dtype=np.int64)
h_hw = np.stack([hq + cub5[T11 >> 6], np.maximum(hq - cub5[T11 >> 6], 0)], axis=0)

s_u = (U < 0).astype(np.int64)
T_u = np.where(U < 0, ~U, U)
U_tot = U + h_hw[s_u, T_u >> 7]
Y, sigs, fin = ref_main_w26((1 << 26) + U_tot, d, m, bt=5)

print("=== ROUTE 1: ZERO f3 PARKING — Check R24..R21 and (v7, z_hi) -> s23, s22, s21! ===", flush=True)
z_hi = (U_tot >> 13) & 63  # 6 bits!
R_mod = (U_tot >> 13) & 1023
R24 = (R_mod - 24 * d) & 1023
R23 = (R24 - np.where(sigs[23] == 0, 1, -1) * 4 * d) & 1023
R22 = (R23 - np.where(sigs[22] == 0, 1, -1) * 2 * d) & 1023
R21 = (R22 - np.where(sigs[21] == 0, 1, -1) * 1 * d) & 1023

def chk(key, tgt, nm):
    o = np.argsort(key)
    ks, ts = key[o], tgt[o]
    bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
    print(f"  {nm:50s}: bad = {bad}", flush=True)
    return bad

# Check if s23, s22, s21 are functions of (v7, R_top[8]) (9-bit R_top!)
chk((v7 << 1) | ((R24 >> 8) & 1), sigs[23], "s23 from (v7, R24[8]) [9-bit R_top!]")
chk((v7 << 1) | ((R23 >> 8) & 1), sigs[22], "s22 from (v7, R23[8]) [9-bit R_top!]")
chk((v7 << 1) | ((R22 >> 8) & 1), sigs[21], "s21 from (v7, R22[8]) [9-bit R_top!]")
chk((v7 << 10) | ((R21 & 511) << 1) | sigs[21], sigs[20], "sig[20] from (v7, R21[0..8], s21)")

# Check if s23, s22, s21 are functions of (v7, z_hi) (ONLY 7+6=13 bits — BEFORE allocating R_top[6..9]!!)!
for b in (23, 22, 21, 20):
    chk((v7 << 6) | z_hi, sigs[b], f"sig[{b}] from (v7, z_hi[0..5])")
# Even more minimal: how many top bits of z_hi?
for nb in (0, 1, 2, 3, 4, 5, 6):
    zh_top = z_hi >> (6 - nb)
    b23 = chk((v7 << nb) | zh_top, sigs[23], f"  s23 from (v7, z_hi[{6-nb}..5]) [{7+nb}b]")
    if b23 == 0: break
for nb in (0, 1, 2, 3, 4, 5, 6):
    zh_top = z_hi >> (6 - nb)
    b22 = chk((v7 << nb) | zh_top, sigs[22], f"  s22 from (v7, z_hi[{6-nb}..5]) [{7+nb}b]")
    if b22 == 0: break
for nb in (0, 1, 2, 3, 4, 5, 6):
    zh_top = z_hi >> (6 - nb)
    b21 = chk((v7 << nb) | zh_top, sigs[21], f"  s21 from (v7, z_hi[{6-nb}..5]) [{7+nb}b]")
    if b21 == 0: break

# Check how many v7 values EVER vary s23, s22, s21!
for b in (23, 22, 21):
    var_v = [vv for vv in range(128) if len(np.unique(sigs[b][v7 == vv])) > 1]
    print(f"  s{b} varies with z_hi on ONLY {len(var_v)}/128 v7 values: {var_v}", flush=True)

# WAIT A SECOND!! CHECK IF ROW 23, 22, 21 CAN USE `R_top[9]` *IN-PLACE* WITHOUT A `sig` WIRE!!
# Wait: for row 23: s23 ONLY varies on 1..2 v7 values!
# Wait: what is R_true_24, R_true_23, R_true_22, R_true_21?
# Even BETTER: if we allocate ONLY 3 wires [r6, r7, r8] AND 1 wire [r9] (4 wires = 35 live):
# Can we compute s23, s22, s21 BEFORE allocating r6..r9?!
# CHECK:
#   At start of MAIN: live = 31 (4 clean wires!).
#   WAIT A SECOND!! If we allocate 3 wires [s23, s22, s21] FIRST (live = 34, 1 clean wire!),
#   compute s23, s22, s21 from (v7, z_hi) — NO, if we hold s23, s22, s21 we only have 1 wire left for r6..r9!
#   WAIT: WHAT IF WE COMPUTE R21[0..9] BIT BY BIT OR ROW BY ROW?!
#   LOOK AT R21[0..5] = U_new[13..18] (ALREADY ALLOCATED!) AND R21[6..9] (4 NEW WIRES)!
#   WAIT A SECOND!!
#   Look at row 23: R24 - (1-2*s23)*4*d = R24 - 4*d + 8*s23*d!
#   Look at row 22: R23 - (1-2*s22)*2*d = R23 - 2*d + 4*s22*d!
#   Look at row 21: R22 - (1-2*s21)*1*d = R22 - 1*d + 2*s21*d!
#   PUT ALL THREE TOGETHER!!
#     R21 = z_hi - 31*d + 2*(4*s23 + 2*s22 + s21)*d  (mod 1024)!!
#   HOLD EVERYTHING!! STOP!! READ THAT LINE AGAIN!!
#     Let M3 = 4*s23 + 2*s22 + s21  (3 bits in 0..7!!).
#     1. We ONLY have 1 wire? NO: at live = 31 (4 clean wires):
#        - Do R_top[0..8] (allocate 3 wires r6, r7, r8 -> live = 34, 1 clean wire left: `c_tmp`!)
#        - Compute R21[0..8] mod 512 (wait: if we do r9 = R21[9] LAST?! Let's check!)
#     2. Wait: what is the MAXIMUM |R21|? |R21| < d <= 511!
#        Wait: what if we ONLY allocate r9 LAST — no, we saw R21[9] needs the carry out of bit 8!
#     3. WAIT A SECOND!! WHAT ABOUT DOING `R21 = z_hi - 31*d + 8*s23*d + 4*s22*d + 2*s21*d`
#        WHERE WE COMPUTE `s23` ON `r9` FIRST? NO, `8*s23*d` MODIFIES `r9`!
#        WAIT: `8*s23*d` ONLY MODIFIES `r3..r9`, AND `r9` IS BIT 9 (`512`) — SO `8*s23*d` ONLY ADDS
#        `s23 * d[6]` TO `r9` (PLUS CARRY FROM `r3..r8`)!!
#        WAIT A SECOND!! IN `R21 = z_hi - 31*d + 8*s23*d + 4*s22*d + 2*s21*d`:
#        - First: `R_top[0..9] <- z_hi - 31*d`? No, we need `s23, s22, s21`!
#        - Check if `s23` ONLY varies on 1 value of `v7`!
#          If `s23` is `0` on `v7 <= 41`, `1` on `v7 >= 43`, and `[z_hi < -8]` on `v7 == 42`:
#          Wait: `s23` is ALREADY known AFTER row 23 from `(v7, R23[9])`!
#          What about `s22` and `s21`? Let's print their exact `var_v` counts!

print("\n=== Check synthesizing s23, s22, s21 from (v7, R[9]) ===", flush=True)
for nm, R_arr, sb in [
    ("s23_bef(v7, R24[9])", R24, sigs[23]),
    ("s23_aft(v7, R23[9])", R23, sigs[23]),
    ("s22_bef(v7, R23[9])", R23, sigs[22]),
    ("s22_aft(v7, R22[9])", R22, sigs[22]),
    ("s21_bef(v7, R22[9])", R22, sigs[21]),
    ("s21_aft(v7, R21[9])", R21, sigs[21]),
]:
    key = (v7 << 1) | ((R_arr >> 9) & 1)
    uk, idx = np.unique(key, return_index=True)
    X_r = np.array([[(kv >> i) & 1 for i in range(8)] for kv in uk], dtype=np.uint8)
    y_r = sb[idx].astype(np.uint8)
    p = BS.synthesize_fast(X_r, y_r, max_and=12, conf_budget=15000)
    print(f"  {nm:24s}: {len(uk):3d} uniq rows -> r = {p['r']} ANDs!", flush=True)

print("\n=== Check if (v7, R24[0..8], s23) etc. or f3 on F_code==7 (255 inputs) ===", flush=True)
# Test f3 recovery on ONLY 255 inputs (x=1..255, k>=7) when k=8->U^2, k=9->U^1, k=10->U^4!
msk7 = (k >= 7)
U_p2 = U.copy()
U_p2 = np.where(k == 8, U_p2 ^ 2, U_p2)
U_p2 = np.where(k == 9, U_p2 ^ 1, U_p2)
U_p2 = np.where(k == 10, U_p2 ^ 4, U_p2)
s_u2 = (U_p2 < 0).astype(np.int64)
T_u2 = np.where(U_p2 < 0, ~U_p2, U_p2)
U_tot2 = U_p2 + h_hw[s_u2, T_u2 >> 7]
Y2, _, _ = ref_main_w26((1 << 26) + U_tot2, d, m, bt=5)
Y_255 = Y2[msk7]
k_255 = k[msk7]
f3_255 = (k_255 >= 8).astype(np.uint8)
o = np.argsort(Y_255)
print(f"  x=1..255 (255 inputs): Y collision for f3 = {int(np.sum((Y_255[o][1:]==Y_255[o][:-1]) & (f3_255[o][1:]!=f3_255[o][:-1])))}", flush=True)
# Check how many bits of Y_255 separate f3_255 (and synthesize_fast AND count!)
for nbits in (8, 9, 10, 12):
    sub = Y_255 & ((1 << nbits) - 1)
    o2 = np.argsort(sub)
    bad = int(np.sum((sub[o2][1:] == sub[o2][:-1]) & (f3_255[o2][1:] != f3_255[o2][:-1])))
    print(f"    f3 on 255 inputs from Y[0..{nbits-1}]: bad={bad}", flush=True)
