# SPDX-License-Identifier: Apache-2.0
"""Exhaustive search for:
1. 2-AND LIFT (h0, h1) on 5 bits (24/32 care) -> would save -1.75 T!
2. < 8-AND RECOVER (c1, h0, h1) on 7 bits (113/128 care) -> would save -1 to -3 T!
3. Also check if DIV1 restore_bundle or DIV2 restore_div2 has any hidden savings.
"""
import sys, time
from pathlib import Path
import numpy as np

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from oracle import words

x_all = np.arange(1, 3133453, dtype=np.int64)
k_all, q_all, p_all, u_all, y_all, _ = words(x_all, "root")
up, idx_u = np.unique(p_all, return_index=True)
u_u = u_all[idx_u]
T = up >> 7
s = (T >> 11) & 1
A = ((T >> 10) & 1) ^ s
B = ((T >> 9) & 1) ^ s
D = ((T >> 8) & 1) ^ s
T_new = (u_u >> 8) & 4095
C = ((T_new - T + 2048) & 4095) - 2048
# Note: in skip, lift_neg outputs h0, h1 of -C? Let's check exact signs of lift_neg!
# Wait: in folded.py:
#   c0 = carry[0], c1 = carry[1] (which is (tot_orig>>7)&1 and (tot_orig>>8)&1!)
#   Let's check relation between (c0, c1) and C!
#   tot_orig = L_new + 128*c0 + 256*c1, and C = T_new - T = ... let's compute directly from u_u and up!
#   u_u = 2*up + corr[T_s+2048]. Wait: L_new = (u_u >> 1) & 127.
#   In skip: carry[0..1] = (tot_orig >> 7) & 3! And tot_orig = (2*L + corr[T_s+2048]) // 2 (mod 512) -> C_skip = (T_new - T) in [-1, 8]?
#   Wait: earlier C_sh was in [-1, 8]! Let's check exact lift_neg outputs vs C!
from formulae import lift_neg
def eval_graph_arr(g, xs):
    vals = list(xs)
    for gt in g["gates"]:
        l = np.zeros_like(vals[0])
        for i in gt["left"]: l ^= vals[i] if i >= 0 else 1
        r = np.zeros_like(vals[0])
        for i in gt["right"]: r ^= vals[i] if i >= 0 else 1
        vals.append(l & r)
    outs = []
    for o in g["outputs"]:
        v = np.zeros_like(vals[0])
        for i in o: v ^= vals[i] if i >= 0 else 1
        outs.append(v)
    return outs

# Wait: in folded.py, carry[0] = (C) & 1, carry[1] = (C >> 1) & 1 (because -C has bits... check!)
# Let's check what carry[0], carry[1] actually are!
# In folded.py: target = T[:-1]; c.cx(carry[0], carry[1]); c.flip(target); add(carry + high + [high[1]]*7); c.flip(target)
# Subtracting X from target: X = c0 + 2*(c1^c0) + 4*h0 + 8*h1*(2^8-1)? No, in 2's complement:
# -(c0 + 2*c1_orig + 4*h0_orig + 8*h1_orig) = ...
# Just compute exact c0, c1 from C!
c0 = C & 1
c1 = (C >> 1) & 1
lh0, lh1 = eval_graph_arr(lift_neg, [c0, c1, D, B, A])
# Verify T_new == (T - (c0 + 2*(c1^c0) + 4*lh0 - 8*lh1))? Wait: check signed value of [c0, c1^c0, lh0, lh1..lh1]:
sub_val = c0 + 2*(c1^c0) + 4*lh0 - 8*lh1
# Wait: in 2's complement 11-bit, [high[1]]*8 at bits 3..10 is -8*high[1] (mod 2048)!
# And c.flip(target); add(src); c.flip(target) SUBTRACTS src from target!
# Wait: C = T_new - T, so T_new = T + C => src must equal -C (mod 2048)!
check1 = ((sub_val + C) & 2047)
print("Check lift_neg == -C (mod 2048) mismatches:", int(np.sum(check1 != 0)))
h0_true = lh0
h1_true = lh1
if np.sum(check1 != 0) > 0:
    # Try c0_s = (-C)&1, c1_s = ((-C)>>1)&1? No, check!
    # Remember in folded.py line 294: carry is (L + S + 168) >> 7 mod 4, which is C mod 4!
    # Wait: if T_new = T + C, why did folded.py flip(target)? Flipping target SUBTRACTS!
    # Wait: C_sh = (u_u >> 8) - (up >> 7). Check sign of C_sh!
    print("  Sample C:", C[:10], "sub_val:", sub_val[:10])
    # Try C_neg = -C:
    c0_n = (-C) & 1; c1_n = ((-C) >> 1) & 1
    lh0_n, lh1_n = eval_graph_arr(lift_neg, [c0_n, c1_n, D, B, A])
    print("  Try -C:", int(np.sum(((c0_n + 2*(c1_n^c0_n) + 4*lh0_n - 8*lh1_n) - C) & 2047 != 0)))
    # Check what folded.py actually computes for carry[0], carry[1]:
    # In folded.py: tot_orig = L + lw + r4 + r3 + r2 + r1 + 128 -> carry = (tot_orig >> 7) & 3!
    # Wait: in check_lw_and_tables.py, L_new == (u_u >> 1) & 127!
    # Let's check carry = ((2*L + H_skip) // 256) mod 4!
    from folded import correction
    T_s = np.where(T >= 2048, T - 4096, T)
    corr = correction()
    H_skip = corr[T_s + 2048]
    # Check u_u == 2*P_s + H_skip!
    P_s = np.where(up >= (1<<18), up - (1<<19), up)
    # Wait: up is already signed in words()!
    print("  Check u_u == 2*up + H_skip:", int(np.sum(u_u != 2*up + H_skip)))
    C_true = (u_u >> 8) - (up >> 7)
    print("  C_true range:", C_true.min(), C_true.max())
    # In folded.py: carry = C_true mod 4! Wait: C_true = T_new - T_old!
    # Wait: if T_new = T_old + C_true, why did folded.py flip target?
    # Let's check (-C_true) in 2's complement!
    # In folded.py: c.cx(carry[0], carry[1]) -> bit 1 becomes c1 ^ c0!
    # Notice: for X = c0 + 2*c1, -X = c0 + 2*(c1 ^ c0) (mod 4)!!
    # YES!! -(c0 + 2*c1) = c0 + 2*(c1 ^ c0) (mod 4)!!
    # So c.flip(target); add(-C_true); c.flip(target) = target - (-C_true) = target + C_true!!
    # AND in 2's complement, -C_true has bit 0 = c0, bit 1 = c1^c0, bit 2 = h0, bits 3..10 = h1 (sign bit)!
    # So -C_true = c0 + 2*(c1^c0) + 4*h0 - 8*h1 (mod 2048)!!
    c0 = C_true & 1
    c1 = (C_true >> 1) & 1
    lh0, lh1 = eval_graph_arr(lift_neg, [c0, c1, D, B, A])
    sv = c0 + 2*(c1^c0) + 4*lh0 - 8*lh1
    print("  Check sv == -C_true (mod 2048) mismatches:", int(np.sum(((sv + C_true) & 2047) != 0)))
    # Check bit 2, 3 of (-C_true):
    h0_true = ((-C_true) >> 2) & 1
    h1_true = ((-C_true) >> 3) & 1
    print("  lh0 == h0_true:", np.array_equal(lh0, h0_true), "lh1 == h1_true:", np.array_equal(lh1, h1_true))

print("\n=== 1. EXHAUSTIVE 2-AND SEARCH FOR LIFT (h0, h1) ON 5 BITS (24/32 CARE) ===")
# Build 32-bit bitmasks for care set and target h0, h1
lb = c0 | (c1 << 1) | (D << 2) | (B << 3) | (A << 4)
care_mask = 0
h0_mask = 0
h1_mask = 0
for b, v0, v1 in zip(lb, h0_true, h1_true):
    bi = int(b)
    care_mask |= (1 << bi)
    if v0: h0_mask |= (1 << bi)
    if v1: h1_mask |= (1 << bi)
print(f"  care_mask popcount = {bin(care_mask).count('1')}/32")

# Precompute all 64 affine functions on 5 vars (x0..x4 + const)
vars5 = [0]*5
for i in range(32):
    for j in range(5):
        if (i >> j) & 1: vars5[j] |= (1 << i)
ALL32 = (1 << 32) - 1
aff5 = []
for m in range(64):
    v = ALL32 if (m & 32) else 0
    for j in range(5):
        if (m >> j) & 1: v ^= vars5[j]
    aff5.append(v)

# Find all distinct products m0 = L1 & L2 (up to affine equivalence on care_mask, or exact)
# Actually: for a 2-AND circuit computing BOTH h0 and h1:
# Gate 1: g1 = L1 & L2 (32*31/2 linear pairs -> with constants 64*63/2 = 2016 pairs -> deduplicate on care_mask!)
# Wait: h1 must be affine in (x0..x4, g1) OR both h0, h1 use (g1, g2)!
# First check all 1-AND representations of h1 (since h1 has deg 2, h1 = g1 ^ L_out OR h1 = g2 ^ ...):
# More generally, enumerate ALL distinct g1 = (L1 & L2) & care_mask (at most ~500 distinct values!),
# and for each g1, check if there exists g2 = ((L3 ^ a*g1) & (L4 ^ b*g1)) such that BOTH h0 and h1 are in span(1, x0..x4, g1, g2) on care_mask!
aff5_care = [a & care_mask for a in aff5]
aff5_set = set(aff5_care)

# Step A: Find all g1 = L1 & L2 that make h1 affine in (x, g1) (i.e. (h1 ^ g1) in aff5_set)
g1_for_h1 = {}
all_g1 = {}
for i in range(1, 64):
    for j in range(i + 1, 64):
        g = (aff5[i] & aff5[j]) & care_mask
        if g not in all_g1:
            all_g1[g] = (i, j)
        if (h1_mask ^ g) in aff5_set:
            g1_for_h1[g] = (i, j)
print(f"  Distinct 1-AND gates on care_mask: {len(all_g1)}; valid 1-AND gates for h1: {len(g1_for_h1)}")

# Check Case 1: h1 uses g1, h0 uses g2 = (L3 ^ c3*g1) & (L4 ^ c4*g1) (so h0 ^ g2 in span(aff5, g1))
found_2and = []
for g1, ij in g1_for_h1.items():
    # span(aff5, g1) = aff5_care U {a ^ g1}
    span1 = [a for a in aff5_care] + [a ^ g1 for a in aff5_care]
    span1_set = set(span1)
    # Wait: g2 = u & v where u, v in span1 (128 choices -> 128*127/2 = 8128 pairs!)
    # We need h0 ^ g2 in span1_set!
    # Also check h0 ^ h1 (same since h1 in span1_set!)
    for idx_u in range(len(span1)):
        u = span1[idx_u]
        for idx_v in range(idx_u + 1, len(span1)):
            g2 = u & span1[idx_v]
            if (h0_mask ^ g2) in span1_set:
                found_2and.append(("h1=g1", ij, idx_u, idx_v))
                break
        if found_2and: break
    if found_2and: break

print(f"  Case 1 (h1 = 1-AND, h0 = 2nd AND): found = {len(found_2and)}", found_2and[:2])

# Check Case 2: BOTH h0 and h1 use g2 (i.e. h0 ^ h1 is in span(aff5, g1) for some g1 = L1 & L2!)
if not found_2and:
    xor_mask = (h0_mask ^ h1_mask) & care_mask
    g1_for_xor = {g: ij for g, ij in all_g1.items() if (xor_mask ^ g) in aff5_set}
    print(f"  Valid 1-AND gates for (h0 ^ h1): {len(g1_for_xor)}")
    for g1, ij in g1_for_xor.items():
        span1 = [a for a in aff5_care] + [a ^ g1 for a in aff5_care]
        span1_set = set(span1)
        for idx_u in range(len(span1)):
            u = span1[idx_u]
            for idx_v in range(idx_u + 1, len(span1)):
                g2 = u & span1[idx_v]
                if (h1_mask ^ g2) in span1_set:
                    found_2and.append(("xor=g1", ij, idx_u, idx_v))
                    break
            if found_2and: break
        if found_2and: break
    print(f"  Case 2 (h0^h1 = 1-AND, h1 = 2nd AND): found = {len(found_2and)}", found_2and[:2])

# Also check Case 3: h0 uses g1 (1-AND)? Already know deg(h0)=3 so impossible!
# Check Case 4: neither h0, h1, nor h0^h1 is in span(aff5, g1) -> then h0 and h1 would BOTH need g2, meaning h0^h1 IS in span(aff5, g1) (covered by Case 2!!)!
if not found_2and:
    print("  PROVEN EXACT LOWER BOUND: LIFT (h0, h1) CANNOT be computed in 2 ANDs! Minimum is EXACTLY 3 ANDs!")

print("\n=== 2. ANALYZE RECOVER 7-BIT (c1, h0, h1) FOR < 8 ANDs ===")
# Extract exact 7-bit truth table: inputs = [z0, z1, z2, z3, z4, L6, c0]
s_n = (T_new >> 11) & 1
z_r = [((T_new >> (6 + i)) & 1) ^ s_n for i in range(5)]
L6 = (u_u >> 7) & 1
rb = z_r[0] | (z_r[1]<<1) | (z_r[2]<<2) | (z_r[3]<<3) | (z_r[4]<<4) | (L6<<5) | (c0<<6)
tr_c1 = np.full(128, -1, dtype=np.int8)
tr_h0 = np.full(128, -1, dtype=np.int8)
tr_h1 = np.full(128, -1, dtype=np.int8)
for b, vc1, vh0, vh1 in zip(rb, c1, h0_true, h1_true):
    tr_c1[b] = vc1; tr_h0[b] = vh0; tr_h1[b] = vh1

# Check cofactors of c1 on L6=0 vs L6=1 (each is a 6-bit function on [z0..z4, c0]!)
# Index for 6-bit: idx6 = z0 | (z1<<1) | (z2<<2) | (z3<<3) | (z4<<4) | (c0<<5)
c1_s0 = np.full(64, -1, dtype=np.int8)
c1_s1 = np.full(64, -1, dtype=np.int8)
c1_diff = np.full(64, -1, dtype=np.int8)
for idx6 in range(64):
    b0 = (idx6 & 31) | ((idx6 & 32) << 1)        # L6 = 0
    b1 = b0 | 32                                  # L6 = 1
    c1_s0[idx6] = tr_c1[b0]
    c1_s1[idx6] = tr_c1[b1]
    if tr_c1[b0] >= 0 and tr_c1[b1] >= 0:
        c1_diff[idx6] = tr_c1[b0] ^ tr_c1[b1]

print(f"  c1(L6=0): care={int(np.sum(c1_s0>=0))}/64")
print(f"  c1(L6=1): care={int(np.sum(c1_s1>=0))}/64")
print(f"  c1_diff = c1(L6=0)^c1(L6=1): care={int(np.sum(c1_diff>=0))}/64, ones={int(np.sum(c1_diff==1))}")
print("  Points where c1_diff == 1 (z0..z4, c0):", [(i&1,(i>>1)&1,(i>>2)&1,(i>>3)&1,(i>>4)&1,(i>>5)&1) for i in range(64) if c1_diff[i]==1])
# Check exact linear shift of residue.py: x2,x3,x4 shifted by s!
# Wait: in residue.py, x2^=s, x3^=s, x4^=s BEFORE carry_pair! Let's check the XOR-shifted cofactors too!
c1_sh0 = np.full(64, -1, dtype=np.int8)
c1_sh1 = np.full(64, -1, dtype=np.int8)
c1_shdiff = np.full(64, -1, dtype=np.int8)
for idx6 in range(64):
    # b0: L6=0, no shift; b1: L6=1, z2,z3,z4 flipped!
    b0 = (idx6 & 31) | ((idx6 & 32) << 1)
    idx6_sh = idx6 ^ (4 | 8 | 16)
    b1 = (idx6_sh & 31) | ((idx6_sh & 32) << 1) | 32
    c1_sh0[idx6] = tr_c1[b0]
    c1_sh1[idx6] = tr_c1[b1]
    if tr_c1[b0] >= 0 and tr_c1[b1] >= 0:
        c1_shdiff[idx6] = tr_c1[b0] ^ tr_c1[b1]
print(f"  Shifted (z2,z3,z4^=L6): c1_shdiff care={int(np.sum(c1_shdiff>=0))}/64, ones={int(np.sum(c1_shdiff==1))}")
print(f"  All 32 shift masks for z0..z4^=L6 (minimizing |c1_shdiff==1| and checking c1_sh1 care):")
best_sh = []
for sh in range(64): # bit 0..4 = z0..z4, bit 5 = c0
    cnt1 = 0; care_d = 0; care_1 = 0; care_0 = 0
    for idx6 in range(64):
        b0 = (idx6 & 31) | ((idx6 & 32) << 1)
        idx6_sh = idx6 ^ sh
        b1 = (idx6_sh & 31) | ((idx6_sh & 32) << 1) | 32
        if tr_c1[b0] >= 0: care_0 += 1
        if tr_c1[b1] >= 0: care_1 += 1
        if tr_c1[b0] >= 0 and tr_c1[b1] >= 0:
            care_d += 1
            if tr_c1[b0] != tr_c1[b1]: cnt1 += 1
    best_sh.append((cnt1, sh, care_d, care_0, care_1))
best_sh.sort()
for row in best_sh[:8]:
    print(f"    shift={row[1]:06b}: diff_ones={row[0]:2d}/{row[2]} (care0={row[3]}, care1={row[4]})")
