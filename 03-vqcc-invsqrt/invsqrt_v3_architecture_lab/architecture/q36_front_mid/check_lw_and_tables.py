# SPDX-License-Identifier: Apache-2.0
"""Test last_word reverse savings, verify negated-L double-stash FIVE, and inspect LIFT & RECOVER truth tables."""
import sys
from pathlib import Path
import numpy as np

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from core import Tape, NW, ONE
from folded import _game_add_m7
from oracle import words

print("=== 1. EXACT _game_add_m7 COST FOR low[1:] (L=7: 6 carries on m7=1, 5 on m7=0) ===")
for C in (2, 3, 4, 5, 6):
    c = Tape(48)
    c.tag("T")
    sw = c.alloc(3) + [None]*4 # bits 1,2,3 (b, v, r) + 4 Nones
    tw = c.alloc(7)            # low[1..7]
    cin = c.alloc(1)[0]        # w1 = c1
    m8, m7a, m7b = c.bit(), c.bit(), c.bit()
    debts = {k: c.bit() for k in range(1, 6)}
    extra = len(c.free) - C
    if extra > 0: c.alloc(extra)
    try:
        _game_add_m7(c, sw, tw, cin, debts, C, m8, m7a, m7b)
        print(f"  low[1:] (L=7, C={C}): _game_add_m7 = {c.toffolis_exp():.2f} T -> +1.0(w1)+0.5(CCZ) = {c.toffolis_exp()+1.5:.2f} T (vs 7.25 T!)")
    except Exception as e:
        print(f"  low[1:] (L=7, C={C}): ERR {e}")

print("\n=== 2. EXACT _game_add_m7 COST FOR low[2:] (L=6: 5 carries on m7=1, 4 on m7=0) ===")
for C in (2, 3, 4, 5):
    c = Tape(48)
    c.tag("T")
    sw = c.alloc(2) + [None]*4
    tw = c.alloc(6)
    cin = c.alloc(1)[0]
    m8, m7a, m7b = c.bit(), c.bit(), c.bit()
    debts = {k: c.bit() for k in range(1, 5)}
    extra = len(c.free) - C
    if extra > 0: c.alloc(extra)
    try:
        _game_add_m7(c, sw, tw, cin, debts, C, m8, m7a, m7b)
        print(f"  low[2:] (L=6, C={C}): _game_add_m7 = {c.toffolis_exp():.2f} T")
    except Exception as e:
        print(f"  low[2:] (L=6, C={C}): ERR {e}")

print("\n=== 3. VERIFY NEGATED-L DOUBLE-STASH ON ALL 3,133,452 INPUTS ===")
x_all = np.arange(1, 3133453, dtype=np.int64)
k, q, p, u, y, _ = words(x_all, "root")
# Note: p is 19-bit unsigned int. Deduplicate unique p values for lightning speed!
up, idx_u = np.unique(p, return_index=True)
print(f"  Unique P values across 3,133,452 inputs: {len(up)}")
L = up & 127
T = up >> 7
s = (T >> 11) & 1
Z = [None] + [((T >> (12 - j)) & 1) for j in range(1, 13)]
A = ((T >> 10) & 1) ^ s
B = ((T >> 9) & 1) ^ s
D = ((T >> 8) & 1) ^ s

a_orig = ((T >> 5) & 1) ^ ((T >> 7) & 1) ^ 1
b_orig = ((T >> 6) & 1) ^ ((T >> 7) & 1) ^ 1
x_bit = (A & D) ^ s
y_bit = (A & B) ^ s
lw_orig = a_orig + x_bit + 2*(b_orig + y_bit) + 4*(1 - s) + 8
q4 = Z[4]^Z[9]^1; q5 = Z[5]^Z[8]^1; q3 = Z[3]^Z[10]^1
q6 = Z[6]^Z[7]^1; q2 = Z[2]^Z[11]^1; p1 = Z[1]^Z[12]
maj_a = (q4&q5)^(q4&q3)^(q5&q3)
maj_b = (q6&q2)^(q6&p1)^(q2&p1)
xa = q4^q5^q3; xb = q6^q2^p1
maj_abz = (xa&xb)^(xa&Z[1])^(xb&Z[1])
z12_in = Z[4]^Z[9]^Z[5]^Z[8]^Z[3]^Z[10]^Z[6]^Z[7]^Z[2]^Z[11]^Z[12]
g_w = Z[2]^Z[3]^Z[1]^1
c4 = (z12_in & g_w) ^ 1

def row_val(i, width, comp):
    terms = [((Z[j] ^ Z[i]) ^ (1 if comp else 0)) for j in range(12 - i, i, -1)][:width]
    v = np.zeros_like(L)
    for bi, t in enumerate(terms):
        v += t << bi
    return v

r4 = row_val(4, 8, True) + 32 + c4
r3 = row_val(3, 8, True) + maj_abz
r2 = row_val(2, 9, True) + maj_b
r1 = row_val(1, 9, False) + maj_a
tot_orig = (L + lw_orig + r4 + r3 + r2 + r1 + 128) % 512

# Negated-L with 2 half-bits negated (e.g. c4_neg = 1-c4, maj_abz_neg = 1-maj_abz; keep maj_b, maj_a positive?
# Wait: check exact sign! Each half-bit entered with + in tot_orig, so in 511 - tot_orig it enters with - = (1-h) - 1!
# Wait: if we negate ALL 4 half-bits, raw_neg needed +382. If we keep 2 half-bits POSITIVE? No, that changes their sign!
# WAIT A SECOND! Earlier I added +k_neg without checking sign! Let's check!
a_neg = 1 - a_orig
b_neg = 1 - b_orig
x_neg = 1 - x_bit
y_neg = 1 - y_bit
lw_neg = a_neg + x_neg + 2*(b_neg + y_neg) + 4*s
r4_neg = row_val(4, 8, False) + (1 - c4)
r3_neg = row_val(3, 8, False) + (1 - maj_abz)
r2_neg = row_val(2, 9, False) + (1 - maj_b)
r1_neg = row_val(1, 9, True) + (1 - maj_a)
L_comp = 127 - L
raw_neg = (L_comp + lw_neg + r4_neg + r3_neg + r2_neg + r1_neg) % 512
target_neg = (511 - tot_orig) % 512
print("  Exact const for ALL 4 half-bits negated (correct signs!):", np.unique((target_neg - raw_neg) % 512))
# Check 512 - tot_orig (i.e., ~tot_orig + 1 -> NO, 511-tot_orig is ~tot_orig!).
# Wait: why was const = 382 = 384 - 2?!
# CHECK: 382 = 256 + 128 - 2 = 384 - 2!!
# WHERE CAN WE ABSORB -2?!
# In lw_neg = a_neg + x_neg + 2*(b_neg + y_neg) + 4*s:
# Wait: -2 = -2!! Check if (b_neg + y_neg + 2*s) - 1 is ALWAYS >= 0!
# b_neg + y_neg + 2*s == 0 ONLY when b_neg=0, y_neg=0, s=0!
# Wait: what is y_neg when s=0?! y_neg = 1 - ((A&B)^0) = 1 - (A&B)!
# When A=1, B=1, s=0, b_neg=0: b_neg + y_neg + 2*s = 0!
# WAIT: check a_neg + x_neg + 2*(b_neg + y_neg) + 4*s - 2!
lw_m2 = lw_neg - 2
print("  min(lw_neg - 2) =", lw_m2.min(), "max(lw_neg - 2) =", lw_m2.max(), "count(<0) =", int(np.sum(lw_m2 < 0)))
# Check L_comp + lw_neg + r4_neg + r3_neg + r2_neg + r1_neg + 382!
print(f"  max(L'+lw')={(L_comp+lw_neg).max()}, max(+r4')={(L_comp+lw_neg+r4_neg).max()}, max(+r3')={(L_comp+lw_neg+r4_neg+r3_neg).max()}")

print("\n=== 4. INSPECT LIFT (5-bit) & RECOVER (7-bit) TRUTH TABLES ===")
# Extract exact (c0, c1, D, B, A) -> (h0, h1) for LIFT and (x0..x4, s, x5) -> (c1, h0, h1) for RECOVER!
from formulae import lift_neg
from residue import carry_pair
print("  lift_neg gates:", len(lift_neg["gates"]), lift_neg)
print("  carry_pair gates:", len(carry_pair["gates"]), carry_pair)

# Compute exact care set & truth table for RECOVER across all 3,133,452 inputs!
# Wait: after LIFT, T becomes T_new = (T - C) mod 2^12 (wait: T[:-1] has 11 bits, sign T[11] unchanged!).
# Let's extract T_new, L_new, carry[0], carry[1], high[0], high[1] on all unique P!
c0_v = (tot_orig >> 7) & 1
c1_v = (tot_orig >> 8) & 1
L_new = tot_orig & 127
# Eval lift_neg on [c0_v, c1_v, D, B, A]
def eval_graph(g, xs):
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

# Check how CP.emit_acc interprets lift_neg!
from program import CP
h0_v, h1_v = eval_graph(lift_neg, [c0_v, c1_v, D, B, A])
# Check exact T_new! In h1: target = T[:-1], c.cx(carry[0], carry[1]); c.flip(target); add src; c.flip(target)
# That subtracts (c0 + 2*(c1^c0) + 4*h0 + 8*h1*(2^8-1))? Wait: let's just read T_new directly from u!
# U = [slot] + L_new + T_new, so T_new = u >> 8!
T_new = u[idx_u] >> 8
L_new_u = (u[idx_u] >> 1) & 127
assert np.array_equal(L_new, L_new_u), "L_new mismatch!"
s_new = (T_new >> 11) & 1
# z = fold(T_new, 5) = [T_new[6]^s, T_new[7]^s, T_new[8]^s, T_new[9]^s, T_new[10]^s] (check order!)
# In h1.py fold(T, 5): returns [T[-6]^s, T[-5]^s, T[-4]^s, T[-3]^s, T[-2]^s]
z_rec = [((T_new >> (6 + i)) & 1) ^ s_new for i in range(5)]
L6 = (L_new >> 6) & 1
T0_orig = T & 1 # Wait: slot = c0 ^ T_orig[0], and in repair: c.cx(slot, T_new[0])!
# Wait: T_new[0] = T_orig[0] ^ c0 (since carry[0] is added at bit 0 of T!), so T_new[0] ^ slot = T_orig[0] ^ c0 ^ c0 ^ T_orig[0]? No!
# In repair: c.cx(slot, T[0]) restores T_new[0] ^ slot = (T_orig[0]^c0) ^ (c0^T_orig[0])? Wait: T[0] was subtracted by carry[0], so T_new[0] = T_orig[0] ^ c0!
# Wait: check! In h1: slot = carry[0]; c.cx(T_new[0], slot) -> slot = c0 ^ T_new[0] = T_orig[0]!
# Then in repair: c.cx(slot, T_new[0]) -> T_new[0] becomes T_new[0] ^ T_orig[0] = c0!!
# AHA!! inputs[6] in rebuild is c0!!
rec_bits = z_rec[0] | (z_rec[1]<<1) | (z_rec[2]<<2) | (z_rec[3]<<3) | (z_rec[4]<<4) | (L6<<5) | (c0_v<<6)
tt_c1 = np.full(128, -1, dtype=np.int8)
tt_h0 = np.full(128, -1, dtype=np.int8)
tt_h1 = np.full(128, -1, dtype=np.int8)
cols = 0
for b, c1i, h0i, h1i in zip(rec_bits, c1_v, h0_v, h1_v):
    if tt_c1[b] == -1:
        tt_c1[b] = c1i; tt_h0[b] = h0i; tt_h1[b] = h1i
    else:
        if tt_c1[b] != c1i or tt_h0[b] != h0i or tt_h1[b] != h1i:
            cols += 1
print(f"  RECOVER 7-bit truth table: care={int(np.sum(tt_c1>=0))}/128, collisions={cols}")
# Print LIFT 5-bit truth table care count!
lift_bits = c0_v | (c1_v<<1) | (D<<2) | (B<<3) | (A<<4)
tt_lh0 = np.full(32, -1, dtype=np.int8)
tt_lh1 = np.full(32, -1, dtype=np.int8)
for b, h0i, h1i in zip(lift_bits, h0_v, h1_v):
    tt_lh0[b] = h0i; tt_lh1[b] = h1i
print(f"  LIFT 5-bit truth table: care={int(np.sum(tt_lh0>=0))}/32")
for name, arr in [("h0", tt_lh0), ("h1", tt_lh1)]:
    print(f"    {name}: {''.join('.' if v<0 else str(v) for v in arr)}")
