# SPDX-License-Identifier: Apache-2.0
"""Check negated-L FIVE constant & double-stash, plus LIFT/RECOVER/DIV1/DIV2 micro-audits."""
import sys
from pathlib import Path
import numpy as np

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from oracle import words
from core import Tape, NW, ONE
from front import front_start, div1, div2
from scale import saturate
from folded import h1

print("=== 1. EXACT CONSTANT OF NEGATED-L (~L) FIVE ===")
x = np.arange(1, 50001, dtype=np.int64)
k, q, p, u, y, _ = words(x, "root")
L = p & 127
T = p >> 7
s = (T >> 11) & 1
Z = [None] + [((T >> (12 - j)) & 1) for j in range(1, 13)]
A = ((T >> 10) & 1) ^ s
B = ((T >> 9) & 1) ^ s
D = ((T >> 8) & 1) ^ s

# Original skip sum (mod 512):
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

# Now test NEGATED L (~L = 127 - L) with POSITIVE rows 4, 3, 2 and COMPLEMENTED row 1!
# Wait: check 511 - tot_orig vs (~L) + lw_neg + r4_neg + r3_neg + r2_neg + r1_neg!
# In lw_neg: a_neg = 1 - a_orig = T[5]^T[7], b_neg = 1 - b_orig = T[6]^T[7]
# x_neg = 1 - x_bit = (A&D)^(~s), y_neg = 1 - y_bit = (A&B)^(~s), s_neg = s (4*s instead of 4*(1-s)!)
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
const_needed = (target_neg - raw_neg) % 512
print(f"  const_needed (all 4 half-bits negated): unique = {np.unique(const_needed)} (bin: {[bin(int(v)) for v in np.unique(const_needed)]})")
# Also check with 0..4 half-bits negated (shifts const_needed by 0..4)
for k_neg in range(5):
    cn = (int(const_needed[0]) + k_neg) % 512
    print(f"    with {4-k_neg} half-bits negated -> const = {cn:3d} = {bin(cn):>11s}")

# Check max intermediate values for NEGATED L with const = const_needed!
# Wait: check max(L_comp + lw_neg), max(+ r4_neg), max(+ r3_neg)!!
s1 = L_comp + lw_neg
s2 = s1 + r4_neg
s3 = s2 + r3_neg
print(f"  NEG-L (no extra const yet): max(L'+lw')={s1.max()}, max(+r4')={s2.max()}, max(+r3')={s3.max()}")
# Check with +c_low in r4_neg if const_needed fits!
# Wait: what is target_neg vs (512 - tot_orig)?
target_neg2 = (512 - tot_orig) % 512
cn2 = (target_neg2 - raw_neg) % 512
print(f"  If target = (512 - tot_orig) mod 512: const_needed = {np.unique(cn2)} (bin: {[bin(int(v)) for v in np.unique(cn2)]})")

print("\n=== 2. CHECK EXACT LIFT & RECOVER OP BREAKDOWN ===")
from oracle import config
coeff = config("root")
coeff.setdefault("complement", False)
c = Tape(36)
c.variant = "root"
F, d, v = front_start(c)
D = div1(c, d, v)
F = saturate(c, F, D, v)
P = div2(c, D, v)
U = h1(c, P)
# Inspect LIFT ops and RECOVER ops directly!
tag_map = {name: pos for pos, name, _ in c.tags}
lift_start = tag_map["LIFT"]
rec_start = tag_map["RECOVER"]
lift_f = c.ops[lift_start:rec_start]
lift_r = c.rev(lift_f)
rec_f = c.ops[rec_start:]
rec_r = c.rev(rec_f)
print(f"LIFT: fwd={c.toffolis_exp(lift_f):.2f} T, rev={c.toffolis_exp(lift_r):.2f} T")
print(f"RECOVER: fwd={c.toffolis_exp(rec_f):.2f} T, rev={c.toffolis_exp(rec_r):.2f} T")

# Inspect LIFT forward ops: how many ANDs in populate vs NW.fwd?
print("  LIFT fwd AND/CCX ops:", [(op[0], op[1:]) for op in lift_f if op[0] in ("AND_C", "CCX", "CAND_C", "CCZ")])
print("  LIFT rev non-clifford count:", len([op for op in lift_r if op[0] in ("AND_C", "CCX", "CAND_C", "CCZ")]))
print("  RECOVER rev non-clifford ops:", [(op[0], op[1:]) for op in rec_r if op[0] in ("AND_C", "CCX", "CAND_C", "CCZ")])

# Inspect DIV2_LOW / bundle in DIV2!
div2_start = tag_map["DIV2"]
five_start = tag_map["FIVE"]
div2_f = c.ops[div2_start:five_start]
div2_r = c.rev(div2_f)
# Break down DIV2 fwd & rev by blocks!
print(f"\nDIV2 total: fwd={c.toffolis_exp(div2_f):.2f}, rev={c.toffolis_exp(div2_r):.2f}")
# Sum of rows 13..23 (j=2..12) + j=1 (8+7=15)
rows_div2 = [r for r in c.rows if r[0] == "DIV2"]
print(f"  DIV2 logged rows (j=2..12): fwd={sum(r[6] for r in rows_div2):.2f}, rev={sum(r[7] for r in rows_div2):.2f}")
print(f"  DIV2 j=1 + bundle(j=13..18): fwd={c.toffolis_exp(div2_f)-sum(r[6] for r in rows_div2):.2f}, rev={c.toffolis_exp(div2_r)-sum(r[7] for r in rows_div2):.2f}")

# Inspect DIV1 bundle(j=14..17)!
div1_start = tag_map["DIV1"]
fold_start = tag_map["FOLD_K"]
div1_f = c.ops[div1_start:fold_start]
div1_r = c.rev(div1_f)
rows_div1 = [r for r in c.rows if r[0] == "DIV1"]
print(f"\nDIV1 total: fwd={c.toffolis_exp(div1_f):.2f}, rev={c.toffolis_exp(div1_r):.2f}")
print(f"  DIV1 logged rows (j=1..13): fwd={sum(r[6] for r in rows_div1):.2f}, rev={sum(r[7] for r in rows_div1):.2f}")
print(f"  DIV1 bundle(j=14..17): fwd={c.toffolis_exp(div1_f)-sum(r[6] for r in rows_div1):.2f}, rev={c.toffolis_exp(div1_r)-sum(r[7] for r in rows_div1):.2f}")
