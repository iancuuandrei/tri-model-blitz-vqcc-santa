# SPDX-License-Identifier: Apache-2.0
"""Deep op-by-op audit of FIVE, LIFT, RECOVER, DIV1, DIV2 + exact low_words constant & _game_add_m7 table."""
import sys
from pathlib import Path
import numpy as np

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from core import Tape, NW, ONE
from front import front_start, div1, div2
from scale import saturate
from folded import h1, _game_add_m7
from bm import mainstage
from endpoint import endpoint
from oracle import config

print("=== 1. _game_add_m7 COST vs C (for L=8: 7 carries on m7=1, 6 on m7=0) ===")
for C in range(2, 8):
    c = Tape(48)
    c.tag("T")
    sw = c.alloc(4) + [None]*4
    tw = c.alloc(8)
    cin = c.alloc(1)[0]
    m8, m7a, m7b = c.bit(), c.bit(), c.bit()
    debts = {k: c.bit() for k in range(1, 7)}
    # make len(c.free) == C
    extra = len(c.free) - C
    if extra > 0: c.alloc(extra)
    assert len(c.free) == C
    try:
        _game_add_m7(c, sw, tw, cin, debts, C, m8, m7a, m7b)
        print(f"  _game_add_m7 (L=8, src[:4], C={C}): {c.toffolis_exp():.2f} T")
    except Exception as e:
        print(f"  _game_add_m7 (L=8, src[:4], C={C}): ERR {e}")

print("\n=== 2. EXACT INTEGER CONSTANT CHECK FOR low_words (skip/folded.py) ===")
# Check exact sum of low_words across random P values!
from folded import low_words, correction
corr = correction()
# Simulate low_words on 5000 inputs of P = 19 bits
rng = np.random.default_rng(7)
# Generate valid P from oracle!
from oracle import words
x = np.arange(1, 10001, dtype=np.int64)
k, q, p, u, y, _ = words(x, "root")
# p is 19-bit unsigned int (P[:7] = L, P[7:] = T)
# Wait: check exact relation between u and p!
P_vals = p[:16]
U_vals = u[:16]
L_vals = P_vals & 127
T_vals = P_vals >> 7
# In low_words: output is [slot] + L_new + T_orig (before LIFT), where slot = carry[0] ^ T[0]
# Let's compute exact integer sum of the 5 rows in skip/folded.py!
def sim_low_words_int(P_arr):
    # P_arr: 19-bit ints. L = P & 127, T = P >> 7 (12 bits: T[0..11], s = T[11])
    L = P_arr & 127
    T = P_arr >> 7
    s = (T >> 11) & 1
    # Z[1..12] = T[11..0] -> Z[j] = (T >> (12 - j)) & 1
    Z = [None] + [((T >> (12 - j)) & 1) for j in range(1, 13)]
    # fold(T, 3): D=T[8]^s, B=T[9]^s, A=T[10]^s (wait: T[-4]=T[8], T[-3]=T[9], T[-2]=T[10])
    A = ((T >> 10) & 1) ^ s
    B = ((T >> 9) & 1) ^ s
    D = ((T >> 8) & 1) ^ s
    # last_word: a = (T[-7]^T[-5])^1 = (T[5]^T[7])^1, b_old = (T[6]^T[7])^1
    a = ((T >> 5) & 1) ^ ((T >> 7) & 1) ^ 1
    b_old = ((T >> 6) & 1) ^ ((T >> 7) & 1) ^ 1
    x_bit = (A & D) ^ s
    y_bit = (A & B) ^ s
    # 2*(b_old + y) + 4*~s + 8
    lw = a + x_bit + 2 * (b_old + y_bit) + 4 * (1 - s) + 8
    # half-bit compressors
    q4 = Z[4] ^ Z[9] ^ 1
    q5 = Z[5] ^ Z[8] ^ 1
    q3 = Z[3] ^ Z[10] ^ 1
    q6 = Z[6] ^ Z[7] ^ 1
    q2 = Z[2] ^ Z[11] ^ 1
    p1 = Z[1] ^ Z[12]
    maj_a = (q4 & q5) ^ (q4 & q3) ^ (q5 & q3)
    maj_b = (q6 & q2) ^ (q6 & p1) ^ (q2 & p1)
    xa = q4 ^ q5 ^ q3
    xb = q6 ^ q2 ^ p1
    maj_abz = (xa & xb) ^ (xa & Z[1]) ^ (xb & Z[1])
    # compute_c4: g = Z[2] ^ Z[3] ^ Z[1] ^ 1; Z12_xor = xa ^ xb ^ 1 (wait: Z[4]^Z[9]^Z[5]^Z[8]^Z[3]^Z[10]^Z[6]^Z[7]^Z[2]^Z[11]^Z[12] = xa^xb^Z[1]^1)
    # Wait: check exact compute_c4!
    z12_in = Z[4]^Z[9]^Z[5]^Z[8]^Z[3]^Z[10]^Z[6]^Z[7]^Z[2]^Z[11]^Z[12]
    g_w = Z[2] ^ Z[3] ^ Z[1] ^ 1
    c4 = (z12_in & g_w) ^ 1
    # rows 4, 3, 2, 1:
    def row_val(i, width):
        terms = [((Z[j] ^ Z[i]) ^ (1 if i != 1 else 0)) for j in range(12 - i, i, -1)][:width]
        v = np.zeros_like(L)
        for bit_idx, t in enumerate(terms):
            v += t << bit_idx
        return v
    r4 = row_val(4, 8) + 32 + c4
    r3 = row_val(3, 8) + maj_abz
    r2 = row_val(2, 9) + maj_b
    r1 = row_val(1, 9) + maj_a
    # Check max intermediate values before carry[1] is allocated!
    s_lw = L + lw
    s_r4 = s_lw + r4
    s_r3 = s_r4 + r3
    s_r2 = s_r3 + r2
    s_r1 = s_r2 + r1
    tot = (s_r1 + 128) % 512 # Wait: c.cx(carry[0], carry[1]); c.x(carry[0]) adds +128 mod 512!
    # Check max of s_lw, s_r4, s_r3!
    print(f"  skip: max(L+lw)={s_lw.max()}, max(after r4)={s_r4.max()}, max(after r3)={s_r3.max()} (must be < 256!)")
    # Now check WITHOUT +8 in lw (shift +8 into r4? No, what if +8 is in r4 or r3 or r2?)
    # Wait: if we drop +8 from lw AND drop +32 from r4, total dropped is 40!
    # Wait: can we keep +32 at bit 5 of r4 (free!), and only need +8 somewhere?
    s_lw_no8 = L + (lw - 8)
    s_r4_no8 = s_lw_no8 + r4 # keeps +32 at bit 5 of r4!
    s_r3_no8 = s_r4_no8 + r3
    print(f"  no +8 in lw: max(L+lw-8)={s_lw_no8.max()}, max(after r4)={s_r4_no8.max()}, max(after r3)={s_r3_no8.max()}")
    # Verify tot matches U[:7] and carry!
    return tot, s_r1

tot, s_r1 = sim_low_words_int(p)
print("  L_new matches (u >> 1) & 127:", np.all((tot & 127) == ((u >> 1) & 127)))

print("\n=== 3. FULL SKIP STAGE & SUB-BLOCK BREAKDOWN ===")
coeff = config("root")
coeff.setdefault("complement", False)
c = Tape(36)
c.variant = "root"
F, d, v = front_start(c)
D = div1(c, d, v)
F = saturate(c, F, D, v)
P = div2(c, D, v)
U = h1(c, P)
reg, finish = mainstage(c, U, v, F, coeff)
undo = c.rev(c.ops)
endpoint(c, F, v, reg, coeff)
finish()
st = c.summary()
c.ops.extend(undo)
for name, q_in, q_pk, tf, tr in st:
    print(f"  {name:10s} (in={q_in:2d}, pk={q_pk:2d}): fwd={tf:6.2f} + rev={tr:6.2f} = {tf+tr:6.2f} T")

print("\nDIV1 rows:")
for idx, r in enumerate(c.rows):
    if r[0] == "DIV1":
        print(f"  row {idx:2d}: L={len(r[1]):2d} C_fwd={r[4]} C_rev={r[5]} fwd={r[6]:5.2f} rev={r[7]:5.2f} tot={r[6]+r[7]:5.2f}")

print("\n=== 4. CHECK LIFT & RECOVER GATE COUNTS ===")
# Check LIFT fwd/rev op counts by looking at tags!
tags = c.tags
for idx, (pos, name, used) in enumerate(tags):
    if name in ("DIV1_LOW", "DIV2", "DIV2_LOW", "FIVE", "LIFT", "RECOVER"):
        end = tags[idx+1][0] if idx+1 < len(tags) else len(c.ops) - len(undo)
        fops = c.ops[pos:end]
        rops = c.rev(fops)
        print(f"  {name:10s}: fwd_T={c.toffolis_exp(fops):6.2f} rev_T={c.toffolis_exp(rops):6.2f} tot={c.toffolis_exp(fops)+c.toffolis_exp(rops):6.2f}")
