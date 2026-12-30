# SPDX-License-Identifier: Apache-2.0
"""Measure exact row-by-row Toffoli costs of o35_div2 and j61_front_opt,
and verify the exact Boolean algebra of early-drop DIV1 (j=8, j=9 dm1) and DIV2_dm1!
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor",
           ARCH/"o35_div1", ARCH/"o35_div2", ARCH/"o35_curve", ARCH/"neon58_short"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from j61_front_opt import build_div1_j61, build_u5_front_j61
from div2_scale_opt import _emit_div2_j1_to_j14, _emit_div2_tail_bundled, div2_scale_clean

# 1. Exact DIV2 row-by-row breakdown in o35_div2
c = core.Tape(35)
d = list(range(19))
v = list(range(19, 25))
k = list(range(25, 29))
c.free = list(range(29, 35))
p0 = len(c.ops)
u, div = _emit_div2_j1_to_j14(c, d, v)
p14 = len(c.ops)
_emit_div2_tail_bundled(c, u, div, v)
p19 = len(c.ops)
# Wait: just inspect c.rows from _emit_div2_j1_to_j14!
print("=== o35_div2 rows j=1..14 ===")
tot_1_13 = 0.0
for idx, rinfo in enumerate(c.rows, 1):
    tf, tr = rinfo[6], rinfo[7]
    print(f"  j={idx:2d}: fwd={tf:5.2f}  rev={tr:5.2f}  sum={tf+tr:5.2f}")
    if idx <= 13:
        tot_1_13 += tf + tr
j14_f, j14_r = c.rows[13][6], c.rows[13][7]
tail_ops = c.ops[p14:p19]
tail_f = c.toffolis_exp(tail_ops)
tail_r = c.toffolis_exp(c.rev(tail_ops))
all_f = c.toffolis_exp(c.ops[p0:p19])
all_r = c.toffolis_exp(c.rev(c.ops[p0:p19]))
print(f"  j=1..13 total:          {tot_1_13:.2f} T")
print(f"  j=14 total:             {j14_f + j14_r:.2f} T ({j14_f:.2f} + {j14_r:.2f})")
print(f"  j=15..19+D2_LOW total:  {tail_f + tail_r:.2f} T ({tail_f:.2f} + {tail_r:.2f})")
print(f"  j=14..19+D2_LOW total:  {j14_f + j14_r + tail_f + tail_r:.2f} T")
print(f"  ALL DIV2+D2_LOW:        {all_f + all_r:.2f} T ({all_f:.2f} + {all_r:.2f})")
print(f"  D2_dm1 j=14..19 = 12+10+8+6+4+2 = 42.00 T -> SAVING = {(j14_f+j14_r+tail_f+tail_r) - 42.00:+.2f} T!")
print(f"  Wait: what is DIV2_dm1 total? {tot_1_13 + 42.00:.2f} T (vs {all_f+all_r:.2f} T)!")

# 2. Check exact algebraic complexity of early-drop DIV1 (j=8 dm1, j=9 dm1) on ALL 2^9 = 512 truth table entries!
print("\n=== Early-drop DIV1 (j=8 dm1, j=9 dm1) exact carry/residue algebra ===")
# After j=7 in j6_1:
#   r[-4] = s5 ^ s7
#   r[-3] = s4 ^ s5 ^ s6 ^ s7
#   r[-2] = s3 ^ s4 ^ s5 ^ c2(j=7)
# At j=8 (rsh=3):
#   dig(8, -5) = ~s5 (since k+j-8 = -5 -> s5, flipped!)
#   dig(8, -6) = ~s6, dig(8, -7) = ~s7
#   In frame (1 ^ s8):
#     b(-5) = 1 ^ s8  (since r[-5] starts at 0)
#     b(-4) = 1 ^ s8 ^ s5 ^ s7
#     b(-3) = 1 ^ s8 ^ s4 ^ s5 ^ s6 ^ s7
#   With j=8 dm1: cin = d_m1 = ~s6 (NO mux AND w1 = (s6^s7)&(s7^s8)!)
#   Check r[-5]_a8, c1(j=8), r[-4]_a8, c2(j=8), r[-3]_a8!
vars_s = np.arange(512, dtype=np.int64)
s = {k: (vars_s >> (k - 1)) & 1 for k in range(1, 10)}
# At j=8 in frame (1 ^ s8):
#   a(-5) = ~s5, b(-5) = ~s8, cin = ~s6
a_m5 = 1 ^ s[5]; b_m5 = 1 ^ s[8]; cin8 = 1 ^ s[6]
r_m5_a8 = (a_m5 ^ b_m5 ^ cin8) ^ (1 ^ s[8])  # unframe!
c1_8 = (a_m5 & b_m5) | (a_m5 & cin8) | (b_m5 & cin8)
#   a(-4) = ~s4, b(-4) = 1 ^ s8 ^ s5 ^ s7
a_m4 = 1 ^ s[4]; b_m4 = 1 ^ s[8] ^ s[5] ^ s[7]
r_m4_a8 = (a_m4 ^ b_m4 ^ c1_8) ^ (1 ^ s[8])
c2_8 = (a_m4 & b_m4) | (a_m4 & c1_8) | (b_m4 & c1_8)
#   a(-3) = ~s3, b(-3) = 1 ^ s8 ^ s4 ^ s5 ^ s6 ^ s7
a_m3 = 1 ^ s[3]; b_m3 = 1 ^ s[8] ^ s[4] ^ s[5] ^ s[6] ^ s[7]
r_m3_a8 = (a_m3 ^ b_m3 ^ c2_8) ^ (1 ^ s[8])

def anf_deg(vec, nvars=9):
    f = vec.copy()
    for i in range(nvars):
        step = 1 << i
        f = f.reshape(-1, 2, step)
        f[:, 1, :] ^= f[:, 0, :]
        f = f.reshape(-1)
    terms = []
    maxd = 0
    for m in np.flatnonzero(f):
        d = bin(int(m)).count("1")
        maxd = max(maxd, d)
        names = [f"s{k+1}" for k in range(nvars) if (m >> k) & 1]
        terms.append("*".join(names) if names else "1")
    return maxd, terms

for nm, vec in [("r[-5]_a8", r_m5_a8), ("c1(j=8)", c1_8), ("r[-4]_a8", r_m4_a8), ("c2(j=8)", c2_8), ("r[-3]_a8", r_m3_a8)]:
    d_anf, t_anf = anf_deg(vec)
    print(f"  j=8 dm1 | {nm:10s}: deg={d_anf}, #terms={len(t_anf)} -> {' ^ '.join(t_anf[:10])}{' ...' if len(t_anf)>10 else ''}")

# Now at j=9 dm1 (cin9 = ~s7):
#   a9(-5) = ~s6, b9(-5) = (1 ^ s9) ^ r_m5_a8, cin9 = ~s7
a9_m5 = 1 ^ s[6]; b9_m5 = (1 ^ s[9]) ^ r_m5_a8; cin9 = 1 ^ s[7]
r_m5_a9 = (a9_m5 ^ b9_m5 ^ cin9) ^ (1 ^ s[9])
c1_9 = (a9_m5 & b9_m5) | (a9_m5 & cin9) | (b9_m5 & cin9)
a9_m4 = 1 ^ s[5]; b9_m4 = (1 ^ s[9]) ^ r_m4_a8
r_m4_a9 = (a9_m4 ^ b9_m4 ^ c1_9) ^ (1 ^ s[9])
c2_9 = (a9_m4 & b9_m4) | (a9_m4 & c1_9) | (b9_m4 & c1_9)
for nm, vec in [("r[-5]_a9", r_m5_a9), ("c1(j=9)", c1_9), ("r[-4]_a9", r_m4_a9), ("c2(j=9)", c2_9)]:
    d_anf, t_anf = anf_deg(vec)
    print(f"  j=9 dm1 | {nm:10s}: deg={d_anf}, #terms={len(t_anf)} -> {' ^ '.join(t_anf[:10])}{' ...' if len(t_anf)>10 else ''}")
