"""Scratch Exp 4c: Test ZERO-QUBIT GHOST-BIT (`guard.py`!) inside mul3 on BOTH W9 and W10!
Look at the exact math:
  1) W9 + ghost bit `g` at weight 1/2 (i+j=12 -> s12 in ghost column!):
     Inside mul3: computes `floor((2*w11 - s12) / 2)` on W9 (9 real wires, C = 5 clean wires!).
     Wait: `g` carries `floor(-s12 / 2)` into `W9[0]`, and AFTER `mul3_fwd(W9)`:
     we have `3*w11 - 3*ceil(s12/2)`! Adding `+ (s12 & 1)` (which is `p1^p2^p3^p4^p5`, LINEAR in T!!) in `TAIL_V`
     gives **`3*w11 - floor(1.5 * s12)` — 100% EXACT `1.5 * s12` WITH ZERO EXTRA ANDs FOR `s12`!!**
     CHECK THAT IDENTITY!!
       `-3 * floor((s12 + 1)/2) + (s12 & 1)`:
       - s12=0:  0 + 0 =  0   (exact -0.0)
       - s12=1: -3 + 1 = -2   (exact -1.5, err -0.5)
       - s12=2: -3 + 0 = -3   (exact -3.0, err  0.0)
       - s12=3: -6 + 1 = -5   (exact -4.5, err -0.5)
       - s12=4: -6 + 0 = -6   (exact -6.0, err  0.0)
       - s12=5: -9 + 1 = -8   (exact -7.5, err -0.5)
     IT MATCHES `-1.5 * s12` TO WITHIN `±0.25` IN `V` (`±0.5` IN `U`!!) FOR ALL `s12 = 0..5`!!
     AND `(s12 & 1) = p1 ^ p2 ^ p3 ^ p4 ^ p5 = Z1^Z11^Z2^Z10^Z3^Z9^Z4^Z8^Z5^Z7` IS PURELY LINEAR IN `T`!!

  2) W10 + ghost bit `g` at weight 1/2 (i+j=13 -> s13 in ghost column!):
     Inside mul3: computes `w12 - floor((s13 + 1)/2)` on W10!
     After `mul3_fwd(W10)`: `3*w12 - 3*floor((s13+1)/2) + (s13 & 1)` = **EXACT `-1.5 * s13` TO `±0.25` IN `C`!!**
     AND `(s13 & 1)` IS PURELY LINEAR IN `T`!!
     Wait: how much does `guard.py` ghost bit cost per row on W9 (`C=5`) and W10 (`C=4`)?
     CHECK!! On each row with a nonzero ghost bit `word[0]`, `guard.add` computes `MAJ(prev, word[0], carry)` (1 AND -> same 1 carry per bit, `+1` AND per row -> `+1` fwd / `+1` rev = `+2` T per row that touches ghost bit!).
     Let's emit BOTH on REAL `Tape(36)` right now and measure to the exact `0.25` T!!
"""
import sys
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
NEON = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(W44))
sys.path.insert(1, str(E38))
sys.path.insert(2, str(NEON))

import core
from core import Tape, ONE, plus, NW, K
from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]

# Verify the exact `-3*ceil(s/2) + (s&1)` identity!
for s in range(7):
    approx = -3 * ((s + 1) // 2) + (s & 1)
    print(f"  s={s}: -3*ceil(s/2)+(s&1) = {approx:+3d}, exact -1.5*s = {-1.5*s:+5.1f}, diff = {approx - (-1.5*s):+4.1f}")

# Check exact error of W10 + ghost(s13) + clk4/clk5 cub_C!
w12 = np.full(len(T), 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)
s13 = sum(Z[i] ^ Z[13 - i] for i in range(1, 7))
u4 = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, 5))
u5 = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, 6))
cub4_C = np.rint((1 << 27) * 2.5 * (u4 ** 3)).astype(np.int64)
cub5_C = np.rint((1 << 27) * 2.5 * (u5 ** 3)).astype(np.int64)

for nm, cub in [("W10_ghost13_clk4", cub4_C), ("W10_ghost13_clk5", cub5_C)]:
    # Inside mul3: Q = w12 - floor((s13 + 1)/2)  (note: adding (1 - (Z_i^Z_{13-i})) in ghost column!)
    # After mul3: 3*Q + (s13 & 1) + cub
    C0 = 3 * (w12 - ((s13 + 1) >> 1)) + (s13 & 1) + cub
    sh = round(float(np.mean(ideal_C - C0)))
    C = C0 + sh
    C_p = C ^ ((C ^ T) & 1)
    err = C_p - ideal_C
    print(f"{nm:20s}: sh={sh:+2d} err=[{err.min():+5.2f},{err.max():+5.2f}] rms={np.sqrt(np.mean(err**2)):.2f}")

# WAIT A SECOND!! CHECK `W9` WITH `w11` + `s12` + `s13` INSIDE `mul3`?!
# Look at W9 (`U = 2*(P + V) + (T & 1)`):
# In W9, `1` unit of `Q` = `3` units of `V` = `6` units of `U`!
# Wait: `s12` has weight `-1.5` in `V` = `-1/2` in `Q` -> ghost bit `g`!
# What about `s13` (weight `-0.75` in `V` = `-1/4` in `Q`)?
# In W9, if we ALSO include `s13` in the post-mul3 `TAIL_V` row (`-round(0.75 * s13)`), remember `exp4b` already showed:
#   `W9_clk5_s12_s13`: err = [-5.62, +4.47], rms = 1.52!
# Wait: let's see from `task-177` (when it completes!) what LP margin `W9_clk5_s12_s13`, `W10_d12_clk5_qpop`, and `W10_d12_clk5_qpop_r14` get!
print("\nDone quick ghost-bit identity check.")
