import os, sys, time
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from collections import Counter
from prefix import solve
from itertools import combinations

# Exact care set of w21 from (v=q15..q21, w20, rem12[8..0])
# Let's extract from the ACTUAL (v, u) bins AND also verify against full domain!
v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d_arr = 257 + 2 * v_arr
use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
acc = (1 << 27) + u_arr
for t in range(18, 10, -1):
    w_bit = (acc >= 0).astype(np.int64)
    if t == 12:
        w21_arr = w_bit
        rem13_arr = acc.copy()
    if t == 11:
        w20_arr = w_bit
        rem12_arr = acc.copy()
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

# Check patterns of (w20, w21) per v
pairs_by_v = [set() for _ in range(128)]
for vv, b20, b21 in zip(v_arr, w20_arr, w21_arr):
    pairs_by_v[int(vv)].add((int(b20), int(b21)))

print("Patterns of (w20, w21) across 128 values of v:")
print(" ", Counter(tuple(sorted(s)) for s in pairs_by_v))

# Check the EXACT 128-entry truth table of w21 when w20=0 and w20=1!
# Specifically: for each v in 0..127, let
#   f0(v) = w21 when w20=0 (or None if don't care)
#   f1(v) = w21 when w20=1 (or None if don't care)
f0 = [None] * 128
f1 = [None] * 128
for vv in range(128):
    for b20, b21 in pairs_by_v[vv]:
        if b20 == 0:
            assert f0[vv] is None or f0[vv] == b21
            f0[vv] = b21
        else:
            assert f1[vv] is None or f1[vv] == b21
            f1[vv] = b21

dc0 = sum(x is None for x in f0)
dc1 = sum(x is None for x in f1)
both = sum(f0[i] is not None and f1[i] is not None for i in range(128))
same = sum(f0[i] is not None and f1[i] is not None and f0[i] == f1[i] for i in range(128))
diff = sum(f0[i] is not None and f1[i] is not None and f0[i] != f1[i] for i in range(128))
print(f"f0 cares={128-dc0}, f1 cares={128-dc1}, both={both} (same={same}, diff={diff})")

# Check f0^1 vs f1: remember on ambiguous v, w21 = 1 ^ w20!
# So let g(v, w20) = w21 ^ w20 ^ 1:
#   When (w20, w21) = (0, 1) -> g = 0
#   When (w20, w21) = (1, 0) -> g = 0
#   What about non-ambiguous v?!
print("Checking w21 ^ w20 ^ 1:")
g_vals = {}
for vv in range(128):
    for b20, b21 in pairs_by_v[vv]:
        g_vals[(vv, b20)] = b21 ^ b20 ^ 1
print(f"  g=0 count: {sum(val==0 for val in g_vals.values())}, g=1 count: {sum(val==1 for val in g_vals.values())}")

# Wait: what is the arithmetic meaning of rem12 and w21?!
# At t=12 reverse, reg[12:22] holds rem12_10bit = (rem12 >> 12) & 1023!!
# Let's check: rem13 = rem12 + (2*w21 - 1)*(d << 12)!
# In units of 2^12: let R12 = rem12 >> 12 (signed 10-bit integer in [-512, 511]!)
# and R13 = rem13 >> 12!
R12 = rem12_arr >> 12
R13 = rem13_arr >> 12
print(f"R13 min={R13.min()}, max={R13.max()}, R12 min={R12.min()}, max={R12.max()}")
# Check how R13 compares to d!
print(f"When w21=1: (R13/d) min={(R13[w21_arr==1]/d_arr[w21_arr==1]).min():.4f}, max={(R13[w21_arr==1]/d_arr[w21_arr==1]).max():.4f}")
print(f"When w21=0: (R13/d) min={(R13[w21_arr==0]/d_arr[w21_arr==0]).min():.4f}, max={(R13[w21_arr==0]/d_arr[w21_arr==0]).max():.4f}")
print(f"When w21=1: (R12/d) min={(R12[w21_arr==1]/d_arr[w21_arr==1]).min():.4f}, max={(R12[w21_arr==1]/d_arr[w21_arr==1]).max():.4f}")
print(f"When w21=0: (R12/d) min={(R12[w21_arr==0]/d_arr[w21_arr==0]).min():.4f}, max={(R12[w21_arr==0]/d_arr[w21_arr==0]).max():.4f}")

# Check exact values of floor(2^27 / (d << 12)) = 32768 // d!
# Note: (2^27 + u) / (d << 12) = (32768 + u/4096) / d
# Since |u/4096| <= 128, (32768 + u/4096) in [32640, 32896]!
# And w21 is bit 0 of floor((2^27 + u)/(d << 12))? Let's check!
q12 = ((1 << 27) + u_arr) // (d_arr << 12)
print("Does w21 == q12 & 1?", np.array_equal(w21_arr, q12 & 1))
print("Does w21 == (q12 & 1) ^ 1?", np.array_equal(w21_arr, (q12 & 1) ^ 1))
# Wait: non-restoring division sign at step t=12!
# In non-restoring division, w25..w21 is the binary representation of floor((2^27+u)/(d<<12)) - 64!
# Check relationship between w21 and q12!
for vv in range(0, 128, 16):
    m = (v_arr == vv)
    print(f"  v={vv:3d} d={257+2*vv}: q12 in [{q12[m].min()},{q12[m].max()}], w21={set(w21_arr[m].tolist())}, w20={set(w20_arr[m].tolist())}, R12 in [{R12[m].min()},{R12[m].max()}]")
