import os, sys, time
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted

# Sample 200,000 inputs across full domain + small x to test if ANY of q15, q16, q17, r0, r1
# is uniquely determined by the remaining wires at END!
rng = np.random.default_rng(42)
xs = np.unique(np.r_[np.arange(1, 20000, dtype=np.int64), rng.integers(1, 3133453, 250000)])
k_r, q_in, P, _, _ = adjust_pre_div2(xs)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = adjusted(q_in, u, k_r)
v = q_in - 128

print(f"Testing on {len(xs)} inputs: y in [{y.min()}, {y.max()}], r in [{r.min()}, {r.max()}], u in [{u.min()}, {u.max()}]")

# Check q17 from (y[top 10 bits], q15, q16) and from (y, r, q15, q16)
# Note: w25..w1 = y & ((1<<25)-1), r0,r1 = r & 3
# Pack (y, r, v_without_bit) into uint64!
for name, bit_vals, other_key in [
    ("q17 from (y, r, q15, q16)", (v >> 2) & 1, (y.astype(np.uint64) << 4) | ((r & 3).astype(np.uint64) << 2) | (v & 3).astype(np.uint64)),
    ("q17 from (y>>17 = w18..25, q16)", (v >> 2) & 1, ((y >> 17).astype(np.uint64) << 1) | ((v >> 1) & 1).astype(np.uint64)),
    ("q17 from (y>>18 = w19..25, q16)", (v >> 2) & 1, ((y >> 18).astype(np.uint64) << 1) | ((v >> 1) & 1).astype(np.uint64)),
    ("q17 from (y>>16 = w17..25, q16)", (v >> 2) & 1, ((y >> 16).astype(np.uint64) << 1) | ((v >> 1) & 1).astype(np.uint64)),
    ("q17 from (y>>15 = w16..25)", (v >> 2) & 1, (y >> 15).astype(np.uint64)),
    ("q16 from (y, r, q15, q17)", (v >> 1) & 1, (y.astype(np.uint64) << 4) | ((r & 3).astype(np.uint64) << 2) | (((v >> 2) & 1) << 1).astype(np.uint64) | (v & 1).astype(np.uint64)),
    ("q15 from (y, r, q16, q17)", v & 1, (y.astype(np.uint64) << 4) | ((r & 3).astype(np.uint64) << 2) | ((v >> 1) & 3).astype(np.uint64)),
    ("r0  from (y, r1, q15..17)", r & 1, (y.astype(np.uint64) << 4) | (((r >> 1) & 1).astype(np.uint64) << 3) | (v & 7).astype(np.uint64)),
    ("r1  from (y, r0, q15..17)", (r >> 1) & 1, (y.astype(np.uint64) << 4) | ((r & 1).astype(np.uint64) << 3) | (v & 7).astype(np.uint64)),
]:
    comb = (other_key << 1) | bit_vals.astype(np.uint64)
    ucomb = np.unique(comb)
    confs = int(np.sum((ucomb[1:] >> 1) == (ucomb[:-1] >> 1)))
    print(f"  {name:36s}: unique_keys={len(ucomb)-confs:7d}, conflicts={confs}")
