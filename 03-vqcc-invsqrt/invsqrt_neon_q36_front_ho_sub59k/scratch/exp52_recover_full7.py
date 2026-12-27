"""Test CEGAR synthesis of full 7-var RECOVER carry[1] at k=7 (saves -1.50 T -> 7.00 T!)
and also test if adding 1 extra free input bit (T[6] or L[5]) enables k=6 or k=7!
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
import numpy as np
from minand_struct import solve_cegar, evaluate, blocks_allowed
from folded import correction
from scale import cols

p = np.arange(-262144, 262144, dtype=np.int64)
t = p >> 7
y = 2 * p + correction()[t + 2048]
keep = (y < 524288) & (y >= -524288) & ((y ^ p) >= 0)
k = (y >> 8) - t
z = cols(((y >> 8) ^ (y >> 23)) >> 6, 5) + [y >> 7 & 1, k & 1]
codes = sum(x[keep] << j for j, x in enumerate(z))
c1_arr = (k[keep] >> 1) & 1

full7 = {}
for idx_c in np.unique(codes).tolist():
    mask = (codes == idx_c)
    vals = np.unique(c1_arr[mask])
    assert len(vals) == 1
    x7 = tuple((idx_c >> j) & 1 for j in range(7))
    full7[x7] = (int(vals[0]),)

print(f"full7 patterns = {len(full7)}", flush=True)
# Test k=7 with 5 clean wires + 2 CCX directly on target (strictly 7.00 T, 0 cand_compute!)
# Try blocks_allowed(7) first (fast!), then 5-clean-wire structure!
for name, k_g, allowed in [
    ("full7 k=7 blocks_allowed (2 clean -> 7.00 T!)", 7, blocks_allowed(7)),
    ("full7 k=7 3-block [0,1,2],[3,4],[5,6] (3 clean -> 7.00 T!)", 7, {0:set(), 1:{0}, 2:{0,1}, 3:set(), 4:{3}, 5:set(), 6:{5}}),
    ("full7 k=7 5-clean + 2-CCX -> 7.00 T!", 7, {0:set(), 1:{0}, 2:{0,1}, 3:{0,1,2}, 4:{0,1,2,3}, 5:{0,1,2,3,4}, 6:{0,1,2,3,4}}),
]:
    t0 = time.time()
    prog, nused = solve_cegar(full7, 7, 1, k_g, 'cadical195', start=40, add=10, seed=1, allowed=allowed)
    dt = time.time() - t0
    print(f"[{name}]: {'SAT' if prog else 'UNSAT'} (used={nused}, {dt:.2f}s)", flush=True)
    if prog:
        assert all(evaluate(prog, 7, a) == b for a, b in full7.items())
        print("  PROG:", prog, flush=True)
        break
