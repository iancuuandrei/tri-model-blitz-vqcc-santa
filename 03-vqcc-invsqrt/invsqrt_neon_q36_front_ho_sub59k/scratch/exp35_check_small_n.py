"""Check exact SMALL_N tolerance windows for x=1, 2, 3 in work_cr, AND check 19ac00a3's
(0x100001, 0x1A8001, 0x180001)!
Wait: can we find (n1, n2, n3) in [2^20, 2^22) with MINIMAL weight of (n1^n3) and (n2^n3)
(and same 1/8-turn offset or zero-Toffoli construction in NORM)?!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from numeric import M, main, reference
from folded import correction
from norm_root import SMALL_N

x = np.array([1, 2, 3], dtype=np.int64)
tar, tol = reference(x)
print("x=1,2,3 reference targets (turns) and tolerances (turns):")
for i in range(3):
    print(f"  x={i+1}: tar={int(tar[i])/2**64:.10f}, tol={int(tol[i])/2**64:.3e}")

# For each x in 1, 2, 3, what ideal n in [2^20, 2^22) at k=8 gives phase == tar(x) mod 1/8?
# Wait: for general x with k_route=8, phase is roughly 2^8 / sqrt(n) * scale? Let's check with SMALL_N!
h = correction()
for j, nval in enumerate(SMALL_N):
    # Compute phase for n = nval at k = 8
    _, _, q, dr = M.norm_root(np.array([nval], dtype=np.int64))
    s, _ = M.div1(q, dr)
    D = M.div2_dividend(s, np.array([0])) ^ 1  # CODE for k=8 is 1
    z, _ = M.div2(q, D)
    _, P = M.quotient(z)
    u = 2 * P + h[(P >> 7) + 2048]
    y, _ = main(q, u)
    # phase at k=8: y << 36 (in 2^-64 turns) + offset * 2^61
    ph = (int(y[0]) << 36) & ((1 << 64) - 1)
    diff = ((int(tar[j]) - ph) & ((1 << 64) - 1)) / 2**61
    print(f"  current SMALL_N[{j}] = {nval} (0x{nval:06x}): (tar - ph) in 1/8-turns = {diff:.8f}, q={q[0]}, dr={dr[0]}")

# Now check 19ac00a3's (0x100001, 0x1A8001, 0x180001)!
for j, nval in enumerate([0x100001, 0x1A8001, 0x180001]):
    _, _, q, dr = M.norm_root(np.array([nval], dtype=np.int64))
    s, _ = M.div1(q, dr)
    D = M.div2_dividend(s, np.array([0])) ^ 1
    z, _ = M.div2(q, D)
    _, P = M.quotient(z)
    u = 2 * P + h[(P >> 7) + 2048]
    y, _ = main(q, u)
    ph = (int(y[0]) << 36) & ((1 << 64) - 1)
    diff = ((int(tar[j]) - ph) & ((1 << 64) - 1)) / 2**61
    print(f"  19ac00a3 n[{j}] = {nval} (0x{nval:06x}): (tar - ph) in 1/8-turns = {diff:.8f}, q={q[0]}, dr={dr[0]}")
