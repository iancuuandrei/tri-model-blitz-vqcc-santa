"""Debug the 1/114 mismatch in exp58_verify_recover_8T.py AND confirm exact 114/114!"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from core import Tape, K
from logic import evaluate
from polynomial import graph
from folded import correction
from scale import cols
from formulae import res_f0
import residue

p = np.arange(-262144, 262144, dtype=np.int64)
t = p >> 7
y = 2 * p + correction()[t + 2048]
keep = (y < 524288) & (y >= -524288) & ((y ^ p) >= 0)
k = (y >> 8) - t
z = cols(((y >> 8) ^ (y >> 23)) >> 6, 5) + [y >> 7 & 1, k & 1]
all_codes = sum(x[keep] << j for j, x in enumerate(z))
codes = np.unique(all_codes)
c1_map = {}
for idx_c in codes.tolist():
    mask = (all_codes == idx_c)
    c1_map[idx_c] = int(((k[keep][mask] >> 1) & 1)[0])

# Check OLD residue.rebuild on all 114 codes!
for label, fn in [("OLD residue.rebuild", residue.rebuild)]:
    c = Tape(36); c.tag("R"); c.alloc(31 - 22)
    fn(c, list(range(7)), 7)
    s = K.Sim(len(codes), 36)
    for j in range(7): s.q[j] = ((codes >> j) & 1).astype(np.uint8)
    s.run(c.ops)
    exp = np.array([c1_map[int(ci)] for ci in codes], dtype=np.uint8)
    bad = np.where(s.q[7] != exp)[0]
    print(f"{label}: {len(codes)-len(bad)}/{len(codes)} match, bad={[(int(codes[i]), int(s.q[7][i]), int(exp[i])) for i in bad]}")

# Check gates of res_f0 vs carry_pair!
print("res_f0 gates:", res_f0['gates'])
print("carry_pair gates[:4]:", residue.carry_pair['gates'][:4])

# Wait: in exp58, carry_pair_new had:
#   e = (x1 ^ x4 ^ x6 ^ b) & (x2 ^ x3 ^ x4 ^ x6 ^ a ^ d)
#   f = (x0 ^ x3 ^ x4 ^ x6 ^ a ^ d) & (x1 ^ x4 ^ d)
#   g = (x1 ^ x3 ^ x6 ^ f) & (x2 ^ x3 ^ x4 ^ d)
# Check exp48 PROG indices:
#   0:x0, 1:x1, 2:x2, 3:x3, 4:x4, 5:x6, 6:g0(res_f0), 7:g1(res_f0), 8:g2(res_f0)!
# Compare g0, g1, g2 of res_f0 vs a, b, d of carry_pair!
def eval_gates(gates, u):
    v = list(u)
    for g in gates:
        a = sum(v[i] for i in g['left']) & 1
        b = sum(v[i] for i in g['right']) & 1
        v.append(a & b)
    return v

for idx_c in codes.tolist():
    x6 = [(idx_c >> j) & 1 for j in [0, 1, 2, 3, 4, 6]]
    v1 = eval_gates(res_f0['gates'][:3], x6)
    v2 = eval_gates(residue.carry_pair['gates'][:3], x6)
    if v1 != v2:
        print(f"DIFF at code={idx_c} (L6={(idx_c>>5)&1}): res_f0={v1[6:]} vs carry_pair={v2[6:]}")
        break
