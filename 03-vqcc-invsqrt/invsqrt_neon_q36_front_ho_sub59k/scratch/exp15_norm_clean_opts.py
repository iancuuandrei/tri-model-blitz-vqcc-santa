"""Scratch Exp 15: Exact K.Sim-verified Clean-Room NORM Optimizations!
Tests:
  1. Baseline #44 NORM: 51.00 fwd / 43.25 rev = 94.25 T.
  2. Verified P[3] reverse identity (`P[3] = ((P[2]^P[10]) & z3) ^ P[10]`): saves -0.50 T rev!
  3. Clean-room K=9 NORM (drop j=11 pair 11 AND + P[10] altogether! Let x=1,2,3 shift by k=9 instead of k=10!):
     - Check forward savings:
       * Pair 10 (bits 3,2): STILL need q = P[9] & ~x3 for Lodd (for x in 4..15, k=9!),
         NO P[10] = q & ~x2 (-1 AND!), NO Pair 11 (-1 AND!) -> saves -2.00 T fwd!
       * Wait: can we ALSO check if x=1,2,3 shifted by k=9 (n = 262144, 524288, 786432) stay 100% distinct
         after ROOT + CENTRE + DD7 DIV1 + DIV2 from all x in 4..255?!
     - Check reverse savings:
       * NO P[10] in reverse! So m2 doesn't need the P[9] & z_pair10 phase correction (-0.50 T rev)!
       * Plus P[3] identity (-0.50 T rev) -> saves -1.00 T rev (or -1.25 T rev)!
       * Total K=9 + P[3] = -3.00 to -3.25 T!
  4. ALSO check: What happens for K=8 (x=1..15 shifted by k=8) or shifting by k_max=9 with NET11(K=9) & NET10(K=9)!
     Wait: how many CSWAPs do _butterfly_net(11, 9) and _butterfly_net(10, 9) have? Check!
     AND check if ANY non-butterfly shift network for L=11, K=9 or L=10, K=9 has < 17 / < 15 CSWAPs!
"""
import sys
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38))
import core
from core import Tape, K
from vendor import norm_root, root
import arithmetic as a38

# 1. Check exact butterfly sizes for L=11, 10 and K=8, 9, 10:
for L in (11, 10):
    for Km in (8, 9, 10):
        net = norm_root._butterfly_net(L, Km)
        print(f"  _butterfly_net(L={L:2d}, K={Km:2d}): {len(net):2d} CSWAPs")

# 2. Check exact (Q, delta) and DD7 (q, P) for x=1..255 when x=1,2,3 shift by k=9 (no k=10!) vs k=10!
c_rc = Tape(36); c_rc.tag("RC")
X = list(range(22))
root.st_root(c_rc, X, 7)
root.st_centre(c_rc, X, 7)

xs_255 = np.arange(1, 256, dtype=np.int64)
k_std = np.array([10 - ((int(v).bit_length() - 1) // 2) for v in xs_255], dtype=np.int64)
k_k9  = np.minimum(k_std, 9)
n_k9  = xs_255 << (2 * k_k9)

s = K.Sim(len(xs_255), 36, seed=1)
s.set_word(range(22), n_k9)
s.run(c_rc.ops)
q_k9 = s.get_word(X[15:]) + 128
dr_k9 = s.get_word(X[:15], signed=True)
d_k9 = 2 * q_k9 + 1
a_k9, _ = a38.div(d_k9, 7, dr_k9, 5, 18, 5, 0, 7)
p_k9, _ = a38.div(d_k9, 7, ~a_k9, 8, 18, 2, 0, 3)

print("\n=== K=9 (NO k=10!) ON x=1, 2, 3 ===")
for xv in (1, 2, 3):
    i = xv - 1
    print(f"  x={xv}: k={k_k9[i]}, n={n_k9[i]}, q={q_k9[i]}, dr={dr_k9[i]}, P={p_k9[i]}")
# Check collisions with x=4..255 on (q, P) (and after CODE=(0,1,2,3)!)
CODE = np.array([0, 1, 2, 3], np.int64)
pf_k9 = p_k9 ^ CODE[np.maximum(0, k_k9 - 7)]
pairs_4_255 = set(zip(q_k9[3:].tolist(), pf_k9[3:].tolist()))
pairs_1_3 = list(zip(q_k9[:3].tolist(), pf_k9[:3].tolist()))
print(f"  x=1,2,3 (q, P^CODE): {pairs_1_3}")
print(f"  collisions with x=4..255: {[p for p in pairs_1_3 if p in pairs_4_255]}")
print(f"  x=1,2,3 pairwise distinct: {len(set(pairs_1_3)) == 3}")

# 3. WAIT A SECOND! Check x=1,2,3 ALSO when k_k8_for_123 = np.where(k_std==10, 8, k_std) (like model.md!)
k_8 = np.where(k_std == 10, 8, k_std)
n_8 = xs_255 << (2 * k_8)
s2 = K.Sim(len(xs_255), 36, seed=1)
s2.set_word(range(22), n_8)
s2.run(c_rc.ops)
q_8 = s2.get_word(X[15:]) + 128
dr_8 = s2.get_word(X[:15], signed=True)
print("\n=== x=1,2,3 SHIFTED BY k=8 (Compare to model.md!) ===")
for xv in (1, 2, 3):
    i = xv - 1
    print(f"  x={xv}: k={k_8[i]}, n={n_8[i]}, q={q_8[i]}, dr={dr_8[i]}")
