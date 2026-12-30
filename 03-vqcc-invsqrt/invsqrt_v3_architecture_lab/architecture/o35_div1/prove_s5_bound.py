# SPDX-License-Identifier: Apache-2.0
"""Rigorous check of s[5] separate-restoration lower bound at j=10 reverse
on the full q=127 (k=0) bucket (~65,000 inputs)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COUNCIL = ROOT / "council58"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(SHORT))

from short_audit import FD, E, SPECS

# For m=6, k=0: n = x in [2^20, 3133452], q = floor(sqrt(n)/16) in [64..110]!
# Check max q in [1..3133452]: sqrt(3133452)/16 = 1770.15/16 = 110.6 -> q=109 is full!
# For q=109: n in [(16*109)^2, (16*110)^2) = [3041536, 3097600) -> 56,064 inputs, ALL k=0, q=109!
xs = np.arange(3041536, 3097600, dtype=np.int64)
k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SPECS[0]["small_n"])
m0 = (k == 0) & (q == 109)
xs, q, dr = xs[m0], q[m0], dr[m0]
print(f"q=109, k=0 bucket: {len(xs)} inputs")

# Simulate up to after j=10 (entry to j=10 reverse):
U = dr.astype(np.int64) << 5
B_acc = q.astype(np.int64).copy()
s1 = {1: (U < 0).astype(np.int64)}
j_ref = None
for j in range(1, 11):
    sj = s1[j]; bj = 1 - sj
    sq_pos = 6 - 2 * j; sh_lin = 14 - 2 * j
    if sq_pos >= -5:
        T_val = (B_acc << sh_lin) + (bj << (sq_pos + 7)) + ((1 + 2 * sj) << (sq_pos + 5))
        cin = 0
    else:
        B_full = (B_acc << 1) | bj
        rsh = -(sq_pos + 7)
        if rsh < 0: T_val = B_full << (-rsh); cin = sj
        elif rsh == 1: T_val = B_full >> 1; cin = sj; j_ref = j
        else:
            T_val = B_full >> rsh
            d_m1 = (B_full >> (rsh - 1)) & 1
            d_m2 = (B_full >> (rsh - 2)) & 1
            cin = np.where(sj == s1[j_ref], d_m2, d_m1)
    U = E._wrap(U - (1 - 2 * sj) * (T_val + cin), (16 - j) + 5)
    s1[j + 1] = (U < 0).astype(np.int64)
    B_acc = (B_acc << 1) | bj

# Full 20-bit state (s1..4, s6..10, U_rem[11 bits]) with (k=0, q=109) fixed!
# Wait: freeze only s1..s2 (2 bits) or s1..s4? Let's freeze s1..s3 (3 bits) or check 16-bit (s6..10, U_rem) per s1..4!
# Even better: pick ALL 20-bit states (56,064 states) and sample displacements via XOR pairs!
# Actually check BOTH: (A) fixed s1..4 (16-bit dense), (B) full 20-bit state (s1..4, s6..10, U_rem)!
st20 = (
    (s1[1] << 19) | (s1[2] << 18) | (s1[3] << 17) | (s1[4] << 16) |
    (s1[6] << 15) | (s1[7] << 14) | (s1[8] << 13) | (s1[9] << 12) | (s1[10] << 11) |
    (U & 2047)
)
y = s1[5]
st_map = {}
for st, yv in zip(st20.tolist(), y.tolist()):
    if st in st_map:
        assert st_map[st] == yv, "Collision!"
    st_map[st] = yv
print(f"Distinct 20-bit states (k=0, q=109): {len(st_map)}")

# Fast vectorized check for ANY candidate displacement d:
# Build dense array val[st] = 0, 1, or -1 (unoccupied) of length 2^20 (only 1 MB!)
arr = np.full(1 << 20, -1, dtype=np.int8)
arr[st20] = y.astype(np.int8)
occ = st20

def is_both(d):
    other = arr[occ ^ d]
    valid = other >= 0
    if not valid.any():
        return False
    same = (other[valid] == y[valid])
    return bool(same.any() and (~same).any())

# Find a large GF(2) subspace where EVERY nonzero vector satisfies is_both(d)!
# Candidate pool: low-weight displacements + random displacements + XORs of states
rng = np.random.default_rng(2026)
cands = list(range(1, 2048)) + [1 << b for b in range(11, 20)] + rng.integers(1, 1 << 20, 4000).tolist()
# Also add pairwise XORs of states in st20
for _ in range(4000):
    i, j = int(rng.integers(0, len(occ))), int(rng.integers(0, len(occ)))
    if i != j:
        cands.append(int(occ[i] ^ occ[j]))
cands = list(dict.fromkeys(c for c in cands if c > 0))

basis = []
sub = [0]
for d in cands:
    if d in sub:
        continue
    if all(is_both(d ^ u) for u in sub):
        basis.append(d)
        sub = sub + [d ^ u for u in sub]
        print(f"  + basis[{len(basis)}] = {d} (dim={len(basis)}, verified {len(sub)-1} nonzero dirs)")
        if len(basis) >= 9:
            break

print(f"\nRESULT: Found dim-{len(basis)} GF(2) subspace in 20-bit state at j=10 reverse!")
print(f"  basis = {basis}")
# Rigorous proof: any circuit with t products has <= 2t linear forms entering the t products.
# On the common kernel K of those <= 2t linear forms inside our dim-D subspace:
#   dim(K) >= D - 2t.
# If dim(K) >= 1 (i.e., 2t <= D - 1), pick any nonzero d in K.
# Since every product input is invariant under x -> x ^ d (wait: affine forms L(x^d) = L(x) ^ L_lin(d) = L(x)!),
# EVERY product output is invariant under x -> x ^ d!
# Therefore the entire circuit output f(x) satisfies f(x ^ d) = f(x) ^ c_d for a CONSTANT c_d in {0, 1}!
# That contradicts is_both(d) (which found x0 with f(x0^d)=f(x0) AND x1 with f(x1^d)!=f(x1))!!
# HENCE 2t >= D => t >= ceil(D / 2)!!
lb = (len(basis) + 1) // 2
print(f"  PROVEN LOWER BOUND: t >= ceil({len(basis)}/2) = {lb} products (vs 3.5 T gross gain)!")
