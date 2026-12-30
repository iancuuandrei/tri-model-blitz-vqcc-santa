import os, sys, time
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import cols, _pack, _solve_affine
from prefix import solve
from logic import factors

print("=== TARGET A: unscale (x=1..255, 30 signals) ===")
x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = adjusted(q_in, u, k_route)
v = q_in - 128
post = cols(y, 25) + cols(v, 3) + cols(r, 2)  # 30 bits
n_sig = len(post)
print(f"n_sig = {n_sig}, x=1..255: k>=8 count={int((k_orig>=8).sum())}, k==9 count={int((k_orig==9).sum())}")

# 1. Check if [k==9] on x=1..63 (k>=8) is affine!
X63 = np.column_stack([w[:63] for w in post])
y63 = (k_route[:63] == 9).astype(np.int64)
cols63 = [(1 << 63) - 1] + [_pack(w[:63]) for w in post]
lin9 = solve(cols63, _pack(y63))
print(f"  [k==9] on x=1..63 affine? {lin9 is not None}")

# Check if [k>=8] on x=1..255 is affine!
cols255 = [(1 << 255) - 1] + [_pack(w) for w in post]
y255 = (k_orig >= 8).astype(np.int64)
lin8 = solve(cols255, _pack(y255))
print(f"  [k>=8] on x=1..255 affine? {lin8 is not None}")

# Check if [k>=8] on x=1..255 has a 1-product (rank 1) representation via random hyperplane split!
from class_opt import one_product
try:
    p8 = one_product(post, y255, seed=42, steps=10000)
    print("  [k>=8] on x=1..255 has 1-product!!", len(p8[1]))
except ValueError:
    print("  [k>=8] on x=1..255: no 1-product in 10k trials")

# Check rank of ANY quadratic form for [k>=8] on x=1..255 (all 30 vars -> 466 monomials vs 255 rows!)
# Build full quadratic system on 30 vars: 1 + 30 + 435 = 466 cols
def min_quad_rank_greedy(bits_list, target, trials=200):
    m = len(target)
    one = (1 << m) - 1
    n = len(bits_list)
    pk = [_pack(b) for b in bits_list]
    t_pk = _pack(target)
    # Also check how many quadratic monomials are needed!
    # First check if a single quadratic form exists at all on all n vars:
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    all_cols = [one] + pk + [pk[i] & pk[j] for i, j in pairs]
    basis = {}
    nulls = []
    for idx, w in enumerate(all_cols):
        mask = 1 << idx
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, mask)
                break
            a, b = basis[p]
            w ^= a; mask ^= b
        else:
            nulls.append(mask)
    z = t_pk
    part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, len(nulls)
        a, b = basis[p]
        z ^= a; part ^= b
    # Compute symplectic rank of a solution mask
    def symp_rank(sol):
        qm = sol >> (1 + n)
        rows = [0] * n
        mm = qm
        while mm:
            lsb = mm & -mm
            idx = lsb.bit_length() - 1
            i, j = pairs[idx]
            rows[i] |= 1 << j
            rows[j] |= 1 << i
            mm ^= lsb
        pivs = {}
        for rw in rows:
            while rw:
                p = rw.bit_length() - 1
                if p not in pivs:
                    pivs[p] = rw
                    break
                rw ^= pivs[p]
        return len(pivs) // 2
    r0 = symp_rank(part)
    # Try linear-column subsets (small subsets of variables)
    return r0, len(nulls)

r_full, n_null = min_quad_rank_greedy(post, y255)
print(f"  [k>=8] quadratic solvable on 30 vars? part_rank={r_full}, nullity={n_null}")

# Check if there is a 2-product (rank 2) quadratic form for [k>=8]:
# If rank=2, f = L0 ^ A1*B1 ^ A2*B2. Fixing A1, B1 (4 buckets) leaves an affine function on each?
# Wait: even better, check on k>=8 AND k==9!
# Check if a 2-term conjunction q1 & q2 where BOTH q1, q2 have rank 1 exists!
# Wait: currently q1 has rank 1, leaves 132 rows (63 ones + 69 zeros).
# Can we find a rank-1 q1 that leaves <= 90 rows so q2 ALSO has rank 1?!
rng = np.random.default_rng(123)
best_fp = 999
for trial in range(5000):
    # Pick random linear form A; on A=0, solve for B?
    # Better: find rank-1 q1 = 1 on all 63 rows of k>=8, with minimal false positives on 64..255!
    # Take random linear form L that vanishes on a subset of 64..255, or random pair (A,B) with A&B=0 on k>=8!
    # Wait: if q1 = 1 ^ (A & B), then q1 = 1 on all 63 rows of k>=8 iff A & B == 0 on all 63 rows!
    # Find A orthogonal to some of 63 rows, then B orthogonal to the rest of 63 rows!
    pass

print("\n=== TARGET B: w21 (reg[22]) and w20 (reg[21]) on FULL 3,133,452 domain ===")
t0 = time.time()
# Compute exact reachable (q15..q21, w20, w21, w19, w18, rem12) over full domain in chunks!
N = 3133452
h_cor = correction()
seen_w21_8 = {}   # key = (v<<1)|w20 -> set of w21
seen_w21_9 = {}   # key = (v<<2)|(w20<<1)|w19 -> set of w21
seen_w20_8 = {}   # key = (v<<1)|w19 -> set of w20
seen_w20_9 = {}   # key = (v<<2)|(w19<<1)|w18 -> set of w20
seen_q18_7 = {}   # key = (q17, w20..w25) -> set of q18
seen_q18_8 = {}   # key = (q17, w19..w25) -> set of q18
seen_q18_9 = {}   # key = (q16, q17, w19..w25) -> set of q18
seen_q17_check = {} # check if q17 is determined by word + q15,q16 + r0,r1!

for lo in range(1, N + 1, 262144):
    hi = min(lo + 262144, N + 1)
    xs = np.arange(lo, hi, dtype=np.int64)
    k, q, p, u, y, r = adjust_pre_div2(xs)[0], None, None, None, None, None
    k_r, q_in, P_v, _, _ = adjust_pre_div2(xs)
    u_v = 2 * P_v + h_cor[(P_v >> 7) + 2048]
    y_v, r_v = adjusted(q_in, u_v, k_r)
    vv = q_in - 128  # 7 bits: q15..q21
    # Check bit indexing of y_v vs w1..w25!
    # In bm.py/numeric.py: y has 26 bits (bit 25 = 1, bits 24..0 = w25..w1)
    # Wait: let's verify! w25 = y>>24&1, w24 = y>>23&1, w23 = y>>22&1, w22 = y>>21&1, w21 = y>>20&1, w20 = y>>19&1, w19 = y>>18&1, w18 = y>>17&1
    w25 = (y_v >> 24) & 1
    w24 = (y_v >> 23) & 1
    w23 = (y_v >> 22) & 1
    w22 = (y_v >> 21) & 1
    w21 = (y_v >> 20) & 1
    w20 = (y_v >> 19) & 1
    w19 = (y_v >> 18) & 1
    w18 = (y_v >> 17) & 1
    q17 = (vv >> 2) & 1
    q18 = (vv >> 3) & 1
    q16 = (vv >> 1) & 1

    # Unique keys per chunk
    k8 = (vv << 1) | w20
    u8 = np.unique((k8 << 1) | w21)
    for code in u8:
        seen_w21_8.setdefault(int(code >> 1), set()).add(int(code & 1))

    k9 = (vv << 2) | (w20 << 1) | w19
    u9 = np.unique((k9 << 1) | w21)
    for code in u9:
        seen_w21_9.setdefault(int(code >> 1), set()).add(int(code & 1))

    kw20_8 = (vv << 1) | w19
    uw20 = np.unique((kw20_8 << 1) | w20)
    for code in uw20:
        seen_w20_8.setdefault(int(code >> 1), set()).add(int(code & 1))

    kw20_9 = (vv << 2) | (w19 << 1) | w18
    uw20_9 = np.unique((kw20_9 << 1) | w20)
    for code in uw20_9:
        seen_w20_9.setdefault(int(code >> 1), set()).add(int(code & 1))

    kq18_7 = (q17 << 6) | ((y_v >> 19) & 63)
    uq18 = np.unique((kq18_7 << 1) | q18)
    for code in uq18:
        seen_q18_7.setdefault(int(code >> 1), set()).add(int(code & 1))

    kq18_8 = (q17 << 7) | ((y_v >> 18) & 127)
    uq18_8 = np.unique((kq18_8 << 1) | q18)
    for code in uq18_8:
        seen_q18_8.setdefault(int(code >> 1), set()).add(int(code & 1))

print(f"Full-domain scan done in {time.time()-t0:.2f}s")
for name, d in [
    ("w21 from (q15..q21, w20)", seen_w21_8),
    ("w21 from (q15..q21, w20, w19)", seen_w21_9),
    ("w20 from (q15..q21, w19)", seen_w20_8),
    ("w20 from (q15..q21, w19, w18)", seen_w20_9),
    ("q18 from (q17, w20..w25)", seen_q18_7),
    ("q18 from (q17, w19..w25)", seen_q18_8),
]:
    conf = sum(1 for s in d.values() if len(s) > 1)
    print(f"  {name:35s}: distinct={len(d):4d}, conflicts={conf}")
