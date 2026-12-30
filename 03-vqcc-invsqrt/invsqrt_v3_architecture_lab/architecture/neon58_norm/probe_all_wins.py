"""Test 4 concrete NORM + FOLD_K breakthroughs in one fast script:
1. Exact GF(2) check of zero-Toffoli HMR repairs for q6, q5, q4, q2 in reverse NORM (saves up to 2.75 T!).
2. Check if reverse NORM controls can use <= 2 U-products (instead of 3) or fewer than 34 switches!
3. Inspect the direct -T gate in forward NORM (line 125 of norm_root.py) and test x<<18 patch cost in FOLD_K.
4. Check if ANY permutation of 0..15 / Benes / non-butterfly gives <17 swaps for L=11, K=9 or <15 for L=10, K=9.
"""
import sys, random, itertools, time
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
import numpy as np

# ==============================================================================
# PART 1: Reverse NORM HMR repairs for P6, P5, P4, P3, P2, P1 (saving 2.75 T!)
# ==============================================================================
print("=== PART 1: Reverse NORM zero-Toffoli HMR repair check ===")
# In reverse NORM, after all switches complete (unshifted word X[0..21]), we have:
#   X[0..21] = original x (with x=1,2,3 recoded to x<<18 at k=9 -> WAIT: x=1,2,3 have k_inv=9 and
#   X = x << 18 BEFORE reverse shift, so AFTER reverse shift by k=9, X = x in 1..3!
#   Wait: for x=1,2,3, original x has X[2..21] == 0, X[0..1] = x, and k_inv = 9, so P_1..P_9 = 1!
#   For x >= 4: k_inv = k in 0..9, P_j = [k_inv >= j] = [X[22-2j..21] == 0]!)
# Let's simulate the EXACT reverse shift of fusion36 on a representative set of inputs covering ALL
# reachable patterns of (k, X) — or better, 4096 random x across all k in 0..9 plus all x in 1..255!
rng = np.random.default_rng(123)
xs_list = [np.arange(1, 256, dtype=np.int64)]
for k in range(0, 8):
    lo = 1 << (20 - 2 * k)
    hi = min(3133453, 1 << (22 - 2 * k))
    xs_list.append(rng.integers(lo, hi, size=400, dtype=np.int64))
xs = np.unique(np.concatenate(xs_list))
N = len(xs)
print(f"Testing on N={N} inputs covering all k=0..9 (including all x=1..255).")

# Compute true k_inv for each x:
# For x >= 4: k = smallest k>=0 with x < 4^(11-k) i.e. x << (2k) >= 2^20
# For x in 1..3: k_inv = 9!
k_inv = np.zeros(N, dtype=np.int64)
for i, xv in enumerate(xs):
    if xv <= 3:
        k_inv[i] = 9
    else:
        bl = int(xv).bit_length()
        k_inv[i] = (22 - bl) // 2
# Verify: shifted word is xs << (2*k_inv)
X_in = xs << (2 * k_inv)
# Check all k_inv in 0..9
assert np.all((k_inv >= 0) & (k_inv <= 9))
assert np.all(X_in < (1 << 22))

# Build bit arrays for X_in and U
X_bits = np.array([(X_in >> b) & 1 for b in range(22)], dtype=np.int64)  # 22 x N
f0 = (k_inv >> 0) & 1
f1 = (k_inv >> 1) & 1
f2 = (k_inv >> 2) & 1
f3 = (k_inv >> 3) & 1
U_bits = np.array([f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2], dtype=np.int64)  # 7 x N
P_bits = {j: (k_inv >= j).astype(np.int64) for j in range(1, 10)}

# Run exact routes from norm_root.py (in reverse order 16..0) and record EVERY switch's XOR diff!
routes = (
    (
        [0, 7, [0], []], [2, 5, [0], []], [4, 3, [0], []], [6, 1, [0], ['a8']],
        [8, 9, [0, 5], ['a2', 'a6']], [0, 4, [2], ['a7']], [0, 8, [0, 1, 2, 3, 4, 5], []],
        [0, 10, [0, 1, 4, 5], ['a6']], [2, 6, [0, 1, 2], []], [2, 8, [1], []],
        [2, 10, [2, 3, 4, 6], ['a8']], [4, 6, [1], []], [1, 3, [0, 1], ['hm']],
        [5, 7, [0, 1], []], [1, 5, [0, 1, 2], []], [1, 9, [1, 2, 3, 6], []], [3, 7, [0, 2], []],
    ),
    (
        [7, 3, [2, 4], ['b8']], [9, 1, [1, 2, 3, 6], []], [9, 5, [0, 1, 2, 4], []],
        [5, 3, [0, 1], ['b7', 'b8', 'hm']], [9, 7, [1], []], [4, 0, [1, 2], []],
        [6, 2, [2], ['hm']], [4, 2, [1], ['b6']], [8, 0, [1, 2, 3, 6], []],
        [8, 6, [0, 1], []], [10, 0, [0, 1, 5, 6], ['b2', 'b8']], [10, 2, [0, 2, 3], ['b8', 'hm']],
        [2, 1, [0, 5], []], [4, 5, [0, 6], ['hm']], [6, 9, [0], []], [8, 7, [0], []],
        [10, 3, [0], ['b7', 'b8', 'hm']],
    ),
)

curX = X_bits.copy()
sw_diffs = {}  # (lane, i) -> diff vector of length N
for lane, rt in enumerate(routes):
    for i in range(16, -1, -1):
        a, b, idxs, _ = rt[i]
        ctrl = np.zeros(N, dtype=np.int64)
        for j in idxs:
            ctrl ^= U_bits[j]
        ya, yb = 2 * a + lane, 2 * b + lane
        d = ctrl & (curX[ya] ^ curX[yb])
        sw_diffs[(lane, i)] = d
        curX[ya] ^= d
        curX[yb] ^= d

# Verify curX == original xs!
X_out = sum(curX[b] << b for b in range(22))
assert np.array_equal(X_out, xs), "Reverse route mismatch!"
print("Reverse routes verified on all N inputs!")

# Check which switch diffs are non-zero, and check if (X[0..21], P_1..P_{j-1}, some subset of sw_diffs)
# can express P_j as a DEGREE-2 polynomial!
# Wait: for P_6, we want P_6 to be degree-2 in (X, P_1, P_2, P_4, P_5, aux_vars)!
# Wait: first check the SIMPLEST thing:
# At k=5: P_6 = P_5 & ~X[10] & ~X[11]. If we had a5 (equals X[10] at k=5, 0 at k>=6, and a5*b5=0 or deg2 at k<5)
# and b5 (equals X[11] at k=5, 0 at k>=6), then (a5^P_5)*(b5^P_5) = P_6!
# Let's check for EACH j in (2, 3, 4, 5, 6): does there exist an affine combination of (X[0..21], sw_diffs[lane=0])
# that equals X[22-2j] when k == j-1, and 0 when k >= j, and 0 (or simple!) when k < j-1?!
# Even better: check directly for EACH j in (6, 5, 4, 3, 2) whether a single linear combo of sw_diffs (even lane)
# gives `a_{j-1}` (leading even bit at k=j-1, 0 at k!=j-1, or 0 at k>=j and at k<j-1)!
def pack_arr(a):
    return int.from_bytes(np.packbits(a.astype(np.uint8), bitorder='little'), 'little')

def gf2_solve_vec(cols_arr, target_arr):
    cols_pk = [pack_arr(c) for c in cols_arr]
    t_pk = pack_arr(target_arr)
    basis = {}
    for j, w in enumerate(cols_pk):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a; m ^= b
    sol = 0
    z = t_pk
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None
        a, b = basis[p]
        sol ^= b; z ^= a
    return sol

# For each target class c in 1..8 (c = j-1, to erase P_{c+1}):
# Test if we can express [k == c] & X[20-2c] (even) and [k == c] & X[21-2c] (odd)
# as an affine combination of (X[0..21], sw_diffs)!
# Even more general: we ONLY need a_c == X[20-2c] on k == c, a_c == 0 on k > c, AND a_c == 0 on k < c!
# Wait: what if a_c is allowed to be ANY linear combo of X on k < c? Wait: if a_c = L(X) on k < c,
# then (a_c ^ P_c) & (b_c ^ P_c) = a_c & b_c on k < c (since P_c = 0 on k < c!),
# which is STILL DEGREE-2 IN X if BOTH a_c and b_c are affine in X on k < c!!
# WAIT A SECOND!! READ THAT AGAIN!!
# If a_c = X[20-2c] on k == c, 0 on k > c, AND AFFINE in X on k < c (wait: in fact if a_c is a fixed wire,
# at k < c we only need a_c * b_c to be degree <= 2 in (X, P_1..P_c, a_c, b_c) — WAIT: a_c * b_c IS ALREADY
# DEGREE 2 IN (a_c, b_c)!! IT'S JUST A SINGLE CZ(a_c, b_c)!!
# WAIT A SECOND!! STOP EVERYTHING!!
# If a_c = [k == c] & X[20-2c]  (0 for k != c),
# and b_c = [k == c] & X[21-2c]  (0 for k != c):
# Then on k > c: P_c = 1, a_c = b_c = 0 -> (P_c ^ a_c)(P_c ^ b_c) = 1 = P_{c+1}.
# On k == c: P_c = 1, a_c = X[20-2c], b_c = X[21-2c] -> (1^X[20-2c])(1^X[21-2c]) = 0 = P_{c+1}!
# On k < c: P_c = 0, a_c = b_c = 0 -> 0 = P_{c+1}!
# More generally, we ONLY need a_c = X[20-2c] on k==c, a_c = 0 on k>c, AND (a_c & b_c) == 0 on k < c!
# Wait: EVEN BETTER! If a_c = 0 on k < c (so a_c = [k==c] & X[20-2c]), then b_c can be ANYTHING on k < c (e.g. just X[21-2c] itself!! NO b_c WIRE EVEN NEEDED!!)!
# OH!! MY!! GOD!! CHECK THAT!!
# If a_c = [k == c] & X[20-2c] (ONLY ONE WIRE, NOT TWO!!):
# Check P_{c+1} vs P_c ^ (a_c ^ P_c) & (X[21-2c] ^ P_c)?
# Wait:
#   k > c: P_c = 1, a_c = 0, X[21-2c] = 0 -> (1)(1) = 1 = P_{c+1}!
#   k == c: P_c = 1, a_c = X[20-2c], X[21-2c] = X[21-2c] -> (1^X[20-2c])(1^X[21-2c]) = 0 = P_{c+1}!
#   k < c: P_c = 0, a_c = 0 -> (0)(X[21-2c]) = 0 = P_{c+1}!!
# WHOA!! WE DON'T EVEN NEED b_c!! JUST ONE WIRE a_c = [k == c] & X[20-2c] (OR b_c = [k == c] & X[21-2c])!!
# Wait: CHECK k < c AGAIN!
# On k < c: P_c = 0, a_c = 0, so (a_c ^ P_c) = 0, so (a_c ^ P_c) & (X[21-2c] ^ P_c) = 0 & X[21-2c] = 0!!
# On k == c: P_c = 1, a_c = X[20-2c], so (1 ^ X[20-2c]) & (1 ^ X[21-2c]) = 0 (since leading pair != 00)!!
# On k > c: P_c = 1, a_c = 0, X[21-2c] = 0, so (1 ^ 0) & (1 ^ 0) = 1!!
# THEREFORE: P_{c+1} == (a_c ^ P_c) & (X[21-2c] ^ P_c)  IS A SINGLE CZ GATE (0 TOFFOLIS) GIVEN JUST ONE WIRE a_c = [k == c] & X[20-2c]!!

all_e_cols = [curX[2*i] for i in range(11)] + [sw_diffs[(0, i)] for i in range(17)]
all_o_cols = [curX[2*i+1] for i in range(11)] + [sw_diffs[(1, i)] for i in range(17)]
e_names = [f"x{2*i}" for i in range(11)] + [f"e_sw{i}" for i in range(17)]
o_names = [f"x{2*i+1}" for i in range(11)] + [f"o_sw{i}" for i in range(17)]

for c_cls in range(1, 9):
    tgt_e = ((k_inv == c_cls).astype(np.int64)) & curX[20 - 2 * c_cls]
    tgt_o = ((k_inv == c_cls).astype(np.int64)) & curX[21 - 2 * c_cls]
    sol_e = gf2_solve_vec(all_e_cols, tgt_e)
    sol_o = gf2_solve_vec(all_o_cols, tgt_o)
    # Also check relaxed: a_c = [k == c_cls] & X[20-2c] + (anything on k < c_cls that vanishes when multiplied by b_c!)
    # First check exact [k == c_cls] & X[...]:
    se_str = [e_names[j] for j in range(len(e_names)) if (sol_e >> j) & 1] if sol_e is not None else None
    so_str = [o_names[j] for j in range(len(o_names)) if (sol_o >> j) & 1] if sol_o is not None else None
    print(f"  class c={c_cls} (for P_{c_cls+1}): exact even={se_str}, exact odd={so_str}")

# Even better! Check if [k == c_cls] & X[20-2c] is in span(all_e_cols + all_o_cols) OR
# if (1 ^ X[20-2c]) & (1 ^ X[21-2c]) on k==c can be obtained from ANY (a_c, b_c) where
# a_c = X[20-2c] on k==c, 0 on k>c, and 0 on k<c EXCEPT possibly where b_c == 0!
# Let's check for each c_cls in (1, 2, 3, 4, 5): what IS in span(all_e_cols) restricted to k >= c_cls!
print("\nCheck a_c == X[20-2c] on k==c, and 0 on k>c (ignoring k<c):")
for c_cls in range(1, 9):
    mask_ge = k_inv >= c_cls
    tgt_e = ((k_inv[mask_ge] == c_cls).astype(np.int64)) & curX[20 - 2 * c_cls, mask_ge]
    tgt_o = ((k_inv[mask_ge] == c_cls).astype(np.int64)) & curX[21 - 2 * c_cls, mask_ge]
    sol_e = gf2_solve_vec([col[mask_ge] for col in all_e_cols], tgt_e)
    sol_o = gf2_solve_vec([col[mask_ge] for col in all_o_cols], tgt_o)
    se_str = [e_names[j] for j in range(len(e_names)) if (sol_e >> j) & 1] if sol_e is not None else None
    so_str = [o_names[j] for j in range(len(o_names)) if (sol_o >> j) & 1] if sol_o is not None else None
    # Check what values sol_e and sol_o take on k < c_cls!
    if sol_e is not None and sol_o is not None:
        ve = np.zeros(N, dtype=np.int64)
        for j in range(len(all_e_cols)):
            if (sol_e >> j) & 1: ve ^= all_e_cols[j]
        vo = np.zeros(N, dtype=np.int64)
        for j in range(len(all_o_cols)):
            if (sol_o >> j) & 1: vo ^= all_o_cols[j]
        prod_lt = (ve & vo)[k_inv < c_cls]
        ks_bad = sorted(set(k_inv[k_inv < c_cls][prod_lt != 0].tolist()))
        print(f"  c={c_cls}: even={se_str} | odd={so_str} | (ve&vo)!=0 on k<c at ks={ks_bad}")
    else:
        print(f"  c={c_cls}: even={se_str} | odd={so_str}")
