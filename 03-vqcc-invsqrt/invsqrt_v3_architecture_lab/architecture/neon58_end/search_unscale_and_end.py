import os, sys, time, random
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import cols, _pack
from prefix import solve
from logic import factors

# ------------------------------------------------------------------
# 1. UNSCALE: x = 1..255 (30 signals = word[0..24] + v[0..2] + r[0..1])
# ------------------------------------------------------------------
x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = adjusted(q_in, u, k_route)
v = q_in - 128
post = cols(y, 25) + cols(v, 3) + cols(r, 2)  # 30 bits
n = len(post)
pk = [_pack(b) for b in post]
one255 = (1 << 255) - 1
y_ge8 = (k_orig >= 8).astype(np.int64)     # 1 on x=1..63 (indices 0..62), 0 on 64..255
y_eq9 = (k_route == 9).astype(np.int64)    # 1 on x=4..15 (12 rows)
y_eq8 = ((k_orig >= 8) & (k_route != 9)).astype(np.int64)  # 51 rows

print("=== 1. UNSCALE RANK-1 + RANK-1 CONJUNCTION SEARCH ===")
# Strategy: find a rank-1 quadratic q1 = 1 on all 63 rows of k>=8 (indices 0..62)
# with FEW false positives on 63..254!
# Any linear form L on post has support on 0..62.
# Wait: for q1 = L0 ^ (A & B) to be 1 on 0..62:
#   On 0..62, q1 == 1 <=> L0 ^ (A & B) == 1.
#   Simpler case: L0 = 1 ^ L_lin, so A & B == L_lin on 0..62.
#   Even simpler: q1 = 1 ^ (A & B) where A & B == 0 on 0..62!
#   Wait: A can be ANY vector in the 30-dim space!
#   If we pick random A, let S1 = {i in 0..62 : A[i] == 1}.
#   Then on S1, we need B == 0 (if L0=1) or B == L0^1!
#   In general, fix A: on A=0 (subset of 0..62), we need L0 == 1!
#   On A=1 (subset of 0..62), we need L0 ^ B == 1!
#   Notice: if we fix A (random!), S0 = {i in 0..62 : A[i]=0}, S1 = {i in 0..62 : A[i]=1}.
#   We ONLY have 31 unknowns for L0 and 31 unknowns for B!
#   As long as |S0| <= 30 (and |S1| <= 30), BOTH L0 and B ALWAYS HAVE SOLUTIONS (with nullspace)!
#   Wait: |S0| + |S1| = 63, so if |S0| ~ 31 and |S1| ~ 32, BOTH are almost always solvable!
#   AND THEN on the remaining 192 rows (63..254), q1 will be 1 on ~half (~96 rows), OR if we use the nullspace of L0 and B we can minimize false positives, OR EVEN BETTER:
#   Check directly if q2 on the surviving rows has RANK 1 (1-product) OR LINEAR (0-product)!!

mask63 = (1 << 63) - 1
mask192 = one255 ^ mask63
all_aff = [one255] + pk

def solve_subset(subset_mask, target_mask):
    # Solve sum_j c_j * (all_aff[j] & subset_mask) == target_mask & subset_mask
    # Return (particular, nullspace_list)
    basis = {}
    nulls = []
    for j, col in enumerate(all_aff):
        w = col & subset_mask
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a; m ^= b
        else:
            nulls.append(m)
    z = target_mask & subset_mask
    part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, []
        a, b = basis[p]
        z ^= a; part ^= b
    return part, nulls

def eval_aff(mask):
    res = 0
    m = mask
    while m:
        lsb = m & -m
        res ^= all_aff[lsb.bit_length() - 1]
        m ^= lsb
    return res

rng = random.Random(2026)
found_q1 = []
for trial in range(2000):
    am = rng.getrandbits(n + 1)
    if am < 2: continue
    A = eval_aff(am)
    s0 = mask63 & ~A
    s1 = mask63 & A
    c0 = s0.bit_count()
    c1 = s1.bit_count()
    if c0 > 30 or c1 > 30: continue
    p0, n0 = solve_subset(s0, s0)  # L0 == 1 on s0
    if p0 is None: continue
    p1, n1 = solve_subset(s1, s1)  # L1 == 1 on s1 (where L1 = L0 ^ B)
    if p1 is None: continue
    # Try a few random nullspace combinations to minimize false positives on mask192!
    best_fp = 193
    best_pair = None
    for _ in range(8):
        m0 = p0
        for nv in n0:
            if rng.getrandbits(1): m0 ^= nv
        m1 = p1
        for nv in n1:
            if rng.getrandbits(1): m1 ^= nv
        L0 = eval_aff(m0)
        L1 = eval_aff(m1)
        q1 = (L0 & ~A) | (L1 & A)
        fp = (q1 & mask192).bit_count()
        if fp < best_fp:
            best_fp = fp
            best_pair = (am, m0, m0 ^ m1, q1)
    if best_fp <= 65:
        found_q1.append((best_fp, *best_pair))

found_q1.sort(key=lambda t: t[0])
print(f"Found {len(found_q1)} rank-1 q1 candidates with fp <= 65 (best fp = {found_q1[0][0] if found_q1 else 'none'})")
for fp, am, m0, mb, q1 in found_q1[:15]:
    # Check if q2 on surviving rows (mask63 | (q1 & mask192)) is AFFINE or RANK-1!
    surv = mask63 | (q1 & mask192)
    # Check affine:
    p_aff, _ = solve_subset(surv, mask63)
    if p_aff is not None:
        print(f"  JACKPOT! AFFINE q2!! fp={fp} (surv={surv.bit_count()})!")
        break
    # Check rank-1 q2 on surv! (Only 200 random A trials per candidate)
    hit_r1 = False
    for _ in range(400):
        a2m = rng.getrandbits(n + 1)
        if a2m < 2: continue
        A2 = eval_aff(a2m)
        u0 = surv & ~A2
        u1 = surv & A2
        if u0.bit_count() > 31 or u1.bit_count() > 31: continue
        # Wait: even if u0 > 31, still try if <= 65!
    # Actually test rank-1 with broader u0/u1 (rank of 31 cols is <=31, so u0 can have >31 rows ONLY if target lies in span; still worth checking if surv <= 100? Wait: on random subset of size ~60, chance is small, UNLESS fp <= 55!)
    # Wait: test rank-1 where q2 == 1 on mask63 and 0 on (q1 & mask192)
    # For rank-1 q2: L0 ^ A2 & B2 == [k>=8] on surv.
    # For each random A2, check if (mask63 & ~A2) is solvable on (surv & ~A2) AND (mask63 & A2) is solvable on (surv & A2)!
    for _ in range(500):
        a2m = rng.getrandbits(n + 1)
        if a2m < 2: continue
        A2 = eval_aff(a2m)
        u0 = surv & ~A2
        u1 = surv & A2
        if solve_subset(u0, mask63 & u0)[0] is not None and solve_subset(u1, mask63 & u1)[0] is not None:
            print(f"  RANK-1 q2 FOUND!! fp={fp} (surv={surv.bit_count()})!!")
            hit_r1 = True
            break
    if hit_r1:
        break

# ALSO check: can [k>=8] on ALL 255 rows be represented as a single rank-2 or rank-3 quadratic form?
# Test rank-2: L0 ^ A1*B1 ^ A2*B2. Fixing (A1, A2) splits 255 into 4 buckets (~64 each); on each bucket it must be affine!
# Since 64 > 31, a random (A1, A2) won't work unless algebraically special.
# What about rank-3? 8 buckets of ~32 rows each -> 31 unknowns vs 32 rows -> VERY LIKELY SOLVABLE!!
print("\n=== 1B. DIRECT RANK-3 QUADRATIC FOR [k>=8] ON ALL 255 ROWS (3 T + 1 T = 4 T vs 6 T!) ===")
# Fix A1, A2, A3 -> 8 buckets of ~32 rows.
# Wait: for rank-3 quadratic L0 ^ A1*B1 ^ A2*B2 ^ A3*B3:
# In the 8 buckets indexed by (a1, a2, a3) in {0,1}^3, the affine function is L0 ^ a1*B1 ^ a2*B2 ^ a3*B3.
# That's 4*31 = 124 affine unknowns vs 255 constraints (overconstrained! Not independent per bucket!).
# Wait: what about a 3-product DAG (1 internal + 2 outputs, or 2 internal + 1 output) for [k>=8]?!
# Wait: BEFORE that, test a 2-level stump: q = L0 ^ A*(L1 ^ B*C) [2 T] or q = (L0 ^ A*B) & (L1 ^ C*D) [already tested above]!
# WAIT: Why did fp only get <= 65 above? Because we only tried 2000 random A and 8 nullspace tries!
# Let's check what happens if we optimize L0 and L1 on the nullspace to MINIMIZE fp (or maximize zeros on mask192)!
print("Best 5 fp from random search:", [t[0] for t in found_q1[:5]])

# ------------------------------------------------------------------
# 2. Check q18 / q19 / q20 / w21 care-set algebraic structure
# ------------------------------------------------------------------
print("\n=== 2. CARE-SET STRUCTURE OF q18, q19, q20, w21 ===")
v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d_arr = 257 + 2 * v_arr
use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
bits = {f"q{15+i}": (v_arr >> i) & 1 for i in range(7)}
acc = (1 << 27) + u_arr
for t in range(18, 9, -1):
    bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

def analyze_fn(name, in_names, out_name):
    keys = np.zeros(len(v_arr), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm] << j
    vals = bits[out_name]
    mp = {}
    for k, val in zip(keys, vals):
        k = int(k); val = int(val)
        assert k not in mp or mp[k] == val
        mp[k] = val
    pts = sorted(mp.keys())
    ys = [mp[k] for k in pts]
    m = len(pts)
    nin = len(in_names)
    # Check min GF(2) degree
    cols_deg = []
    from itertools import combinations
    t_pk = sum(val << i for i, val in enumerate(ys))
    for deg in range(nin + 1):
        for comb in combinations(range(nin), deg):
            cm = sum(1 << j for j in comb)
            cols_deg.append(sum(int((pt & cm) == cm) << i for i, pt in enumerate(pts)))
        if solve(cols_deg, t_pk) is not None:
            min_deg = deg
            break
    print(f"  {name:18s}: n_in={nin}, care={m:3d}, min_GF2_deg={min_deg}")

analyze_fn("w23(q17..21,w22)", ["q21","q20","q19","q18","q17","w22"], "w23")
analyze_fn("w23(+q16,w21)", ["q21","q20","q19","q18","q17","q16","w21","w22"], "w23")
analyze_fn("q18(q17,w20..25)", ["q17","w20","w21","w22","w23","w24","w25"], "q18")
analyze_fn("q18(+w19)", ["q17","w19","w20","w21","w22","w23","w24","w25"], "q18")
analyze_fn("q18(+q16,w19)", ["q16","q17","w19","w20","w21","w22","w23","w24","w25"], "q18")
analyze_fn("q19(q18,w21..25)", ["q18","w21","w22","w23","w24","w25"], "q19")
analyze_fn("q19(+q17,w20)", ["q17","q18","w20","w21","w22","w23","w24","w25"], "q19")
analyze_fn("w21(q15..21,w20)", ["q15","q16","q17","q18","q19","q20","q21","w20"], "w21")
analyze_fn("w21(+w19)", ["q15","q16","q17","q18","q19","q20","q21","w20","w19"], "w21")
