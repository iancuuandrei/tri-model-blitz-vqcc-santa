import os, sys, time, random
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from itertools import combinations
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import cols, _pack, POST_Q1, _fi_from_masks, projection
from prefix import solve

# ==================================================================
# GOLDMINE 1: UNSCALE NULLSPACE SYMPLECTIC RANK MINIMIZATION
# ==================================================================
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
mask63 = (1 << 63) - 1
mask192 = one255 ^ mask63
q1_cur = _pack(projection(post, _fi_from_masks(n, POST_Q1)))
surv132 = mask63 | (q1_cur & mask192)

def symp_rank_from_rows(rows):
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = rw
                break
            rw ^= pivs[p]
    return len(pivs) // 2

def minimize_quad_rank(subset_mask, target_mask, label, restarts=30, seed=42):
    t0 = time.time()
    pairs = list(combinations(range(n), 2))
    all_cols = [one255] + pk + [pk[i] & pk[j] for i, j in pairs]
    basis = {}
    nulls = []
    for idx, col in enumerate(all_cols):
        w = col & subset_mask
        m = 1 << idx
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
            print(f"  {label}: NOT quadratically solvable!")
            return None
        a, b = basis[p]
        z ^= a; part ^= b
    off = 1 + n
    # Precompute skew-symmetric row representation (list of n bitmasks) for part and each null vector!
    def to_rows(sol):
        qm = sol >> off
        rows = [0] * n
        mm = qm
        while mm:
            lsb = mm & -mm
            i, j = pairs[lsb.bit_length() - 1]
            rows[i] |= 1 << j
            rows[j] |= 1 << i
            mm ^= lsb
        return rows
    part_rows = to_rows(part)
    qnulls = []
    for nv in nulls:
        if nv >> off:
            qnulls.append((nv, to_rows(nv)))
    print(f"  {label}: rows={subset_mask.bit_count()}, qnulls={len(qnulls)}, init_rank={symp_rank_from_rows(part_rows)} ({time.time()-t0:.2f}s)")

    # Fast rank reduction: try to make rows linearly dependent!
    # Actually: a matrix M (n x n skew-sym over GF(2)) has rank <= 2r iff there is an (n - 2r)-dim kernel!
    # Even simpler: try to ZERO OUT as many rows/cols as possible in some basis, OR coordinate descent + 2-opt!
    # Even BETTER: pick a random subspace V of dimension d (say d=4, 6, 8) and solve linearly for M in V x V!
    # WAIT A SECOND!! THAT'S GENIUS!!
    # If M has symplectic rank r, its column space has dimension 2r!
    # So pick a random linear subspace U of GF(2)^n of dimension 2r (or equivalently a random set of 2r linear forms u_1..u_{2r})
    # AND solve for a quadratic form ONLY on those 2r linear forms!!
    # Check: 2r linear forms have C(2r, 2) = r(2r-1) quadratic monomials!
    #   r=2 (4 forms):  6 quad monomials + 31 linear = 37 cols (vs 132 rows -> too small unless forms are chosen right)
    #   r=3 (6 forms): 15 quad + 31 linear = 46 cols
    #   r=4 (8 forms): 28 quad + 31 linear = 59 cols
    # No, wait: for ANY rank-r quadratic form, the skew-symmetric matrix M = sum_{k=1}^r (a_k b_k^T + b_k a_k^T) has rank 2r,
    # so EVERY column lies in span(a_1, b_1, ..., a_r, b_r) (dim 2r) -> M has n - 2r zero rows AFTER basis change!
    # Let's check greedy coordinate descent on qnulls first AND subspace projection!
    rng = random.Random(seed)
    best_r = symp_rank_from_rows(part_rows)
    best_sol = part
    for rs in range(restarts):
        cur = part if rs == 0 else best_sol
        cur_rows = list(part_rows) if rs == 0 else to_rows(best_sol)
        if rs > 0:
            # Perturb by random combination of qnulls
            for _ in range(rng.randint(1, 6)):
                nv, nr = qnulls[rng.randrange(len(qnulls))]
                cur ^= nv
                for i in range(n): cur_rows[i] ^= nr[i]
        cur_r = symp_rank_from_rows(cur_rows)
        # Try random greedy steps (fast!)
        order = list(range(len(qnulls)))
        for sweep in range(4):
            rng.shuffle(order)
            improved = False
            for idx in order:
                nv, nr = qnulls[idx]
                cand = [cur_rows[i] ^ nr[i] for i in range(n)]
                r2 = symp_rank_from_rows(cand)
                if r2 < cur_r:
                    cur ^= nv; cur_rows = cand; cur_r = r2; improved = True
            if not improved:
                break
        if cur_r < best_r:
            best_r = cur_r; best_sol = cur
            print(f"    restart {rs}: NEW BEST RANK = {best_r} ({time.time()-t0:.2f}s)")
    print(f"  {label}: FINAL best_rank = {best_r} ({time.time()-t0:.2f}s)")
    return best_r, best_sol

print("=== GOLDMINE 1: UNSCALE SYMPLECTIC RANK MINIMIZATION ===")
minimize_quad_rank(surv132, mask63, "q2 on surv132", restarts=15)
minimize_quad_rank(one255, mask63, "direct Q on all 255", restarts=15)

# ==================================================================
# GOLDMINE 2: w21 PIECEWISE STRUCTURE & FUSION36 Q37 GROSS SAVING
# ==================================================================
print("\n=== GOLDMINE 2: w21 PIECEWISE COMPLEXITY (halves & quarters of v) ===")
v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d_arr = 257 + 2 * v_arr
use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
bits = {f"q{15+i}": (v_arr >> i) & 1 for i in range(7)}
acc = (1 << 27) + u_arr
for t in range(18, 10, -1):
    bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
    if t == 11:
        R12 = acc >> 12
        bits["r8"] = (R12 >> 8) & 1
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

def piece_info(mask_idx, in_names, label):
    keys = np.zeros(int(mask_idx.sum()), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm][mask_idx] << j
    vals = bits["w21"][mask_idx]
    mp = {}
    for k, val in zip(keys, vals):
        mp[int(k)] = int(val)
    pts = sorted(mp.keys())
    m = len(pts); nin = len(in_names)
    one = (1 << m) - 1
    cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(nin)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    cols_all = []
    for deg in range(nin + 1):
        for comb in combinations(range(nin), deg):
            vv = one
            for j in comb: vv &= cs[j]
            cols_all.append(vv)
        if solve(cols_all, tt) is not None:
            print(f"  {label:28s}: cares={m:3d}, min_deg={deg}")
            break

for q21 in (0, 1):
    piece_info(bits["q21"] == q21, ["q15","q16","q17","q18","q19","q20","w20"], f"q21={q21} (v0..5,w20)")
for q21 in (0, 1):
    for q20 in (0, 1):
        m = (bits["q21"] == q21) & (bits["q20"] == q20)
        piece_info(m, ["q15","q16","q17","q18","q19","w20"], f"q21={q21},q20={q20} (v0..4,w20)")
        piece_info(m, ["q15","q16","q17","q18","q19","w20","r8"], f"q21={q21},q20={q20} (+r8)")
for top3 in range(8):
    m = ((v_arr >> 4) == top3)
    piece_info(m, ["q15","q16","q17","q18","w20"], f"top3={top3:03b} (v0..3,w20)")
