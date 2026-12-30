"""Search for minimum-rank / factored quadratic forms for FOLD_K reverse on 28 vars (D[0..17], v[0..6], low[0..2])."""
import sys, time, random
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
import numpy as np
from exception import adjust_pre_div2
from scale import low_carries, _pack, PRE_FI, _fi_from_masks, projection
from rare import cols

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
pre += low_carries(pre)  # 28 bits!
n = len(pre)  # 28
X = np.column_stack([np.ones(255, dtype=np.int64)] + pre) # 255 x 29

def gf2_solve(cols_pk, target_pk):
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
    z = target_pk
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None
        a, b = basis[p]
        sol ^= b; z ^= a
    return sol

def find_rank1_quadratic(mask_rows, target_bool, nvars=28, trials=20000, seed=42):
    """Search for L0 ^ (A & B) == target on mask_rows!
    Trick: fix A (or search over A!). Given A, target ^ L0 = A & B means:
    On rows where A == 0, L0 == target (linear system for L0!).
    On rows where A == 1, B == target ^ L0 (linear system for B!).
    Even simpler: target ^ L0 must be AFFINE on {A == 0} AND {target ^ L0} affine on {A == 1}?
    No! L0 is a single affine function, so:
    1) On {A == 0}, target must be AFFINE! (Wait: L0 is affine, so target = L0 on {A == 0}!)
    2) On {A == 1}, target ^ L0 = B is ALSO AFFINE -> so target is AFFINE on {A == 1} TOO!!
    WAIT A SECOND!!
    L0 ^ (A & B) == target  <==>  target is AFFINE on {A == 0} AND target is AFFINE on {A == 1}!!
    BECAUSE if target == f0 on {A==0} and target == f1 on {A==1} (both affine!), then
    target == f0 ^ (A & (f0 ^ f1))!!
    AND EVEN BETTER: if target is CONSTANT on {A == 0} (e.g. 0!), then A & B suffices (L0 = 0)!"""
    idx = np.flatnonzero(mask_rows)
    m = len(idx)
    Xm = X[idx, :nvars + 1]
    ym = target_bool[idx].astype(np.int64)
    # Build packed columns for fast evaluation
    # Actually: a function is affine on S iff y[S] is in colspace(X[S])!
    # Wait: if we pick a random hyperplane A = Xm @ a_vec, we can check both halves in O(nvars^2)!
    # Even better: we want A = 0 on MOST rows where target = 0, or search over A!
    # Wait: for sparse target (like k==9: 12 ones out of 255!), if A == 0 on 243-ish rows?
    # No! Wait: if target has 12 ones, on {A == 0} target is affine! If target == 0 on {A == 0},
    # then A MUST BE 1 ON ALL 12 ONES of target!!
    # OH!! STOP EVERYTHING!!
    # IF L0 == 0 (i.e. target == A & B):
    #   A MUST be 1 on ALL positive rows {y == 1}!!
    #   How many affine forms A are 1 on ALL positive rows?!
    #   It's a LINEAR SUBSPACE of GF(2)^{nvars+1}!
    pos = np.flatnonzero(ym == 1)
    neg = np.flatnonzero(ym == 0)
    # Find ALL affine forms A that equal 1 on ALL pos rows!
    # Solve Xm[pos] @ a = 1 over GF(2)
    def row_nullspace_and_part(M_mat, rhs):
        # M_mat is R x C
        R, C = M_mat.shape
        # Pack rows as ints of C+1 bits (last bit is rhs)
        rows = []
        for r in range(R):
            v = 0
            for c in range(C):
                if M_mat[r, c]:
                    v |= (1 << c)
            if rhs[r]:
                v |= (1 << C)
            rows.append(v)
        # RREF
        pivs = {}
        for v in rows:
            while v & ((1 << C) - 1):
                p = (v & ((1 << C) - 1)).bit_length() - 1
                if p not in pivs:
                    pivs[p] = v
                    break
                v ^= pivs[p]
            else:
                if v >> C:
                    return None, [] # inconsistent!
        # Back-sub
        for p in sorted(pivs):
            for q in pivs:
                if q != p and (pivs[q] >> p) & 1:
                    pivs[q] ^= pivs[p]
        free_cols = [c for c in range(C) if c not in pivs]
        part = 0
        for p, v in pivs.items():
            if (v >> C) & 1:
                part |= (1 << p)
        nulls = []
        for fc in free_cols:
            vec = 1 << fc
            for p, v in pivs.items():
                if (v >> fc) & 1:
                    vec |= (1 << p)
            nulls.append(vec)
        return part, nulls

    # Test PURE A & B (L0 = 0):
    part_A, nulls_A = row_nullspace_and_part(Xm[pos], np.ones(len(pos), dtype=int))
    print(f"    Pure A&B: pos={len(pos)}, neg={len(neg)}, affine forms ==1 on pos: {'NONE' if part_A is None else f'dim={len(nulls_A)}'}")
    if part_A is not None:
        # Pick random A in part_A + span(nulls_A), check if remaining neg rows (where A==1) can be separated by B (B==1 on pos, B==0 on neg&{A==1})!
        rng = random.Random(seed)
        # Precompute col packs for fast eval of A on neg
        neg_cols = [_pack(Xm[neg, c]) for c in range(nvars + 1)]
        def eval_mask(vec, cols):
            r = 0
            mm = vec
            while mm:
                lsb = mm & -mm
                r ^= cols[lsb.bit_length() - 1]
                mm ^= lsb
            return r
        # First check exact dim: if dim <= 16, enumerate ALL!
        limit = (1 << len(nulls_A)) if len(nulls_A) <= 15 else trials
        for it in range(limit):
            if len(nulls_A) <= 15:
                a_vec = part_A
                for bi in range(len(nulls_A)):
                    if (it >> bi) & 1:
                        a_vec ^= nulls_A[bi]
            else:
                a_vec = part_A
                for nv in nulls_A:
                    if rng.getrandbits(1):
                        a_vec ^= nv
            rem_neg_pk = eval_mask(a_vec, neg_cols)
            # Check if B == 1 on pos and B == 0 on rem_neg!
            # Collect indices of rem_neg
            rem_idx = []
            z = rem_neg_pk
            while z:
                lsb = z & -z
                rem_idx.append(neg[lsb.bit_length() - 1])
                z ^= lsb
            sub_idx = np.concatenate([pos, np.array(rem_idx, dtype=int)]) if rem_idx else pos
            sub_rhs = np.concatenate([np.ones(len(pos), dtype=int), np.zeros(len(rem_idx), dtype=int)]) if rem_idx else np.ones(len(pos), dtype=int)
            part_B, _ = row_nullspace_and_part(Xm[sub_idx], sub_rhs)
            if part_B is not None:
                print(f"    *** FOUND PURE A & B (0 constant)! A={a_vec}, B={part_B}, rem_neg={len(rem_idx)} ***")
                return (0, a_vec, part_B)

    # Also test general L0 ^ (A & B): check if target is affine on {A==0} AND {A==1}!
    # Equivalent: try L0 = 1 (i.e. ~(A & B)): swap pos and neg!
    part_A0, nulls_A0 = row_nullspace_and_part(Xm[neg], np.ones(len(neg), dtype=int))
    print(f"    Pure ~(A&B): affine forms ==1 on neg: {'NONE' if part_A0 is None else f'dim={len(nulls_A0)}'}")
    # Also test general L0: pick A from small weight or random? Wait: for L0 ^ (A & B),
    # if L0 = 0 or 1 fails, try random A? No, for random A, half of 255 rows are in {A==0} (127 rows) which has 29 cols -> affine probability 2^-98!
    # Wait: how did PRE_FI and PRE_NINE find rank-1 forms? Look at class_opt.py!
    return None

fi = _fi_from_masks(28, PRE_FI)
fi_v = projection(pre, fi)
print("1. Check k==9 on all 255 (28 vars):")
find_rank1_quadratic(np.ones(255, dtype=bool), k_orig == 9, 28)
print("2. Check k==8 on fi==1 (127 rows, 28 vars):")
find_rank1_quadratic(fi_v == 1, k_orig == 8, 28)
print("3. Check k==9 on fi==0 (128 rows, 28 vars):")
find_rank1_quadratic(fi_v == 0, k_orig == 9, 28)
print("4. Check k>=8 on all 255 (28 vars):")
find_rank1_quadratic(np.ones(255, dtype=bool), k_orig >= 8, 28)
print("5. Check k==8 on all 255 (28 vars):")
find_rank1_quadratic(np.ones(255, dtype=bool), k_orig == 8, 28)
print("6. Check k==9 on k>=8 (63 rows, 28 vars):")
find_rank1_quadratic(k_orig >= 8, k_orig == 9, 28)
