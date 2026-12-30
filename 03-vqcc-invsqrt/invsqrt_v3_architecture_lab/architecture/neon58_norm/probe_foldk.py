"""Test exact Boolean complexity of FOLD_K reverse (g=[k>=8], i=[k==8], j=[k==9]) on the 255 saturated rows (D[0..17], v[0..6], low[0..2])."""
import sys, time
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
import numpy as np
from exception import adjust_pre_div2
from scale import low_carries, _pack
from rare import cols

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
pre += low_carries(pre)  # 28 bits!
n = len(pre)
N = len(x)
print(f"N={N}, n_vars={n}, counts: k=7: {np.sum(k_orig==7)}, k=8: {np.sum(k_orig==8)}, k=9: {np.sum(k_orig==9)}")

# Check affine separability on subsets!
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

def gf2_rank_and_nulls(cols_pk):
    basis = {}
    nulls = []
    for j, w in enumerate(cols_pk):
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
    return len(basis), basis, nulls

def check_subset(name, mask_idx, target_bool, nvars=28):
    sub_cols = [(1 << int(np.sum(mask_idx))) - 1] + [_pack(pre[j][mask_idx]) for j in range(nvars)]
    t_pk = _pack(target_bool[mask_idx].astype(int))
    sol = gf2_solve(sub_cols, t_pk)
    print(f"  {name} (rows={int(np.sum(mask_idx))}, nvars={nvars}): affine={'YES' if sol is not None else 'NO'}")
    # Also check degree-2!
    if sol is None:
        # Build all quadratic monomials
        qcols = list(sub_cols)
        pairs = []
        for i in range(nvars):
            for j in range(i + 1, nvars):
                qcols.append(sub_cols[1 + i] & sub_cols[1 + j])
                pairs.append((i, j))
        rk, basis, nulls = gf2_rank_and_nulls(qcols)
        # Solve
        z = t_pk
        part = 0
        ok = True
        while z:
            p = z.bit_length() - 1
            if p not in basis:
                ok = False; break
            a, b = basis[p]
            part ^= b; z ^= a
        print(f"    deg-2 solvable? {ok} (span rank={rk}/{int(np.sum(mask_idx))}, nullspace dim={len(nulls)})")
        if ok:
            # Check if a rank-1 quadratic (A & B ^ L) exists!
            # Wait: let's check using random/structured search or check rank of quadratic part!
            pass

all_m = np.ones(N, dtype=bool)
hi_m = k_orig >= 8
check_subset("k==9 on k>=8 (63 rows)", hi_m, k_orig == 9, 28)
check_subset("k==9 on k>=8 (25 vars, no carries)", hi_m, k_orig == 9, 25)
check_subset("k>=8 on all 255", all_m, k_orig >= 8, 28)
check_subset("k==9 on all 255", all_m, k_orig == 9, 28)
check_subset("k==8 on all 255", all_m, k_orig == 8, 28)
check_subset("k==9 on k!=8 (204 rows)", k_orig != 8, k_orig == 9, 28)
check_subset("k==8 on k!=9 (243 rows)", k_orig != 9, k_orig == 8, 28)

# Also check if there is a linear split on 63 rows (k==9 vs k==8) on 28 vars, AND
# check whether on the k==8 side of PRE_FI, [k==8] is quadratic on 28 vars!
from scale import _fi_from_masks, PRE_FI, projection
fi = _fi_from_masks(28, PRE_FI)
fi_v = projection(pre, fi)
check_subset("k==8 on fi==1 (28 vars!)", fi_v == 1, k_orig == 8, 28)
check_subset("k==8 on fi==1 (26 vars)", fi_v == 1, k_orig == 8, 26)
check_subset("k==9 on fi==0 (28 vars)", fi_v == 0, k_orig == 9, 28)
