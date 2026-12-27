import ctypes
import time
import math
import numpy as np

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
DLL_PATH = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_xhigh_involution_sub195m\gf2_fast.dll"

lib = ctypes.CDLL(DLL_PATH)
lib.greedy_dual_subspace.argtypes = [
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8),
]
lib.greedy_dual_subspace.restype = ctypes.c_int

d = np.load(GUARDED)
aw = d["angle_words"].astype(np.int64)
edges = d["tree_edges"].astype(np.int64)
A, E = aw.shape  # 1219, 75

def gf2_rref(M):
    A_m = M.astype(np.uint8).copy()
    r, c = A_m.shape
    pivs = []; row = 0
    for j in range(c):
        idx = np.where(A_m[row:, j])[0]
        if len(idx) == 0: continue
        i = row + idx[0]
        if i != row: A_m[[row, i]] = A_m[[i, row]]
        others = np.where(A_m[:, j])[0]; others = others[others != row]
        A_m[others] ^= A_m[row]
        pivs.append(j); row += 1
    return A_m, pivs

def gf2_nullspace(M):
    R, pivs = gf2_rref(M)
    r, c = R.shape
    piv_set = set(pivs)
    free = [j for j in range(c) if j not in piv_set]
    ns = np.zeros((len(free), c), dtype=np.uint8)
    for k, f in enumerate(free):
        ns[k, f] = 1
        for ri, pc in enumerate(pivs):
            ns[k, pc] = R[ri, f]
    return ns

def gf2_rank(M):
    _, pivs = gf2_rref(M)
    return len(pivs)

def gf2_solve(A_mat, b_mat):
    r, c = A_mat.shape
    squeeze = (b_mat.ndim == 1)
    b = b_mat[:, None].astype(np.uint8) if squeeze else b_mat.astype(np.uint8)
    m = b.shape[1]
    aug = np.concatenate([A_mat.astype(np.uint8), b], axis=1)
    pivs = []; row = 0
    for j in range(c):
        idx = np.where(aug[row:, j])[0]
        if len(idx) == 0: continue
        i = row + idx[0]
        if i != row: aug[[row, i]] = aug[[i, row]]
        others = np.where(aug[:, j])[0]; others = others[others != row]
        aug[others] ^= aug[row]
        pivs.append(j); row += 1
    if np.any(aug[row:, c:]):
        return False, None
    X = np.zeros((c, m), dtype=np.uint8)
    for ri, pc in enumerate(pivs):
        X[pc] = aug[ri, c:]
    return True, (X[:, 0] if squeeze else X)

# =========================================================================
# TEST 1: Pure-w^64 subspace P for planting dense h_7 bank functions on 3+8 leaders (1,5,7,11)!
# =========================================================================
current_wire = {0: 0}; edge_wires = []; next_w = 1
for e, (p, c) in enumerate(edges):
    p, c = int(p), int(c)
    iw = current_wire[p]; op = next_w; next_w += 1; oc = next_w; next_w += 1
    edge_wires.append((iw, op, oc)); current_wire[p] = op; current_wire[c] = oc
leaf_wires = set(current_wire.values())
internal_wires = [w for w in range(1, next_w) if w not in leaf_wires]
var_idx = {w: i for i, w in enumerate(internal_wires)}
M_alpha = np.zeros((E, E), dtype=np.uint8)
M_beta  = np.zeros((E, E), dtype=np.uint8)
for e, (iw, op, oc) in enumerate(edge_wires):
    for M, ow in [(M_alpha, op), (M_beta, oc)]:
        if iw in var_idx: M[e, var_idx[iw]] ^= 1
        elif iw in leaf_wires: M[e, 74] ^= 1
        if ow in var_idx: M[e, var_idx[ow]] ^= 1
        elif ow in leaf_wires: M[e, 74] ^= 1

ns_diff = gf2_nullspace(M_alpha ^ M_beta)  # (32, 75)
P_basis = (ns_diff @ M_alpha.T) & 1        # (32, 75)

print("=== TEST 1: Pure-w^64 Gauge Subspace P across consecutive batches ===")
# Check if we can simultaneously plant dense h_7 functions on batches 1, 5, 7, 11
# WHILE keeping EVERY 4+7 follower batch (2,3,4,6,8,9,10,12,13,14) with 5/5 invariant b5^b6!
# Constraint for batch k to keep ALL 5 b5^b6 invariant: v[5k+j] == v[5(k-1)+j] for j=0..4!
# Build constraint matrix for ALL 14 follower transitions k=1..14!
C_all14 = []
for k in range(1, 15):
    for j in range(5):
        C_all14.append(P_basis[:, 5*k+j] ^ P_basis[:, 5*(k-1)+j])
C_all14 = np.stack(C_all14, axis=0)  # (70, 32)
ker_all14 = gf2_nullspace(C_all14)
print(f"  dim(P invariant across ALL 14 transitions): {len(ker_all14)}")

# Check invariant across ALL 10 4+7 transitions + each 3+8 leader!
for target_leaders in [[1], [5], [7], [11], [1, 5, 7, 11]]:
    C_47 = []
    for k in [2, 3, 4, 6, 8, 9, 10, 12, 13, 14] + target_leaders:
        for j in range(5):
            C_47.append(P_basis[:, 5*k+j] ^ P_basis[:, 5*(k-1)+j])
    C_47 = np.stack(C_47, axis=0)
    ker = gf2_nullspace(C_47)
    vecs = (ker @ P_basis) & 1
    if len(vecs):
        r_lead = [gf2_rank(vecs[:, 5*k:5*k+5].T) for k in target_leaders]
    else:
        r_lead = [0] * len(target_leaders)
    print(f"  P invariant on all 10 4+7 + leaders {target_leaders}: dim={len(vecs)}, rank_on_leaders={r_lead}")

# Check relaxing just 1 transition after each leader (e.g. only requiring invariance on leader k, letting k+1 drop 1..5 b5^b6 invs?
# Wait: what if we drop invariance ONLY on transitions k in {1, 5, 7, 11}? NO, we WANT invariance on {1,5,7,11}!)
# What if we allow a vector v in P to be equal on (k-1, k) for k=1,5,7,11 AND check how many 4+7 transitions break?
for k_lead in [1, 5, 7, 11]:
    C_k = np.stack([P_basis[:, 5*k_lead+j] ^ P_basis[:, 5*(k_lead-1)+j] for j in range(5)], axis=0)
    ker_k = gf2_nullspace(C_k)
    vecs_k = (ker_k @ P_basis) & 1
    # Find vectors in vecs_k that are nonzero on k_lead and break the MINIMUM number of 4+7 transitions!
    best_br = []
    # Check each basis vector of vecs_k restricted to k_lead
    R_k, pivs_k = gf2_rref(vecs_k[:, 5*k_lead:5*k_lead+5].T)
    print(f"  Leader k={k_lead:2d}: dim(equal on k-1,k)={len(vecs_k)}, rank on k={len(pivs_k)}/5")
    # Count how many of the 50 (10*5) 4+7 transition slots are broken by minimum-weight combinations!
    # Minimize total violations on 4+7 transitions for each target slot j in 0..4!
    for j in range(5):
        # Need v[5*k_lead + j] == 1, v[5*k_lead + j'] == 0 for j' != j
        ok, sol = gf2_solve(vecs_k[:, 5*k_lead:5*k_lead+5].T, np.eye(5, dtype=np.uint8)[:, j])
        if not ok:
            continue
        # Particular + nullspace of vecs_k[:, 5*k_lead:5*k_lead+5].T
        v0 = (sol @ vecs_k) & 1
        ns_0 = gf2_nullspace(vecs_k[:, 5*k_lead:5*k_lead+5].T)
        null_vecs = (ns_0 @ vecs_k) & 1  # vectors that are 0 on k_lead (and k_lead-1)
        # Check which 4+7 transition bits (10*5=50 bits) v0 breaks, and reduce greedily with null_vecs!
        def viol_vec(v):
            return np.array([v[5*kk+jj] ^ v[5*(kk-1)+jj] for kk in [2,3,4,6,8,9,10,12,13,14] for jj in range(5)], dtype=np.uint8)
        cur_v = v0.copy()
        cur_viol = viol_vec(cur_v)
        # Greedy local search in null_vecs
        improved = True
        while improved and len(null_vecs) > 0:
            improved = False
            for nv in null_vecs:
                cand_viol = cur_viol ^ viol_vec(nv)
                if cand_viol.sum() < cur_viol.sum():
                    cur_v ^= nv; cur_viol = cand_viol; improved = True
        print(f"    slot {j}: min 4+7 transition bits broken = {int(cur_viol.sum())}/50 (batches broken: {[kk for kk in [2,3,4,6,8,9,10,12,13,14] if any(cur_v[5*kk+jj]^cur_v[5*(kk-1)+jj] for jj in range(5))]})")

# =========================================================================
# TEST 2: Exact End-to-End 2-Slice Free-F' Mixed-High + Selector Proof-of-Concept!
# =========================================================================
print("\n=== TEST 2: Exact End-to-End Free-F' Mixed-High + Selector Verification on Batch 2 (m=24) ===")
k_b = 2
Bc = np.stack([(aw[:, 5*k_b+j]>>b)&1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
Bp = np.stack([(aw[:, 5*(k_b-1)+j]>>b)&1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
D_full = Bc ^ Bp  # (1219, 35)
G = D_full[:1216].reshape(76, 16, 35)
M_full = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (75, 15, 35)
_, pivs_out = gf2_rref(M_full.reshape(1125, 35))
m = len(pivs_out)  # 24
M_ind = M_full[:, :, pivs_out]  # (75, 15, 24)

# Test 2a: Build a real 4+7 high basis W_0 (dim H_0 = 52 -> 44 pure high products) + 24 Z_j = G_j * F_j!
# Represent H on h = 0..75 (76 rows):
# First 8 vectors: 1, h_0..h_6 (h = 0..75)
h_vals = np.arange(76, dtype=np.int64)
H_lin = np.stack([np.ones(76, dtype=np.uint8)] + [((h_vals >> i) & 1).astype(np.uint8) for i in range(7)], axis=1)  # (76, 8)
rng = np.random.default_rng(12345)

# Build 44 pure-high products -> W_0 of shape (76, 52), rank 52!
W0_cols = [H_lin[:, i].copy() for i in range(8)]
W0_mat = np.stack(W0_cols, axis=1)
# Iteratively pick products of linear combinations of current W0_cols until dim = 52
while W0_mat.shape[1] < 52:
    c1 = rng.integers(0, 2, size=W0_mat.shape[1], dtype=np.uint8)
    c2 = rng.integers(0, 2, size=W0_mat.shape[1], dtype=np.uint8)
    prod = ((W0_mat @ c1) & 1) & ((W0_mat @ c2) & 1)
    cand = np.concatenate([W0_mat, prod[:, None]], axis=1)
    if gf2_rank(cand) > W0_mat.shape[1]:
        W0_mat = cand
print(f"  Built W0 of shape {W0_mat.shape}, rank={gf2_rank(W0_mat)}")

# Now check: for ANY target vector x_j in F_2^76 on S_fit (52 rows of h in 0..75),
# choose S_fit = 52 rows where W0_mat[S_fit, :] is invertible!
# Find 52 linearly independent rows of W0_mat!
_, row_pivs = gf2_rref(W0_mat.T)
assert len(row_pivs) == 52
S_fit_15 = np.array(row_pivs, dtype=np.int64)
S_rem_15 = np.array([h for h in range(76) if h not in set(row_pivs)], dtype=np.int64)
print(f"  W0 invertible on {len(S_fit_15)} rows (S_fit_15), leaving {len(S_rem_15)} rows (S_rem_15)!")

# Now test the KEY THEOREM:
# Given 24 arbitrary binary target vectors G_target[0..23] on the 52 rows S_fit_15,
# each G'_j in W0 is uniquely determined on ALL 76 rows!
# Then check if there exist F'_0..F'_23 in W0 such that:
#   (1) {G'_0 * F'_0, ..., G'_23 * F'_23} together with W0 span ALL 76 dimensions of F_2^76!
#   (2) AND how many rows of slice l=14 can F'_j simultaneously match?!
# Pick 24 random G'_j in W0 (simulating fitted witnesses x^(15) on S_fit_15!)
G_primes = []
for j in range(24):
    # Ensure G'_j has enough weight (~38 ones)
    g_c = rng.integers(0, 2, size=52, dtype=np.uint8)
    G_primes.append((W0_mat @ g_c) & 1)

# For each j=0..23, check dim of { (G'_j * F) mod W0 : F in W0 }!
# Wait: W0_perp = left nullspace of W0_mat (shape (24, 76))!
W0_perp = gf2_nullspace(W0_mat.T)  # (24, 76)
assert W0_perp.shape == (24, 76)
ranks_mul = []
for j in range(24):
    # Matrix M_j (24, 52): column k is W0_perp @ (G'_j * W0_mat[:, k])
    prod_cols = (G_primes[j][:, None] & W0_mat)  # (76, 52)
    M_j = (W0_perp @ prod_cols) & 1  # (24, 52)
    ranks_mul.append(gf2_rank(M_j))
print(f"  For 24 random fitted G'_j in W0: rank of (F -> G'_j*F mod W0) = {ranks_mul}")
print(f"  ALL 24 surjective onto H/W0 (rank 24/24)? {all(r == 24 for r in ranks_mul)}!")
print(f"  Free DOF left in EACH F'_j after fixing G'_j*F'_j = Z_j (mod W0): {52 - 24} bits (= 28 rows of l=14!)")

# Verify simultaneously solving G'_j * F'_j = Z_j (mod W0) AND F'_j[S_fit_14] = target_14[j] (on 28 rows!)
# Pick 28 rows S_fit_14 of h=0..75
S_fit_14 = S_fit_15[:28]
ok_cnt = 0
for j in range(24):
    prod_cols = (G_primes[j][:, None] & W0_mat)
    M_j = (W0_perp @ prod_cols) & 1  # (24, 52)
    # Stack M_j (24, 52) and W0_mat[S_fit_14, :] (28, 52) -> (52, 52)!
    A_52 = np.concatenate([M_j, W0_mat[S_fit_14, :]], axis=0)
    r52 = gf2_rank(A_52)
    if r52 == 52:
        ok_cnt += 1
print(f"  Simultaneous 52x52 exact solve (24 Z_j constraints + 28 rows of l=14): {ok_cnt}/24 full rank (if <24, drop 1-2 rows -> 26-27 rows)!")
# Check 26 rows!
for nr in [28, 27, 26, 25, 24]:
    S14 = S_fit_15[:nr]
    cnt_ok = 0
    for j in range(24):
        prod_cols = (G_primes[j][:, None] & W0_mat)
        M_j = (W0_perp @ prod_cols) & 1
        A_sys = np.concatenate([M_j, W0_mat[S14, :]], axis=0)
        if gf2_rank(A_sys) == 24 + nr:
            cnt_ok += 1
    print(f"    nr={nr:2d} rows of l=14: {cnt_ok}/24 exact full-rank solves!")
