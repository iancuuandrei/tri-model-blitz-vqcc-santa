import json
import math
import numpy as np

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
d = np.load(GUARDED)
aw = d["angle_words"].astype(np.int64)
edges = d["tree_edges"].astype(np.int64)
A, E = aw.shape  # 1219, 75

def gf2_rank(M):
    A_m = M.astype(np.uint8).copy()
    r, c = A_m.shape
    piv = 0
    for j in range(c):
        idx = np.where(A_m[piv:, j])[0]
        if len(idx) == 0:
            continue
        i = piv + idx[0]
        if i != piv:
            A_m[[piv, i]] = A_m[[i, piv]]
        rows = np.where(A_m[:, j])[0]
        rows = rows[rows != piv]
        A_m[rows] ^= A_m[piv]
        piv += 1
    return piv

def mixed_part(bits_2d):
    # bits_2d: (1219, m) -> take 1216 rows as (76, 16, m), subtract row 0 & col 0 -> (75*15, m)
    G = bits_2d[:1216].reshape(76, 16, -1)
    M = G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :]
    return M[1:, 1:, :].reshape(-1, bits_2d.shape[1]).astype(np.uint8)

# 1. Inspect ALL bit-0 mixed equality classes across all 75 columns!
b0 = (aw & 1).astype(np.uint8)
b0_mix = mixed_part(b0)  # (1125, 75)
groups = {}
for e in range(E):
    key = b0_mix[:, e].tobytes()
    groups.setdefault(key, []).append(e)
print(f"=== Bit-0 mixed equality classes ({len(groups)} distinct out of 75 cols) ===")
for idx, cols in enumerate(groups.values()):
    if len(cols) > 1:
        print(f"  class {idx:2d} (size {len(cols)}): cols {cols}")

# 2. Check topological DAG of tree_edges!
# Edge e2 depends on edge e1 if e2's parent p2 was created by e1 (as child c1), OR e1 and e2 share parent p!
# Wait: in Givens tree, two edges sharing parent p do NOT commute (rotation on (p, c1) followed by (p, c2) != reverse)!
# Let's check the exact partial order (DAG) on the 75 edges!
last_on_vertex = {0: -1}
deps = [set() for _ in range(E)]
for e, (p, c) in enumerate(edges):
    p, c = int(p), int(c)
    if last_on_vertex[p] != -1:
        deps[e].add(last_on_vertex[p])
    last_on_vertex[p] = e
    last_on_vertex[c] = e

# Compute earliest and latest possible position of each edge in any topological order
anc = [set() for _ in range(E)]
for e in range(E):
    for d_ in deps[e]:
        anc[e].add(d_)
        anc[e] |= anc[d_]
desc = [set() for _ in range(E)]
for e in range(E):
    for a_ in anc[e]:
        desc[a_].add(e)

print(f"\n=== Topological DAG of tree_edges ===")
slack = [E - 1 - len(desc[e]) - len(anc[e]) for e in range(E)]
print(f"  min/median/max topological slack: {min(slack)} / {int(np.median(slack))} / {max(slack)}")
print(f"  edges with >10 slack: {sum(s > 10 for s in slack)} / 75")

# Check whether any topological reordering can align the stride-5 bit-0 classes into stride-6 (J=6) or stride-7 (J=7)!
# Look at class sizes:
class_sizes = sorted([len(c) for c in groups.values()], reverse=True)
print(f"  bit-0 class sizes: {class_sizes}")

# Check bit-1 relations across ALL 75 columns!
b1 = ((aw >> 1) & 1).astype(np.uint8)
b1_mix = mixed_part(b1)
print(f"\n=== Bit-1 mixed rank across all 75 cols: {gf2_rank(b1_mix)} / 75 ===")
for b in range(7):
    bb = ((aw >> b) & 1).astype(np.uint8)
    print(f"  bit {b} global mixed rank: {gf2_rank(mixed_part(bb))} / 75")

# Full 525 bits global mixed rank
all_bits = np.concatenate([((aw >> b) & 1).astype(np.uint8) for b in range(7)], axis=1)
all_mix = mixed_part(all_bits)
print(f"  ALL 525 bits global mixed rank: {gf2_rank(all_mix)} / 525")

# 3. Exact dead-cell map (parent_value == 0 when reconstructing u_vectors)
vectors = np.zeros((A, 76), dtype=np.float64)
vectors[:, 0] = 1.0
dead = np.zeros((A, E), dtype=bool)
for e, (p, c) in enumerate(edges):
    pv = vectors[:, p].copy()
    cv = vectors[:, c].copy()
    dead[:, e] = (pv == 0.0)
    theta = np.pi * (aw[:, e] / 64.0)
    cs, sn = np.cos(theta), np.sin(theta)
    vectors[:, p] = cs * pv - sn * cv
    vectors[:, c] = sn * pv + cs * cv
print(f"\n=== Dead cells (parent_value == 0): total={int(dead.sum())} / {A*E} ({100*dead.sum()/(A*E):.2f}%) ===")
dead_per_batch = [int(dead[:, 5*k:5*k+5].sum()) for k in range(15)]
print(f"  dead cells per J=5 batch: {dead_per_batch}")

# 4. Pure-w^64 gauge subspace P (dim 32) intersection with consecutive-batch invariant subspace!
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

def gf2_nullspace(M):
    A_m = M.astype(np.uint8).copy(); r, c = A_m.shape
    pivs = []; row = 0
    for j in range(c):
        idx = np.where(A_m[row:, j])[0]
        if len(idx) == 0: continue
        i = row + idx[0]
        if i != row: A_m[[row, i]] = A_m[[i, row]]
        others = np.where(A_m[:, j])[0]; others = others[others != row]
        A_m[others] ^= A_m[row]
        pivs.append(j); row += 1
    free = [j for j in range(c) if j not in pivs]
    ns = []
    for f in free:
        v = np.zeros(c, dtype=np.uint8); v[f] = 1
        for ri, pc in enumerate(pivs): v[pc] = A_m[ri, f]
        ns.append(v)
    return np.array(ns, dtype=np.uint8) if ns else np.zeros((0, c), dtype=np.uint8)

ns_diff = gf2_nullspace(M_alpha ^ M_beta)  # (32, 75)
P_basis = (ns_diff @ M_alpha.T) & 1        # (32, 75), rows span pure-w^64 subspace in F_2^75
print(f"\n=== Pure-w^64 subspace P (dim={len(P_basis)}) ===")
# Check projection of P onto each batch k (5 cols) and pair of batches (k-1, k)
for k in range(1, 15):
    # How many vectors in P have IDENTICAL 5-bit pattern on batch k-1 and batch k?
    # Constraint: v[5k+j] ^ v[5(k-1)+j] == 0 for j=0..4, AND nonzero on batch k!
    C_eq = np.zeros((5, len(P_basis)), dtype=np.uint8)
    for j in range(5):
        C_eq[j] = P_basis[:, 5*k+j] ^ P_basis[:, 5*(k-1)+j]
    ker_eq = gf2_nullspace(C_eq)  # (d, 32)
    vecs_eq = (ker_eq @ P_basis) & 1  # (d, 75)
    rank_on_k = gf2_rank(vecs_eq[:, 5*k:5*k+5].T)
    # Also without requiring same slot (just span of batch k-1 and batch k)
    rank_k_alone = gf2_rank(P_basis[:, 5*k:5*k+5].T)
    print(f"  batch k={k:2d}: dim(P|_k)={rank_k_alone}/5, dim(P equal on k-1 & k)={rank_on_k}/5")

# 5. Check symmetric non-invariant bit-0 features on batch k=2!
# In batch k=2 (cols 10..14 vs cols 5..9):
#   w0_prev = b0[:, 5..9], w0_cur = b0[:, 10..14], d0 = w0_prev ^ w0_cur = pure_h ^ pure_l!
# Check rank of:
#   (a) [1, a_0..a_10, b5^b6 (5)]
#   (b) + 5 masked invariants: (1 ^ d0_j) * w0_j
#   (c) + 10 alternating invariants: d0_i * w0_j ^ d0_j * w0_i
#   AND check if ANY bit of Delta_2 is in their linear span!
addr = np.arange(A)
a_bits = np.stack([(addr >> i) & 1 for i in range(11)], axis=1).astype(np.uint8)
print("\n=== Testing symmetric bit-0 invariants on follower batches k=2,3,4,6,8,9,10,12,13,14 ===")
for k in [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]:
    B_prev = np.stack([(aw[:, 5*(k-1)+j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
    B_cur  = np.stack([(aw[:, 5*k+j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
    D = B_prev ^ B_cur
    # Invariant b5^b6
    g_inv = np.stack([((aw[:, 5*k+j] >> 5) ^ (aw[:, 5*k+j] >> 6)) & 1 for j in range(5)], axis=1).astype(np.uint8)
    # bit 0 of prev & cur
    w0_p = b0[:, 5*(k-1):5*(k-1)+5]
    w0_c = b0[:, 5*k:5*k+5]
    d0 = w0_p ^ w0_c
    # Masked invariants: (1 ^ d0) & w0_p == (1 ^ d0) & w0_c
    s_mask = (1 ^ d0) & w0_p
    assert np.array_equal(s_mask, (1 ^ d0) & w0_c)
    # Alternating invariants: d0_i * w0_j ^ d0_j * w0_i
    s_alt = []
    for i in range(5):
        for j in range(i + 1, 5):
            v1 = (d0[:, i] & w0_p[:, j]) ^ (d0[:, j] & w0_p[:, i])
            v2 = (d0[:, i] & w0_c[:, j]) ^ (d0[:, j] & w0_c[:, i])
            assert np.array_equal(v1, v2)
            s_alt.append(v1)
    s_alt = np.stack(s_alt, axis=1)
    # Check GF(2) regression of D onto [1, a, g_inv, s_mask, s_alt]
    X = np.concatenate([np.ones((A, 1), dtype=np.uint8), a_bits, g_inv, s_mask, s_alt], axis=1)
    rX = gf2_rank(X)
    rD = gf2_rank(D)
    rXD = gf2_rank(np.concatenate([X, D], axis=1))
    print(f"  k={k:2d}: rank(X)={rX:2d}/32, rank(D)={rD:2d}, rem={rXD-rX:2d} (saved={rD-(rXD-rX)})")

# 6. Check EXACT Shannon counting lower bounds for guarded.npz (J=5, 6, 7)!
print("\n=== Exact Shannon Information-Theoretic Lower Bounds on guarded.npz ===")
# Total mixed entropy of guarded.npz: 385 * 1125 = 433,125 bits (+ pure h/l)
# Exact batch mixed ranks for J=5:
ranks_j5 = [30, 30, 24, 23, 24, 30, 24, 30, 24, 23, 23, 30, 24, 23, 23]
# Also compute exact mixed ranks for J=6 and J=7 on current column order (and best lower bound sum_r=385)
for name, J, n_in_base in [("J=5 (K=15, Q=405, W=82)", 5, 16), ("J=6 (K=13, Q=412, W=75)", 6, 17), ("J=7 (K=11, Q=419, W=68)", 7, 18)]:
    W_cap = 128 - 11 - 7 * J
    K = math.ceil(75 / J)
    Q = 370 + 7 * J  # verified from DOSSIER: J=5->405, J=6->412, J=7->419!
    # Suppose total mixed rank is 385 distributed across K batches (avg r = 385/K)
    r_avg = 385.0 / K
    # Pure + mixed bits per batch ~ r_avg * 1219 (Wait: pure h and pure l are only ~r_avg * (76+16) = 92 bits/col, already in 1219!)
    H_batch = r_avg * 1125.0  # conservative mixed-only entropy per batch
    # Model 1: S <= W_cap stored products + W_out direct writes (controls from n_in + S wires)
    best_C = 1e9
    best_S = 0
    for S in range(1, W_cap + 1):
        # Info of S stored products: sum_{t=0}^{S-1} (2*(n_in + t) - 2)
        cap_S = sum(2 * (n_in_base + t) - 2 for t in range(S))
        # Info per direct output write: 2*(n_in + S) - 2 + r_avg
        bits_per_W = 2 * (n_in_base + S) - 2 + r_avg
        W_need = max(0.0, (H_batch - cap_S) / bits_per_W)
        if S + W_need < best_C:
            best_C = S + W_need
            best_S = S
    T_pass_lb = K * best_C
    score_lb = 46.862097009445804 * Q * (6422 + 2 * T_pass_lb) / 1e6
    # Model 2: Unrestricted 128-qubit reversible (every gate reads all 127 other wires + targets r_avg)
    bits_per_gate_unres = 2 * 127 - 2 + r_avg
    T_pass_unres = (385 * 1125.0) / bits_per_gate_unres
    score_unres = 46.862097009445804 * Q * (6422 + 2 * T_pass_unres) / 1e6
    print(f"  {name}:")
    print(f"    Static-S<={W_cap} Shannon LB: {best_C:.1f}/batch (S={best_S}) -> T_pass >= {T_pass_lb:.0f} -> score >= {score_lb:.2f}M")
    print(f"    Unrestricted 128Q LB:     T_pass >= {T_pass_unres:.0f} -> score >= {score_unres:.2f}M")
