import sys
import math
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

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

def mixed_part(bits_2d, low_bits=4):
    L = 1 << low_bits
    H = A // L
    G = bits_2d[:H * L].reshape(H, L, -1)
    M = G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :]
    return M[1:, 1:, :].reshape(-1, bits_2d.shape[1]).astype(np.uint8)

# =========================================================================
# 1. Exact dead cells (|pv| < 1e-12) and verify 0.000000 error when randomized!
# =========================================================================
vectors = np.zeros((A, 76), dtype=np.float64)
vectors[:, 0] = 1.0
dead = np.zeros((A, E), dtype=bool)
for e, (p, c) in enumerate(edges):
    pv = vectors[:, p].copy()
    cv = vectors[:, c].copy()
    dead[:, e] = (np.abs(pv) < 1e-12)
    theta = np.pi * (aw[:, e] / 64.0)
    cs, sn = np.cos(theta), np.sin(theta)
    vectors[:, p] = cs * pv - sn * cv
    vectors[:, c] = sn * pv + cs * cv

rng = np.random.default_rng(123)
aw_rand_dead = aw.copy()
aw_rand_dead[dead] = rng.integers(0, 128, size=int(dead.sum()))
u_orig = reconstruct_u_vectors(aw / 64.0, edges)
u_rd = reconstruct_u_vectors(aw_rand_dead / 64.0, edges)
print(f"=== 1. True dead cells (|pv| < 1e-12): {int(dead.sum())} / {A*E} ({100*dead.sum()/(A*E):.2f}%) ===")
print(f"  max |u_rand_dead - u_orig| = {np.max(np.abs(u_rd - u_orig)):.3e}")
print(f"  dead per J=5 batch: {[int(dead[:, 5*k:5*k+5].sum()) for k in range(15)]}")

# =========================================================================
# 2. Exact mixed ranks in 3+8, 4+7, 5+6 splits on guarded.npz!
# =========================================================================
print("\n=== 2. Mixed ranks of J=5 batches across 3+8, 4+7, 5+6 splits ===")
for low_bits in [3, 4, 5]:
    ranks = []
    for k in range(15):
        B = np.stack([(aw[:, 5*k+j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
        D = B if k == 0 else (B ^ B_prev)
        B_prev = B
        ranks.append(gf2_rank(mixed_part(D, low_bits=low_bits)))
    print(f"  split {low_bits}+{11-low_bits}: ranks={ranks}, sum={sum(ranks)}")

# =========================================================================
# 3. Check ALL 15 bit-1 mixed relations across all 75 columns!
# =========================================================================
b0 = (aw & 1).astype(np.uint8)
b1 = ((aw >> 1) & 1).astype(np.uint8)
b0_mix = mixed_part(b0, 4)
b1_mix = mixed_part(b1, 4)
# Find nullspace of b1_mix (columns of b1_mix that sum to 0)
def gf2_col_nullspace(M):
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
    free = [j for j in range(c) if j not in pivs]
    ns = []
    for f in free:
        v = np.zeros(c, dtype=np.uint8); v[f] = 1
        for ri, pc in enumerate(pivs): v[pc] = A_m[ri, f]
        ns.append(v)
    return np.array(ns, dtype=np.uint8)

ns_b1 = gf2_col_nullspace(b1_mix)
print(f"\n=== 3. Exact 15 bit-1 mixed relations (supports in col 0..74) ===")
for i, v in enumerate(ns_b1):
    cols = np.where(v)[0].tolist()
    batches = sorted(set(c // 5 for c in cols))
    print(f"  rel {i:2d}: cols={cols}, batches={batches}")

# =========================================================================
# 4. Can topological edge reordering align bit-0 & bit-1 relations to J=6 (K=13) or J=7 (K=11)?!
# =========================================================================
# First find exact DAG dependencies
last_on_v = {0: -1}
deps = [set() for _ in range(E)]
for e, (p, c) in enumerate(edges):
    p, c = int(p), int(c)
    if last_on_v[p] != -1:
        deps[e].add(last_on_v[p])
    last_on_v[p] = e
    last_on_v[c] = e

# Check the 20 bit-0 classes and whether their elements have DAG edges between them!
groups = {}
for e in range(E):
    groups.setdefault(b0_mix[:, e].tobytes(), []).append(e)
print(f"\n=== 4. DAG dependencies inside bit-0 classes and bit-1 relations ===")
# Compute transitive closure of deps
anc = [set() for _ in range(E)]
for e in range(E):
    for p_e in deps[e]:
        anc[e].add(p_e)
        anc[e] |= anc[p_e]

# Check greedy topological packing for J=6 and J=7 to minimize sum_r!
# First check if a simple topological sort can keep consecutive-batch bit-0 chains intact at J=6 and J=7!
def eval_order(order, J):
    # Verify valid topological order
    pos = {e: i for i, e in enumerate(order)}
    for e in range(E):
        for p_e in deps[e]:
            assert pos[p_e] < pos[e], f"Invalid topo order: {p_e} after {e}"
    K = math.ceil(E / J)
    aw_ord = aw[:, order]
    pad = np.zeros((A, K * J), dtype=np.int64)
    pad[:, :E] = aw_ord
    ranks = []
    exact_invs = []
    for k in range(K):
        B = np.stack([(pad[:, k*J+j] >> b) & 1 for j in range(J) for b in range(7)], axis=1).astype(np.uint8)
        D = B if k == 0 else (B ^ B_prev)
        B_prev = B
        ranks.append(gf2_rank(mixed_part(D, 4)))
        if k > 0:
            exact_invs.append(7 * J - gf2_rank(D))
    return ranks, exact_invs

# Try greedy topological packing for J=6 and J=7:
# At each batch k=0..K-1, choose J ready edges (all deps already placed) that maximize overlap of
# bit-0 classes with batch k-1 (and keep bit-1 relation partners adjacent, and match b5^b6 slot types!).
b0_cid = {}
for cid, cols in enumerate(groups.values()):
    for c in cols:
        b0_cid[c] = cid

# Also track for each column e its b5^b6 type (0..4)
g_type = [e % 5 for e in range(E)]

for J in [5, 6, 7]:
    # Default order first
    r_def, inv_def = eval_order(list(range(E)), J)
    print(f"  J={J} default order: sum_r={sum(r_def)}, ranks={r_def}, sum_inv={sum(inv_def)}")

    # Greedy topo order maximizing bit-0 chain continuation & bit-1 adjacency
    placed = []
    placed_set = set()
    prev_batch = []
    K = math.ceil(E / J)
    # Build bit-1 partner map from ns_b1
    b1_partners = [set() for _ in range(E)]
    for v in ns_b1:
        cs = np.where(v)[0].tolist()
        for c in cs:
            b1_partners[c].update(cs)
    for k in range(K):
        need = min(J, E - len(placed))
        cur_batch = []
        prev_cids = {b0_cid[e] for e in prev_batch}
        # Track remaining class sizes
        rem_in_cid = {}
        for e in range(E):
            if e not in placed_set:
                rem_in_cid[b0_cid[e]] = rem_in_cid.get(b0_cid[e], 0) + 1
        for slot in range(need):
            ready = [e for e in range(E) if e not in placed_set and deps[e].issubset(placed_set)]
            # Score each ready edge:
            # +100 if its b0_cid is in prev_cids (and not already taken in cur_batch!)
            # +20 if it unlocks future edges in same b0_cid
            # +10 if its b1_partner is in prev_batch or cur_batch
            # +5 if it has a large remaining b0_cid chain to start (when prev_cids exhausted)
            cur_cids = {b0_cid[e] for e in cur_batch}
            def score_e(e):
                sc = 0
                cid = b0_cid[e]
                if cid in prev_cids and cid not in cur_cids:
                    sc += 100
                elif cid not in cur_cids:
                    sc += 8 * rem_in_cid.get(cid, 0)
                if b1_partners[e] & (set(prev_batch) | set(cur_batch)):
                    sc += 15
                # Prefer matching slot g_type if possible
                if g_type[e] == (slot % 5):
                    sc += 3
                # Tie-break by original index
                return (sc, -e)
            best_e = max(ready, key=score_e)
            cur_batch.append(best_e)
            placed.append(best_e)
            placed_set.add(best_e)
        # Reorder slots inside cur_batch ONLY if no internal DAG edge is violated!
        if k > 0 and len(cur_batch) == J:
            has_internal_dep = any((deps[e] & set(cur_batch)) for e in cur_batch)
            if not has_internal_dep:
                aligned = [None] * J
                used = set()
                for j in range(J):
                    for e in cur_batch:
                        if e not in used and b0_cid[e] == b0_cid[prev_batch[j]]:
                            aligned[j] = e; used.add(e); break
                for j in range(J):
                    if aligned[j] is None:
                        for e in cur_batch:
                            if e not in used and g_type[e] == g_type[prev_batch[j]]:
                                aligned[j] = e; used.add(e); break
                for j in range(J):
                    if aligned[j] is None:
                        for e in cur_batch:
                            if e not in used:
                                aligned[j] = e; used.add(e); break
                placed[-J:] = aligned
                cur_batch = aligned
        prev_batch = cur_batch
    r_opt, inv_opt = eval_order(placed, J)
    print(f"  J={J} greedy topo:   sum_r={sum(r_opt)}, ranks={r_opt}, sum_inv={sum(inv_opt)}, invs={inv_opt}")

# =========================================================================
# 5. Check EXACT selector-shift capacity & low-slice peeling on Batch 2 (m=24) & Batch 1 (m=30)!
# =========================================================================
print("\n=== 5. Exact cost projection of Multi-Slice Selector + Joint-m Bilinear ===")
for label, m, free_low in [("Batch 0 (m=30, k=0)", 30, 0), ("Batch 1,5,7,11 (m=30, k>=1)", 30, 5), ("Batch 2,4,6,8,12 (m=24)", 24, 5), ("Batch 3,9,10,13,14 (m=23)", 23, 5)]:
    low_ccx = 11 - free_low
    print(f"  {label}:")
    for k_sel_slices in [0, 1, 2, 3, 4]:
        L_rem = 15 - k_sel_slices
        # Joint-m bilinear writes on L_rem slices (H=75):
        # 2*H + 2*L_rem - 3 + m = 147 + 2*L_rem + m
        W_joint = math.ceil((75 * L_rem * m) / (147 + 2 * L_rem + m))
        # Rows per selector with W_joint writes:
        g = 1 + (2 * W_joint) // m
        # Selectors needed for k_sel_slices (first slice gets ~32 rows from 24 mixed high, rest get 76 rows):
        if k_sel_slices == 0:
            s_tot = 0
        else:
            s_first = math.ceil((76 - 32) / g)
            s_rest = (k_sel_slices - 1) * math.ceil(76 / g)
            s_tot = s_first + s_rest
        # Total CCX: low_ccx + 68 (high+mixed) + s_tot + W_joint
        tot = low_ccx + 68 + s_tot + W_joint
        work_q = low_ccx + 68 + s_tot
        print(f"    k_sel={k_sel_slices}: L_rem={L_rem:2d}, W_joint={W_joint:3d}, g={g:2d}, sels={s_tot:2d}, work_q={work_q:3d} -> TOT={tot:3d} CCX")
