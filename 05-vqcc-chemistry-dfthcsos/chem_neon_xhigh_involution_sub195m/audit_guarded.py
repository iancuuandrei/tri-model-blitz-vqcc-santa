import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, reconstruct_u_vectors, symmetric_from_lower
from dfthcsos.scoreinfra.reference import load_factorization, load_fixed_shifts, load_reference, check_fcidump, UPPER_ENERGY

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
d = np.load(GUARDED)
aw = d["angle_words"].astype(np.int64)
edges = d["tree_edges"].astype(np.int64)
A, E = aw.shape
print(f"A={A}, E={E}")

# 1. Inspect b5 ^ b6 across columns
b5 = (aw >> 5) & 1
b6 = (aw >> 6) & 1
g = b5 ^ b6
addr = np.arange(A, dtype=np.int64)
a_bits = np.stack([(addr >> i) & 1 for i in range(11)], axis=1)

# Check if g[:, e] equals any simple function of a_bits
prods = {}
for i in range(11):
    prods[f"a{i}"] = a_bits[:, i]
for i in range(11):
    for j in range(i + 1, 11):
        prods[f"a{i}*a{j}"] = a_bits[:, i] & a_bits[:, j]
prods["0"] = np.zeros(A, dtype=np.int64)
prods["1"] = np.ones(A, dtype=np.int64)

print("\n--- Column b5^b6 inspection ---")
for e in range(E):
    matches = [name for name, vec in prods.items() if np.array_equal(g[:, e], vec)]
    if not matches:
        # check negated
        matches = ["~" + name for name, vec in prods.items() if np.array_equal(g[:, e], 1 ^ vec)]
    if e < 25 or not matches:
        print(f"  col {e:2d} (batch {e//5:2d}, slot {e%5}): sum={g[:,e].sum():4d}, matches={matches[:4]}")

# 2. Check exact sign-gauge freedom on the Givens tree!
# Each edge e=(p,c) takes current wire of p, outputs two wires: new_p and new_c.
# Let's build the binary tree of wires.
# Wire 0 is initial v[0]=1 (root).
# For each edge e=(p,c):
#   in_wire = current_wire[p]
#   out_p_wire = new wire ID
#   out_c_wire = new wire ID
#   current_wire[p] = out_p_wire
#   current_wire[c] = out_c_wire
# After all 75 edges, the 76 leaf wires are current_wire[0..75].
# The internal wires are all wire IDs in [1..2*75] that are NOT leaves.
current_wire = {0: 0}
edge_wires = []
next_w = 1
for e, (p, c) in enumerate(edges):
    p, c = int(p), int(c)
    iw = current_wire[p]
    op = next_w; next_w += 1
    oc = next_w; next_w += 1
    edge_wires.append((iw, op, oc))
    current_wire[p] = op
    current_wire[c] = oc

leaf_wires = set(current_wire.values())
internal_wires = [w for w in range(1, next_w) if w not in leaf_wires]
print(f"\nTree wires: total={next_w}, root=1, leaves={len(leaf_wires)}, internal={len(internal_wires)}")
assert len(leaf_wires) == 76 and len(internal_wires) == 74

# Check exact sign-gauge map:
# Given 75 arbitrary binary targets t[0..74] in {0,1} (desired bit5^bit6 for each edge!),
# wait: for any sign assignment sigma[w] in {0,1} (with sigma[0]=0, sigma[leaf]=sigma_global for all leaves),
# edge e gets:
#   alpha_e = sigma[iw] ^ sigma[op]  (negates cos)
#   beta_e  = sigma[iw] ^ sigma[oc]  (negates sin)
# Transformations of word w in [0, 127]:
#   (0,0): w
#   (1,1): (w + 64) % 128  [flips bit 6 -> flips b5^b6!]
#   (0,1): (-w) % 128      [preserves b5^b6 for w not in {32, 96}!]
#   (1,0): (64 - w) % 128  [flips b5^b6 for w not in {32, 96}!]
# Notice! In ALL cases (except w in {32, 96} where cos=0!):
#   b5^b6 flips iff alpha_e == 1!!
# WAIT A SECOND!
# Check the linear system alpha_e = sigma[iw] ^ sigma[op] over the 75 variables (sigma_internal[74], sigma_global[1])!
# That is a 75 x 75 matrix over GF(2)!! Is it INVERTIBLE?!
var_idx = {w: i for i, w in enumerate(internal_wires)}
M_alpha = np.zeros((E, E), dtype=np.uint8)
for e, (iw, op, oc) in enumerate(edge_wires):
    if iw in var_idx:
        M_alpha[e, var_idx[iw]] ^= 1
    elif iw in leaf_wires:
        M_alpha[e, 74] ^= 1
    if op in var_idx:
        M_alpha[e, var_idx[op]] ^= 1
    elif op in leaf_wires:
        M_alpha[e, 74] ^= 1

def gf2_rank(M):
    A = M.copy()
    r, c = A.shape
    piv = 0
    for j in range(c):
        idx = np.where(A[piv:, j])[0]
        if len(idx) == 0:
            continue
        i = piv + idx[0]
        if i != piv:
            A[[piv, i]] = A[[i, piv]]
        rows = np.where(A[:, j])[0]
        rows = rows[rows != piv]
        A[rows] ^= A[piv]
        piv += 1
    return piv

print(f"Rank of M_alpha (75x75 wire-sign -> cos-sign map): {gf2_rank(M_alpha)} / 75")

# Check occurrences of w in {0, 32, 64, 96} in guarded.npz!
for val in [0, 32, 64, 96]:
    print(f"  count(aw == {val:2d}): {(aw == val).sum()}")

# Check how many words in guarded.npz have EXACT canonical form vs sign-flipped!
u_orig = reconstruct_u_vectors(aw / 64.0, edges)

rng = np.random.default_rng(42)
sig = rng.integers(0, 2, size=(A, 75)) # 0..73 internal, 74 global leaf
# Map wire -> sig
wire_sig = np.zeros((A, next_w), dtype=np.int64)
for w, idx in var_idx.items():
    wire_sig[:, w] = sig[:, idx]
for w in leaf_wires:
    wire_sig[:, w] = sig[:, 74]

aw_new = np.empty_like(aw)
for e, (iw, op, oc) in enumerate(edge_wires):
    al = wire_sig[:, iw] ^ wire_sig[:, op]
    be = wire_sig[:, iw] ^ wire_sig[:, oc]
    w = aw[:, e]
    # (0,0)->w, (1,1)->(w+64)%128, (0,1)->(-w)%128, (1,0)->(64-w)%128
    res = np.where(
        (al == 0) & (be == 0), w,
        np.where(
            (al == 1) & (be == 1), (w + 64) & 127,
            np.where(
                (al == 0) & (be == 1), (-w) & 127,
                (64 - w) & 127
            )
        )
    )
    aw_new[:, e] = res

u_new = reconstruct_u_vectors(aw_new / 64.0, edges)
# Check u_new == (-1)^sigma_global * u_orig!
sign_expected = np.where(sig[:, 74] == 1, -1.0, 1.0)[:, None]
max_diff = np.max(np.abs(u_new - sign_expected * u_orig))
print(f"Random 75-bit sign gauge test: max |u_new - (-1)^glob * u_orig| = {max_diff:.3e}")

# 3. Check exact kernel dimensions dim ker(Delta_k^T) for J=5, 6, 7 on guarded.npz!
for J in [5, 6, 7]:
    K = (E + J - 1) // J
    padded = np.zeros((A, K * J), dtype=np.int64)
    padded[:, :E] = aw
    # Convert each batch to (A, 7*J) bit matrix
    B_bits = []
    for k in range(K):
        blk = np.zeros((A, 7 * J), dtype=np.uint8)
        for j in range(J):
            col = padded[:, k * J + j]
            for b in range(7):
                blk[:, j * 7 + b] = (col >> b) & 1
        B_bits.append(blk)
    print(f"\n=== J={J} (K={K}, word_bits={7*J}, free_work_qubits={128-11-7*J}) ===")
    tot_delta_rank = 0
    tot_inv = 0
    for k in range(K):
        if k == 0:
            D = B_bits[0]
        else:
            D = B_bits[k] ^ B_bits[k - 1]
        r = gf2_rank(D)
        inv = 7 * J - r
        tot_delta_rank += r
        if k > 0:
            tot_inv += inv
        # Also check how many bits of D are ALREADY in linear span of [1, a_0..a_10, inv_bits_of_B_{k-1}]!
        if k > 0:
            # Find basis of left nullspace of D^T (i.e. vectors c with D @ c == 0 over GF(2))
            # Equivalently nullspace of D (A x 7J)
            # Compute row-reduced echelon form of D to get nullspace basis
            M = D.copy()
            pivs = []
            row = 0
            for col_i in range(7 * J):
                idx = np.where(M[row:, col_i])[0]
                if len(idx) == 0:
                    continue
                i = row + idx[0]
                if i != row:
                    M[[row, i]] = M[[i, row]]
                others = np.where(M[:, col_i])[0]
                others = others[others != row]
                M[others] ^= M[row]
                pivs.append(col_i)
                row += 1
            free_cols = [c for c in range(7 * J) if c not in pivs]
            # Nullspace vectors: for each free col f, vector v has v[f]=1, v[piv_r]=M[r, f]
            inv_feats = []
            for f in free_cols:
                v = np.zeros(7 * J, dtype=np.uint8)
                v[f] = 1
                for ri, pc in enumerate(pivs):
                    v[pc] = M[ri, f]
                # Evaluate v on B_{k-1} (same as on B_k!)
                feat = (B_bits[k - 1] @ v) & 1
                inv_feats.append(feat)
            if inv_feats:
                F_inv = np.stack(inv_feats, axis=1)
            else:
                F_inv = np.zeros((A, 0), dtype=np.uint8)
            # Linear basis: [1, a_0..a_10, F_inv]
            X_lin = np.concatenate([np.ones((A, 1), dtype=np.uint8), a_bits.astype(np.uint8), F_inv], axis=1)
            r_X = gf2_rank(X_lin)
            r_XD = gf2_rank(np.concatenate([X_lin, D], axis=1))
            r_rem = r_XD - r_X
            r_lin_saved = r - r_rem
        else:
            X_lin = np.concatenate([np.ones((A, 1), dtype=np.uint8), a_bits.astype(np.uint8)], axis=1)
            r_X = gf2_rank(X_lin)
            r_XD = gf2_rank(np.concatenate([X_lin, D], axis=1))
            r_rem = r_XD - r_X
            r_lin_saved = r - r_rem
        print(f"  k={k:2d}: rank(D)={r:2d}/{7*J}, inv_dim={inv:2d}, rank(1,a,inv)={r_X:2d}, nonlinear_rem={r_rem:2d} (0-CCX lin elim={r_lin_saved:2d})")
    print(f"  TOTAL: sum rank(D)={tot_delta_rank}, sum follower inv_dim={tot_inv}")

# 4. Evaluate guarded.npz exact metrics
params = load_factorization(GUARDED)
params.update(load_fixed_shifts())
ref = load_reference(check_fcidump())
w = np.asarray(params["W"], dtype=np.float64)
W = np.asarray(params["H2_I"], dtype=np.float64) - np.sum(w, axis=1)
S = np.asarray(symmetric_from_lower(params["Hsym_lower"], 76), dtype=np.float64)
beta_1 = float(params["H1_I"]) - 0.5 * float(np.trace(S))
m = evaluate_dfthc_angle_words(aw, w, W, S, beta_1, ref, brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY)
print("\n--- Official evaluate_words on guarded.npz ---")
for k, v in m.items():
    print(f"  {k}: {v}")
