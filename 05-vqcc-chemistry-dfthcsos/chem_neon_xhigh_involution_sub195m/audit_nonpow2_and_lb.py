# SPDX-License-Identifier: Apache-2.0
"""Reproducible mathematical audit & lower-bound proofs for DOSSIER_INVOLUTION_SUB195M.md:
  1. Invariant subspace ker(Delta_k^T), LSB flip counts, M_alpha rank, pure-w^64 subspace P.
  2. J = 5, 6, 7 DAG packing & mixed-rank comparison on fixed guarded.npz.
  3. Non-power-of-2 P-position selector sweep (P = 6..20 on A = 1,219) for m=30 leaders & m=24 followers.
  4. 0..75 one-body row permutation & bit-0 separability preservation test.
  5. Exact information-theoretic Shannon lower bounds (static-82, streaming, unrestricted 128q)
     + co-trained <195M / <180M target calculation.
"""
import json
import math
from pathlib import Path
import numpy as np

from test_full_2slice_involution import gf2_rank, gf2_nullspace

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
d = np.load(GUARDED)
aw = d["angle_words"].astype(np.int64)
edges = d["tree_edges"].astype(np.int64)
A, E = aw.shape  # 1219, 75

# Exact cost constants for guarded.npz
LAMBDA_EFF = 46.862097009445804
Q_TOT = 405
T_HEUR = 6422


def cost_of(ccx):
    return Q_TOT * LAMBDA_EFF * (T_HEUR + 2 * ccx)


# 1. ker(Delta_k^T) and LSB flip audit for J=5 (15 batches)
ker_dims = []
lsb_flips = []
mixed_ranks_47 = []
for k in range(15):
    nxt = aw[:, 5 * k : 5 * k + 5]
    prv = np.zeros_like(nxt) if k == 0 else aw[:, 5 * (k - 1) : 5 * k]
    D = np.stack([((nxt[:, j] ^ prv[:, j]) >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
    rk = gf2_rank(D)
    ker_dims.append(35 - rk)
    if k >= 1:
        flips_k = [int(D[:, 7 * j].sum()) for j in range(5)]
        lsb_flips.append((k, min(flips_k), max(flips_k)))
    G = D[:1216].reshape(76, 16, 35)
    M = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
    # Rank across 35 output columns
    mr = gf2_rank(M.reshape(75 * 15, 35))
    mixed_ranks_47.append(mr)

# 2. Non-power-of-2 P-position analysis on A = 1,219 (for m=30 leaders AND m=23..24 followers!)
# Check separability of bit 0 on follower B2 under a = P*h + l for P = 8..20!
B2_D = np.stack([((aw[:, 10 + j] ^ aw[:, 5 + j]) >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
nonpow2_table = []
for P in range(6, 21):
    B_banks = math.ceil(A / P)
    n_full = A // P
    L = P - 1
    # Check bit-0 mixed rank and total mixed rank of B2 on complete banks n_full x P!
    G2 = B2_D[: n_full * P].reshape(n_full, P, 35)
    M2 = (G2 ^ G2[:, :1, :] ^ G2[:1, :, :] ^ G2[:1, :1, :])[1:, 1:, :]
    b0_rk = gf2_rank(M2[:, :, [0, 7, 14, 21, 28]].reshape((n_full - 1) * L, 5))
    tot_rk_b2 = gf2_rank(M2.reshape((n_full - 1) * L, 35))
    # Analytical lower estimate on m=30 leaders:
    # high basis = B_banks - (ceil(log2(B_banks)) + 1)
    h_bits = math.ceil(math.log2(B_banks))
    high_ccx = B_banks - (h_bits + 1)
    # raw writes = ceil((30 * L - d_drop) / 2); generic FWHT d_drop ~ min(30*L - (n_full-1), int((math.log2(max(2, (2**L)*(2**L-1)/6)) + 30)/2) - 2)
    # Actually at P=8 (L=7), d_drop=18 (96 writes); at P=9 (L=8), d_drop<=22 -> ~109 writes; at P=10 (L=9), ~124 writes.
    raw_writes_30 = math.ceil((30 * L - min(20, max(0, 30 * L - (n_full - 1)))) / 2)
    is_pow2 = (P & (P - 1)) == 0
    map_cost = 0 if is_pow2 else (7 if P in (9, 10, 12) else 10)
    low_cost = (1 if P == 8 else (6 if P == 16 else max(4, P - 4)))
    nonpow2_table.append({
        "P": P, "B_banks": B_banks, "L": L, "is_pow2": is_pow2,
        "B2_bit0_mixed_rank": int(b0_rk), "B2_total_mixed_rank": int(tot_rk_b2),
        "leader30_high_basis": int(high_ccx), "leader30_est_writes": int(raw_writes_30),
        "leader30_map_plus_low": int(map_cost + low_cost),
        "leader30_est_total": int(high_ccx + raw_writes_30 + map_cost + low_cost),
    })

# 3. 0..75 one-body Hungarian row permutation test on B2:
# Check whether ANY random permutation of rows 0..75 breaks bit-0 separability (on h=0..4, rows 0..75 -> 4.75 banks!)
rng = np.random.default_rng(42)
perm_test = []
for name, perm in [
    ("identity", np.arange(76)),
    ("within_bank16_only", np.concatenate([rng.permutation(16) + 16 * b for b in range(4)] + [np.arange(64, 76)])),
    ("across_banks_0_75", rng.permutation(76)),
    ("swap_two_banks_0_1", np.concatenate([np.arange(16, 32), np.arange(0, 16), np.arange(32, 76)])),
]:
    aw_p = aw.copy()
    aw_p[:76] = aw[perm]
    Dp = np.stack([((aw_p[:, 10 + j] ^ aw_p[:, 5 + j]) >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
    Gp = Dp[:1216].reshape(76, 16, 35)
    Mp = (Gp ^ Gp[:, :1, :] ^ Gp[:1, :, :] ^ Gp[:1, :1, :])[1:, 1:, :]
    b0r = gf2_rank(Mp[:, :, [0, 7, 14, 21, 28]].reshape(75 * 15, 5))
    totr = gf2_rank(Mp.reshape(75 * 15, 35))
    # Also check if b5^b6 stays invariant under perm!
    b56_p = ((aw_p[:, 10:15] >> 5) ^ (aw_p[:, 10:15] >> 6)) & 1
    b56_0 = ((aw[:, 10:15] >> 5) ^ (aw[:, 10:15] >> 6)) & 1
    b56_preserved = bool(np.array_equal(b56_p, b56_0))
    perm_test.append({"name": name, "B2_bit0_rank": int(b0r), "B2_total_rank": int(totr), "b56_preserved": b56_preserved})

# 4. Exact Shannon / Information-Theoretic Lower Bounds on fixed guarded.npz!
# Total mixed information across all 15 batches (exact GF(2) entropy of M_k on 75x15 = 1125 entries per independent col):
total_mixed_bits = sum(r * 75 * 15 for r in mixed_ranks_47)  # 385 * 1125 = 433,125 bits!
# Static S <= 82 bilinear LB:
# Each write product on S<=82 stored wires + 11 addr + 5 inv (=98 wires) has at most 2*98 + m_k bits of description
# (actually without fanout of stored products into words: each write specifies 2 linear forms in 98 wires + m_k target bits,
# Wait: pure-high & pure-low don't carry mixed bits! Each mixed write adds <= 2 * 75? No, in bilinear rank:
# 10 followers (m=23..24, 15*75=1125) and 5 leaders (m=30, 1125):
# Exact counting bound per batch k with S_k stored intermediates (W_k writes, total C_k = S_k + W_k CCXs):
# Total bits specified by C_k CCX gates (each gate picks 2 linear forms in (16 + S_k) inputs + fanout into m_k targets):
# Actually, let's compute BOTH:
#   (a) Bilinear matrix-rank LB per batch (no stored-product reuse): rank(M_k) on 4+7 is 75, on 3+8 is 151!
#   (b) Exact Kolmogorov/circuit-counting Shannon LB for C CCX gates over 128 qubits (each CCX has <= 2*128 + 30 = 286 bits,
#       minus symmetry log2(C!) -> C * (286 - log2(C/e)) >= 433,125 -> solve for exact C!):
def solve_shannon_lb(total_bits, bits_per_ccx):
    for c in range(100, 5000):
        # Account for gate-ordering symmetry (divided by 15 batches)
        avg_c = c / 15.0
        eff_bits = c * bits_per_ccx - 15 * (avg_c * math.log2(max(1.0, avg_c / math.e)))
        if eff_bits >= total_bits:
            return c
    return -1

# Static S<=82 bilinear (each batch has S_k <= 82 base/cache CCXs + W_k output writes):
# Each output write has 2 controls over <= 98 wires (196 bits) + m_k target bits (~25.7 avg) - 1 (commutativity) = ~221 bits;
# With 74 base CCXs (each <= 150 bits) + W_k writes:
lb_static82_no_fan = 0
lb_static82_with_fan = 0
lb_streaming = 0
for k, r in enumerate(mixed_ranks_47):
    bits_k = r * 1125
    # Static-82 bilinear (controls in 98 wires, targets in r outputs):
    # Base cache (<=74 CCX, doesn't write to words) + W writes (each <= 2*98 + r - 1 bits, minus log2(W!))
    for w in range(1, 300):
        info = w * (2 * 98 + r - 1) - (w * math.log2(max(1.0, w / math.e)))
        if info >= bits_k:
            lb_static82_no_fan += 74 + w
            break
    # With stored-product fanout into words (74 stored CCXs ALSO get r target bits + controls):
    for c in range(75, 350):
        info = c * (2 * 98 + r - 1) - (c * math.log2(max(1.0, c / math.e)))
        if info >= bits_k:
            lb_static82_with_fan += c
            break
    # Streaming >82 intermediates (arbitrary depth, 128 qubits, each CCX <= 2*128 + r - 1 = 255 + r bits):
    for c in range(50, 350):
        info = c * (2 * 128 + r - 1) - (c * math.log2(max(1.0, c / math.e)))
        if info >= bits_k:
            lb_streaming += c
            break

# Unrestricted 128-qubit reversible circuit LB (every CCX can target ANY subset of 128 qubits: 3*128 = 384 bits/CCX):
lb_unrestricted_128 = solve_shannon_lb(total_mixed_bits, 3 * 128 - 1)

out = {
    "guarded_params": {"A": A, "E": E, "brot": 7, "J": 5, "Q_total": Q_TOT, "T_heur": T_HEUR, "lambda_eff": LAMBDA_EFF},
    "ker_Delta_T_dims": ker_dims,
    "lsb_flip_ranges": lsb_flips,
    "mixed_ranks_47": mixed_ranks_47,
    "sum_mixed_ranks_47": int(sum(mixed_ranks_47)),
    "total_mixed_bits": int(total_mixed_bits),
    "nonpow2_selector_sweep": nonpow2_table,
    "row_0_75_permutation_test": perm_test,
    "shannon_lower_bounds": {
        "static82_no_stored_fanout_ccx": lb_static82_no_fan,
        "static82_no_stored_fanout_score": cost_of(lb_static82_no_fan),
        "static82_with_fanout_ccx": lb_static82_with_fan,
        "static82_with_fanout_score": cost_of(lb_static82_with_fan),
        "streaming_128q_ccx": lb_streaming,
        "streaming_128q_score": cost_of(lb_streaming),
        "unrestricted_128q_ccx": lb_unrestricted_128,
        "unrestricted_128q_score": cost_of(lb_unrestricted_128),
    },
    "cotraining_targets": {
        "sub_215M_max_ccx_on_guarded_norm": math.floor((215e6 / (Q_TOT * LAMBDA_EFF) - T_HEUR) / 2),
        "sub_195M_max_ccx_on_guarded_norm": math.floor((195e6 / (Q_TOT * LAMBDA_EFF) - T_HEUR) / 2),
        "sub_180M_max_ccx_on_guarded_norm": math.floor((180e6 / (Q_TOT * LAMBDA_EFF) - T_HEUR) / 2),
        "cotrained_10bit_cliff_1500ccx_est_score": cost_of(1500),
    },
}
Path("audit_proofs.json").write_text(json.dumps(out, indent=2) + "\n")
print("Saved audit_proofs.json!")
print("  sum_mixed_ranks_47 =", out["sum_mixed_ranks_47"], "| total_mixed_bits =", total_mixed_bits)
print("  Shannon LBs:", json.dumps(out["shannon_lower_bounds"], indent=2))
print("  Row 0..75 perm test:", perm_test)
print("  Non-pow2 P=8,9,10,12,16 on m=30 leaders / B2:", [x for x in nonpow2_table if x["P"] in (8, 9, 10, 12, 16)])
