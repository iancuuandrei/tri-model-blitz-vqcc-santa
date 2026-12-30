# SPDX-License-Identifier: Apache-2.0
"""Stage-1 diagnostic probe for Pista E2 (neon_code_audit)."""
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path
import numpy as np

# Add official verifier and #84 compiler modules (read-only imports!)
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra84_compiler_gap_cracker")

from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

R83 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v7apex_rtx5050_allgreen")
R86 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra86_certify_f10_274m_allgreen")
R78 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v6apex_rtx5050_allgreen")
R84 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra84_compiler_gap_cracker")
CACHE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v4_council\council_01\chair\femoco_ref_cache.npz")

P83 = R83 / "submission_best_v7.npz"
P86 = R86 / "release" / "submission.npz"
P78_BASE = R83 / "submission_base_11_127_37.npz"

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def pack_bits(x: np.ndarray) -> int:
    return int.from_bytes(np.packbits(x.astype(np.uint8), bitorder="little").tobytes(), "little")

def dbits(q: np.ndarray) -> np.ndarray:
    return ((q[:, :, None] >> np.arange(6)) & 1).astype(np.uint8).reshape(len(q), 30)

def gd(y: np.ndarray) -> np.ndarray:
    return (y >> 6) ^ ((y >> 5) & 1)

def mixes(v: np.ndarray, M: int) -> np.ndarray:
    a = np.arange(len(v))
    return v ^ v[a % M] ^ v[(a // M) * M] ^ v[0]

def gf2_rank_cols(V: np.ndarray) -> int:
    """Rank over GF(2) of binary matrix V (rows x cols), cols <= 64."""
    piv = {}
    for c in V.T:
        v = pack_bits(c)
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                break
    return len(piv)

def invariants(x: np.ndarray, y: np.ndarray, M: int = 16) -> dict:
    a = np.arange(len(y))
    d = dbits(x ^ y)
    p = dbits(x)
    r_exact = gf2_rank_cols(d)
    r_high = gf2_rank_cols(d ^ d[(a // M) * M])
    r_low = gf2_rank_cols(d ^ d[a % M])
    r_sep = gf2_rank_cols(mixes(d, M))
    r_ph = gf2_rank_cols(np.vstack([d, p ^ p[(a // M) * M]]))
    r_sep_ctrl = gf2_rank_cols(np.vstack([d, mixes(p, M)]))
    return dict(
        m=r_sep,
        exact_null=30 - r_exact,
        pure_high_exact=30 - r_ph,
        sep_exact=30 - r_sep_ctrl,
        high_delta_null=30 - r_high,
        low_delta_null=30 - r_low,
        add_delta_null=30 - r_sep,
    )

def analyze_tree_dag(edges: np.ndarray, J: int = 5):
    """Exact commuting partial order of Givens tree edges and batches."""
    n_edges = len(edges)
    assert n_edges == 75
    # Edge i = (p_i, c_i) must precede edge j = (p_j, c_j) if {p_i, c_i} & {p_j, c_j} != empty and i < j
    edge_deps = [set() for _ in range(n_edges)]
    for i in range(n_edges):
        si = {int(edges[i, 0]), int(edges[i, 1])}
        for j in range(i + 1, n_edges):
            sj = {int(edges[j, 0]), int(edges[j, 1])}
            if si & sj:
                edge_deps[j].add(i)
    # Batch DAG: batch b2 depends on batch b1 if any edge in b2 depends on any edge in b1 (b1 < b2)
    K = n_edges // J
    batch_deps = [set() for _ in range(K)]
    for b2 in range(K):
        for j in range(b2 * J, (b2 + 1) * J):
            for i in edge_deps[j]:
                b1 = i // J
                if b1 != b2:
                    batch_deps[b2].add(b1)
    # Transitive reduction / reachability
    reach = [set(batch_deps[b]) for b in range(K)]
    changed = True
    while changed:
        changed = False
        for b in range(K):
            new = set(reach[b])
            for p in list(reach[b]):
                new |= reach[p]
            if len(new) > len(reach[b]):
                reach[b] = new
                changed = True
    # Count total linear extensions of the 15-batch DAG using DP!
    dep_mask = [0] * K
    for b in range(K):
        for p in reach[b]:
            dep_mask[b] |= 1 << p
    dp = np.zeros(1 << K, dtype=np.int64)
    dp[0] = 1
    for mask in range(1 << K):
        val = dp[mask]
        if val == 0:
            continue
        for b in range(K):
            if not ((mask >> b) & 1) and (dep_mask[b] & mask) == dep_mask[b]:
                dp[mask | (1 << b)] += val
    total_lin_ext = int(dp[(1 << K) - 1])
    return dict(
        edge_deps_count=sum(len(s) for s in edge_deps),
        batch_deps=[sorted(s) for s in batch_deps],
        batch_ancestors=[sorted(s) for s in reach],
        dep_mask=dep_mask,
        total_batch_linear_extensions=total_lin_ext,
    )

def main():
    for name, path in [("#83", P83), ("#86", P86), ("#78_base", P78_BASE)]:
        z = np.load(path, allow_pickle=False)
        aw = z["angle_words"]
        edges = z["tree_edges"]
        print(f"\n================ {name} ({path.name}) ================")
        print("shape:", aw.shape, "dtype:", aw.dtype, "sha:", sha256(path)[:16])
        g = gd(aw)
        g_m16_mixed = [int(np.sum(np.any(g[:1472].reshape(92, 16, 75)[:, :, j::5] != g[:1472:16, None, j::5], axis=1))) for j in range(5)]
        g_m8_mixed = [int(np.sum(np.any(g[:1472].reshape(184, 8, 75)[:, :, j::5] != g[:1472:8, None, j::5], axis=1))) for j in range(5)]
        # Also check lane-by-lane gauge agreement across k=0..14
        g_across_k = [int(np.sum(g[:, j::5] != g[:, j:j+1])) for j in range(5)]
        print("gauge across k mismatches:", g_across_k)
        print("gauge M16 mixed:", g_m16_mixed, "M8 mixed:", g_m8_mixed)

        # Transition invariants k=0..14
        print("k | m16 | m8 | exact_null | pure_hi_ex | sep_ex | hi_d | lo_d | add_d")
        for k in range(15):
            y = aw[:, 5*k:5*k+5]
            x = np.zeros_like(y) if k == 0 else aw[:, 5*k-5:5*k]
            inv16 = invariants(x, y, 16)
            inv8 = invariants(x, y, 8)
            print(f"{k:2d}| {inv16['m']:3d} | {inv8['m']:2d} | {inv16['exact_null']:10d} | {inv16['pure_high_exact']:10d} | {inv16['sep_exact']:6d} | {inv16['high_delta_null']:4d} | {inv16['low_delta_null']:4d} | {inv16['add_delta_null']:5d}")

        # 15x15 pairwise m16 matrix + 0->B_i
        m16_0 = [invariants(np.zeros((len(aw), 5), dtype=np.uint8), aw[:, 5*i:5*i+5], 16)["m"] for i in range(15)]
        m16_pair = np.zeros((15, 15), dtype=int)
        for i in range(15):
            for j in range(i + 1, 15):
                v = invariants(aw[:, 5*i:5*i+5], aw[:, 5*j:5*j+5], 16)["m"]
                m16_pair[i, j] = m16_pair[j, i] = v
        print("m16(0 -> B_i):", m16_0)
        low_pairs = [(i, j, int(m16_pair[i, j])) for i in range(15) for j in range(i + 1, 15) if m16_pair[i, j] < 30]
        print("All (i, j) with m16(B_i ^ B_j) < 30:", low_pairs)

        # Tree DAG
        dag = analyze_tree_dag(edges)
        print("Batch DAG linear extensions:", dag["total_batch_linear_extensions"])
        print("Batch deps:", dag["batch_deps"])

        # Held-Karp exact DP over legal commuting batch orderings minimizing sum of m16 (with proxy CCX cost)
        # Proxy: m=30 -> 273 (284 if k=0), m=24 -> 252, m=22 -> 238, general -> 11 + 80 + 3*((5*m-12)//2)
        def est_ccx(m_val, is_first):
            if m_val == 30:
                return 284 if is_first else 273
            base = 11 + 80 + 3 * ((5 * m_val - 12) // 2)
            return base + (11 if is_first else 0)
        K = 15
        dep_mask = dag["dep_mask"]
        INF = 10**9
        dp_cost = np.full((1 << K, K), INF, dtype=np.int32)
        dp_prev = np.full((1 << K, K), -1, dtype=np.int8)
        for b in range(K):
            if dep_mask[b] == 0:
                dp_cost[1 << b, b] = est_ccx(m16_0[b], True)
        for mask in range(1, 1 << K):
            for last in range(K):
                c = dp_cost[mask, last]
                if c >= INF:
                    continue
                for nxt in range(K):
                    if not ((mask >> nxt) & 1) and (dep_mask[nxt] & mask) == dep_mask[nxt]:
                        nc = c + est_ccx(int(m16_pair[last, nxt]), False)
                        nmask = mask | (1 << nxt)
                        if nc < dp_cost[nmask, nxt]:
                            dp_cost[nmask, nxt] = nc
                            dp_prev[nmask, nxt] = last
        full = (1 << K) - 1
        best_last = int(np.argmin(dp_cost[full]))
        best_cost = int(dp_cost[full, best_last])
        # Reconstruct order
        order = []
        mask = full
        cur = best_last
        while cur != -1:
            order.append(cur)
            prv = int(dp_prev[mask, cur])
            mask ^= 1 << cur
            cur = prv
        order.reverse()
        orig_cost = est_ccx(m16_0[0], True) + sum(est_ccx(int(m16_pair[k-1, k]), False) for k in range(1, K))
        print(f"DAG-optimal batch order cost={best_cost} vs original={orig_cost} (delta={best_cost - orig_cost}), order={order}")

if __name__ == "__main__":
    main()
