"""Exact physical lower bound on block-sparse / subtree-localized DF-THC for FeMoCo76o113e!

Computes the exact Frobenius norm contribution of every orbital pair (p, q) in M_pack (2926 x 2926),
and tests:
1. What is the exact minimum sparsity |E| of orbital pairs (p, q) needed to capture M_pack to < 10 mHa, < 15 mHa, < 18 mHa?
2. How many orbital pairs are covered by K overlapping/disjoint subtrees of size s (yielding (1 - s/76) dead-cell fraction!)?
3. Exact optimal W-refit error for k-sparse U vectors (zeroing tiny entries + re-solving W via closed-form PSD projection)!
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list, fcluster

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower
from dfthcsos.scoreinfra.reference import check_fcidump, load_fixed_shifts, load_reference

OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_chem_neon_xhigh_paradigm")


def main():
    N = 76
    ref = load_reference(check_fcidump())
    shifts = load_fixed_shifts()
    S = np.asarray(symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
    tei = ref["tei"]

    ri, ci = np.tril_indices(N)
    n_pairs = len(ri)  # 2926
    sc = np.where(ri == ci, 1.0, math.sqrt(2.0))

    M_pack = tei[ri[:, None], ci[:, None], ri[None, :], ci[None, :]].astype(np.float64)
    s_vec = S[ri, ci]
    i_vec = (ri == ci).astype(np.float64)
    M_pack += 0.5 * (np.outer(s_vec, i_vec) + np.outer(i_vec, s_vec))
    M_pack *= np.outer(sc, sc)

    norm_M2 = float(np.sum(M_pack ** 2))
    print(f"||M_pack||_F = {math.sqrt(norm_M2):.6f} Ha ({math.sqrt(norm_M2)*1e3:.2f} mHa)")

    # Exact energy of each orbital pair (p, q): if pair (p, q) is zeroed out in ALL X_rc,
    # then row (p, q) and col (p, q) of X^T X are 0!
    # More precisely, if S_keep is a subset of pairs, the best approximation supported on S_keep x S_keep
    # has squared error ||M||_F^2 - ||M[S_keep, S_keep]||_F^2!
    # First compute per-pair row norm^2 = sum_j M[i, j]^2 (this upper-bounds single-pair omission; exact subset error is ||M||^2 - ||M[S,S]||^2).
    pair_energy = np.sum(M_pack ** 2, axis=1)  # (2926,)
    # Build symmetric 76x76 pair-coupling matrix W_orb[p, q] = sqrt(pair_energy[pair(p,q)])
    W_orb = np.zeros((N, N), dtype=np.float64)
    W_orb[ri, ci] = np.sqrt(pair_energy)
    W_orb[ci, ri] = W_orb[ri, ci]

    # 1. Sort all 2926 orbital pairs by importance and compute exact subset-omission floor!
    order = np.argsort(pair_energy)[::-1]
    print("\n=== 1. EXACT ORBITAL-PAIR SUPPORT LOWER BOUND ON FeMoCo76o113e ===")
    print("(If only the top K orbital pairs (p,q) ever co-occur in ANY u_b, exact ||M - M[S,S]||_F floor:)")
    for K in [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2500, 2700, 2926]:
        S_keep = order[:K]
        sub_norm2 = float(np.sum(M_pack[np.ix_(S_keep, S_keep)] ** 2))
        err_mha = math.sqrt(max(0.0, norm_M2 - sub_norm2)) * 1e3
        # Also compute average degree per orbital in this pair graph!
        avg_deg = 2.0 * (K - N) / N if K >= N else 0.0
        print(f"  Top K={K:4d}/2926 pairs ({100*K/2926:5.1f}%, avg_nbrs={avg_deg:4.1f}): exact floor = {err_mha:7.3f} mHa")

    # 2. Check orbital-block / subtree clustering of the 76 orbitals using W_orb!
    # Build distance matrix from W_orb (high coupling -> small distance)
    W_norm = W_orb / np.maximum(np.sqrt(np.outer(np.diag(W_orb), np.diag(W_orb))), 1e-12)
    dist = np.maximum(0.0, 1.0 - np.clip(W_norm, 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    from scipy.spatial.distance import squareform
    Z = linkage(squareform(dist), method="average")
    perm = leaves_list(Z)

    print("\n=== 2. EXACT DISJOINT-CLUSTER & BANDED-SUBTREE SUPPORT FLOORS ===")
    # (a) Disjoint clusters (every u_b lives in ONE of G disjoint clusters!)
    for G in [2, 3, 4, 6, 8]:
        labels = fcluster(Z, G, criterion="maxclust")
        keep = [idx for idx in range(n_pairs) if labels[ri[idx]] == labels[ci[idx]]]
        sub_norm2 = float(np.sum(M_pack[np.ix_(keep, keep)] ** 2))
        err_mha = math.sqrt(max(0.0, norm_M2 - sub_norm2)) * 1e3
        sizes = [int(np.sum(labels == g)) for g in range(1, G + 1)]
        print(f"  {G} disjoint clusters (sizes={sizes}, pairs={len(keep)}): exact floor = {err_mha:7.2f} mHa")

    # (b) Overlapping tree subtrees / k-nearest orbital neighborhoods!
    # Suppose EVERY vector u_b is supported on ONLY <= s orbitals (either a tree subtree of size s, OR the top-s
    # neighbors of its center orbital i)!
    # Check: if orbital i is allowed to co-occur with its top-s strongest coupled orbitals (including itself),
    # what is the exact floor of the union of all 76 s-neighborhoods?!
    print("\n--- Union of 76 s-orbital neighborhoods (each u_b supported on <= s orbitals!) ---")
    for s in [4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 38, 48, 56, 64]:
        # Build union of edges: pair (p,q) is kept if q is in top-s of p OR p is in top-s of q
        adj = np.zeros((N, N), dtype=bool)
        for p in range(N):
            top_q = np.argsort(W_orb[p])[::-1][:s]
            adj[p, top_q] = True
            adj[top_q, p] = True
        keep = [idx for idx in range(n_pairs) if adj[ri[idx], ci[idx]]]
        sub_norm2 = float(np.sum(M_pack[np.ix_(keep, keep)] ** 2))
        err_mha = math.sqrt(max(0.0, norm_M2 - sub_norm2)) * 1e3
        print(f"  Neighborhood size s={s:2d}/76 (dead_frac~{100*(1-s/76):4.1f}%): pairs={len(keep):4d}/2926, exact floor = {err_mha:7.3f} mHa")

    # (c) Contiguous intervals of width s along the clustered leaf ordering `perm` (corresponding to tree subtrees of size s!!)!
    # Wait: if we cover the clustered line `perm` with overlapping intervals of size s (stride s/2),
    # each vector u_b lives inside ONE interval of size s -> AT LEAST (76 - s) orbitals are ZERO in u_b!
    # Even better: check band-width b along `perm` (|pos[p] - pos[q]| < b)!
    pos = np.empty(N, dtype=int)
    pos[perm] = np.arange(N)
    print("\n--- Contiguous intervals of size s along clustered leaf order (directly maps to Givens subtrees!) ---")
    for s in [12, 16, 20, 24, 28, 32, 38, 44, 50, 56, 64]:
        keep = [idx for idx in range(n_pairs) if abs(pos[ri[idx]] - pos[ci[idx]]) < s]
        sub_norm2 = float(np.sum(M_pack[np.ix_(keep, keep)] ** 2))
        err_mha = math.sqrt(max(0.0, norm_M2 - sub_norm2)) * 1e3
        print(f"  Band width s={s:2d}/76: pairs={len(keep):4d}/2926, exact floor = {err_mha:7.3f} mHa")

    # 3. Check the EXACT 1-body matrix h1_thc sparsity too!
    h1 = ref["h1_thc"]
    evals_h1, evecs_h1 = np.linalg.eigh(h1)
    pr_h1 = [float(1.0 / np.sum(evecs_h1[:, j] ** 4)) for j in range(N)]
    gt01_h1 = [int(np.sum(np.abs(evecs_h1[:, j]) > 0.01)) for j in range(N)]
    print(f"\n1-body H1_THC eigenvectors (76 rows): median IPR={np.median(pr_h1):.1f}/76, median #>|0.01|={np.median(gt01_h1):.1f}/76")

    # 4. CRITICAL TEST: What if we keep the top-s orbitals of EVERY vector in boost_9_127_48_pos.npz AND REFIT W OPTIMAL?!
    boost_path = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_fadeshrink_sa10_sub225m\boost_9_127_48_pos.npz")
    if boost_path.is_file():
        bd = np.load(boost_path, allow_pickle=False)
        V_b = bd["V"].astype(np.float64)  # (9, 127, 76)
        u_b = V_b.reshape(-1, N)
        u_b = u_b / np.linalg.norm(u_b, axis=1, keepdims=True)
        print("\n=== 3. EXACT OPTIMAL-WEIGHT FLOOR OF k-SPARSE VECTORS FROM boost_9_127_48 (FREE WEIGHTS!) ===")
        for s in [8, 12, 16, 20, 24, 32, 48, 76]:
            u_sp = np.zeros_like(u_b)
            for row_i in range(u_b.shape[0]):
                top_idx = np.argsort(np.abs(u_b[row_i]))[::-1][:s]
                u_sp[row_i, top_idx] = u_b[row_i, top_idx]
            u_sp /= np.linalg.norm(u_sp, axis=1, keepdims=True)
            P = (u_sp[:, ri] * u_sp[:, ci]) * sc[None, :]  # (1143, 2926)
            # Orthonormal basis Q of span(P)
            Q, _ = np.linalg.qr(P.T, mode="reduced")  # (2926, <=1143)
            G_sub = Q.T @ M_pack @ Q
            ev_s = np.sort(np.linalg.eigvalsh(G_sub))[::-1]
            ev_s_pos = ev_s[ev_s > 0]
            e2_405 = math.sqrt(max(0.0, norm_M2 - float(np.sum(ev_s_pos[:405] ** 2)))) * 1e3
            e2_all = math.sqrt(max(0.0, norm_M2 - float(np.sum(ev_s_pos ** 2)))) * 1e3
            print(f"  s={s:2d}-sparse/76 (zero_frac={100*(1-s/76):4.1f}%): optimal relaxed floor C=405 -> {e2_405:7.3f} mHa (C=all -> {e2_all:7.3f} mHa)")


if __name__ == "__main__":
    main()
