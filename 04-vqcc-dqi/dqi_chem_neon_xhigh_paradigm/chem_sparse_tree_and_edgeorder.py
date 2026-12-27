"""Test clustered Givens trees, sparsity/dead-cell explosion, and don't-care matrix rank collapse on FeMoCo76o113e."""
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import linkage

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.dfthc_math import (
    evaluate_dfthc_angle_words,
    evaluate_dfthc_vectors,
    reconstruct_u_vectors,
    symmetric_from_lower,
)
from dfthcsos.scoreinfra.reference import (
    UPPER_ENERGY,
    check_fcidump,
    load_factorization,
    load_fixed_shifts,
    load_reference,
)

GUARDED = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_dualsubspace_sub3250\guarded.npz")
OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_chem_neon_xhigh_paradigm")


def encode_u_to_tree(U: np.ndarray, edges: np.ndarray, brot: int = 7, sign_gauge: bool = True):
    """Exact inverse of reconstruct_u_vectors: encode unit vectors U (A, N) onto tree_edges (N-1, 2).

    In reconstruct_u_vectors (forward from e_0):
      for (p, c) in edges:
        v[p] = cos(th) * v_old[p]
        v[c] = sin(th) * v_old[p]
    So reversing the edge order (leaves to root):
      At edge (p, c) going backward, we have current (vp, vc) and want to zero vc into vp:
      r = hypot(vp, vc).
      If r == 0: angle = 0 (DEAD CELL!).
      Else: vp_old = r (if sign_gauge: choose sign of r so cos(th) >= 0, i.e., th in [-pi/2, pi/2) -> bit6 == bit5!),
            Wait: if vp >= 0: r = +hypot(vp, vc) -> cos = vp/r >= 0, sin = vc/r -> th = atan2(vc, vp) in [-pi/2, pi/2]!
            If vp < 0: setting r = -hypot(vp, vc) ALSO gives cos = vp/r = |vp|/|r| >= 0, sin = vc/r -> th in [-pi/2, pi/2]!!
            AND flipping the sign of vp_old ONLY flips the sign of the parent amplitude, propagating up to the root
            (which flips the global sign of u, leaving u u^T 100% INVARIANT!!).
    """
    A, N = U.shape
    M = len(edges)
    work = U.copy().astype(np.float64)
    # Normalize rows
    work /= np.linalg.norm(work, axis=1, keepdims=True)
    theta_over_pi = np.zeros((A, M), dtype=np.float64)
    dead_mask = np.zeros((A, M), dtype=bool)
    zero_word_mask = np.zeros((A, M), dtype=bool)
    scale = 1 << (brot - 1)  # 64 for brot=7
    mod = 1 << brot  # 128

    for k in range(M - 1, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        vp = work[:, p]
        vc = work[:, c]
        r = np.hypot(vp, vc)
        dead = r < 1e-14
        dead_mask[:, k] = dead
        # Choose sign of r to match sign of vp (so cos = vp/r >= 0 -> th in [-pi/2, pi/2] -> bit6 == bit5!)
        if sign_gauge:
            sgn = np.where(vp < 0.0, -1.0, 1.0)
            r_signed = sgn * r
            # Compute atan2(vc * sgn, vp * sgn)
            th = np.where(dead, 0.0, np.arctan2(vc * sgn, vp * sgn))
            work[:, p] = r_signed
        else:
            th = np.where(dead, 0.0, np.arctan2(vc, vp))
            work[:, p] = r
        work[:, c] = 0.0
        theta_over_pi[:, k] = th / np.pi

    # Quantize theta_over_pi to integer words in [0, 2^brot)
    words = np.rint(theta_over_pi * scale).astype(np.int64) % mod
    # Recompute TRUE dead mask after quantization (using forward pass with quantized words!)
    vecs = np.zeros((A, N), dtype=np.float64)
    vecs[:, 0] = 1.0
    true_dead = np.zeros((A, M), dtype=bool)
    amp_rms = np.zeros(M, dtype=np.float64)
    for k, (p, c) in enumerate(edges):
        pv = vecs[:, p].copy()
        true_dead[:, k] = np.abs(pv) < 1e-12
        amp_rms[k] = float(np.sqrt(np.mean(pv ** 2)))
        th = np.pi * (words[:, k] / float(scale))
        vecs[:, p] = np.cos(th) * pv
        vecs[:, c] = np.sin(th) * pv
    return words, true_dead, dead_mask, amp_rms, vecs


def build_clustered_tree(U_2body: np.ndarray) -> np.ndarray:
    """Build a Givens tree by hierarchical agglomerative clustering of the 76 orbitals by U^2 co-occurrence!

    Orbitals that co-occur in the same localized vectors u_b are merged FIRST (placed in the same deep subtrees),
    so for any localized vector u_b, almost all other subtrees have ZERO amplitude and become 100% dead cells!
    """
    N = U_2body.shape[1]
    # Feature vector for each orbital i: U_2body[:, i]^2 (shape 1143)
    X = (U_2body ** 2).T  # (76, 1143)
    # Normalize each orbital's profile
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, 1e-12)
    # Cosine distance / Ward linkage
    Z = linkage(Xn, method="average", metric="cosine")
    # Convert merge tree Z (N-1 merges) into a rooted tree on 0..N-1!
    # Each merge combines cluster a and cluster b -> pick representative vertex of the larger/heavier cluster as parent
    # (or pick 0 as ultimate root by re-rooting the resulting unrooted tree at vertex 0!).
    adj = [[] for _ in range(N)]
    rep = {i: i for i in range(N)}
    weight = {i: float(np.sum(X[i])) for i in range(N)}
    for m_idx, row in enumerate(Z):
        a, b = int(row[0]), int(row[1])
        ra, rb = rep[a], rep[b]
        # Connect ra and rb!
        adj[ra].append(rb)
        adj[rb].append(ra)
        # Keep representative of heavier cluster (or cluster containing 0!)
        new_id = N + m_idx
        if weight[a] >= weight[b]:
            rep[new_id] = ra
        else:
            rep[new_id] = rb
        weight[new_id] = weight[a] + weight[b]

    # BFS from root 0 to get valid parent-before-child tree_edges!
    edges = []
    visited = {0}
    queue = [0]
    while queue:
        u = queue.pop(0)
        # Sort neighbors by descending total energy so highest-energy branches go first
        nbrs = sorted([v for v in adj[u] if v not in visited], key=lambda v: -weight[v])
        for v in nbrs:
            visited.add(v)
            edges.append((u, v))
            queue.append(v)
    assert len(edges) == N - 1
    return np.array(edges, dtype=np.int64)


def build_balanced_binary_tree(N: int = 76, perm=None) -> np.ndarray:
    """Balanced binary tree on a given orbital permutation (starting with 0)."""
    if perm is None:
        perm = list(range(N))
    else:
        perm = list(perm)
        if perm[0] != 0:
            idx0 = perm.index(0)
            perm[0], perm[idx0] = perm[idx0], perm[0]
    # Recursive midpoint split: parent = interval[0], child = interval[mid]
    edges = []
    q = [perm]
    while q:
        arr = q.pop(0)
        if len(arr) <= 1:
            continue
        mid = len(arr) // 2
        left = arr[:mid]
        right = arr[mid:]
        edges.append((left[0], right[0]))
        if len(left) > 1:
            q.append(left)
        if len(right) > 1:
            q.append(right)
    assert len(edges) == N - 1
    return np.array(edges, dtype=np.int64)


def estimate_dontcare_mixed_rank(words: np.ndarray, dead: np.ndarray, brot: int = 7):
    """Estimate achievable mixed rank when dead cells (and bit 5==bit 6) can be filled to minimize B_k ^ B_{k-1} rank!

    Even simpler lower-effort constructive fill:
    - For any dead cell in batch k (k>=1), if cell (a, j) in batch k is dead, we can set word_{k,j}(a) = word_{k-1,j}(a),
      which makes the XOR delta B_k ^ B_{k-1} IDENTICALLY ZERO on that cell!!
    - More generally, measure:
      (1) Fraction of dead cells (`dead.mean()`),
      (2) Fraction of ZERO words (`(words == 0).mean()`),
      (3) Fraction of ZERO XOR-delta cells when dead cells copy their predecessor (`delta == 0`)!
      (4) Mean Hamming weight (density of 1s) of the 15x75 mixed matrices when dead cells are zeroed in delta!
    """
    A, M = words.shape
    w_fill = words.copy()
    # Forward-propagate predecessor word into dead cells (Wait: dead means incoming amp==0, so ANY word produces identical vector!)
    # Check: if cell (a, col) is dead, its word does NOT affect any descendant because pv==0 -> co*pv=0, si*pv=0!!
    for col in range(5, M):
        dmask = dead[:, col]
        w_fill[dmask, col] = w_fill[dmask, col - 5]
    # Also for col < 5, set dead cells to 0
    for col in range(5):
        w_fill[dead[:, col], col] = 0

    zero_deltas = 0
    total_deltas = A * M
    bit_densities = []
    for k in range(15):
        cur = w_fill[:, k * 5:(k + 1) * 5]
        delta = cur if k == 0 else (cur ^ w_fill[:, (k - 1) * 5:k * 5])
        zero_deltas += int(np.sum(delta == 0))
        # Density of nonzero bits in delta (bits 0..5)
        for b in range(6):
            bit_densities.append(float(np.mean((delta >> b) & 1)))
    return {
        "dead_pct": 100.0 * float(dead.mean()),
        "zero_word_pct": 100.0 * float((words == 0).mean()),
        "zero_delta_pct": 100.0 * zero_deltas / total_deltas,
        "mean_delta_bit_density": float(np.mean(bit_densities)),
        "words_filled": w_fill,
    }


def main():
    d = np.load(GUARDED, allow_pickle=False)
    words_orig = d["angle_words"].astype(np.int64)
    edges_orig = d["tree_edges"].astype(np.int64)
    params = load_factorization(GUARDED)
    params.update(load_fixed_shifts())
    ref = load_reference(check_fcidump())
    w = np.asarray(params["W"], dtype=np.float64)
    W = np.asarray(params["H2_I"], dtype=np.float64) - np.sum(w, axis=1)
    S = np.asarray(symmetric_from_lower(params["Hsym_lower"], 76), dtype=np.float64)
    beta_1 = float(params["H1_I"]) - 0.5 * float(np.trace(S))

    # Reconstruct exact continuous U_all from guarded.npz decoded words (baseline 19.999994 mHa!)
    u_all = reconstruct_u_vectors(words_orig / 64.0, edges_orig)  # (1219, 76)
    # Also check raw stored continuous U (two-body) + exact 1-body from u_all[:76]
    u_2body = u_all[76:]

    print("=== 1. SPARSITY PROFILE OF guarded.npz VECTORS IN FIXED FCIDUMP BASIS ===")
    for tau in [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08]:
        u_sp = u_all.copy()
        u_sp[np.abs(u_sp) < tau] = 0.0
        # Renormalize rows (guard all-zero)
        rn = np.linalg.norm(u_sp, axis=1, keepdims=True)
        u_sp = np.where(rn > 0, u_sp / np.maximum(rn, 1e-12), u_all)
        nnz_pct = 100.0 * float(np.mean(u_sp != 0.0))
        m = evaluate_dfthc_vectors(u_sp, w, W, S, beta_1, ref, energy_upper=UPPER_ENERGY)
        print(f"  tau={tau:.3f}: nnz={nnz_pct:5.2f}% (avg {0.76*nnz_pct:4.1f}/76) | cont e1={1e3*m['error_1']:7.3f} mHa, e2={1e3*m['error_2']:7.3f} mHa, lam={m['lambda_eff']:.4f}")

    print("\n=== 2. CLUSTERED GIVENS TREE vs ORIGINAL TREE ON guarded.npz (AND SPARSIFIED U!) ===")
    edges_clust = build_clustered_tree(u_2body)
    # Check depth of clustered tree
    depth_c = {0: 0}
    for p, c in edges_clust:
        depth_c[int(c)] = depth_c[int(p)] + 1
    print(f"Clustered tree max depth: {max(depth_c.values())}, avg depth: {np.mean(list(depth_c.values())):.2f}")

    # Also build a clustered-order balanced binary tree (leaf-ordered by hierarchical clustering -> balanced splits!)
    from scipy.cluster.hierarchy import leaves_list
    X = (u_2body ** 2).T
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Z = linkage(Xn, method="average", metric="cosine")
    leaf_ord = leaves_list(Z).tolist()
    edges_bal_clust = build_balanced_binary_tree(76, perm=leaf_ord)

    for tree_name, edges in [
        ("orig_tree", edges_orig),
        ("clustered_agglom_tree", edges_clust),
        ("clustered_balanced_tree", edges_bal_clust),
    ]:
        print(f"\n--- Tree: {tree_name} ---")
        for brot in [6, 7]:
            for tau in [0.0, 0.015, 0.03, 0.05]:
                u_sp = u_all.copy()
                if tau > 0:
                    u_sp[np.abs(u_sp) < tau] = 0.0
                    rn = np.linalg.norm(u_sp, axis=1, keepdims=True)
                    u_sp = np.where(rn > 0, u_sp / np.maximum(rn, 1e-12), u_all)
                w_enc, true_dead, _, _, _ = encode_u_to_tree(u_sp, edges, brot=brot)
                stats = estimate_dontcare_mixed_rank(w_enc, true_dead, brot=brot)
                # Verify filled words give EXACT SAME chemistry error as w_enc!
                m_enc = evaluate_dfthc_angle_words(
                    stats["words_filled"], w, W, S, beta_1, ref,
                    brot=brot, tree_edges=edges, energy_upper=UPPER_ENERGY,
                )
                print(
                    f"  brot={brot} tau={tau:.3f}: dead={stats['dead_pct']:5.2f}%, word==0={stats['zero_word_pct']:5.2f}%, "
                    f"delta==0={stats['zero_delta_pct']:5.2f}%, bit_dens={stats['mean_delta_bit_density']:.3f} | "
                    f"e1={1e3*m_enc['error_1']:6.2f} mHa, e2={1e3*m_enc['error_2']:6.2f} mHa"
                )

    # =========================================================================
    # 3. ALSO TEST CONTINUOUS 13.06 mHa CHECKPOINT (if present!) ON CLUSTERED TREE!
    # =========================================================================
    boost_path = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_fadeshrink_sa10_sub225m\boost_9_127_48_pos.npz")
    if boost_path.is_file():
        print("\n=== 3. SPARSITY & CLUSTERED-TREE TEST ON CONTINUOUS 13.06 mHa (9, 127, 48) CHECKPOINT ===")
        bd = np.load(boost_path, allow_pickle=False)
        print("boost keys:", list(bd.keys()))
        # Check keys
        if "V" in bd and "W" in bd:
            V_b = bd["V"].astype(np.float64)
            W_b = bd["W"].astype(np.float64)
            print("V shape:", V_b.shape, "W shape:", W_b.shape)
            u_b = V_b.reshape(-1, 76)
            u_b = u_b / np.linalg.norm(u_b, axis=1, keepdims=True)
            pr_b = [float(1.0 / np.sum(u ** 4)) for u in u_b]
            gt01_b = [int(np.sum(np.abs(u) > 0.01)) for u in u_b]
            gt05_b = [int(np.sum(np.abs(u) > 0.05)) for u in u_b]
            print(f"boost U (1143 rows): median #>|0.01|={np.median(gt01_b):.1f}/76, #>|0.05|={np.median(gt05_b):.1f}/76, median IPR={np.median(pr_b):.1f}/76")
            # Build clustered balanced tree for boost!
            Xb = (u_b ** 2).T
            Xbn = Xb / np.maximum(np.linalg.norm(Xb, axis=1, keepdims=True), 1e-12)
            Zb = linkage(Xbn, method="average", metric="cosine")
            eb_clust = build_clustered_tree(u_b)
            eb_bal = build_balanced_binary_tree(76, perm=leaves_list(Zb).tolist())
            # Build fast packed M_pack for exact e2 evaluation without needing 1-body!
            ri, ci = np.tril_indices(76)
            sc = np.where(ri == ci, 1.0, math.sqrt(2.0))
            tei = ref["tei"]
            M_pack = tei[ri[:, None], ci[:, None], ri[None, :], ci[None, :]].astype(np.float64)
            s_vec = S[ri, ci]
            i_vec = (ri == ci).astype(np.float64)
            M_pack += 0.5 * (np.outer(s_vec, i_vec) + np.outer(i_vec, s_vec))
            M_pack *= np.outer(sc, sc)

            def fast_e2(u_3d, w_3d):
                # u_3d: (R, B, 76), w_3d: (R, B, C)
                R_, B_, _ = u_3d.shape
                u_n = u_3d / np.linalg.norm(u_3d, axis=2, keepdims=True)
                # Pack projectors: (R, B, 2926)
                P = (u_n[:, :, ri] * u_n[:, :, ci]) * sc[None, None, :]
                # X: (R, C, 2926) = einsum('rbp,rbc->rcp', P, w_3d)
                X_rc = np.einsum("rbp,rbc->rcp", P, w_3d, optimize=True).reshape(-1, len(ri))
                G = X_rc.T @ X_rc
                return float(np.linalg.norm(G - M_pack)) * 1e3

            print(f"Continuous boost e2 = {fast_e2(V_b, W_b):.3f} mHa")
            for tau in [0.005, 0.01, 0.02, 0.03, 0.04, 0.05]:
                u_sp = u_b.copy()
                u_sp[np.abs(u_sp) < tau] = 0.0
                rn = np.linalg.norm(u_sp, axis=1, keepdims=True)
                u_sp = np.where(rn > 0, u_sp / np.maximum(rn, 1e-12), u_b)
                e2_sp = fast_e2(u_sp.reshape(9, 127, 76), W_b)
                # Encode on clustered_balanced_tree at brot=7 and brot=6!
                w7, td7, _, _, v7 = encode_u_to_tree(u_sp, eb_bal, brot=7)
                e2_q7 = fast_e2(v7.reshape(9, 127, 76), W_b)
                w6, td6, _, _, v6 = encode_u_to_tree(u_sp, eb_bal, brot=6)
                e2_q6 = fast_e2(v6.reshape(9, 127, 76), W_b)
                # Also on clustered_agglom_tree at brot=7
                w7a, td7a, _, _, v7a = encode_u_to_tree(u_sp, eb_clust, brot=7)
                e2_q7a = fast_e2(v7a.reshape(9, 127, 76), W_b)
                print(
                    f"  tau={tau:.3f} (nnz={100*np.mean(u_sp!=0):5.1f}%): cont={e2_sp:6.2f} mHa | "
                    f"bal_b7: dead={100*td7.mean():5.1f}% z={100*np.mean(w7==0):5.1f}% e2={e2_q7:6.2f} | "
                    f"agglom_b7: dead={100*td7a.mean():5.1f}% z={100*np.mean(w7a==0):5.1f}% e2={e2_q7a:6.2f} | "
                    f"bal_b6: dead={100*td6.mean():5.1f}% e2={e2_q6:6.2f}"
                )


if __name__ == "__main__":
    main()
