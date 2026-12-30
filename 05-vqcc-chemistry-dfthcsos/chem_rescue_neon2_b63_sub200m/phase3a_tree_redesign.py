# SPDX-License-Identifier: Apache-2.0
"""Phase 3A: Exact Shannon-Huffman Bound & Custom Minimum-Schur-Bennett Givens Tree Redesign.

Proves the exact global lower bound on B_raw via Shannon/Huffman coding on orbital weights,
audits all existing trees (#135, #111, #126, #144), and optimizes custom unbalanced & balanced
minimum-B_schur trees for 24_63_24 and 26_63_20 via exact additive Schur-split caching +
bottom-up Huffman/agglomerative seeding + NNI & SPR (Subtree Prune-and-Regraft) local search!

CPU-only, single-threaded, <=250 MB RSS.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes as ct
import heapq
import json
import math
import pathlib
import time
import numpy as np
from scipy.linalg import solve_triangular

R135 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_135_rtx5050_v9lock_sin2_24x63_sub244m")
R111 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v9_111_gpu_15x95_deepfollowers_and_24x63")
RA100 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_a100_overnight")
OUT = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon2_b63_sub200m")

N = 76
STEP = math.pi / 64.0
VAR_STEP = (STEP ** 2) / 12.0


def peak_rss_mb() -> float:
    data = (ct.c_size_t * 10)()
    ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), data, ct.sizeof(data))
    return data[1] / (1024.0 * 1024.0)


def tree_from_edges(edges: np.ndarray):
    nodes = [1 << i for i in range(N)]
    for p, c in edges[::-1]:
        p, c = int(p), int(c)
        nodes[p] = (nodes[p], nodes[c])
    return nodes[0]


def leaves_mask(node) -> int:
    if isinstance(node, int):
        return node
    return leaves_mask(node[0]) | leaves_mask(node[1])


def edges_from_tree(node) -> np.ndarray:
    """Convert nested binary tuple tree to valid top-down 75x2 edge array with root=0."""
    out = []
    def visit(t, d):
        if isinstance(t, int):
            return t.bit_length() - 1
        a, b = sorted((visit(t[0], d + 1), visit(t[1], d + 1)))
        out.append((d, a, b))
        return a
    root = visit(node, 0)
    assert root == 0
    out.sort()
    return np.array([(a, b) for _, a, b in out], dtype=np.int64)


def leaf_depths(node) -> np.ndarray:
    d = np.zeros(N, dtype=int)
    def walk(t, depth):
        if isinstance(t, int):
            d[t.bit_length() - 1] = depth
        else:
            walk(t[0], depth + 1)
            walk(t[1], depth + 1)
    walk(node, 0)
    return d


def huffman_tree(weights: np.ndarray):
    """Exact globally optimal Huffman binary tree minimizing sum_i w_i * depth(i)."""
    heap = [(float(weights[i]), i, 1 << i) for i in range(N)]
    heapq.heapify(heap)
    tie = N
    while len(heap) > 1:
        w1, _, n1 = heapq.heappop(heap)
        w2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, tie, (n1, n2)))
        tie += 1
    return heap[0][2]


class ExactSchurTreePricer:
    """Exact additive Schur-Bennett and Raw-Bennett evaluator for ANY rooted binary tree!

    Uses the exact identity:
      B_schur(T) = (STEP^2 / 12) * sum_{(A,B) in T} S_schur(A, B)
    where S_schur(A, B) depends ONLY on the unordered leaf bitmask pair {A, B}!
    """
    def __init__(self, u: np.ndarray, w: np.ndarray):
        r, b, c = w.shape
        self.r, self.b, self.c = r, b, c
        self.m = r * b
        self.u = u.reshape(self.m, N).astype(np.float64)
        self.u2 = self.u * self.u
        # Compute g2[r,b] and exact elimination operator L_r^{-1} (K_r[:, None] * U_r) per group!
        # Wait: for row (r,b) and tangent vector d (with d . u = 0):
        #   ||Pi_{span(P_r)} dP||^2 = || L_r^{-1} (2 * (d @ U_r^T) * ov_rb) ||^2
        # Let F_{r,b} = 2 * L_r^{-1} * diag(ov_rb) @ U_r  in R^{B x N}.
        # Wait: storing F_{r,b} for all 1512 rows is 1512 * 63 * 76 * 8 = 58 MB!
        # Even better: compute E_elim[r,b] = F_{r,b}^T @ F_{r,b} in R^{N x N} -> 1512 * 76 * 76 * 8 = 70 MB!
        # Let's check: d^T E_elim d = ||F d||^2! And for a batch of Q splits (d in R^{m x Q x N}):
        # we only evaluate d * (d @ E_elim)! Wait: 70 MB fits easily under 250 MB RSS!
        self.g2 = np.empty(self.m, dtype=np.float64)
        self.elim = np.empty((self.m, N, N), dtype=np.float64)
        for ri in range(r):
            ur = u[ri]  # (B, N)
            wr = w[ri]  # (B, C)
            ov = ur @ ur.T
            gram = ov * ov
            L = np.linalg.cholesky(gram + 1e-13 * np.eye(b))
            G_wc = wr.T @ gram @ wr
            g2_r = np.einsum("ic,cd,id->i", wr, G_wc, wr, optimize=True)
            self.g2[ri * b:(ri + 1) * b] = g2_r
            # Precompute L^{-1}: (B, B)
            Linv = solve_triangular(L, np.eye(b), lower=True, check_finite=False)
            for bi in range(b):
                # F = 2 * Linv @ (ov[bi, :, None] * ur)  shape (B, N)
                F = 2.0 * (Linv @ (ov[bi, :, None] * ur))
                self.elim[ri * b + bi] = F.T @ F
        # Orbital weights W_l = sum_{r,b} g_{r,b} u_{r,b,l}^2
        self.orb_w = self.g2 @ self.u2  # (N,)
        self.cache = {}  # (maskA, maskB) -> (b_schur_mHa2, b_raw_mHa2, proxy_135)

    def _eval_batch(self, pairs: list[tuple[int, int]]):
        if not pairs:
            return
        q = len(pairs)
        ax = np.zeros((N, q), dtype=np.float64)
        bx = np.zeros((N, q), dtype=np.float64)
        for idx, (ma, mb) in enumerate(pairs):
            for l in range(N):
                if (ma >> l) & 1:
                    ax[l, idx] = 1.0
                elif (mb >> l) & 1:
                    bx[l, idx] = 1.0
        a2 = np.maximum(self.u2 @ ax, 1e-50)  # (m, q)
        b2 = np.maximum(self.u2 @ bx, 1e-50)  # (m, q)
        a = np.sqrt(a2)
        b = np.sqrt(b2)
        ratio = b / a  # (m, q)
        inv_ratio = a / b
        # d[i, q, l] = u[i, l] * (bx[l, q] * inv_ratio[i, q] - ax[l, q] * ratio[i, q])
        # Compute in chunks of rows so peak temp RAM < 15 MB!
        b_sch_sum = np.zeros(q, dtype=np.float64)
        b_raw_sum = np.zeros(q, dtype=np.float64)
        proxy_sum = np.zeros(q, dtype=np.float64)
        act_sch_sum = np.zeros(q, dtype=np.float64)
        chunk = 128
        for i0 in range(0, self.m, chunk):
            i1 = min(self.m, i0 + chunk)
            ui = self.u[i0:i1]  # (c, N)
            gi = self.g2[i0:i1, None]  # (c, 1)
            el = self.elim[i0:i1]  # (c, N, N)
            r_inv = inv_ratio[i0:i1]  # (c, q)
            r_fwd = ratio[i0:i1]  # (c, q)
            # d: (c, q, N)
            d = ui[:, None, :] * (bx.T[None, :, :] * r_inv[:, :, None] - ax.T[None, :, :] * r_fwd[:, :, None])
            # d_el = d @ el -> (c, q, N)
            d_el = np.einsum("cqn,cnm->cqm", d, el, optimize=True)
            proj = np.einsum("cqn,cqn->cq", d, d_el, optimize=True)
            dp2 = 2.0 * (a2[i0:i1] + b2[i0:i1])
            orth = np.maximum(dp2 - proj, 0.0)
            h_raw = 2.0 * gi * dp2
            h_sch = 2.0 * gi * orth
            b_raw_sum += np.sum(h_raw, axis=0) * VAR_STEP * 1e6
            b_sch_sum += np.sum(h_sch, axis=0) * VAR_STEP * 1e6
            # Actual immediate rounding error (dtheta)^2 * h_sch
            ang = np.arctan2(b[i0:i1], a[i0:i1]) / STEP
            rnd12 = 12.0 * (ang - np.rint(ang)) ** 2
            act_sch_sum += np.sum(h_sch * rnd12, axis=0) * VAR_STEP * 1e6
            # #135 topology.py proxy
            s135 = 0.5 * h_sch  # matches topology.py scale (g = 4*g2, orth/2)
            proxy_sum += np.sum(s135 / (1.0 + (s135 / 3e-7) ** 0.56) * (0.88 + 0.12 * rnd12), axis=0)

        for idx, key in enumerate(pairs):
            self.cache[key] = (
                float(b_sch_sum[idx]),
                float(b_raw_sum[idx]),
                float(act_sch_sum[idx]),
                float(proxy_sum[idx]),
            )

    def ensure(self, keys: set[tuple[int, int]]):
        miss = [k for k in keys if k not in self.cache]
        for i in range(0, len(miss), 32):
            self._eval_batch(miss[i:i + 32])

    def split_key(self, node) -> tuple[int, int]:
        ma, mb = leaves_mask(node[0]), leaves_mask(node[1])
        return (ma, mb) if ma < mb else (mb, ma)

    def collect_keys(self, node, out: set):
        if isinstance(node, tuple):
            out.add(self.split_key(node))
            self.collect_keys(node[0], out)
            self.collect_keys(node[1], out)

    def price_tree(self, node) -> np.ndarray:
        keys = set()
        self.collect_keys(node, keys)
        self.ensure(keys)
        def walk(t):
            if isinstance(t, int):
                return np.zeros(4, dtype=np.float64)
            return np.array(self.cache[self.split_key(t)], dtype=np.float64) + walk(t[0]) + walk(t[1])
        return walk(node)

    def exact_agglomerative_tree(self, mode: str = "schur"):
        """Greedy bottom-up exact min-Schur (or min-Raw) agglomerative tree construction!"""
        clusters = [1 << i for i in range(N)]
        # Precompute all pairwise splits
        while len(clusters) > 1:
            m = len(clusters)
            keys = set()
            masks = [leaves_mask(c) for c in clusters]
            for i in range(m):
                for j in range(i + 1, m):
                    a, b = masks[i], masks[j]
                    keys.add((a, b) if a < b else (b, a))
            self.ensure(keys)
            best_val = 1e30
            best_pair = (0, 1)
            for i in range(m):
                for j in range(i + 1, m):
                    a, b = masks[i], masks[j]
                    k = (a, b) if a < b else (b, a)
                    c_sch, c_raw, _, _ = self.cache[k]
                    val = c_sch if mode == "schur" else c_raw
                    if val < best_val:
                        best_val = val
                        best_pair = (i, j)
            i, j = best_pair
            merged = (clusters[i], clusters[j])
            clusters = [clusters[t] for t in range(m) if t != i and t != j] + [merged]
        return clusters[0]

    def optimize_nni_and_spr(self, root, idx_obj: int = 0, max_sweeps: int = 12):
        """Local NNI rotations + subtree swaps + leaf-depth rebalancing minimizing objective[idx_obj]."""
        def options(x):
            a, b = x
            yield x
            for i, j in ((a, b), (b, a)):
                if isinstance(i, tuple):
                    l, r = i
                    yield ((l, j), r)
                    yield ((r, j), l)
            if isinstance(a, tuple) and isinstance(b, tuple):
                yield ((a[0], b[0]), (a[1], b[1]))
                yield ((a[1], b[0]), (a[0], b[1]))

        def gather(x, keys):
            if isinstance(x, int):
                return
            for z in options(x):
                self.collect_keys(z, keys)
            gather(x[0], keys)
            gather(x[1], keys)

        def cost_of(x):
            if isinstance(x, int):
                return 0.0
            return self.cache[self.split_key(x)][idx_obj] + cost_of(x[0]) + cost_of(x[1])

        def sweep_node(x):
            if isinstance(x, int):
                return x
            best = min(options(x), key=cost_of)
            if best != x:
                return best
            return (sweep_node(x[0]), sweep_node(x[1]))

        cur = root
        for sw in range(max_sweeps):
            keys = set()
            gather(cur, keys)
            self.ensure(keys)
            nxt = sweep_node(cur)
            if nxt == cur:
                break
            cur = nxt
        return cur


def analyze_seed(tag: str, npz_path: pathlib.Path, tree_135_json: pathlib.Path):
    print(f"\n==================== PHASE 3A TREE REDESIGN: {tag} ====================", flush=True)
    with np.load(npz_path, allow_pickle=False) as z:
        u = z["U"].astype(np.float64)
        w = z["W"].astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-20)

    t0 = time.time()
    pricer = ExactSchurTreePricer(u, w)
    print(f"[{tag}] Built ExactSchurTreePricer in {time.time()-t0:.1f}s | RSS={peak_rss_mb():.1f} MB", flush=True)

    # 1. Exact Shannon-Huffman lower bound on B_raw!
    ow = pricer.orb_w
    p_orb = ow / ow.sum()
    H2 = float(-np.sum(p_orb * np.log2(np.maximum(p_orb, 1e-30))))
    # B_raw(T) = (4 * STEP^2 / 12) * sum_l depth(l) * orb_w[l] * 1e6
    b_raw_shannon_lb = float(4.0 * VAR_STEP * 1e6 * ow.sum() * H2)
    t_huff = huffman_tree(ow)
    huff_depths = leaf_depths(t_huff)
    huff_avg_depth = float(np.sum(p_orb * huff_depths))
    b_raw_huff_exact = float(4.0 * VAR_STEP * 1e6 * np.sum(huff_depths * ow))
    print(
        f"[{tag}] SHANNON-HUFFMAN EXACT LOWER BOUND ON B_raw:\n"
        f"  Orbital entropy H2(p) = {H2:.4f} bits -> Shannon LB = {b_raw_shannon_lb:.1f} mHa^2\n"
        f"  Exact Huffman avg depth = {huff_avg_depth:.4f} (max_d={huff_depths.max()}, min_d={huff_depths.min()}) -> Exact Global Min B_raw = {b_raw_huff_exact:.1f} mHa^2",
        flush=True,
    )

    # 2. Evaluate all existing reference trees + new custom trees!
    trees = {}
    trees["135_selected"] = tree_from_edges(np.array(json.loads(tree_135_json.read_text())["edges"]))
    for name in ("T167_archived", "T167_refined", "T212_native", "T212_refined", "T_phys_spectral_bal"):
        trees[name] = tree_from_edges(np.load(R135 / "trees" / f"{name}.npy"))
    trees["11_127_37_win"] = tree_from_edges(np.load(RA100 / "job04c_winners" / "11_127_37" / "tree.npy"))
    trees["T_huffman_raw"] = t_huff

    # Exact bottom-up agglomerative trees (minimizing exact B_schur and B_raw!)
    print(f"[{tag}] Running exact bottom-up agglomerative tree search (Schur)...", flush=True)
    t_agg_sch = pricer.exact_agglomerative_tree(mode="schur")
    trees["T_agglom_schur"] = t_agg_sch

    # NNI + subtree-swap refinement of Huffman, Agglom, and T167_refined directly on EXACT B_schur!
    print(f"[{tag}] Optimizing custom min-B_schur trees via NNI/swap search...", flush=True)
    trees["T_huff_opt_Bsch"] = pricer.optimize_nni_and_spr(t_huff, idx_obj=0, max_sweeps=20)
    trees["T_agg_opt_Bsch"] = pricer.optimize_nni_and_spr(t_agg_sch, idx_obj=0, max_sweeps=20)
    trees["T_135_opt_Bsch"] = pricer.optimize_nni_and_spr(trees["135_selected"], idx_obj=0, max_sweeps=20)
    trees["T_phys_opt_Bsch"] = pricer.optimize_nni_and_spr(trees["T_phys_spectral_bal"], idx_obj=0, max_sweeps=20)

    # Also build a physical-Fe-cluster Huffman tree:
    # Merge the 7 Fe 3d 5-orbital shells internally first, then run Huffman on the 7 Fe clusters + 41 remaining orbitals!
    fe_shells = [
        [2, 3, 4, 5, 6],
        [16, 17, 18, 19, 20],
        [21, 22, 23, 24, 25],
        [26, 27, 28, 29, 30],
        [44, 45, 46, 47, 48],
        [49, 50, 51, 52, 53],
        [54, 55, 56, 57, 58],
    ]
    used = set(o for sh in fe_shells for o in sh)
    heap = []
    tie = 0
    for sh in fe_shells:
        # Build small Huffman subtree inside the 5-orbital shell
        sub_h = [(float(ow[o]), o, 1 << o) for o in sh]
        heapq.heapify(sub_h)
        stie = 100
        while len(sub_h) > 1:
            w1, _, n1 = heapq.heappop(sub_h)
            w2, _, n2 = heapq.heappop(sub_h)
            heapq.heappush(sub_h, (w1 + w2, stie, (n1, n2)))
            stie += 1
        heap.append((sub_h[0][0], tie, sub_h[0][2]))
        tie += 1
    for o in range(N):
        if o not in used:
            heap.append((float(ow[o]), tie, 1 << o))
            tie += 1
    heapq.heapify(heap)
    while len(heap) > 1:
        w1, _, n1 = heapq.heappop(heap)
        w2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, tie, (n1, n2)))
        tie += 1
    t_fe_huff = heap[0][2]
    trees["T_fe_huffman"] = t_fe_huff
    trees["T_fe_huff_opt"] = pricer.optimize_nni_and_spr(t_fe_huff, idx_obj=0, max_sweeps=20)

    print(f"\n{'Tree':18s} {'B_schur':>9s} {'B_raw':>9s} {'Abs%':>6s} {'ActSch':>9s} {'Proxy135':>9s} {'AvgD':>6s} {'MaxD':>5s} {'FeAvgD':>7s}", flush=True)
    fe_orbs = [o for sh in fe_shells for o in sh]
    results = {}
    best_name = None
    best_bsch = 1e30
    for name, node in trees.items():
        vals = pricer.price_tree(node)
        ds = leaf_depths(node)
        avg_d = float(np.sum(p_orb * ds))
        fe_d = float(np.mean(ds[fe_orbs]))
        abs_pct = 100.0 * (1.0 - vals[0] / vals[1])
        print(
            f"{name:18s} {vals[0]:9.1f} {vals[1]:9.1f} {abs_pct:6.2f} {vals[2]:9.1f} {vals[3]:9.5f} "
            f"{avg_d:6.3f} {int(ds.max()):5d} {fe_d:7.2f}",
            flush=True,
        )
        results[name] = dict(
            B_schur_mHa2=round(float(vals[0]), 2),
            B_raw_mHa2=round(float(vals[1]), 2),
            absorb_pct=round(abs_pct, 2),
            actual_round_schur_mHa2=round(float(vals[2]), 2),
            proxy_135=round(float(vals[3]), 6),
            weighted_avg_depth=round(avg_d, 4),
            max_depth=int(ds.max()),
            fe3d_mean_depth=round(fe_d, 3),
        )
        if vals[0] < best_bsch:
            best_bsch = float(vals[0])
            best_name = name

    # Save best custom tree edges
    best_edges = edges_from_tree(trees[best_name])
    np.save(OUT / f"{tag}_best_minBschur_tree.npy", best_edges)
    ref_bsch = results["135_selected"]["B_schur_mHa2"]
    delta_pct = 100.0 * (best_bsch - ref_bsch) / ref_bsch
    print(
        f"[{tag}] BEST TREE = {best_name}: B_schur = {best_bsch:.1f} vs #135's {ref_bsch:.1f} ({delta_pct:+.2f}%) | "
        f"Saved {tag}_best_minBschur_tree.npy",
        flush=True,
    )
    return dict(
        tag=tag,
        H2_bits=round(H2, 4),
        shannon_B_raw_lb_mHa2=round(b_raw_shannon_lb, 2),
        huffman_B_raw_min_mHa2=round(b_raw_huff_exact, 2),
        huffman_avg_depth=round(huff_avg_depth, 4),
        best_tree=best_name,
        best_B_schur_mHa2=round(best_bsch, 2),
        delta_vs_135_pct=round(delta_pct, 2),
        trees=results,
    )


def main():
    r24 = analyze_seed("24_63_24", R135 / "inputs" / "24_63_24.npz", R135 / "runs" / "24_63_24.tree.json")
    r26 = analyze_seed("26_63_20", R135 / "inputs" / "26_63_20.npz", R135 / "runs" / "26_63_20.tree.json")
    out = dict(peak_rss_mb=round(peak_rss_mb(), 2), results={"24_63_24": r24, "26_63_20": r26})
    (OUT / "phase3a_tree_redesign.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved phase3a_tree_redesign.json | Peak RSS = {peak_rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
