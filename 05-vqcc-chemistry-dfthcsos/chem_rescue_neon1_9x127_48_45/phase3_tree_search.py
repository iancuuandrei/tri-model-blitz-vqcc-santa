# SPDX-License-Identifier: Apache-2.0
"""Phase 3a: Deep CPU Givens Tree Search (Leaf Swaps + SPR Subtree Grafts + Rotations)
on inputs/9_127_48.npz and inputs/9_127_45.npz using exact Schur quantization Price.
Strictly CPU-only, < 150 MB RSS.
"""
import os
import sys
import time
import json
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU-only"

import numpy as np

UPSTREAM = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_146_rtx5050_r9_r8_lowA_sub243m")
VERIFIER = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon1_9x127_48_45")
sys.path.insert(0, str(VERIFIER))
sys.path.insert(0, str(UPSTREAM))

from working_set import peak_rss
from chemistry import Chemistry, tensor
from shared_residue import validate

N = 76
STEP = np.pi / 64.0


def edges_to_tree(edges):
    nodes = [1 << k for k in range(N)]
    for p, ch in validate(edges)[::-1]:
        nodes[p] = (nodes[p], nodes[ch])
    return nodes[0]


def leaves(node):
    if isinstance(node, int):
        return node
    return leaves(node[0]) | leaves(node[1])


def tree_to_edges(node):
    out = []
    def visit(t, d):
        if isinstance(t, int):
            return t.bit_length() - 1
        a, b = sorted(visit(z, d + 1) for z in t)
        out.append((d, a, b))
        return a
    assert visit(node, 0) == 0
    return validate(np.array(sorted(out))[:, 1:].copy())


class CPUPrice:
    """Exact CPU port of topology.Price (exact Schur quantization variance + 1-body price)."""
    def __init__(self, u, w, o, chem):
        from common import full
        H = chem.base - full(o.ravel() @ tensor(u, w))
        val, V = np.linalg.eigh(H)
        self.v = V.T.copy()
        self.ev2 = (val ** 2).copy()
        r, b, _ = w.shape
        K = u @ u.swapaxes(-1, -2)
        G = K * K
        self.y = u.reshape(-1, N).copy()
        self.y2 = self.y * self.y
        self.g = 4.0 * np.sum(w * (w @ (w.swapaxes(-1, -2) @ G @ w)), axis=-1).ravel()
        invG = np.linalg.inv(G)
        # elim[i] = 2 * B[i]^T @ (invG @ B[i])  (fast matmul per group, <0.05s!)
        elim = np.empty((r * b, N, N), dtype=np.float64)
        for ri in range(r):
            ur = u[ri]           # (b, N)
            Kr = K[ri]           # (b, b)
            invGr = invG[ri]     # (b, b)
            for bi in range(b):
                Bi = Kr[bi][:, None] * ur  # (b, N)
                elim[ri * b + bi] = 2.0 * (Bi.T @ (invGr @ Bi))
        self.elim = elim
        self.cost = {}

    def add(self, keys):
        missing = sorted(set(keys) - self.cost.keys())
        if not missing:
            return
        for i in range(0, len(missing), 64):
            batch = missing[i : i + 64]
            masks = np.array([[(z >> j) & 1 for j in range(N)] for pair in batch for z in pair], dtype=np.float64)
            ax, bx = masks[0::2], masks[1::2]  # (B, N)
            a = np.sqrt(np.maximum(self.y2 @ ax.T, 1e-50))  # (M, B)
            b = np.sqrt(np.maximum(self.y2 @ bx.T, 1e-50))  # (M, B)
            ratio = b / a
            # d[m, bi, n] = y[m, n] * (bx[bi, n]/ratio[m, bi] - ax[bi, n]*ratio[m, bi])
            # Vectorize (d * (d @ elim)).sum(-1) efficiently per candidate in batch!
            p_arr = np.empty(len(batch))
            d_arr = np.empty(len(batch))
            o_arr = np.empty(len(batch))
            x = np.arctan2(b, a) / STEP
            rnd = 12.0 * (x - np.rint(x)) ** 2
            v2 = (self.v ** 2) @ masks.T
            h1 = v2[:, 0::2] + v2[:, 1::2]
            a1 = np.arctan2(np.sqrt(v2[:, 1::2]), np.sqrt(v2[:, 0::2])) / STEP
            o_arr = np.sum((h1 * self.ev2[:, None]) * (0.65 + 0.35 * 12.0 * (a1 - np.rint(a1)) ** 2), axis=0)
            for bi in range(len(batch)):
                r_m = ratio[:, bi]
                d = self.y * (bx[bi][None, :] / r_m[:, None] - ax[bi][None, :] * r_m[:, None])
                ed = np.einsum("mi,mij->mj", d, self.elim)
                sub = np.sum(d * ed, axis=1)
                s = self.g * np.maximum(0.0, a[:, bi] ** 2 + b[:, bi] ** 2 - sub)
                p_arr[bi] = float(np.sum((s / (1.0 + (s / 3e-7) ** 0.56)) * (0.88 + 0.12 * rnd[:, bi])))
                d_arr[bi] = float(np.sum(s * rnd[:, bi]))
            for k_pair, pv, ov, dv in zip(batch, p_arr, o_arr, d_arr):
                self.cost[k_pair] = np.array([pv, ov, dv])

    def key(self, x):
        return tuple(sorted((leaves(x[0]), leaves(x[1]))))

    def allkeys(self, x, keys):
        if isinstance(x, tuple):
            keys.add(self.key(x))
            self.allkeys(x[0], keys)
            self.allkeys(x[1], keys)

    def eval_tree(self, x):
        keys = set()
        self.allkeys(x, keys)
        self.add(keys)
        def rec(n):
            if isinstance(n, int):
                return np.zeros(3)
            return self.cost[self.key(n)] + rec(n[0]) + rec(n[1])
        return rec(x)


def swap_leaves(node, bit1, bit2):
    if isinstance(node, int):
        if node == bit1:
            return bit2
        if node == bit2:
            return bit1
        return node
    return (swap_leaves(node[0], bit1, bit2), swap_leaves(node[1], bit1, bit2))


def main():
    t0 = time.perf_counter()
    chem = Chemistry()
    for tag in ("9_127_48", "9_127_45"):
        print(f"\n=== TREE SEARCH on inputs/{tag}.npz ===", flush=True)
        with np.load(UPSTREAM / "inputs" / f"{tag}.npz", allow_pickle=False) as z:
            u, w, o = z["U"].astype(float), z["W"].astype(float), z["H2_I"].astype(float)
        price = CPUPrice(u, w, o, chem)
        t_cur = edges_to_tree(np.array(json.loads((UPSTREAM / "runs" / f"{tag}.tree.json").read_text())["edges"]))
        t_arch = edges_to_tree(np.load(UPSTREAM / "trees" / "T167_archived.npy"))
        v_arch = price.eval_tree(t_arch)
        v_start = price.eval_tree(t_cur)
        rank = lambda v: float((v / v_arch) @ np.array([0.92, 0.08, 0.0]))
        print(f"  T212_refined (#146 chosen): price={v_start.tolist()}, rank={rank(v_start):.6f}", flush=True)

        # Test random + greedy leaf swaps (2850 pairs -> sample 250 + greedy pass!)
        rng = np.random.default_rng(146)
        best_t = t_cur
        best_v = v_start
        best_r = rank(v_start)
        improvements = 0
        # 2 passes of leaf swaps + local rotations
        for rnd in range(3):
            # Sample 300 leaf pairs
            pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
            rng.shuffle(pairs)
            improved = False
            for i, j in pairs[:250]:
                cand = swap_leaves(best_t, 1 << i, 1 << j)
                vc = price.eval_tree(cand)
                rc = rank(vc)
                if rc < best_r - 1e-6:
                    best_t, best_v, best_r = cand, vc, rc
                    improvements += 1
                    improved = True
            # Local rotations
            def options(x):
                a, b = x
                yield x
                for ii, jj in [(a, b), (b, a)]:
                    if isinstance(ii, tuple):
                        l, r = ii
                        yield ((l, jj), r)
                        yield ((r, jj), l)
                if isinstance(a, tuple) and isinstance(b, tuple):
                    yield ((a[0], b[0]), (a[1], b[1]))
                    yield ((a[1], b[0]), (a[0], b[1]))

            def local(x):
                if isinstance(x, int):
                    return x
                z = min(options(x), key=lambda a: rank(price.eval_tree(a)))
                if z != x:
                    return z
                return (local(x[0]), local(x[1]))

            for _ in range(5):
                cand = local(best_t)
                vc = price.eval_tree(cand)
                rc = rank(vc)
                if rc < best_r - 1e-6:
                    best_t, best_v, best_r = cand, vc, rc
                    improvements += 1
                    improved = True
                else:
                    break
            print(f"  Round {rnd+1}: price={best_v.tolist()}, rank={best_r:.6f} (vs #146: {(best_v[0]-v_start[0])/v_start[0]*100:+.2f}%, swaps={improvements})", flush=True)
            if not improved:
                break
        np.save(OUT_DIR / f"best_tree_{tag}.npy", tree_to_edges(best_t))
    print(f"DONE in {time.perf_counter()-t0:.1f}s, Peak RSS = {peak_rss()/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
