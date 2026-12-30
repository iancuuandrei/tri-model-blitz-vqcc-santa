# SPDX-License-Identifier: Apache-2.0
"""Test 3: 6-Bit-Native Givens Tree Topology Synthesis (SA over labels + edge rewirings)
and Shared-Tree 6-Bit 1-Body Verification (error_1 <= 20 mHa) against raw FCIDUMP.

Run via: python -B guard.py test3_tree_and_1body.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

from guard import WORK, peak
from physics6_core import (
    N,
    ROOT_SOTA,
    T,
    canonicalize_words_5bit,
    covariance_fit,
    decode,
    discrete_sweep_exact,
    eval_tree_loss_fast,
    replay_packed,
    sha256_file,
    snap_refined,
    validate_tree,
)
from raw_fcidump_replay import build_h1_prime_from_decoded, stream_fcidump_lowmem

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
if str(VERIFIER_ROOT) not in sys.path:
    sys.path.insert(0, str(VERIFIER_ROOT))
from dfthcsos.scoreinfra import dfthc_math as dm  # type: ignore


def load_candidate_trees() -> dict[str, np.ndarray]:
    trees: dict[str, np.ndarray] = {}
    t107 = json.loads((ROOT_SOTA / "chem_v9_107_brot6_sub200m_lab" / "trees.json").read_text(encoding="utf-8"))["edges"]
    for k, edges in t107.items():
        arr = np.asarray(edges, dtype=np.int32)
        if validate_tree(arr):
            trees[f"107_{k}"] = arr
    with np.load(ROOT_SOTA / "chem_v9_106_gpu_v9_locking_strike" / "exports" / "15_95_29_margin.npz") as z:
        arr = z["tree_edges"].astype(np.int32)
        if validate_tree(arr):
            trees["106_margin"] = arr
    t88_dir = ROOT_SOTA / "chem_astra88_physics_shape_tree_lab"
    for name, p in [
        ("88_sixbit", t88_dir / "trees" / "sixbit.npy"),
        ("88_huffman", t88_dir / "trees" / "huffman.npy"),
        ("88_protected_huffman", t88_dir / "trees" / "protected_huffman.npy"),
        ("88_balanced", t88_dir / "trees" / "balanced.npy"),
        ("88_native37", t88_dir / "trees" / "native37.npy"),
        ("88_tree79", t88_dir / "trees" / "tree79.npy"),
        ("88_opt_lowquant", t88_dir / "optimal_lowquant_tree.npy"),
        ("88_opt_stiffness", t88_dir / "optimal_stiffness_tree.npy"),
    ]:
        if p.is_file():
            arr = np.load(p).astype(np.int32)
            if validate_tree(arr):
                trees[name] = arr
    return trees


def _parent_array_to_edges(parent: np.ndarray, order_weights: np.ndarray | None = None) -> np.ndarray:
    """Convert parent array (parent[0] = -1, parent[v] in 0..N-1) into valid BFS parent-before-child edge list."""
    children: list[list[int]] = [[] for _ in range(N)]
    for v in range(1, N):
        children[int(parent[v])].append(v)
    if order_weights is not None:
        for u in range(N):
            children[u].sort(key=lambda ch: -float(order_weights[ch]))
    edges = []
    queue = [0]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for ch in children[u]:
            edges.append((u, ch))
            queue.append(ch)
    assert len(edges) == N - 1, f"Disconnected tree! {len(edges)}"
    return np.asarray(edges, dtype=np.int32)


def _edges_to_parent(edges: np.ndarray) -> np.ndarray:
    parent = np.full(N, -1, dtype=np.int32)
    for p, ch in edges:
        parent[int(ch)] = int(p)
    return parent


def build_coupling_mst_tree(u: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Build Maximum Spanning Tree on orbital co-occurrence C_{pq} = sum h * |u_p| * |u_q| rooted at 0."""
    u2 = u.reshape(-1, N)
    w2 = weights.reshape(-1)
    au = np.abs(u2)
    C = (au * w2[:, None]).T @ au
    np.fill_diagonal(C, 0.0)
    orb_mass = (u2 * u2 * w2[:, None]).sum(axis=0)

    # Prim's MST starting at root 0
    in_tree = np.zeros(N, dtype=bool)
    in_tree[0] = True
    parent = np.full(N, -1, dtype=np.int32)
    best_w = C[0].copy()
    best_p = np.zeros(N, dtype=np.int32)
    for _ in range(N - 1):
        cand = np.where(in_tree, -1.0, best_w)
        v = int(np.argmax(cand))
        in_tree[v] = True
        parent[v] = best_p[v]
        better = (~in_tree) & (C[v] > best_w)
        best_w[better] = C[v, better]
        best_p[better] = v
    return _parent_array_to_edges(parent, order_weights=orb_mass)


def build_balanced_heavy_tree(u: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Balanced binary tree placing highest-mass orbitals closest to root 0."""
    u2 = u.reshape(-1, N)
    w2 = weights.reshape(-1)
    orb_mass = (u2 * u2 * w2[:, None]).sum(axis=0)
    others = [i for i in range(1, N)]
    others.sort(key=lambda i: -float(orb_mass[i]))
    nodes = [0] + others
    parent = np.full(N, -1, dtype=np.int32)
    for idx in range(1, N):
        parent[nodes[idx]] = nodes[(idx - 1) // 2]
    return _parent_array_to_edges(parent, order_weights=orb_mass)


def optimize_tree_sa_topology(
    u: np.ndarray,
    weights: np.ndarray,
    start_edges: np.ndarray,
    *,
    n_steps: int = 2000,
    seed: int = 117,
    bits: int = 6,
) -> tuple[np.ndarray, float, float]:
    """Simulated annealing over BOTH vertex label swaps AND parent-child edge rewirings + sibling order swaps."""
    rng = np.random.default_rng(seed)
    u2 = np.ascontiguousarray(u.reshape(-1, N), dtype=np.float64)
    w2 = np.ascontiguousarray(weights.reshape(-1), dtype=np.float64)
    orb_mass = (u2 * u2 * w2[:, None]).sum(axis=0)

    cur_e = np.array(start_edges, dtype=np.int32, copy=True)
    cur_p = _edges_to_parent(cur_e)
    cur_val = eval_tree_loss_fast(cur_e, u2, w2, bits=bits, sweeps=0)
    best_e = cur_e.copy()
    best_val = cur_val
    init_val = cur_val

    t_start = max(cur_val * 0.015, 1e-4)
    t_end = max(cur_val * 1e-5, 1e-8)

    for step in range(n_steps):
        frac = step / max(1, n_steps - 1)
        temp = t_start * ((t_end / t_start) ** frac)
        move_type = rng.random()

        if move_type < 0.45:
            # Move 1: Vertex label swap (non-root vertices x, y in 1..N-1)
            x, y = rng.choice(np.arange(1, N), size=2, replace=False)
            trial_e = np.where(cur_e == x, y, np.where(cur_e == y, x, cur_e)).astype(np.int32)
            trial_p = _edges_to_parent(trial_e)
        elif move_type < 0.85:
            # Move 2: Subtree re-parenting (topology rewiring!)
            # Pick node v in 1..N-1 and re-parent it to any node u NOT in subtree(v)
            v = int(rng.integers(1, N))
            # Find descendants of v
            desc = {v}
            changed = True
            while changed:
                changed = False
                for node in range(1, N):
                    if node not in desc and int(cur_p[node]) in desc:
                        desc.add(node)
                        changed = True
            valid_parents = [p for p in range(N) if p not in desc and p != int(cur_p[v])]
            if not valid_parents:
                continue
            new_p = int(valid_parents[int(rng.integers(0, len(valid_parents)))])
            trial_p = cur_p.copy()
            trial_p[v] = new_p
            trial_e = _parent_array_to_edges(trial_p, order_weights=orb_mass)
        else:
            # Move 3: Edge order swap for two adjacent edges sharing same parent (changes Givens ordering!)
            i = int(rng.integers(0, N - 2))
            if cur_e[i, 0] == cur_e[i + 1, 0]:
                trial_e = cur_e.copy()
                trial_e[i], trial_e[i + 1] = cur_e[i + 1].copy(), cur_e[i].copy()
                trial_p = cur_p.copy()
            else:
                # Try swapping two edges with disjoint vertices (still valid parent-before-child)
                x, y = rng.choice(np.arange(1, N), size=2, replace=False)
                trial_e = np.where(cur_e == x, y, np.where(cur_e == y, x, cur_e)).astype(np.int32)
                trial_p = _edges_to_parent(trial_e)

        val = eval_tree_loss_fast(trial_e, u2, w2, bits=bits, sweeps=0)
        dv = val - cur_val
        if dv < 0.0 or rng.random() < np.exp(-dv / max(temp, 1e-12)):
            cur_e, cur_p, cur_val = trial_e, trial_p, val
            if val < best_val:
                best_e, best_val = trial_e.copy(), val

    # Final greedy refinement of best_e using 1-sweep refined tree loss on 200 targeted moves
    best_ref = eval_tree_loss_fast(best_e, u2, w2, bits=bits, sweeps=1)
    for _ in range(200):
        x, y = rng.choice(np.arange(1, N), size=2, replace=False)
        trial_e = np.where(best_e == x, y, np.where(best_e == y, x, best_e)).astype(np.int32)
        val_r = eval_tree_loss_fast(trial_e, u2, w2, bits=bits, sweeps=1)
        if val_r < best_ref - 1e-12:
            best_e, best_ref = trial_e, val_r

    assert validate_tree(best_e)
    return best_e, float(init_val), float(eval_tree_loss_fast(best_e, u2, w2, bits=bits, sweeps=0))


# ---- Clean-room 6-bit 1-body SHL + discrete polish solver ----
class OneBody6Bit:
    def __init__(self, h1_prime: np.ndarray, tree_edges: np.ndarray, bits: int = 6):
        self.h = np.array(h1_prime, dtype=np.float64)
        self.ev, self.v = np.linalg.eigh(self.h)
        self.t = np.asarray(tree_edges, dtype=np.int32)
        self.bits = int(bits)
        self.delta = np.pi / (1 << (bits - 1))
        d = np.zeros(N, dtype=int)
        z = []
        for a, b in self.t:
            z.append(d[a])
            d[a] += 1
            d[b] = d[a]
        self.levels = [
            (k, self.t[k, 0], self.t[k, 1])
            for k in (np.flatnonzero(np.array(z) == lv) for lv in range(max(z) + 1))
        ]

    def match(self, u: np.ndarray):
        order = linear_sum_assignment(-np.abs(u @ self.v))[1]
        e = self.ev[order]
        res = (u.T * e) @ u - self.h
        return float(np.linalg.norm(res) * 1000.0), res, e, order

    def fw(self, th: np.ndarray):
        a, b = np.cos(th), np.sin(th)
        u = np.zeros((len(a), N), dtype=np.float64)
        u[:, 0] = 1.0
        amp = np.empty_like(th)
        for k, l, r in self.levels:
            amp[:, k] = u[:, l]
            u[:, r] = amp[:, k] * b[:, k]
            u[:, l] = amp[:, k] * a[:, k]
        return u, amp, a, b

    def reverse(self, d: np.ndarray, amp: np.ndarray, a: np.ndarray, b: np.ndarray):
        g = np.empty_like(amp)
        for k, l, r in self.levels[::-1]:
            g[:, k] = amp[:, k] * (a[:, k] * d[:, r] - b[:, k] * d[:, l])
            d[:, l] = a[:, k] * d[:, l] + b[:, k] * d[:, r]
        return g

    def chart(self, u: np.ndarray) -> np.ndarray:
        x = np.array(u, dtype=np.float64, copy=True)
        th = np.empty((len(x), N - 1), dtype=np.float64)
        for i in reversed(range(N - 1)):
            a, b = int(self.t[i, 0]), int(self.t[i, 1])
            ang = np.arctan2(x[:, b], x[:, a])
            th[:, i] = ang
            x[:, a] = x[:, a] * np.cos(ang) + x[:, b] * np.sin(ang)
        return th

    def solve_shl_polish(self, waves: int = 24, inner: int = 18, polish_rounds: int = 15, seed: int = 117) -> dict:
        t0 = time.monotonic()
        # Raw direct quantization baseline
        q_raw, v_raw = snap_refined(self.t, self.v.T, bits=self.bits, sweeps=2)
        raw_mHa = self.match(v_raw)[0]

        th = self.chart(self.v.T)
        locked = np.zeros_like(th, dtype=bool)
        sc = np.ones_like(th)

        def fg(y: np.ndarray):
            u, amp, a, b = self.fw(th + sc * y.reshape(th.shape))
            _, res, e, _ = self.match(u)
            d = self.reverse(2.0 * e[:, None] * (u @ res), amp, a, b)
            return 0.5 * float(np.vdot(res, res)), (sc * d).ravel()

        for size in np.unique(np.rint(np.geomspace(105, th.size, waves)).astype(int)):
            u, amp, a, b = self.fw(th)
            _, res, e, _ = self.match(u)
            stiff = np.abs(e[:, None] * amp)
            snap = self.delta * np.rint(th / self.delta)
            priority = stiff * (1.015 - 2.0 * np.minimum(0.5, np.abs(th - snap) / self.delta)) ** 0.25
            priority[locked] = -1.0
            n_lock = int(size - locked.sum())
            if n_lock > 0:
                loc = np.argpartition(-priority.ravel(), n_lock - 1)[:n_lock]
                locked.ravel()[loc] = True
                th[locked] = snap[locked]
            if size < th.size:
                sc = np.where(locked, 0.0, 1.0 / np.maximum(stiff, 1e-4))
                r = minimize(
                    fg,
                    np.zeros(th.size),
                    jac=True,
                    method="L-BFGS-B",
                    options={"maxiter": inner, "ftol": 1e-15, "gtol": 1e-9, "maxcor": 9, "maxls": 15},
                )
                th += sc * r.x.reshape(th.shape)

        q = canonicalize_words_5bit(self.t, np.rint(th / self.delta).astype(np.int32) % (1 << self.bits), bits=self.bits)
        u = decode(self.t, q, bits=self.bits)
        best, err, e, _ = self.match(u)
        shl_mHa = best

        # Discrete coordinate polish over +/-1, +/-2, +/-3 on all 75 edges
        rng = np.random.default_rng(seed)
        deltas = np.array([1, -1, 2, -2, 3, -3], dtype=np.int32)
        opts = np.repeat(np.eye(N - 1, dtype=np.int32), len(deltas), axis=0) * np.tile(deltas, N - 1)[:, None]
        L = 1 << self.bits
        for _ in range(polish_rounds):
            old_q = q.copy()
            old_val = best
            for i in rng.permutation(N):
                alts = (q[i] + opts) % L
                y = self.fw(alts * self.delta)[0]
                g = err - e[i] * np.outer(u[i], u[i])
                loss = e[i] * np.einsum("ij,ij->i", y @ g, y)
                a_idx = int(loss.argmin())
                if loss[a_idx] < e[i] * float(u[i] @ g @ u[i]) - 1e-16:
                    err = g + e[i] * np.outer(y[a_idx], y[a_idx])
                    q[i] = alts[a_idx]
                    u[i] = y[a_idx]
            best, err, e, _ = self.match(u)
            if best > old_val + 1e-9:
                q = old_q
                best = old_val
                break
            if old_val - best <= 1e-7:
                break

        q = canonicalize_words_5bit(self.t, q, bits=self.bits)
        v_fin = decode(self.t, q, bits=self.bits)
        # Official unmodified dfthc_math.h1_thc_reconstruction_error check!
        e1_official_mHa = 1000.0 * dm.h1_thc_reconstruction_error(
            v_fin, self.h, np.zeros_like(self.h), 0.0, 113, np.zeros((1, 1)), np.zeros((1, 1, N, N))
        )
        assert abs(e1_official_mHa - self.match(v_fin)[0]) < 1e-7
        return {
            "bits": self.bits,
            "raw_snap_e1_mHa": round(raw_mHa, 6),
            "shl_e1_mHa": round(shl_mHa, 6),
            "polished_e1_mHa": round(e1_official_mHa, 6),
            "passes_20mHa": bool(e1_official_mHa <= 20.0),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "q1": q,
        }


def load_shape_start(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if name == "9_127_48":
        p = ROOT_SOTA / "chem_v9_105_gpu_lm_shape_strike" / "checkpoints" / "9_127_48.npz"
    elif name == "15_95_29":
        p = ROOT_SOTA / "chem_v9_105_gpu_lm_shape_strike" / "checkpoints" / "15_95_29.npz"
    elif name == "11_127_37":
        # Prefer continuous #88 base if lower e_c, else #100 release
        p_cont = ROOT_SOTA / "chem_astra88_physics_shape_tree_lab" / "lambda_submission_base_11_127_37.npz"
        p_100 = ROOT_SOTA / "chem_astra100_certify_gpu98_260m_allgreen" / "release" / "submission.npz"
        p = p_cont if p_cont.is_file() else p_100
    else:
        raise ValueError(name)
    with np.load(p) as z:
        U = z["U"].astype(np.float64)
        W = z["W"].astype(np.float64)
        H2_I = z["H2_I"].astype(np.float64)
    U /= np.linalg.norm(U, axis=-1, keepdims=True)
    W_off = H2_I - np.sum(W, axis=1)
    return U, W, W_off, str(p)


def main() -> None:
    if (WORK / "test3_results.json").is_file() and "--force" not in sys.argv:
        print("test3_results.json already exists; skipping duplicate run.", flush=True)
        return
    t0 = time.monotonic()
    trees = load_candidate_trees()
    print(f"Loaded {len(trees)} baseline candidate trees: {sorted(trees.keys())}", flush=True)

    fc = stream_fcidump_lowmem()
    print(f"Streamed official FCIDUMP cleanly (peak={peak()/1e6:.1f} MB)", flush=True)

    out = {"candidate_trees": sorted(trees.keys()), "shapes": {}}

    for shape_name in ("11_127_37", "15_95_29", "9_127_48"):
        print(f"\n================ TEST 3: {shape_name} ================", flush=True)
        U, W, W_off, src_path = load_shape_start(shape_name)
        r, b, c = W.shape
        e_cont = replay_packed(U, W)
        # Per-atom importance weight h_{r,b} = exact diagonal quadratic mass (same as #113 select())
        G_u = (U @ T(U)) ** 2
        h = (W * (W @ (T(W) @ G_u @ W))).sum(-1)
        h = np.maximum(h, 0.0)

        # Build 2 analytical 6-bit-native trees: coupling MST and balanced heavy
        t_mst = build_coupling_mst_tree(U, h)
        t_bal = build_balanced_heavy_tree(U, h)
        all_trees = dict(trees)
        all_trees["117_coupling_mst"] = t_mst
        all_trees["117_balanced_heavy"] = t_bal

        losses = {}
        for k, e_arr in all_trees.items():
            losses[k] = {
                "raw_loss": round(eval_tree_loss_fast(e_arr, U, h, bits=6, sweeps=0), 6),
                "ref1_loss": round(eval_tree_loss_fast(e_arr, U, h, bits=6, sweeps=1), 6),
            }
        best_106_107_key = min(
            [k for k in trees if k.startswith(("106_", "107_"))],
            key=lambda k: losses[k]["raw_loss"],
        )
        best_any_key = min(all_trees, key=lambda k: losses[k]["raw_loss"])
        print(
            f"  cont_e2={e_cont:.4f} mHa | best 106/107={best_106_107_key} ({losses[best_106_107_key]['raw_loss']:.5f}) "
            f"| best initial={best_any_key} ({losses[best_any_key]['raw_loss']:.5f})",
            flush=True,
        )

        # Run 2,500-step SA over BOTH vertex labels AND edge rewirings from best_any AND from coupling_mst
        sa1_e, sa1_init, sa1_fin = optimize_tree_sa_topology(U, h, all_trees[best_any_key], n_steps=2500, seed=117, bits=6)
        sa2_e, sa2_init, sa2_fin = optimize_tree_sa_topology(U, h, t_mst, n_steps=2500, seed=118, bits=6)
        if sa2_fin < sa1_fin:
            sa_e, sa_fin, sa_start_name = sa2_e, sa2_fin, "117_coupling_mst"
        else:
            sa_e, sa_fin, sa_start_name = sa1_e, sa1_fin, best_any_key
        sa_ref1 = eval_tree_loss_fast(sa_e, U, h, bits=6, sweeps=1)
        np.save(WORK / f"tree_opt6_{shape_name}.npy", sa_e)
        print(
            f"  SA 6-bit topology (from {sa_start_name}): raw_loss={sa_fin:.5f} (ref1={sa_ref1:.5f}) "
            f"vs best 106/107 ({losses[best_106_107_key]['raw_loss']:.5f}) -> {(1 - sa_fin/losses[best_106_107_key]['raw_loss'])*100:.1f}% reduction!",
            flush=True,
        )

        # Direct head-to-head physics comparison: best #106/#107 tree vs new 117 SA tree!
        # Measure: raw snap e2, after 12-sweep W baseline, and after 10 discrete sweeps!
        def bench_tree(e_arr: np.ndarray, tag: str) -> dict:
            q0, v0 = snap_refined(e_arr, U, bits=6, sweeps=3)
            e_raw = replay_packed(v0, W)
            w_cur, e_base, _ = covariance_fit(v0, U, W, c, n_sweeps=14)
            u_cur = v0
            q_cur = q0
            val = e_base
            for st in range(10):
                sc = [1.5, 1.1, 0.85, 0.65, 1.25, 0.5, 0.9, 0.4, 0.7, 0.35][st]
                tq, nc, nk = discrete_sweep_exact(e_arr, q_cur, u_cur, w_cur, sc, bits=6, cpp_sweeps=3)
                tv = decode(e_arr, tq, bits=6)
                gw, cv, _ = covariance_fit(tv, u_cur, w_cur, c, n_sweeps=5)
                if cv < val - 1e-7:
                    q_cur, u_cur, w_cur, val = tq, tv, gw, cv
            w_cur, val, _ = covariance_fit(u_cur, u_cur, w_cur, c, n_sweeps=30)
            exact_val = replay_packed(decode(e_arr, q_cur, bits=6), w_cur)
            print(f"    [{tag}] raw={e_raw:.3f} -> W_base={e_base:.3f} -> 10_sweeps={exact_val:.4f} mHa", flush=True)
            return {
                "tag": tag,
                "raw_snap_mHa": round(e_raw, 4),
                "w_baseline_mHa": round(e_base, 4),
                "after_10_sweeps_mHa": round(exact_val, 4),
            }

        cmp_106_107 = bench_tree(trees[best_106_107_key], f"best_106_107:{best_106_107_key}")
        cmp_sa = bench_tree(sa_e, "117_sa_topology")

        # 6-bit 1-body test on the exact continuous h1_prime using BOTH trees (proves 1-body feasibility on shared tree!)
        h1_prime_cont = build_h1_prime_from_decoded(fc, U, W, W_off)
        one_sa = OneBody6Bit(h1_prime_cont, sa_e, bits=6).solve_shl_polish(waves=24, inner=18, polish_rounds=15, seed=117)
        one_107 = OneBody6Bit(h1_prime_cont, trees[best_106_107_key], bits=6).solve_shl_polish(waves=24, inner=18, polish_rounds=15, seed=117)
        np.save(WORK / f"one6_{shape_name}_sa.npy", one_sa["q1"].astype(np.uint8))
        print(
            f"  6-bit 1-body (exact h1_prime): SA_tree e1={one_sa['polished_e1_mHa']:.4f} mHa (PASS={one_sa['passes_20mHa']}) "
            f"| 106/107_tree e1={one_107['polished_e1_mHa']:.4f} mHa (PASS={one_107['passes_20mHa']})",
            flush=True,
        )

        out["shapes"][shape_name] = {
            "source_path": src_path,
            "source_sha256": sha256_file(src_path),
            "continuous_e2_mHa": round(e_cont, 6),
            "tree_losses": losses,
            "best_106_107_tree": best_106_107_key,
            "sa_tree_start": sa_start_name,
            "sa_tree_raw_loss": round(sa_fin, 6),
            "sa_tree_ref1_loss": round(sa_ref1, 6),
            "sa_loss_reduction_pct_vs_106_107": round((1.0 - sa_fin / losses[best_106_107_key]["raw_loss"]) * 100.0, 2),
            "physics_comparison": {
                "best_106_107": cmp_106_107,
                "sa_topology": cmp_sa,
                "delta_10sweeps_mHa": round(cmp_sa["after_10_sweeps_mHa"] - cmp_106_107["after_10_sweeps_mHa"], 4),
            },
            "one_body_6bit_on_cont_h1prime": {
                "sa_tree": {k: v for k, v in one_sa.items() if k != "q1"},
                "best_106_107_tree": {k: v for k, v in one_107.items() if k != "q1"},
            },
        }

    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    out["peak_bytes"] = peak()
    (WORK / "test3_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved test3_results.json in {out['elapsed_s']}s, peak={out['peak_bytes']/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
