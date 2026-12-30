# SPDX-License-Identifier: Apache-2.0
"""Deliverable 1 Diagnostic: Exact 0.000 mHa Givens Dead Cells across #148, #161, 11/127/37, 11/127/35, 12/111/35."""
from __future__ import annotations

import json
import sys
import zipfile
import io
from pathlib import Path

import numpy as np

import guard166 as g

g.setup_apache_paths()
from dfthcsos.scoreinfra import dfthc_math as dm
from v10_hybrid_compile_v159 import inspect_batch_v159, load_candidate_input


def compute_givens_deadmask(w: np.ndarray, tree: np.ndarray) -> np.ndarray:
    """Exact 0.000 mHa Givens dead-cell mask:
    Start with amplitude on orbital 0 (`live[:, 0] = True`).
    For edge i = (a, b):
      - If `not live[:, a]`, then input to rotation i is identically 0 -> `dead[:, i] = True`!
      - Sine child b is live iff `live[:, a]` and `w[:, i] % 64 != 0` (`sin(0) = sin(pi) = 0`).
      - Cosine child a remains live iff `live[:, a]` and `w[:, i] % 64 != 32` (`cos(pi/2) = cos(3pi/2) = 0`).
    """
    A, n_edges = w.shape
    live = np.zeros((A, 76), dtype=bool)
    live[:, 0] = True
    dead = np.zeros((A, n_edges), dtype=bool)
    for i, (a, b) in enumerate(tree):
        a, b = int(a), int(b)
        dead[:, i] = ~live[:, a]
        live[:, b] = live[:, a] & ((w[:, i] % 64) != 0)
        live[:, a] &= ((w[:, i] % 64) != 32)
    return dead


def verify_dead_invariance(w: np.ndarray, tree: np.ndarray, dead: np.ndarray, seed: int = 166) -> dict:
    """Randomize ALL dead cells (including arbitrary 7-bit values AND car5-preserving values)
    and verify exact U invariance (`max_U_diff < 1e-14`) under unmodified `dfthc_math.reconstruct_u_vectors`!
    """
    rng = np.random.default_rng(seed)
    u_orig = dm.reconstruct_u_vectors(w.astype(np.float64) / 64.0, tree)
    u_orig = u_orig / np.maximum(1e-30, np.linalg.norm(u_orig, axis=1, keepdims=True))

    # Test 1: Fully arbitrary 7-bit randomization on ALL dead cells
    w_rand = w.copy()
    n_dead = int(dead.sum())
    if n_dead > 0:
        w_rand[dead] = rng.integers(0, 128, size=n_dead, dtype=np.uint8)
    dead_after = compute_givens_deadmask(w_rand, tree)
    assert np.array_equal(dead, dead_after), "Dead mask must be invariant under dead-cell edits!"
    u_rand = dm.reconstruct_u_vectors(w_rand.astype(np.float64) / 64.0, tree)
    u_rand = u_rand / np.maximum(1e-30, np.linalg.norm(u_rand, axis=1, keepdims=True))
    diff_pos = np.max(np.abs(u_orig - u_rand), axis=1)
    diff_neg = np.max(np.abs(u_orig + u_rand), axis=1)
    max_u_diff_raw = float(np.max(np.abs(u_orig - u_rand)))
    max_u_diff_sign = float(np.max(np.minimum(diff_pos, diff_neg)))

    # Test 2: Projector u_i u_i^T max diff
    max_proj_diff = 0.0
    for r0 in range(0, len(u_orig), 128):
        sl = slice(r0, min(len(u_orig), r0 + 128))
        p0 = u_orig[sl, :, None] * u_orig[sl, None, :]
        p1 = u_rand[sl, :, None] * u_rand[sl, None, :]
        max_proj_diff = max(max_proj_diff, float(np.max(np.abs(p0 - p1))))

    # Also check exact zero triggers (w % 64 == 0 vs w % 64 == 32)
    n_mod0 = int(np.sum((w % 64) == 0))
    n_mod32 = int(np.sum((w % 64) == 32))
    return dict(
        n_dead=n_dead,
        n_dead_h1=int(dead[:76].sum()),
        n_dead_h2=int(dead[76:].sum()),
        n_mod0=n_mod0,
        n_mod32=n_mod32,
        dead_mask_invariant=True,
        max_u_diff_raw=max_u_diff_raw,
        max_u_diff_sign=max_u_diff_sign,
        max_proj_diff=max_proj_diff,
        exact_zero_invariance=bool(max_u_diff_raw < 1e-14 and max_proj_diff < 1e-14),
    )


def analyze_candidate(name: str, path: Path) -> dict:
    w, arrs, shape = load_candidate_input(path)
    assert arrs is not None and "tree_edges" in arrs, f"Missing tree_edges in {path}"
    tree = np.asarray(arrs["tree_edges"], dtype=np.int64)
    dead = compute_givens_deadmask(w, tree)
    inv = verify_dead_invariance(w, tree, dead)
    A = w.shape[0]
    batches = []
    for k in range(15):
        prev = np.zeros((A, 5), dtype=np.uint8) if k == 0 else w[:, 5 * (k - 1) : 5 * k]
        nxt = w[:, 5 * k : 5 * (k + 1)]
        info = inspect_batch_v159(prev, nxt)
        d_curr = dead[:, 5 * k : 5 * (k + 1)]
        d_prev = np.zeros_like(d_curr) if k == 0 else dead[:, 5 * (k - 1) : 5 * k]
        batches.append(dict(
            k=k,
            bclass=info["batch_class"],
            m=info["m"],
            m8=info["m8"],
            L=info["L"],
            car=info["carrier_family"],
            dead_curr=int(d_curr.sum()),
            dead_curr_h1=int(d_curr[:76].sum()),
            dead_curr_h2=int(d_curr[76:].sum()),
            dead_prev=int(d_prev.sum()),
            dead_union=int((d_curr | d_prev).sum()),
            dead_per_lane=[int(d_curr[:, l].sum()) for l in range(5)],
        ))
    print(f"=== {name} (A={A}, shape={shape}) ===", flush=True)
    print(
        f"  total_dead={inv['n_dead']} (H1={inv['n_dead_h1']}, H2={inv['n_dead_h2']}) "
        f"mod0={inv['n_mod0']} mod32={inv['n_mod32']} "
        f"max_u_raw={inv['max_u_diff_raw']:.3e} max_proj={inv['max_proj_diff']:.3e}",
        flush=True,
    )
    for b in batches:
        print(
            f"  B{b['k']:2d} [{b['bclass']:23s}] m={b['m']:2d} L={b['L']:2d} car={b['car']:11s} "
            f"dead_curr={b['dead_curr']:4d} (H1={b['dead_curr_h1']:3d},H2={b['dead_curr_h2']:4d}) "
            f"union={b['dead_union']:4d} lanes={b['dead_per_lane']}",
            flush=True,
        )
    return dict(name=name, path=str(path), A=A, shape=shape, invariance=inv, batches=batches)


def main() -> int:
    targets = [
        ("cert_148_11_127_35", g.INP_148_ZIP),
        ("cert_161_11_127_35", g.INP_161_ZIP),
        ("job04c_11_127_37", g.INP_A100_11_37),
        ("job04c_11_127_35", g.INP_A100_11_35),
    ]
    if g.INP_A100_12_35.exists():
        targets.append(("job04c_12_111_35", g.INP_A100_12_35))
    # Also check #150 stiffpack reordered 11/127/37 and 11/127/35 if present
    for nm, p in [
        ("stiffpack_150_37", g.DIR_150 / "chem" / "topo_car5_37.npz"),
        ("stiffpack_150_35", g.DIR_150 / "chem" / "topo_car5_35.npz"),
    ]:
        if p.exists():
            targets.append((nm, p))

    out = []
    for name, path in targets:
        out.append(analyze_candidate(name, path))
    g.safe_dump_json(g.WORK_DIR / "d1_deadcells_probe.json", out)
    print(f"DONE peak_rss={g.peak_rss_bytes()/1e6:.2f}MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
