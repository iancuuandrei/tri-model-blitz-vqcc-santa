"""Fast diagnostic of official FeMoCo76o113e sample_submission + official verify.py + FCIDUMP cache."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers")

import numpy as np
from dfthcsos.verify import load_inputs, verify
from dfthcsos.scoreinfra.dfthc_math import (
    evaluate_dfthc_vectors,
    reconstruct_x,
    build_h1_prime,
    lambda_h2,
)

SAMPLE_DIR = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/sample_submission/dfthcsos")
OUT_DIR = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/dfthcsos_arena/island_neon_real_femoco")


def main():
    t0 = time.time()
    print("=== 1. Run Official verify.py on sample_submission/dfthcsos ===", flush=True)
    summary = verify(SAMPLE_DIR)
    print(f"Official verify() finished in {time.time() - t0:.2f}s", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    (OUT_DIR / "baseline_official_verify.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== 2. Inspect submission.npz arrays ===", flush=True)
    sub_npz = SAMPLE_DIR / "submission.npz"
    with np.load(sub_npz, allow_pickle=False) as d:
        for k in d.files:
            a = d[k]
            info = f"min={a.min():.6g}, max={a.max():.6g}" if a.size > 0 and np.issubdtype(a.dtype, np.number) else ""
            print(f"  {k:15s}: shape={str(a.shape):16s} dtype={str(a.dtype):10s} {info}", flush=True)
        tree_edges = np.array(d["tree_edges"])
        U = np.array(d["U"], dtype=np.float64)

    depths = {0: 0}
    for p, c in tree_edges:
        depths[int(c)] = depths[int(p)] + 1
    print(f"Tree max depth: {max(depths.values())}, first 15 edges: {tree_edges[:15].tolist()}", flush=True)

    print("\n=== 3. Load official inputs & cache parsed FCIDUMP ===", flush=True)
    t1 = time.time()
    inputs = load_inputs(sub_npz)
    R, B, C = inputs.w.shape
    N = inputs.num_orbitals
    print(f"Loaded in {time.time() - t1:.2f}s: N={N}, eta={inputs.ref['electrons']}, R={R}, B={B}, C={C}, A={inputs.num_vectors}", flush=True)

    # Cache parsed reference integrals on D: for instant (<0.2s) reloads during optimization!
    cache_path = OUT_DIR / "femoco_ref_cache.npz"
    rows, cols = np.tril_indices(N)
    n_pairs = len(rows)
    scale_pair = np.where(rows == cols, 1.0, np.sqrt(2.0))
    tei = inputs.ref["tei"]
    # Build exact packed symmetric H2_s matrix (2926 x 2926) so ||X^T X - H2_s||_F == error_2 EXACTLY!
    H2_mat = tei[rows[:, None], cols[:, None], rows[None, :], cols[None, :]].astype(np.float64)
    S_vec = inputs.S[rows, cols]
    I_vec = (rows == cols).astype(np.float64)
    H2_mat += 0.5 * (np.outer(S_vec, I_vec) + np.outer(I_vec, S_vec))
    H2_mat *= np.outer(scale_pair, scale_pair)
    H2_mat = 0.5 * (H2_mat + H2_mat.T)

    np.savez(
        cache_path,
        orbitals=np.int64(N),
        electrons=np.int64(inputs.ref["electrons"]),
        ecore=np.float64(inputs.ref["ecore"]),
        oei=inputs.ref["oei"].astype(np.float64),
        h1_thc=inputs.ref["h1_thc"].astype(np.float64),
        S=inputs.S.astype(np.float64),
        beta_1=np.float64(inputs.beta_1),
        H1_I=inputs.params["H1_I"],
        Hsym_lower=inputs.params["Hsym_lower"],
        H2_mat=H2_mat,
        rows=rows,
        cols=cols,
        scale_pair=scale_pair,
    )
    print(f"Saved cached integrals + exact packed H2_mat (2926x2926) to {cache_path}", flush=True)

    # Unrounded baseline analysis
    X_exact = reconstruct_x(U, inputs.w)
    X_exact = np.tril(X_exact) + np.swapaxes(np.tril(X_exact, k=-1), -1, -2)
    h1p = build_h1_prime(inputs.ref["h1_thc"], inputs.S, inputs.beta_1, inputs.ref["electrons"], inputs.W, X_exact)
    evals, evecs = np.linalg.eigh(h1p)
    lam_h1 = float(np.sum(np.abs(evals)))
    lam_h2 = lambda_h2(inputs.w, inputs.W)
    print("\n=== 4. Unrounded baseline decomposition ===", flush=True)
    print(f"  Lambda_h1 = {lam_h1:.6f}, Lambda_h2 = {lam_h2:.6f}, Lambda = {lam_h1 + lam_h2:.6f}", flush=True)
    print(f"  sum(evals<0) = {np.sum(evals[evals<0]):.6f}, 0.5*sum(W^2) = {0.5*np.sum(inputs.W**2):.6f}", flush=True)
    print(f"  evals: min={evals.min():.4f}, max={evals.max():.4f}, #neg={np.sum(evals<0)}, #pos={np.sum(evals>0)}", flush=True)

    # Fast exact error_2 via H2_mat
    X_packed = X_exact[:, :, rows, cols] * scale_pair[None, None, :]  # (R, C, 2926)
    X_2d = X_packed.reshape(R * C, n_pairs)
    G_X = X_2d.T @ X_2d
    diff_fro = float(np.linalg.norm(G_X - H2_mat))
    print(f"  Exact unrounded error_2 = {diff_fro:.6f} Ha", flush=True)

    # Per-rho diagnostics
    w_B = inputs.W + np.sum(inputs.w, axis=1)
    l1_rc = np.abs(w_B) + np.sum(np.abs(inputs.w), axis=1)
    lam2_rc = 0.25 * (l1_rc ** 2)
    lam2_r = np.sum(lam2_rc, axis=1)
    X_norms = np.linalg.norm(X_packed, axis=2)  # (R, C)
    X_r_norms = np.sqrt(np.sum(X_norms ** 2, axis=1))
    print(f"  Per-rho Lambda_h2: min={lam2_r.min():.5f}, median={np.median(lam2_r):.5f}, max={lam2_r.max():.5f}", flush=True)
    print(f"  Per-rho ||X_r||_F: min={X_r_norms.min():.5f}, median={np.median(X_r_norms):.5f}, max={X_r_norms.max():.5f}", flush=True)
    print(f"  Top-10 rho Lambda_h2: {np.sort(lam2_r)[::-1][:10].round(3).tolist()}", flush=True)
    print(f"  Bot-10 rho Lambda_h2: {np.sort(lam2_r)[:10].round(4).tolist()}", flush=True)
    print(f"  # (r,c) with ||X_rc||_F < 1e-3: {int(np.sum(X_norms < 1e-3))} / {R*C}", flush=True)
    print(f"  # (r,c) with ||X_rc||_F < 1e-2: {int(np.sum(X_norms < 1e-2))} / {R*C}", flush=True)
    print(f"  # (r,c) with ||X_rc||_F < 5e-2: {int(np.sum(X_norms < 5e-2))} / {R*C}", flush=True)

    # Check orthogonality of U[r] and numerical rank of X[r]
    u_orth = []
    s_x_1e2 = []
    for r in range(R):
        Ur = U[r] / np.linalg.norm(U[r], axis=1, keepdims=True)
        u_orth.append(float(np.linalg.norm(Ur @ Ur.T - np.eye(B))))
        sx = np.linalg.svd(X_packed[r], compute_uv=False)
        s_x_1e2.append(int(np.sum(sx > 1e-2)))
    print(f"  U[r] ||U U^T - I||_F: min={min(u_orth):.4f}, median={np.median(u_orth):.4f}, max={max(u_orth):.4f}", flush=True)
    print(f"  Per-rho X[r] SV > 1e-2 count: min={min(s_x_1e2)}, median={np.median(s_x_1e2):.1f}, max={max(s_x_1e2)}, sum={sum(s_x_1e2)}", flush=True)

    print("\n=== 5. Exact eigenspectrum of shifted 2-body tensor H2_s (2926x2926) ===", flush=True)
    t2 = time.time()
    eigs_h2, vecs_h2 = np.linalg.eigh(H2_mat)
    print(f"  eigh(2926x2926) finished in {time.time() - t2:.2f}s", flush=True)
    print(f"  ||H2_s||_F = {np.linalg.norm(eigs_h2):.6f}, min={eigs_h2.min():.6f}, max={eigs_h2.max():.6f}", flush=True)
    neg_mask = eigs_h2 < 0
    neg_fro = float(np.linalg.norm(eigs_h2[neg_mask]))
    print(f"  # neg eigs (<0): {int(np.sum(neg_mask))}, (< -1e-6): {int(np.sum(eigs_h2 < -1e-6))}, neg_fro = {neg_fro:.6f} Ha", flush=True)
    pos_eigs = eigs_h2[eigs_h2 > 0][::-1]
    cum_tail = np.sqrt(np.cumsum(pos_eigs[::-1]**2)[::-1] + neg_fro**2)
    for k in [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 1000, 1200, 1500]:
        if k < len(pos_eigs):
            print(f"    Top {k:4d} eigenmodes: tail Fro err = {cum_tail[k]:.6f} Ha (eig[{k}]={pos_eigs[k]:.6e})", flush=True)

    # Save top positive eigenmodes of H2_s for downstream DF-THC / THC optimization!
    pos_idx = np.where(eigs_h2 > 1e-8)[0][::-1]
    np.savez(
        OUT_DIR / "femoco_h2s_eigs.npz",
        eigs=eigs_h2[pos_idx],
        vecs=vecs_h2[:, pos_idx].astype(np.float32),
        all_eigs=eigs_h2,
    )
    print(f"Saved {len(pos_idx)} positive eigenmodes of H2_s to femoco_h2s_eigs.npz (total elapsed {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
