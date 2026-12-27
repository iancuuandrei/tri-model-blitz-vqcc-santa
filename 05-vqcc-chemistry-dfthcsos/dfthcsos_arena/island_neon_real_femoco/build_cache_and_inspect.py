"""Fast native inspection & binary cache builder for real FeMoCo76o113e."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["OMP_NUM_THREADS"] = "8"

import numpy as np

# Detect Windows vs WSL paths automatically
if sys.platform == "win32":
    BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
else:
    BASE = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")

sys.path.insert(0, str(BASE / "data/official/verifiers"))
from dfthcsos.scoreinfra.reference import (
    ORBITALS,
    UPPER_ENERGY,
    check_fcidump,
    load_factorization,
    load_fixed_shifts,
    load_reference,
)
from dfthcsos.scoreinfra.dfthc_math import (
    build_h1_prime,
    evaluate_dfthc_vectors,
    lambda_h2,
    reconstruct_x,
    symmetric_from_lower,
)

SAMPLE_DIR = BASE / "data/official/sample_submission/dfthcsos"
OUT_DIR = BASE / "dfthcsos_arena/island_neon_real_femoco"


def main():
    t0 = time.time()
    sub_npz = SAMPLE_DIR / "submission.npz"
    print("=== 1. Inspect sample submission.npz ===", flush=True)
    with np.load(sub_npz, allow_pickle=False) as d:
        for k in d.files:
            a = d[k]
            info = f"min={a.min():.6g}, max={a.max():.6g}" if a.size > 0 and np.issubdtype(a.dtype, np.number) else ""
            print(f"  {k:15s}: shape={str(a.shape):16s} dtype={str(a.dtype):10s} {info}", flush=True)
        tree_edges = np.array(d["tree_edges"])
        U = np.array(d["U"], dtype=np.float64)
        angle_words = np.array(d["angle_words"]) if "angle_words" in d.files else None

    depths = {0: 0}
    for p, c in tree_edges:
        depths[int(c)] = depths[int(p)] + 1
    print(f"Tree max depth: {max(depths.values())}, depth counts: { {d: list(depths.values()).count(d) for d in sorted(set(depths.values()))} }", flush=True)
    print(f"First 15 tree_edges: {tree_edges[:15].tolist()}", flush=True)

    print("\n=== 2. Load official FCIDUMP & fixed shifts ===", flush=True)
    t1 = time.time()
    params = load_factorization(sub_npz)
    params.update(load_fixed_shifts())
    ref = load_reference(check_fcidump())
    w = np.asarray(params["W"], dtype=np.float64)
    W = np.asarray(params["H2_I"], dtype=np.float64) - np.sum(w, axis=1)
    S = np.asarray(symmetric_from_lower(params["Hsym_lower"], ORBITALS), dtype=np.float64)
    beta_1 = float(params["H1_I"]) - 0.5 * float(np.trace(S))
    R, B, C = w.shape
    N = ORBITALS
    print(f"Loaded FCIDUMP in {time.time() - t1:.2f}s: N={N}, eta={ref['electrons']}, R={R}, B={B}, C={C}", flush=True)
    print(f"ecore={ref['ecore']:.8f}, beta_1={beta_1:.8f}, E_upper={UPPER_ENERGY}", flush=True)

    # Build packed symmetric H2_s (2926 x 2926)
    rows, cols = np.tril_indices(N)
    n_pairs = len(rows)
    scale_pair = np.where(rows == cols, 1.0, np.sqrt(2.0))
    tei = ref["tei"]
    H2_mat = tei[rows[:, None], cols[:, None], rows[None, :], cols[None, :]].astype(np.float64)
    S_vec = S[rows, cols]
    I_vec = (rows == cols).astype(np.float64)
    H2_mat += 0.5 * (np.outer(S_vec, I_vec) + np.outer(I_vec, S_vec))
    H2_mat *= np.outer(scale_pair, scale_pair)
    H2_mat = 0.5 * (H2_mat + H2_mat.T)

    cache_path = OUT_DIR / "femoco_ref_cache.npz"
    np.savez(
        cache_path,
        orbitals=np.int64(N),
        electrons=np.int64(ref["electrons"]),
        ecore=np.float64(ref["ecore"]),
        oei=ref["oei"].astype(np.float64),
        h1_thc=ref["h1_thc"].astype(np.float64),
        S=S.astype(np.float64),
        beta_1=np.float64(beta_1),
        H1_I=params["H1_I"],
        Hsym_lower=params["Hsym_lower"],
        H2_mat=H2_mat,
        rows=rows,
        cols=cols,
        scale_pair=scale_pair,
    )
    print(f"Saved binary cache to {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Unrounded baseline analysis
    X_exact = reconstruct_x(U, w)
    X_exact = np.tril(X_exact) + np.swapaxes(np.tril(X_exact, k=-1), -1, -2)
    h1p = build_h1_prime(ref["h1_thc"], S, beta_1, ref["electrons"], W, X_exact)
    evals, evecs = np.linalg.eigh(h1p)
    lam_h1 = float(np.sum(np.abs(evals)))
    lam_h2 = lambda_h2(w, W)
    E_SOS = float(ref["ecore"] - ref["electrons"] * beta_1 - (lam_h1 - np.sum(evals)) - 0.5 * np.sum(W**2))
    E_gap = float(UPPER_ENERGY - E_SOS)
    lam_eff = float(np.sqrt(E_gap * (2.0 * (lam_h1 + lam_h2) - E_gap)))

    X_packed = X_exact[:, :, rows, cols] * scale_pair[None, None, :]  # (R, C, 2926)
    X_2d = X_packed.reshape(R * C, n_pairs)
    G_X = X_2d.T @ X_2d
    diff_fro = float(np.linalg.norm(G_X - H2_mat))

    print("\n=== 3. Unrounded baseline decomposition ===", flush=True)
    print(f"  error_2   = {diff_fro:.6f} Ha", flush=True)
    print(f"  Lambda_h1 = {lam_h1:.6f} Ha", flush=True)
    print(f"  Lambda_h2 = {lam_h2:.6f} Ha", flush=True)
    print(f"  Lambda    = {lam_h1 + lam_h2:.6f} Ha", flush=True)
    print(f"  E_SOS     = {E_SOS:.6f} Ha  (E_gap = {E_gap:.6f} Ha, floor = 3.914898)", flush=True)
    print(f"  lambda_eff= {lam_eff:.6f} Ha", flush=True)
    print(f"  sum(evals<0) = {np.sum(evals[evals<0]):.6f}, 0.5*sum(W^2) = {0.5*np.sum(W**2):.6f}", flush=True)
    print(f"  evals: min={evals.min():.4f}, max={evals.max():.4f}, #neg={int(np.sum(evals<0))}, #pos={int(np.sum(evals>0))}", flush=True)

    # Check per-rho & per-copy stats
    w_B = W + np.sum(w, axis=1)
    l1_rc = np.abs(w_B) + np.sum(np.abs(w), axis=1)
    lam2_rc = 0.25 * (l1_rc ** 2)
    lam2_r = np.sum(lam2_rc, axis=1)
    X_norms = np.linalg.norm(X_packed, axis=2)  # (R, C)
    X_r_norms = np.sqrt(np.sum(X_norms ** 2, axis=1))
    print("\n=== 4. Per-rho / per-copy baseline structure ===", flush=True)
    print(f"  Per-rho Lambda_h2: min={lam2_r.min():.5f}, median={np.median(lam2_r):.5f}, max={lam2_r.max():.5f}", flush=True)
    print(f"  Top-10 rho Lambda_h2: {np.sort(lam2_r)[::-1][:10].round(3).tolist()}", flush=True)
    print(f"  Bot-10 rho Lambda_h2: {np.sort(lam2_r)[:10].round(4).tolist()}", flush=True)
    print(f"  Per-rho ||X_r||_F: min={X_r_norms.min():.5f}, median={np.median(X_r_norms):.5f}, max={X_r_norms.max():.5f}", flush=True)
    print(f"  # (r,c) with ||X_rc||_F < 1e-3: {int(np.sum(X_norms < 1e-3))} / {R*C}", flush=True)
    print(f"  # (r,c) with ||X_rc||_F < 1e-2: {int(np.sum(X_norms < 1e-2))} / {R*C}", flush=True)
    print(f"  # (r,c) with ||X_rc||_F < 5e-2: {int(np.sum(X_norms < 5e-2))} / {R*C}", flush=True)

    u_orth = []
    s_x_1e2 = []
    s_x_1e3 = []
    for r in range(R):
        Ur = U[r] / np.linalg.norm(U[r], axis=1, keepdims=True)
        u_orth.append(float(np.linalg.norm(Ur @ Ur.T - np.eye(B))))
        sx = np.linalg.svd(X_packed[r], compute_uv=False)
        s_x_1e2.append(int(np.sum(sx > 1e-2)))
        s_x_1e3.append(int(np.sum(sx > 1e-3)))
    print(f"  U[r] ||U U^T - I||_F: min={min(u_orth):.4f}, median={np.median(u_orth):.4f}, max={max(u_orth):.4f}", flush=True)
    print(f"  Per-rho X[r] SV > 1e-2: min={min(s_x_1e2)}, median={np.median(s_x_1e2):.1f}, max={max(s_x_1e2)}, sum={sum(s_x_1e2)}", flush=True)
    print(f"  Per-rho X[r] SV > 1e-3: min={min(s_x_1e3)}, median={np.median(s_x_1e3):.1f}, max={max(s_x_1e3)}, sum={sum(s_x_1e3)}", flush=True)

    # Check exact quantized baseline angle_words if present
    if angle_words is not None:
        from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words
        m_q = evaluate_dfthc_angle_words(
            angle_words, w, W, S, beta_1, ref, brot=12, tree_edges=tree_edges, energy_upper=UPPER_ENERGY
        )
        print("\n=== 5. Quantized baseline (brot=12 from submission.npz) ===", flush=True)
        for k, v in m_q.items():
            print(f"  {k}: {v}", flush=True)

    print("\n=== 6. Exact eigenspectrum of shifted 2-body tensor H2_s (2926x2926) ===", flush=True)
    t2 = time.time()
    eigs_h2, vecs_h2 = np.linalg.eigh(H2_mat)
    print(f"  eigh(2926x2926) finished in {time.time() - t2:.2f}s", flush=True)
    print(f"  ||H2_s||_F = {np.linalg.norm(eigs_h2):.6f}, min={eigs_h2.min():.6f}, max={eigs_h2.max():.6f}", flush=True)
    neg_mask = eigs_h2 < 0
    neg_fro = float(np.linalg.norm(eigs_h2[neg_mask]))
    print(f"  # neg eigs (<0): {int(np.sum(neg_mask))}, (< -1e-6): {int(np.sum(eigs_h2 < -1e-6))}, neg_fro = {neg_fro:.6f} Ha", flush=True)
    pos_eigs = eigs_h2[eigs_h2 > 0][::-1]
    cum_tail = np.sqrt(np.cumsum(pos_eigs[::-1]**2)[::-1] + neg_fro**2)
    for k in [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 1000, 1200, 1500, 2000]:
        if k < len(pos_eigs):
            print(f"    Top {k:4d} eigenmodes: tail Fro err = {cum_tail[k]:.6f} Ha (eig[{k}]={pos_eigs[k]:.6e})", flush=True)

    pos_idx = np.where(eigs_h2 > 1e-8)[0][::-1]
    np.savez(
        OUT_DIR / "femoco_h2s_eigs.npz",
        eigs=eigs_h2[pos_idx],
        vecs=vecs_h2[:, pos_idx].astype(np.float32),
        all_eigs=eigs_h2,
    )
    print(f"\nSaved {len(pos_idx)} positive eigenmodes to femoco_h2s_eigs.npz (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
