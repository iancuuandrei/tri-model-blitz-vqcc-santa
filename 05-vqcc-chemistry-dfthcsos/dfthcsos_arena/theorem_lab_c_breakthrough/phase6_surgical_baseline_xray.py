"""Phase 6 (<25s total): SURGICAL 4-AXIS COMPRESSION OF GOOGLE'S REAL FeMoCo (65, 60, 60) SOLUTION!
Tests on REAL FeMoCo (femoco_ref_cache.npz):
  Test 3A: Two-body Givens bit-depth decoupling beta_2 in {2, 3, 4, 5, 6, 7, 8} + exact w re-solve!
  Test 3B: Hard k-sparse pruning of U (k in {2, 4, 6, 8, 12, 16, 24, 32, 48}) + exact w re-solve!
  Test 3C: Shared Codebook / Vector Quantization of all 3,900 vectors down to M_dict in {128..1024}!
  Test 3D: Exact (R, B, C) pruning frontier from (65, 60, 60) -> (R_new, B_new, C_new) + exact w re-solve!
  Test 3E: ALSO test DIRECT Pure-DF / Low-Rank-Clustered init from Quartimax-340 for (R, B, C)!
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import sys, time
from pathlib import Path
import numpy as np

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc")
sys.path.insert(0, str(BASE / "data/official/verifiers"))
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors, reconstruct_x
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

CACHE_DIR = BASE / "dfthcsos_arena/island_neon_real_femoco"
SAMPLE_NPZ = BASE / "data/official/sample_submission/dfthcsos/submission.npz"


def encode_givens(U_mat, edges):
    M, N = U_mat.shape
    v = U_mat.copy()
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ang = np.zeros((M, N - 1))
    for idx in range(N - 2, -1, -1):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        vp, vc = v[:, p].copy(), v[:, c].copy()
        ang[:, idx] = np.mod(np.arctan2(vc, vp), 2.0 * np.pi) / np.pi
        v[:, p] = np.hypot(vp, vc)
        v[:, c] = 0.0
    return ang


def re_solve_w_match_X(U_new, X_target_pk, rows, cols, scale_pair, reg=1e-9):
    """For each group r, solve min_{w_r} ||Phi(U_r)^T w_r - X_target_pk[r]^T||_F^2 -> returns w_new, X_new_pk."""
    R, B, N = U_new.shape
    C = X_target_pk.shape[1]
    Un = U_new / np.maximum(np.linalg.norm(U_new, axis=2, keepdims=True), 1e-12)
    w_new = np.zeros((R, B, C), dtype=np.float64)
    X_new_pk = np.zeros_like(X_target_pk)
    I_B = reg * np.eye(B)
    for r in range(R):
        Phi = Un[r][:, rows] * Un[r][:, cols] * scale_pair[None, :]  # (B, 2926)
        wr = np.linalg.solve(Phi @ Phi.T + I_B, Phi @ X_target_pk[r].T)  # (B, C)
        w_new[r] = wr
        X_new_pk[r] = wr.T @ Phi
    return w_new, X_new_pk


def eval_err2_lam2(w, W, X_pk, H2_mat):
    R, C, P = X_pk.shape
    X_2d = X_pk.reshape(R * C, P)
    err2 = float(np.linalg.norm((X_2d.T @ X_2d) - H2_mat))
    w_B = W + np.sum(w, axis=1)
    lam2 = 0.25 * float(np.sum((np.abs(w_B) + np.sum(np.abs(w), axis=1)) ** 2))
    return err2, lam2


def main():
    t0 = time.time()
    cache = np.load(CACHE_DIR / "femoco_ref_cache.npz")
    N = int(cache["orbitals"])
    H2_mat = cache["H2_mat"]
    rows, cols, scale_pair = cache["rows"], cache["cols"], cache["scale_pair"]

    with np.load(SAMPLE_NPZ, allow_pickle=False) as d:
        U_b = np.array(d["U"], dtype=np.float64)
        w_b = np.array(d["W"], dtype=np.float64)
        W_b = np.array(d["H2_I"], dtype=np.float64) - np.sum(w_b, axis=1)
        tree_base = np.array(d["tree_edges"])
    R, B, C = w_b.shape
    U_b /= np.linalg.norm(U_b, axis=2, keepdims=True)
    X_b = reconstruct_x(U_b, w_b)
    X_b = 0.5 * (X_b + np.swapaxes(X_b, -1, -2))
    X_b_pk = X_b[:, :, rows, cols] * scale_pair[None, None, :]  # (65, 60, 2926)
    e2_0, l2_0 = eval_err2_lam2(w_b, W_b, X_b_pk, H2_mat)
    print(f"Baseline unrounded (65,60,60): err2 = {e2_0*1000:.3f} mHa, Lam2 = {l2_0:.2f}", flush=True)

    # =========================================================================
    # TEST 3A: TWO-BODY GIVENS BIT-DEPTH DECOUPLING (beta_2 = 2..10) + w RE-SOLVE!
    # =========================================================================
    print("\n" + "=" * 95, flush=True)
    print("TEST 3A: TWO-BODY BIT-DEPTH DECOUPLING (beta_2 = 2..10) ON GOOGLE'S U_base + EXACT w RE-SOLVE!", flush=True)
    print("=" * 95, flush=True)
    ang_b = encode_givens(U_b.reshape(-1, N), tree_base)  # (3900, 75)
    for b2 in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
        sc = 1 << (b2 - 1)
        wd = np.mod(np.rint(ang_b * sc).astype(np.int64), 1 << b2)
        Uq = reconstruct_u_vectors(wd / sc, tree_base).reshape(R, B, N)
        # Raw (without w re-solve)
        Xq_raw = reconstruct_x(Uq, w_b)
        Xq_raw = 0.5 * (Xq_raw + np.swapaxes(Xq_raw, -1, -2))
        Xq_raw_pk = Xq_raw[:, :, rows, cols] * scale_pair[None, None, :]
        e2_raw, _ = eval_err2_lam2(w_b, W_b, Xq_raw_pk, H2_mat)
        # With exact w re-solve (ridge = 1e-5 to avoid blowing up Lam2!)
        w_re, Xq_re_pk = re_solve_w_match_X(Uq, X_b_pk, rows, cols, scale_pair, reg=1e-5)
        e2_re, l2_re = eval_err2_lam2(w_re, W_b, Xq_re_pk, H2_mat)
        # Stronger ridge 1e-3 for Lam2 control
        w_r3, Xq_r3_pk = re_solve_w_match_X(Uq, X_b_pk, rows, cols, scale_pair, reg=1e-3)
        e2_r3, l2_r3 = eval_err2_lam2(w_r3, W_b, Xq_r3_pk, H2_mat)
        print(f"  beta_2={b2:2d}: raw={e2_raw*1000:7.2f} mHa | w-res(1e-5)={e2_re*1000:6.2f} mHa (L2={l2_re:7.1f}) | w-res(1e-3)={e2_r3*1000:6.2f} mHa (L2={l2_r3:6.1f})", flush=True)

    # =========================================================================
    # TEST 3B: HARD k-SPARSE PRUNING OF GOOGLE'S U_base + EXACT w RE-SOLVE!
    # =========================================================================
    print("\n" + "=" * 95, flush=True)
    print("TEST 3B: HARD k-SPARSE PRUNING OF GOOGLE'S U_base + EXACT w RE-SOLVE!", flush=True)
    print("=" * 95, flush=True)
    U_flat = U_b.reshape(-1, N)
    for k_sp in [4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 56]:
        Ut = U_flat.copy()
        idx_t = np.argpartition(np.abs(Ut), N - k_sp, axis=1)[:, N - k_sp:]
        mk = np.zeros_like(Ut, dtype=bool)
        np.put_along_axis(mk, idx_t, True, axis=1)
        Ut[~mk] = 0.0
        Ut /= np.maximum(np.linalg.norm(Ut, axis=1, keepdims=True), 1e-12)
        U_sp = Ut.reshape(R, B, N)
        w_re, X_re = re_solve_w_match_X(U_sp, X_b_pk, rows, cols, scale_pair, reg=1e-4)
        e2_re, l2_re = eval_err2_lam2(w_re, W_b, X_re, H2_mat)
        print(f"  k={k_sp:2d}-sparse: err2 = {e2_re*1000:7.2f} mHa, Lam2 = {l2_re:7.1f}", flush=True)

    # =========================================================================
    # TEST 3C: SHARED CODEBOOK (VECTOR QUANTIZATION OF U_base TO M_dict VECTORS!)
    # =========================================================================
    print("\n" + "=" * 95, flush=True)
    print("TEST 3C: SHARED CODEBOOK (SPHERICAL K-MEANS OF 3,900 VECTORS TO M_dict VECTORS!)", flush=True)
    print("=" * 95, flush=True)
    # Cluster Phi(u) = u u^T (sign-invariant!) or cluster u directly after canonicalizing sign of max-abs entry!
    U_can = U_flat.copy()
    max_idx = np.argmax(np.abs(U_can), axis=1)
    signs = np.sign(U_can[np.arange(len(U_can)), max_idx])
    signs[signs == 0] = 1.0
    U_can *= signs[:, None]
    # Weight each vector by its total ||w_{r,b,:}||_2 importance in X_b!
    vec_wt = np.linalg.norm(w_b, axis=2).ravel()  # (3900,)
    from sklearn.cluster import MiniBatchKMeans
    for M_d in [128, 256, 384, 512, 768, 1024]:
        km = MiniBatchKMeans(n_clusters=M_d, random_state=42, batch_size=512, n_init=3, max_iter=50)
        labels = km.fit_predict(U_can, sample_weight=vec_wt + 1e-6)
        centers = km.cluster_centers_
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
        U_vq = centers[labels].reshape(R, B, N)
        w_re, X_re = re_solve_w_match_X(U_vq, X_b_pk, rows, cols, scale_pair, reg=1e-4)
        e2_re, l2_re = eval_err2_lam2(w_re, W_b, X_re, H2_mat)
        print(f"  Codebook M_dict={M_d:4d} (n_cb={(M_d-1).bit_length():2d}b): err2 = {e2_re*1000:7.2f} mHa, Lam2 = {l2_re:7.1f}", flush=True)

    # =========================================================================
    # TEST 3D: EXACT (R, B, C) PRUNING FRONTIER OF GOOGLE'S (65, 60, 60)!!
    # =========================================================================
    print("\n" + "=" * 95, flush=True)
    print("TEST 3D: EXACT (R, B, C) PRUNING FRONTIER OF GOOGLE'S (65, 60, 60) (ZERO RETRAINING!)", flush=True)
    print("=" * 95, flush=True)
    # 1. Exact SVD truncation of C per group (0 change to U_b!):
    # Wait: in group r, X_b_pk[r] has shape (60, 2926). SVD = U_s S_s Vt_s -> keep top C_new!
    # Since X_b_pk[r] = w_b[r]^T @ Phi_r, rotating copies by U_s[:, :C_new] gives w_trunc[r] = w_b[r] @ U_s[:, :C_new] EXACTLY!
    U_svds = []
    S_svds = []
    X_svds = []
    for r in range(R):
        us, ss, vts = np.linalg.svd(X_b_pk[r], full_matrices=False)
        U_svds.append(us)
        S_svds.append(ss)
        X_svds.append(ss[:, None] * vts)  # (60, 2926)

    print("  --- Pruning C (keeping R=65, B=60) via exact per-group SVD ---", flush=True)
    for C_new in [60, 40, 32, 24, 20, 16, 12, 10, 8, 6]:
        X_c = np.array([X_svds[r][:C_new] for r in range(R)])  # (65, C_new, 2926)
        w_c = np.array([w_b[r] @ U_svds[r][:, :C_new] for r in range(R)])
        W_c = np.array([W_b[r] @ U_svds[r][:, :C_new] for r in range(R)])
        e2_c, l2_c = eval_err2_lam2(w_c, W_c, X_c, H2_mat)
        print(f"    (65, 60, C={C_new:2d}) RC={65*C_new:4d} RBC={65*60*C_new:6d}: err2 = {e2_c*1000:6.2f} mHa, Lam2 = {l2_c:6.1f}", flush=True)

    # 2. Prune B per group (drop smallest ||w[r, b, :]||_2 vectors, re-solve w!)
    print("  --- Pruning B (keeping R=65, C=60) by dropping weakest vectors + w re-solve ---", flush=True)
    for B_new in [56, 52, 48, 44, 40, 36, 32, 24]:
        U_pr = np.zeros((R, B_new, N))
        for r in range(R):
            imp = np.linalg.norm(w_b[r], axis=1)  # (60,)
            keep = np.argsort(imp)[::-1][:B_new]
            U_pr[r] = U_b[r, keep]
        w_re, X_re = re_solve_w_match_X(U_pr, X_b_pk, rows, cols, scale_pair, reg=1e-5)
        e2_re, l2_re = eval_err2_lam2(w_re, W_b, X_re, H2_mat)
        print(f"    (65, B={B_new:2d}, 60) A={N+65*B_new:4d}: err2 = {e2_re*1000:6.2f} mHa, Lam2 = {l2_re:6.1f}", flush=True)

    # 3. Prune R (drop weakest groups by ||X_b_pk[r]||_F^2!)
    print("  --- Pruning R (keeping B=60, C=60) by dropping weakest groups ---", flush=True)
    r_energy = np.array([np.sum(X_b_pk[r] ** 2) for r in range(R)])
    r_order = np.argsort(r_energy)[::-1]
    print(f"    Smallest 15 group ||X_r||_F^2: {np.sort(r_energy)[:15].round(4).tolist()}", flush=True)
    for R_new in [60, 55, 50, 45, 40, 35, 30]:
        sel_r = r_order[:R_new]
        e2_r, l2_r = eval_err2_lam2(w_b[sel_r], W_b[sel_r], X_b_pk[sel_r], H2_mat)
        print(f"    (R={R_new:2d}, 60, 60) A={N+R_new*60:4d}: err2 = {e2_r*1000:6.2f} mHa, Lam2 = {l2_r:6.1f}", flush=True)

    # 4. GLOBAL COMPRESSION OF GOOGLE'S X_b_pk: Can we MERGE groups of Google's baseline?
    # Note: X_b_pk has 65*60 = 3900 matrices whose Gram X^T X matches H2_mat to 18.6 mHa!
    # What is the TOTAL numerical rank of X_b_pk (3900 x 2926)?!
    sv_all = np.linalg.svd(X_b_pk.reshape(-1, len(rows)), compute_uv=False)
    print(f"\n  Google's X_b_pk (3900x2926) global rank: >1e-1:{int(np.sum(sv_all>1e-1))}, >1e-2:{int(np.sum(sv_all>1e-2))}, >1e-3:{int(np.sum(sv_all>1e-3))}", flush=True)
    print(f"Phase 6 total: {time.time()-t0:.2f}s", flush=True)

if __name__ == "__main__":
    main()
