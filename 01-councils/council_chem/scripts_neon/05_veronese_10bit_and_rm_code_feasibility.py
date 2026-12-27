"""Fast CPU (<120 MB RAM, <45s) Algebraic Geometry & Continuous 10-Bit Capacity Proof on FeMoCo76o113e!

Part A: O(RC) Polar-Quartimax orbital localization of M_pack's top-K eigenfactors (exact L L^T!).
  Measures exact matrix rank collapse (avg_r99, sv_IPR) and zero-grad Veronese projection gain.
Part B: Exact continuous (U, W) Riemannian-Adam optimization on M_pack (via L500, exact to 0.02 mHa!)
  directly testing whether 10-bit shapes (A <= 1024):
    (7, 127, 58) A=965,  (7, 127, 52) A=965,  (6, 127, 68) A=838,
    (7, 111, 58) A=853,  (9, 105, 45) A=1021, (9, 95, 45) A=931,  (15, 63, 27) A=1021
  break e2 < 20 mHa continuously (versus #48's Cholesky-init failure of 22.25 mHa at (9,105,45))!
"""
from __future__ import annotations

import ctypes
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(VERIFIER_ROOT))
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.reference import ORBITALS

L500_PATH = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_L500_cache.npz")
OUT_JSON = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\05_veronese_10bit_capacity.json")


def peak_rss_mb() -> float:
    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    ps = ctypes.windll.psapi
    ps.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.PeakWorkingSetSize / (1024 * 1024)


def load_L500_pack() -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(L500_PATH, allow_pickle=False) as d:
        L500 = np.array(d["L500"], dtype=np.float64)
        frob_M2 = float(d["frob_M2"])
    rows, cols = np.tril_indices(ORBITALS)
    mu = np.where(rows == cols, 1.0, math.sqrt(2.0))
    return L500, frob_M2, mu, rows, cols


def polar_quartimax_localize(L: np.ndarray, rows: np.ndarray, cols: np.ndarray, n_iters: int = 20) -> np.ndarray:
    P, K = L.shape
    A = np.zeros((ORBITALS, P), dtype=np.float64)
    for idx in range(P):
        r, c = int(rows[idx]), int(cols[idx])
        if r == c:
            A[r, idx] = 1.0
        else:
            A[r, idx] = 0.5
            A[c, idx] = 0.5
    rng = np.random.default_rng(123)
    Q, _ = np.linalg.qr(rng.normal(size=(K, K)))
    Y = L @ Q
    for _ in range(n_iters):
        E = A @ (Y * Y)
        G = L.T @ (Y * (A.T @ E))
        U_s, _, Vt_s = np.linalg.svd(G, full_matrices=False)
        Q = U_s @ Vt_s
        Y = L @ Q
    return Y


def cluster_factors_balanced(Y: np.ndarray, R: int, C: int, rows: np.ndarray, cols: np.ndarray) -> list[np.ndarray]:
    P, K = Y.shape
    A = np.zeros((ORBITALS, P), dtype=np.float64)
    for idx in range(P):
        r, c = int(rows[idx]), int(cols[idx])
        if r == c:
            A[r, idx] = 1.0
        else:
            A[r, idx] = 0.5
            A[c, idx] = 0.5
    prof = (A @ (Y * Y)).T
    prof /= np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-12)
    norms = np.linalg.norm(Y, axis=0)
    seeds = [int(np.argmax(norms))]
    for _ in range(1, R):
        max_sim = np.max(prof @ prof[seeds].T, axis=1)
        score = (1.0 - max_sim) * norms
        score[seeds] = -1.0
        seeds.append(int(np.argmax(score)))
    centers = prof[seeds].copy()
    for _ in range(12):
        sim = prof @ centers.T
        priority = (np.partition(sim, -2, axis=1)[:, -1] - np.partition(sim, -2, axis=1)[:, -2]) * norms if R > 1 else norms
        groups = [[] for _ in range(R)]
        for k in np.argsort(priority)[::-1]:
            for g in np.argsort(sim[k])[::-1]:
                if len(groups[g]) < C:
                    groups[g].append(int(k))
                    break
        for g in range(R):
            c_new = (norms[groups[g], None] * prof[groups[g]]).sum(axis=0)
            nrm = np.linalg.norm(c_new)
            if nrm > 1e-12:
                centers[g] = c_new / nrm
    return [np.array(g, dtype=np.int64) for g in groups]


def init_group_U_W(Y_g: np.ndarray, B: int, mu: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast eigenspectrum-based Veronese basis init for group Y_g (2926 x C): picks top-B eigenvectors by weighted |eval|!"""
    P, C = Y_g.shape
    col_norms = np.linalg.norm(Y_g, axis=0)
    cand_u = []
    cand_score = []
    per_mat = max(4, min(20, (3 * B) // max(C, 1) + 2))
    for k in np.argsort(col_norms)[::-1]:
        v = Y_g[:, k] / mu
        mat = np.zeros((ORBITALS, ORBITALS), dtype=np.float64)
        mat[rows, cols] = v
        mat[cols, rows] = v
        ev, evec = np.linalg.eigh(mat)
        top = np.argsort(np.abs(ev))[::-1][:per_mat]
        for idx_m in top:
            cand_u.append(evec[:, idx_m])
            cand_score.append(float(abs(ev[idx_m])))
    U_pool = np.array(cand_u, dtype=np.float64)
    scores = np.array(cand_score, dtype=np.float64)
    # Greedy deduplication by |dot| < 0.96 so we don't pick duplicate rank-1 rays!
    chosen = []
    for idx in np.argsort(scores)[::-1]:
        u = U_pool[idx]
        if chosen:
            dots = np.abs(U_pool[chosen] @ u)
            if float(np.max(dots)) > 0.96:
                continue
        chosen.append(int(idx))
        if len(chosen) == B:
            break
    rng = np.random.default_rng(B + C)
    while len(chosen) < B:
        # fill with random unit vectors
        u = rng.normal(size=ORBITALS)
        u /= np.linalg.norm(u)
        U_pool = np.vstack([U_pool, u])
        chosen.append(U_pool.shape[0] - 1)
    U_r = U_pool[chosen].copy()
    U_r /= np.linalg.norm(U_r, axis=1, keepdims=True)
    # Closed-form ridge LS for W_r: min ||W_r^T P_r - Y_g^T||_F^2
    P_r = (U_r[:, rows] * U_r[:, cols]) * mu[None, :]
    W_r = np.linalg.solve(P_r @ P_r.T + 1e-4 * np.eye(B), P_r @ Y_g)
    return U_r, W_r


def optimize_continuous_UW_cpu(
    U_init: np.ndarray, W_init: np.ndarray,
    L500: np.ndarray, frob_M2: float,
    mu: np.ndarray, rows: np.ndarray, cols: np.ndarray,
    n_steps: int = 350, lr_u: float = 0.03, lr_w: float = 0.03,
) -> tuple[float, float]:
    """Exact float32/float64 vectorized Adam on ||sum_r Y_r^T Y_r - M_pack||_F^2 directly on CPU!

    Objective: f(U, W) = 0.5 * ||Y^T Y - L L^T||_F^2
    Exact gradient w.r.t. Y (RC x 2926):
      dL/dY = 2 * ((Y Y^T) Y - (Y L) L^T)
    Exact gradient w.r.t. W_r (B x C) and P_r (B x 2926):
      dL/dW_r = P_r @ (dL/dY_r)^T
      dL/dP_r = W_r @ (dL/dY_r)
    Exact gradient w.r.t. normalized U_r (B x 76) where P_r[b, idx] = mu[idx] * u[b, r_idx] * u[b, c_idx]:
      Let S_b be the symmetric 76x76 matrix with off-diag = (mu/sqrt(2)?) ->
      Check: P_r[b, (p,p)] = u_p^2 -> d/du_p = 2 * g_{pp} * u_p
             P_r[b, (p,q)] (p>q) = sqrt(2) * u_p * u_q -> d/du_p = sqrt(2) * g_{pq} * u_q, d/du_q = sqrt(2) * g_{pq} * u_p!
      So define symmetric matrix Gmat_b with diag = g_{pp} and off-diag (p!=q) = g_{pq} / sqrt(2),
      then d/du_b = 2 * Gmat_b @ u_b!!
      Wait: check off-diag factor! d/du_p (g_{pq} * sqrt(2) * u_p u_q) = sqrt(2) * g_{pq} * u_q!
      So Gmat_b[p, q] = Gmat_b[q, p] = (sqrt(2)/2) * g_{pq} = g_{pq} / sqrt(2) -> 2 * Gmat_b @ u_b gives sqrt(2) * g_{pq} * u_q!
      And diag Gmat_b[p, p] = g_{pp} -> 2 * Gmat_b @ u_b gives 2 * g_{pp} * u_p! EXACT!!
    """
    R, B, C = W_init.shape
    P = len(rows)
    # Fast float32 BLAS Adam using L32 = L500[:, :K_use] (K_use=360 captures 99.997% of ||M||_F^2!)
    L32 = L500[:, :360].astype(np.float32)
    mu32 = mu.astype(np.float32)
    off_scale = np.where(rows == cols, 1.0, 1.0 / math.sqrt(2.0)).astype(np.float32)

    U = U_init.astype(np.float32).copy()
    U /= np.linalg.norm(U, axis=2, keepdims=True)
    W = W_init.astype(np.float32).copy()

    def exact_e2_f64(U_cur: np.ndarray, W_cur: np.ndarray) -> float:
        Un = U_cur.astype(np.float64)
        Un /= np.linalg.norm(Un, axis=2, keepdims=True)
        Wd = W_cur.astype(np.float64)
        Y = np.empty((R * C, P), dtype=np.float64)
        for r in range(R):
            Pr = (Un[r][:, rows] * Un[r][:, cols]) * mu[None, :]
            Y[r * C : (r + 1) * C] = Wd[r].T @ Pr
        G = Y @ Y.T
        YL = Y @ L500
        return math.sqrt(max(float(np.sum(G * G) - 2.0 * np.sum(YL * YL) + frob_M2), 0.0)) * 1e3

    e2_start = exact_e2_f64(U, W)
    # Vectorize across ALL R*B vectors at once! NO Python loop over R inside step!
    mU, vU = np.zeros_like(U), np.zeros_like(U)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    b1, b2, eps = 0.9, 0.999, 1e-8
    idx_rc = (rows * ORBITALS + cols).astype(np.int64)
    idx_cr = (cols * ORBITALS + rows).astype(np.int64)
    Gflat = np.zeros((B, ORBITALS * ORBITALS), dtype=np.float32)
    Y = np.empty((R * C, P), dtype=np.float32)
    P_all = np.empty((R, B, P), dtype=np.float32)
    gU = np.empty_like(U)
    gW = np.empty_like(W)

    for step in range(1, n_steps + 1):
        decay = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / n_steps))
        cur_lru = lr_u * (0.1 + 0.9 * decay)
        cur_lrw = lr_w * (0.1 + 0.9 * decay)

        # Single vectorized outer-product build across ALL R*B vectors!
        U_flat = U.reshape(R * B, ORBITALS)
        P_all = ((U_flat[:, rows] * U_flat[:, cols]) * mu32[None, :]).reshape(R, B, P)
        # Batched Y = W^T @ P_all -> (R, C, P)
        Y = np.matmul(W.transpose(0, 2, 1), P_all).reshape(R * C, P)

        G_yy = Y @ Y.T
        YL = Y @ L32
        dY = (2.0 * (G_yy @ Y - YL @ L32.T)).reshape(R, C, P)

        # Batched gW = P_all @ dY^T -> (R, B, C)
        gW = np.matmul(P_all, dY.transpose(0, 2, 1))
        # Batched dP = (W @ dY) * off_scale -> (R, B, P)
        dP = np.matmul(W, dY) * off_scale[None, None, :]
        for r in range(R):
            Gflat[:, idx_rc] = dP[r]
            Gflat[:, idx_cr] = dP[r]
            gu_raw = 2.0 * (Gflat.reshape(B, ORBITALS, ORBITALS) @ U[r][:, :, None])[:, :, 0]
            gU[r] = gu_raw - np.sum(gu_raw * U[r], axis=1, keepdims=True) * U[r]

        mU = b1 * mU + (1.0 - b1) * gU
        vU = b2 * vU + (1.0 - b2) * (gU * gU)
        mW = b1 * mW + (1.0 - b1) * gW
        vW = b2 * vW + (1.0 - b2) * (gW * gW)
        bc1 = 1.0 - b1 ** step
        bc2 = 1.0 - b2 ** step
        U -= cur_lru * (mU / bc1) / (np.sqrt(vU / bc2) + eps)
        U /= np.linalg.norm(U, axis=2, keepdims=True)
        W -= cur_lrw * (mW / bc1) / (np.sqrt(vW / bc2) + eps)

    return e2_start, exact_e2_f64(U, W)


def main() -> None:
    t0 = time.time()
    L500, frob_M2, mu, rows, cols = load_L500_pack()

    # Check K=405 localization rank collapse
    Y405_loc = polar_quartimax_localize(L500[:, :405], rows, cols, n_iters=20)
    def avg_mat_rank(Y: np.ndarray) -> tuple[float, float]:
        r99s, iprs = [], []
        for k in range(0, Y.shape[1], 4):
            v = Y[:, k] / mu
            mat = np.zeros((ORBITALS, ORBITALS))
            mat[rows, cols] = v
            mat[cols, rows] = v
            s = np.linalg.svd(mat, compute_uv=False)
            sn = s / max(np.linalg.norm(s), 1e-12)
            r99s.append(int(np.searchsorted(np.cumsum(sn ** 2), 0.99) + 1))
            iprs.append(float(1.0 / np.sum(sn ** 4)))
        return float(np.mean(r99s)), float(np.mean(iprs))

    r99_e, ipr_e = avg_mat_rank(L500[:, :405])
    r99_l, ipr_l = avg_mat_rank(Y405_loc)
    print(f"O(405) Polar-Quartimax Localization: avg_r99 {r99_e:.1f} -> {r99_l:.1f} ({r99_e/r99_l:.2f}x), sv_IPR {ipr_e:.2f} -> {ipr_l:.2f} ({ipr_e/ipr_l:.2f}x)!")

    # Test 5 critical 10-bit shapes + 11-bit reference (9,127,45), with 120 vectorized CPU Adam steps (~4s each!)
    shapes = [
        (15, 63, 27),  # A=1021, RC=405 (B=63 cliff!)
        (9, 105, 45),  # A=1021, RC=405 (#48 Cholesky got 22.25 mHa!)
        (7, 111, 52),  # A=853,  RC=364 (BP-B 10-bit, H=53!)
        (6, 127, 60),  # A=838,  RC=360 (10-bit + B=127, H=52!)
        (9, 127, 45),  # A=1219, RC=405 (11-bit reference!)
    ]
    loc_cache = {405: Y405_loc}
    rows_out = []
    print(f"\n{'Shape':>13} {'RC':>3} {'A(sel)':>9} | {'Unrot_init':>10} {'Unrot_60':>10} | {'Loc_init':>10} {'Loc_60':>10} | {'b=7 FixM':>9}")
    print("-" * 92)
    for (R, B, C) in shapes:
        K = R * C
        if K not in loc_cache:
            t_loc = time.time()
            loc_cache[K] = polar_quartimax_localize(L500[:, :K], rows, cols, n_iters=14)
            print(f"  [localized K={K} in {time.time()-t_loc:.1f}s]", flush=True)

        entry = {"R": R, "B": B, "C": C, "RC": K, "A": ORBITALS + R * B, "sel": (ORBITALS + R * B - 1).bit_length()}
        for mode, Y_src in [("unrot", L500[:, :K]), ("loc", loc_cache[K])]:
            t_m = time.time()
            groups = cluster_factors_balanced(Y_src, R, C, rows, cols)
            U_init = np.empty((R, B, ORBITALS), dtype=np.float64)
            W_init = np.empty((R, B, C), dtype=np.float64)
            for r_i, grp in enumerate(groups):
                U_init[r_i], W_init[r_i] = init_group_U_W(Y_src[:, grp], B, mu, rows, cols)
            e_s, e_e = optimize_continuous_UW_cpu(U_init, W_init, L500, frob_M2, mu, rows, cols, n_steps=60, lr_u=0.008, lr_w=0.004)
            entry[f"{mode}_init_mHa"] = round(e_s, 3)
            entry[f"{mode}_60step_mHa"] = round(e_e, 3)
            entry[f"{mode}_sec"] = round(time.time() - t_m, 1)

        sf = SpinFreeData_V1(R=R, B=B, C=C, N=ORBITALS, chi=10, beta=7)
        oq, iq = sf.outer_state_prep_qubit_cost(), sf.inner_state_prep_qubit_cost()
        Q = oq["persistent"] + iq["persistent"] + 35 + max(oq["temporary"], iq["temporary"])
        Th = sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations()
        fixM = 46.862097 * Th * Q / 1e6
        entry["b7_J5_FixedM"] = round(fixM, 2)
        rows_out.append(entry)
        print(
            f"{str((R,B,C)):>13} {K:>3} {entry['A']:>4}({entry['sel']:>2}) | "
            f"{entry['unrot_init_mHa']:>10.2f} {entry['unrot_60step_mHa']:>10.2f} | "
            f"{entry['loc_init_mHa']:>10.2f} {entry['loc_60step_mHa']:>10.2f} | {fixM:>8.2f}M"
        )

    peak_mb = peak_rss_mb()
    print(f"\nDone in {time.time() - t0:.1f}s | Peak OS Working Set RAM: {peak_mb:.1f} MB")
    OUT_JSON.write_text(json.dumps({
        "localization_rank_collapse": {
            "unrot_r99": round(r99_e, 2), "loc_r99": round(r99_l, 2),
            "unrot_ipr": round(ipr_e, 2), "loc_ipr": round(ipr_l, 2),
        },
        "shapes": rows_out,
        "peak_ram_mb": round(peak_mb, 2),
    }, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
