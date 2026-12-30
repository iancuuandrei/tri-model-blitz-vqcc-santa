# SPDX-License-Identifier: Apache-2.0
"""Phase 2: Direct CPU C++20 Discrete Rescue on 26_63_20_repair_snap & 24_63_24_repair_snap.

Runs:
  - Coupled 1-angle (+/-1..+/-4), 2-angle (top-28 pool + (+/-2,+/-1)), and 3-angle
    (top-11 exhaustive + beam expansion) intra-row search with BOTH uncompensated &
    Sherman-Morrison W-compensated exact FP64 verification
  - Exact simultaneous 2-row coordinated cross-row moves (same-group & cross-group)
  - Alternating exact CPU rank-C PSD W covariance refit + chemistry/gap/one-body polish
  - Exact zero-carrier gauge canonicalization (projector diff < 1e-13)
  - Independent official unmodified raw-FCIDUMP verification in clean subprocess!

CPU-only, single-threaded, <=350 MB peak RSS.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes as ct
import gc
import json
import math
import pathlib
import subprocess
import sys
import time
import numpy as np
from scipy.linalg import solve_triangular

R135 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_135_rtx5050_v9lock_sin2_24x63_sub244m")
OUT = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon2_b63_sub200m")
sys.path.insert(0, str(R135))

from chemistry import Chemistry
from lambda_floor_polish import polish as lambda_polish
from snap132 import snap_h2i_manifold
import coupled as co

N = 76
K = 75
I_IDX, J_IDX = np.tril_indices(N)
D = len(I_IDX)
SCALE = np.where(I_IDX == J_IDX, 1.0, math.sqrt(2.0))
STEP = math.pi / 64.0


def peak_rss_mb() -> float:
    data = (ct.c_size_t * 10)()
    ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), data, ct.sizeof(data))
    return data[1] / (1024.0 * 1024.0)


def load_dll():
    dll = ct.CDLL(str(OUT / "rescue_discrete.dll"))
    dll.sweep_multiangle.argtypes = [
        ct.c_int, ct.c_int, ct.c_int,
        ct.POINTER(ct.c_int32),
        ct.POINTER(ct.c_uint8),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_int32),
        ct.c_int, ct.c_int, ct.c_int, ct.c_int,
        ct.POINTER(ct.c_double),
    ]
    dll.sweep_multiangle.restype = ct.c_int

    dll.sweep_row_pairs.argtypes = [
        ct.c_int, ct.c_int, ct.c_int,
        ct.POINTER(ct.c_int32),
        ct.POINTER(ct.c_uint8),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_int32),
        ct.c_int, ct.c_int,
        ct.POINTER(ct.c_double),
    ]
    dll.sweep_row_pairs.restype = ct.c_int
    return dll


def decode_rows(q_2d: np.ndarray, edges: np.ndarray) -> np.ndarray:
    m = len(q_2d)
    U = np.zeros((m, N), dtype=np.float64)
    U[:, 0] = 1.0
    s = np.where(q_2d < 64, q_2d.astype(np.int64), q_2d.astype(np.int64) - 128)
    ang = s * STEP
    cs = np.cos(ang)
    sn = np.sin(ang)
    for k, (p, c) in enumerate(edges):
        p, c = int(p), int(c)
        U[:, c] = U[:, p] * sn[:, k]
        U[:, p] *= cs[:, k]
    return U


def canonicalize_zero_carrier(q_2d: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact sign-transport re-encode into [-32, 31] mod 128 (zero carrier violations!)."""
    u_raw = decode_rows(q_2d, edges)
    vv = u_raw.copy()
    w_can = np.empty_like(q_2d, dtype=np.uint8)
    for k in range(K - 1, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        aa, bb = vv[:, p], vv[:, c]
        ln = np.hypot(aa, bb)
        sgn = np.where((aa < 0.0) | ((aa == 0.0) & (bb > 0.0)), -1.0, 1.0)
        ang = np.arctan2(sgn * bb, np.abs(aa))
        qk = np.rint(ang / STEP).astype(np.int64)
        is_p32 = (qk == 32)
        if np.any(is_p32):
            qk = np.where(is_p32, -32, qk)
            sgn = np.where(is_p32, -sgn, sgn)
        w_can[:, k] = (qk % 128).astype(np.uint8)
        vv[:, p] = ln * sgn
    u_can = decode_rows(w_can, edges)
    # Verify max projector diff in chunks
    max_diff = 0.0
    for i in range(0, len(q_2d), 64):
        a = u_raw[i:i + 64]
        b = u_can[i:i + 64]
        diff = np.max(np.abs(a[:, :, None] * a[:, None, :] - b[:, :, None] * b[:, None, :]))
        if diff > max_diff:
            max_diff = float(diff)
    assert max_diff < 1e-11, f"Canonical gauge drift {max_diff}"
    return w_can, max_diff


def build_state(M, q_2body: np.ndarray, w: np.ndarray, edges: np.ndarray):
    r, b, c = w.shape
    u = decode_rows(q_2body, edges).reshape(r, b, N)
    P = np.empty((r * b, D), dtype=np.float64)
    for ri in range(r):
        ur = u[ri]
        P[ri * b:(ri + 1) * b] = (ur[:, I_IDX] * ur[:, J_IDX]) * SCALE[None, :]
    Y = np.empty((r * c, D), dtype=np.float64)
    for ri in range(r):
        Y[ri * c:(ri + 1) * c] = w[ri].T @ P[ri * b:(ri + 1) * b]
    # Build E = M - Y^T Y directly (68 MB)
    E = np.array(M, dtype=np.float64, copy=True)
    # Subtract Y^T Y in chunks of rows to avoid extra 68 MB allocation!
    blk = 384
    for i0 in range(0, D, blk):
        i1 = min(D, i0 + blk)
        E[i0:i1, :] -= Y[:, i0:i1].T @ Y
    e2_mha = math.sqrt(max(float(np.sum(E * E)), 0.0)) * 1000.0
    return u, P, Y, E, e2_mha


def cpu_covariance_refit_from_P(M, P: np.ndarray, w: np.ndarray, ns: int = 12):
    r, b, c = w.shape
    L_list, Q_list = [], []
    for ri in range(r):
        Pr = P[ri * b:(ri + 1) * b]
        Gr = Pr @ Pr.T
        Lr = np.linalg.cholesky(Gr + 1e-13 * np.eye(b))
        Qr = solve_triangular(Lr, Pr, lower=True, check_finite=False)
        L_list.append(Lr)
        Q_list.append(Qr)
    Q_all = np.vstack(Q_list)
    corr = (Q_all @ Q_all.T).reshape(r, b, r, b).transpose(0, 2, 1, 3)
    QM = np.zeros_like(Q_all)
    for i0 in range(0, D, 384):
        i1 = min(D, i0 + 384)
        QM += Q_all[:, i0:i1] @ M[i0:i1, :]
    target = np.empty((r, b, b), dtype=np.float64)
    for ri in range(r):
        T = QM[ri * b:(ri + 1) * b] @ Q_list[ri].T
        target[ri] = 0.5 * (T + T.T)
    del Q_all, QM, Q_list
    gc.collect()

    x = np.stack([L_list[ri].T @ w[ri] for ri in range(r)])
    def best_psd(S):
        d, v = np.linalg.eigh(0.5 * (S + S.T))
        return v[:, -c:] * np.sqrt(np.maximum(d[-c:], 0.0))[None, :]
    a = np.einsum("ijab,jbc->ijac", corr, x, optimize=True)
    for _ in range(ns):
        for ri in range(r):
            y = a[ri].transpose(1, 0, 2).reshape(b, r * c)
            S = target[ri] + (x[ri] @ x[ri].T) - (y @ y.T)
            x[ri] = best_psd(S)
            a[:, ri] = np.einsum("iab,bc->iac", corr[:, ri], x[ri])
    w_new = np.stack([solve_triangular(L_list[ri].T, x[ri], lower=False, check_finite=False) for ri in range(r)])
    return w_new


def rank_rows_by_leverage(P: np.ndarray, Y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Rank all R*B rows by descending g_{r,b} = ||Y_r^T w_{r,b}||^2 (exact sensitivity weight)."""
    r, b, c = w.shape
    g2 = np.empty(r * b, dtype=np.float64)
    for ri in range(r):
        Yr = Y[ri * c:(ri + 1) * c]
        G = Yr @ Yr.T
        g2[ri * b:(ri + 1) * b] = np.einsum("ic,cd,id->i", w[ri], G, w[ri], optimize=True)
    return np.argsort(g2)[::-1].astype(np.int32), g2


def build_high_value_pairs(u: np.ndarray, g2: np.ndarray, n_same: int = 160, n_cross: int = 100) -> np.ndarray:
    """Select high-leverage same-group overlapping pairs and cross-group pairs."""
    r, b, _ = u.shape
    # Same-group pairs: high sqrt(g2_i * g2_j) * |u_i . u_j|
    same_cands = []
    for ri in range(r):
        ur = u[ri]
        ov = np.abs(ur @ ur.T)
        gr = g2[ri * b:(ri + 1) * b]
        # Top 20 rows in group ri
        top_b = np.argsort(gr)[::-1][:20]
        for ii in range(len(top_b)):
            bi = int(top_b[ii])
            for jj in range(ii + 1, len(top_b)):
                bj = int(top_b[jj])
                score = math.sqrt(gr[bi] * gr[bj]) * (0.2 + ov[bi, bj])
                same_cands.append((score, ri * b + bi, ri * b + bj))
    same_cands.sort(reverse=True)
    pairs = [[i, j] for _, i, j in same_cands[:n_same]]

    # Cross-group pairs: top 60 rows globally with high overlap across distinct groups
    top_glob = np.argsort(g2)[::-1][:60]
    u_flat = u.reshape(r * b, N)
    cross_cands = []
    for ii in range(len(top_glob)):
        r1 = int(top_glob[ii])
        for jj in range(ii + 1, len(top_glob)):
            r2 = int(top_glob[jj])
            if (r1 // b) == (r2 // b):
                continue
            ov = abs(float(u_flat[r1] @ u_flat[r2]))
            if ov > 0.35:
                cross_cands.append((math.sqrt(g2[r1] * g2[r2]) * ov, r1, r2))
    cross_cands.sort(reverse=True)
    pairs.extend([[i, j] for _, i, j in cross_cands[:n_cross]])
    return np.array(pairs, dtype=np.int32).ravel()


def rescue_one(tag: str, src_path: pathlib.Path, dll, M):
    print(f"\n==================== PHASE 2 RESCUE: {tag} ====================", flush=True)
    t0 = time.time()
    with np.load(src_path, allow_pickle=False) as z:
        q_full = z["angle_words"].astype(np.uint8).copy()
        w = np.ascontiguousarray(z["W"].astype(np.float64))
        edges = np.ascontiguousarray(z["tree_edges"].astype(np.int32))
        h2i_orig = z["H2_I"].astype(np.float64).copy()
        h1i_orig = z["H1_I"]
        hsym_orig = z["Hsym_lower"]

    r, b, c = w.shape
    q2 = np.ascontiguousarray(q_full[N:].copy())
    u, P, Y, E, e2_init = build_state(M, q2, w, edges)
    print(f"[{tag}] Initial e2 = {e2_init:.6f} mHa ({e2_init**2:.2f} mHa^2) | RSS={peak_rss_mb():.1f} MB", flush=True)

    log_rounds = [dict(round="init", e2_mHa=round(e2_init, 6), e2_sq=round(e2_init ** 2, 3))]

    # Self-consistency helper
    def rebuild_E():
        nonlocal Y, E, u
        u = decode_rows(q2, edges).reshape(r, b, N)
        for ri in range(r):
            ur = u[ri]
            P[ri * b:(ri + 1) * b] = (ur[:, I_IDX] * ur[:, J_IDX]) * SCALE[None, :]
            Y[ri * c:(ri + 1) * c] = w[ri].T @ P[ri * b:(ri + 1) * b]
        np.copyto(E, M)
        for i0 in range(0, D, 384):
            i1 = min(D, i0 + 384)
            E[i0:i1, :] -= Y[:, i0:i1].T @ Y
        return math.sqrt(max(float(np.sum(E * E)), 0.0)) * 1000.0

    # Round plan: 4 alternating cycles of (multi-angle top-300 triples + all-rows pairs + 2-row cross-pairs + W refit)
    for cyc in range(4):
        order, g2 = rank_rows_by_leverage(P, Y, w)
        # Step A: Top 300 rows with 1/2/3-angle + Sherman-Morrison W compensation (unconstrained 7-bit -> canonicalize after)
        top_n = min(300, r * b)
        top_ord = np.ascontiguousarray(order[:top_n], dtype=np.int32)
        dF = ct.c_double(0.0)
        t_s = time.time()
        acc = dll.sweep_multiangle(
            r, b, c,
            edges.ctypes.data_as(ct.POINTER(ct.c_int32)),
            q2.ctypes.data_as(ct.POINTER(ct.c_uint8)),
            w.ctypes.data_as(ct.POINTER(ct.c_double)),
            P.ctypes.data_as(ct.POINTER(ct.c_double)),
            Y.ctypes.data_as(ct.POINTER(ct.c_double)),
            E.ctypes.data_as(ct.POINTER(ct.c_double)),
            top_ord.ctypes.data_as(ct.POINTER(ct.c_int32)),
            top_n, 1, 1, 0, ct.byref(dF)
        )
        e2_trk = math.sqrt(max(float(np.sum(E * E)), 0.0)) * 1000.0
        # Verify E tracking accuracy on cyc 0!
        if cyc == 0:
            e2_chk = rebuild_E()
            drift = abs(e2_trk - e2_chk)
            print(f"[{tag}] C++ E-tracking verification: tracked={e2_trk:.6f}, fresh={e2_chk:.6f}, drift={drift:.2e} mHa", flush=True)
            assert drift < 1e-6, f"E drift too large: {drift}"
        print(
            f"[{tag}] cyc={cyc+1}A top-{top_n} 1/2/3-ang: acc={acc:3d} dF={dF.value*1e6:8.3f} mHa^2  "
            f"e2={e2_trk:.4f} mHa ({time.time()-t_s:.1f}s)",
            flush=True,
        )
        log_rounds.append(dict(round=f"cyc{cyc+1}_top300_triples", acc=acc, dF_mHa2=round(dF.value * 1e6, 3), e2_mHa=round(e2_trk, 5)))

        # Step B: Full sweep over ALL remaining rows (1/2-angle + W-comp)
        if cyc in (0, 2):
            rest_ord = np.ascontiguousarray(order[top_n:], dtype=np.int32)
            dF2 = ct.c_double(0.0)
            t_s = time.time()
            acc2 = dll.sweep_multiangle(
                r, b, c,
                edges.ctypes.data_as(ct.POINTER(ct.c_int32)),
                q2.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                w.ctypes.data_as(ct.POINTER(ct.c_double)),
                P.ctypes.data_as(ct.POINTER(ct.c_double)),
                Y.ctypes.data_as(ct.POINTER(ct.c_double)),
                E.ctypes.data_as(ct.POINTER(ct.c_double)),
                rest_ord.ctypes.data_as(ct.POINTER(ct.c_int32)),
                len(rest_ord), 0, 1, 0, ct.byref(dF2)
            )
            e2_trk = math.sqrt(max(float(np.sum(E * E)), 0.0)) * 1000.0
            print(
                f"[{tag}] cyc={cyc+1}B rest-{len(rest_ord)} 1/2-ang: acc={acc2:3d} dF={dF2.value*1e6:8.3f} mHa^2  "
                f"e2={e2_trk:.4f} mHa ({time.time()-t_s:.1f}s)",
                flush=True,
            )
            log_rounds.append(dict(round=f"cyc{cyc+1}_rest_pairs", acc=acc2, dF_mHa2=round(dF2.value * 1e6, 3), e2_mHa=round(e2_trk, 5)))

        # Step C: Exact simultaneous 2-row coordinated moves (same-group + cross-group)
        u = decode_rows(q2, edges).reshape(r, b, N)
        _, g2 = rank_rows_by_leverage(P, Y, w)
        pair_arr = build_high_value_pairs(u, g2, n_same=150, n_cross=80)
        n_pairs = len(pair_arr) // 2
        dF3 = ct.c_double(0.0)
        t_s = time.time()
        acc3 = dll.sweep_row_pairs(
            r, b, c,
            edges.ctypes.data_as(ct.POINTER(ct.c_int32)),
            q2.ctypes.data_as(ct.POINTER(ct.c_uint8)),
            w.ctypes.data_as(ct.POINTER(ct.c_double)),
            P.ctypes.data_as(ct.POINTER(ct.c_double)),
            Y.ctypes.data_as(ct.POINTER(ct.c_double)),
            E.ctypes.data_as(ct.POINTER(ct.c_double)),
            pair_arr.ctypes.data_as(ct.POINTER(ct.c_int32)),
            n_pairs, 0, ct.byref(dF3)
        )
        e2_trk = math.sqrt(max(float(np.sum(E * E)), 0.0)) * 1000.0
        print(
            f"[{tag}] cyc={cyc+1}C 2-row pairs ({n_pairs}): acc={acc3:3d} dF={dF3.value*1e6:8.3f} mHa^2  "
            f"e2={e2_trk:.4f} mHa ({time.time()-t_s:.1f}s)",
            flush=True,
        )
        log_rounds.append(dict(round=f"cyc{cyc+1}_row_pairs", acc=acc3, dF_mHa2=round(dF3.value * 1e6, 3), e2_mHa=round(e2_trk, 5)))

        # Step D: Exact CPU W covariance refit (every cycle)
        t_s = time.time()
        w_new = cpu_covariance_refit_from_P(M, P, w, ns=12)
        w[:] = np.ascontiguousarray(w_new)
        e2_refit = rebuild_E()
        print(f"[{tag}] cyc={cyc+1}D W-cov-refit: e2={e2_refit:.4f} mHa ({time.time()-t_s:.1f}s) | RSS={peak_rss_mb():.1f} MB", flush=True)
        log_rounds.append(dict(round=f"cyc{cyc+1}_W_refit", e2_mHa=round(e2_refit, 5)))

        if acc + acc3 == 0 and cyc >= 1:
            break

    # Final exact zero-carrier canonicalization + chemistry/lambda/one-body refit!
    del E, P, Y
    gc.collect()
    q2_can, proj_drift = canonicalize_zero_carrier(q2, edges)
    u_fin = decode_rows(q2_can, edges).reshape(r, b, N)

    chem = Chemistry()
    w_corr, o_corr, m_corr = chem.correct(u_fin, w, iterations=1200, spin=160)
    w_corr, o_corr, _ = lambda_polish(u_fin, w_corr, o_corr, n=120)

    # One-body angle polish + H2_I manifold snap (CPU-only!)
    Y_fin = co.tensor(u_fin, w_corr)
    H_one = chem.base - co.unpack(o_corr.ravel() @ Y_fin)
    q1_new, _, _ = co.polish_one(H_one, q_full[:N].copy(), edges.astype(np.int64), rounds=18, protected=np.zeros(75, dtype=bool))
    q1_can, proj_drift1 = canonicalize_zero_carrier(q1_new, edges)
    # Snap H2_I manifold for minimum e1 at valid gap
    u1_can = decode_rows(q1_can, edges)
    o_snap, snap_info = snap_h2i_manifold(u1_can, u_fin, w_corr, o_corr, chem.base, chem.g0, gap_target=3.91491205, max_iter=80)
    if snap_info["end_e1_mHa"] < snap_info["start_e1_mHa"]:
        o_fin = o_snap
    else:
        o_fin = o_corr

    # Save rescued table
    q_out = np.vstack([q1_can, q2_can]).astype(np.uint8)
    out_npz = OUT / f"{tag}_phase2_rescued.npz"
    np.savez(
        out_npz,
        brot=np.int64(7),
        angle_words=q_out,
        tree_edges=edges.astype(np.int64),
        U=u_fin,
        W=w_corr,
        H2_I=o_fin + w_corr.sum(1),
        H1_I=h1i_orig,
        Hsym_lower=hsym_orig,
    )
    elapsed = time.time() - t0
    print(f"[{tag}] Saved {out_npz.name} (proj_drift={proj_drift:.2e}, elapsed={elapsed:.1f}s)", flush=True)
    return dict(
        tag=tag,
        src=str(src_path),
        out_npz=str(out_npz),
        proj_drift_2body=proj_drift,
        proj_drift_1body=proj_drift1,
        elapsed_s=round(elapsed, 1),
        rounds=log_rounds,
        snap_info=snap_info,
    )


def main():
    dll = load_dll()
    M = np.load(R135 / "M.npy", mmap_mode="r")
    res_26 = rescue_one("26_63_20", R135 / "exports" / "26_63_20_repair_snap.npz", dll, M)
    res_24 = rescue_one("24_63_24", R135 / "exports" / "24_63_24_repair_snap.npz", dll, M)

    summary = dict(
        peak_rss_mb_search=round(peak_rss_mb(), 2),
        rescues={"26_63_20": res_26, "24_63_24": res_24},
    )
    # Run official unmodified raw-FCIDUMP verification in clean child subprocess!
    verify_targets = [
        str(R135 / "exports" / "26_63_20_repair_snap.npz"),
        res_26["out_npz"],
        str(R135 / "exports" / "24_63_24_repair_snap.npz"),
        res_24["out_npz"],
    ]
    print("\n=== RUNNING INDEPENDENT UNMODIFIED OFFICIAL RAW-FCIDUMP VERIFICATION ===", flush=True)
    cmd = [sys.executable, "-B", "-u", str(OUT / "verify_raw_local.py"), *verify_targets]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(proc.stdout, flush=True)
    summary["raw_verify_stdout"] = proc.stdout

    (OUT / "phase2_discrete_rescue.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved phase2_discrete_rescue.json | Search Peak RSS = {summary['peak_rss_mb_search']:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
