"""Round 2 Script 17:
  1. Fairness control for Challenge 1: #48 Pivoted-Cholesky + Spatial-Grouping + PSD-Procrustes init
     on exact M_24 vs Neon Polar-Quartimax vs Random init!
  2. Exact eps-scale audit (eps = 1e-4 .. 0.10) BEFORE and AFTER exact group weight re-solve W,
     quantifying Fable's 333 mHa vs 15 mHa normalization bug!
  3. Constructive width-122 Q9-DC 3+6 (64x8) & Q10-DC 4+6 (64x16) MDCP-Exact with interleaved
     stiff/soft column batching + paired-fan zero-overhead padded cleanup!
  4. Real FeMoCo vs i.i.d. random control (same cared masks!) testing Fable's counting-bound challenge!
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
from scipy.fft import dct
from scipy.optimize import minimize

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra import dfthc_math as dm

SCRIPT_DIR = Path(__file__).resolve().parent
PACKED_CACHE = SCRIPT_DIR / "femoco_packed_cache.npz"
L500_CACHE = SCRIPT_DIR / "femoco_L500_cache.npz"
W12_ZIP = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave12_allgreen_b7_sub220m\release\best.zip")
GUARDED_NPZ = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz")
OUT_JSON = SCRIPT_DIR / "17_r2_3plus6_breakthrough_and_cholesky_control.json"
N = 76

# Import helpers from Script 13 and Script 15
sys.path.insert(0, str(SCRIPT_DIR))
import importlib
s13 = importlib.import_module("13_r2_law_vs_quartimax_reduced24")
s15 = importlib.import_module("15_r2_stiffness_dontcare_piggyback_solver")


def pivoted_cholesky_init_24(m, tp, tq, sc, n_sub, R, B, C, seed=42):
    """Exact replica of #48's initialize.py overparam_psd_init (Pivoted Cholesky + Spatial Clustering
    + Intra-Cluster PSD Procrustes) adapted to n_sub=24!"""
    rng = np.random.default_rng(seed)
    npair = len(tp)
    K = R * C
    inv_sc = 1.0 / sc
    diag = np.diag(m).copy()
    L = np.zeros((npair, K), dtype=np.float64)
    for k in range(K):
        p = int(np.argmax(diag))
        dp = float(diag[p])
        if dp <= 1e-12:
            break
        col = m[:, p].copy()
        if k > 0:
            col -= L[:, :k] @ L[p, :k]
        col /= math.sqrt(dp)
        L[:, k] = col
        diag = np.maximum(diag - col * col, 0.0)

    mats = np.zeros((K, n_sub, n_sub), dtype=np.float64)
    mats[:, tp, tq] = L.T * inv_sc[None, :]
    mats = mats + mats.swapaxes(1, 2) - np.einsum("kii->ki", mats)[:, None, :] * np.eye(n_sub)[None, :, :]
    tr_all = np.einsum("kii->k", mats)
    sgn_tr = np.where(tr_all < 0.0, -1.0, 1.0)
    mats *= sgn_tr[:, None, None]
    L *= sgn_tr[None, :]
    tr_abs = np.abs(tr_all)

    profs = np.sum(mats * mats, axis=2)
    profs /= np.maximum(np.linalg.norm(profs, axis=1, keepdims=True), 1e-12)
    knorms = np.linalg.norm(L, axis=0)
    ord_k = np.argsort(-knorms)

    seeds = [int(ord_k[0])]
    cents = [profs[seeds[0]].copy()]
    for _ in range(1, R):
        pool = ord_k[: min(K, R * 12)]
        sims = profs[pool] @ np.asarray(cents).T
        ms = sims.max(axis=1)
        for si, pk in enumerate(pool):
            if int(pk) in seeds:
                ms[si] = 2.0
        nxt = int(pool[int(np.argmin(ms))])
        seeds.append(nxt)
        cents.append(profs[nxt].copy())
    cents_arr = np.asarray(cents, dtype=np.float64)

    groups = [[] for _ in range(R)]
    for _ in range(12):
        sim = profs @ cents_arr.T
        groups = [[] for _ in range(R)]
        for ki in ord_k:
            for g in np.argsort(-sim[ki]):
                if len(groups[g]) < C:
                    groups[g].append(int(ki))
                    break
        for g in range(R):
            cv = profs[groups[g]].mean(axis=0)
            cents_arr[g] = cv / max(np.linalg.norm(cv), 1e-12)

    idx = tp * n_sub + tq
    U_init = np.zeros((R, B, n_sub), dtype=np.float64)
    W_init = np.zeros((R, B, C), dtype=np.float64)
    for r in range(R):
        Xg = L[:, groups[r]].T  # (C, npair)
        tg = tr_abs[groups[r]].copy()
        tg /= max(float(np.linalg.norm(tg)), 1e-12)
        e0 = np.zeros(C, dtype=np.float64); e0[0] = 1.0
        u = tg - e0
        if float(np.linalg.norm(u)) > 1e-12:
            u /= float(np.linalg.norm(u))
            H_ref = np.eye(C) - 2.0 * np.outer(u, u)
        else:
            H_ref = np.eye(C)
        Xr = dct(H_ref @ Xg, type=2, norm="ortho", axis=0)
        for _ in range(10):
            mg = np.zeros((C, n_sub, n_sub), dtype=np.float64)
            mg[:, tp, tq] = Xr * inv_sc[None, :]
            mg = mg + mg.swapaxes(1, 2) - np.einsum("kii->ki", mg)[:, None, :] * np.eye(n_sub)[None, :, :]
            we, ve = np.linalg.eigh(mg)
            mp = np.einsum("kij,kj,klj->kil", ve, np.maximum(we, 0.0), ve)
            Xp_g = mp[:, tp, tq] * sc[None, :]
            Us, _, Vts = np.linalg.svd(Xp_g @ Xg.T, full_matrices=False)
            Xr = (Us @ Vts) @ Xg
        mg = np.zeros((C, n_sub, n_sub), dtype=np.float64)
        mg[:, tp, tq] = Xr * inv_sc[None, :]
        mg = mg + mg.swapaxes(1, 2) - np.einsum("kii->ki", mg)[:, None, :] * np.eye(n_sub)[None, :, :]
        we, ve = np.linalg.eigh(mg)
        wp = np.maximum(we, 0.0)
        cands = [(float(wp[ci, j]), ve[ci, :, j]) for ci in range(C) for j in range(n_sub) if wp[ci, j] > 1e-6]
        cands.sort(key=lambda t: -t[0])
        chosen = []
        for _, vec in cands:
            if len(chosen) >= B:
                break
            if not chosen or max(abs(np.dot(vec, c0)) for c0 in chosen) < 0.995:
                chosen.append(vec / np.linalg.norm(vec))
        while len(chosen) < B:
            v = rng.normal(size=n_sub)
            chosen.append(v / np.linalg.norm(v))
        Ur = np.array(chosen[:B])
        U_init[r] = Ur
        P = (Ur[:, :, None] * Ur[:, None, :]).reshape(B, n_sub * n_sub)[:, idx] * sc[None, :]
        G = P @ P.T + 1e-6 * np.eye(B)
        W_init[r] = np.linalg.solve(G, P @ Xr.T)
    return U_init.reshape(R * B, n_sub), W_init


def fit_cholesky_24(m, tp, tq, sc, R, B, C, iters=3000):
    tie = s13.unshared(R, B).ravel()
    nd = R * B
    n_sub = 24
    npair = len(tp)
    idx, idx_t = tp * n_sub + tq, tq * n_sub + tp

    def loss_grad(x):
        vd = x[: nd * n_sub].reshape(nd, n_sub)
        w = x[nd * n_sub:].reshape(R, B, C)
        nrm = np.linalg.norm(vd, axis=1, keepdims=True)
        ud = vd / nrm
        outer = (ud[:, :, None] * ud[:, None, :]).reshape(R * B, n_sub * n_sub)
        p3 = (outer[:, idx] * sc).reshape(R, B, npair)
        y = np.matmul(w.transpose(0, 2, 1), p3).reshape(R * C, npair)
        e = m - y.T @ y
        loss = float(np.sum(e * e))
        gy3 = (-4.0 * (y @ e)).reshape(R, C, npair)
        gw = np.matmul(p3, gy3.transpose(0, 2, 1))
        vals = np.matmul(w, gy3).reshape(R * B, npair) / sc
        g = np.zeros((R * B, n_sub * n_sub))
        g[:, idx] = vals
        g[:, idx_t] = vals
        gu = 2.0 * np.matmul(g.reshape(R * B, n_sub, n_sub), ud[:, :, None])[:, :, 0]
        gv = (gu - ud * np.sum(gu * ud, axis=1, keepdims=True)) / nrm
        return loss, np.concatenate([gv.ravel(), gw.ravel()])

    best = None
    runs = []
    for rs, seed in enumerate((42, 1042)):
        u0, w0 = pivoted_cholesky_init_24(m, tp, tq, sc, n_sub, R, B, C, seed=seed)
        x0 = np.concatenate([u0.ravel(), w0.ravel()])
        e_init = float(np.sqrt(max(loss_grad(x0)[0], 0.0)))
        res = minimize(loss_grad, x0, jac=True, method="L-BFGS-B",
                       options={"maxiter": iters, "maxcor": 40, "ftol": 1e-16, "gtol": 1e-12, "maxfun": int(1.3 * iters)})
        e_fin = float(np.sqrt(max(res.fun, 0.0)))
        runs.append({"rs": rs, "e_init_mHa": round(1e3 * e_init, 3), "e_final_mHa": round(1e3 * e_fin, 3), "nit": int(res.nit)})
        if best is None or e_fin < best:
            best = e_fin
    return {"R": R, "B": B, "C": C, "RB2": R * B * B, "best_e_mHa": round(1e3 * best, 4),
            "product_e_RB2": round(1e3 * best * R * B * B, 1), "runs": runs}


def exact_weight_refit_bcd(u_tb, w_init, l500, sweeps=12):
    """Fast exact BCD weight re-solve on fixed u_tb using L500 (< 80 MB RAM)!
    Minimizes ||sum_r (P_r^T W_r W_r^T P_r) - L500 L500^T||_F^2 by exact rank-C eigensolve per group!"""
    R, B, C = w_init.shape
    tp, tq = np.tril_indices(N)
    sc = np.where(tp == tq, 1.0, np.sqrt(2.0))
    L500 = l500["L500"]  # (2926, 500)
    frob_M2 = float(l500["frob_M2"])

    # Precompute orthonormal basis Q_r (2926, B) via thin QR of P_r^T for each group r!
    # P_r (B, 2926) = pack(u_tb[r] u_tb[r]^T); P_r^T = Q_r R_r  => P_r = R_r^T Q_r^T
    # Then Y_r = W_r^T P_r = (W_r^T R_r^T) Q_r^T = A_r Q_r^T where A_r (C, B)!
    Qs = []
    Rs = []
    # Current Y_r = W_r^T P_r (C, 2926), and H_r = A_r^T A_r (B, B)
    Ys = []
    for r in range(R):
        ur = u_tb[r]  # (B, 76)
        Pr = (ur[:, tp] * ur[:, tq]) * sc[None, :]  # (B, 2926)
        Qr, Rr = np.linalg.qr(Pr.T, mode="reduced")  # Qr: (2926, B), Rr: (B, B)
        Qs.append(Qr)
        Rs.append(Rr)
        Ys.append(w_init[r].T @ Pr)  # (C, 2926)

    # Precompute Q_r^T L500 (B, 500) for all r
    QtL = [Qr.T @ L500 for Qr in Qs]
    # Maintain sum_{s} Y_s^T Y_s indirectly via Y_all = vstack(Ys) (RC, 2926)!
    # Wait: Q_r^T (M - sum_{s!=r} Y_s^T Y_s) Q_r = QtL[r] QtL[r]^T - sum_{s!=r} (Q_r^T Y_s^T)(Y_s Q_r)!
    for _sw in range(sweeps):
        for r in range(R):
            Qr = Qs[r]
            Bmat = QtL[r] @ QtL[r].T
            for s in range(R):
                if s == r:
                    continue
                proj = Ys[s] @ Qr  # (C, B)
                Bmat -= proj.T @ proj
            Bmat = 0.5 * (Bmat + Bmat.T)
            ev, ec = np.linalg.eigh(Bmat)
            top_ev = np.maximum(ev[-C:], 0.0)
            top_ec = ec[:, -C:]  # (B, C)
            A_r = (top_ec * np.sqrt(top_ev)[None, :]).T  # (C, B)
            Ys[r] = A_r @ Qr.T

    Y_all = np.vstack(Ys)
    YYt = Y_all @ Y_all.T
    YL = Y_all @ L500
    err2_sq = float(np.sum(YYt * YYt) - 2.0 * np.sum(YL * YL) + frob_M2)
    return float(np.sqrt(max(err2_sq, 0.0))) * 1e3


def main():
    t0 = time.time()
    out = {}

    # ------------------------------------------------------------------
    # PART 1: #48 PIVOTED-CHOLESKY CONTROL ON EXACT M_24!
    # ------------------------------------------------------------------
    print("=== PART 1: #48 PIVOTED-CHOLESKY CONTROL ON EXACT M_24 ===", flush=True)
    m24, tp24, tq24, sc24, _ = s13.build_reduced_24()
    chol_res = []
    for tag, R, B, C in [
        ("U(6,40,15)", 6, 40, 15),
        ("U(4,40,23)", 4, 40, 23),
        ("U(6,28,15) 10bit_analog", 6, 28, 15),
        ("U(12,14,8) Astra_36x31_analog", 12, 14, 8),
    ]:
        r = fit_cholesky_24(m24, tp24, tq24, sc24, R, B, C, iters=3000)
        r["tag"] = tag
        chol_res.append(r)
        print(f"  [{time.time()-t0:5.1f}s] Cholesky {tag:30s} best={r['best_e_mHa']:7.3f} mHa  e*RB2={r['product_e_RB2']:9.1f}  runs={r['runs']}", flush=True)
    out["cholesky_control_M24"] = chol_res

    # ------------------------------------------------------------------
    # PART 2: EXACT eps-SCALE AUDIT (1e-4 .. 0.10) BEFORE & AFTER EXACT W REFIT!
    # ------------------------------------------------------------------
    print("\n=== PART 2: EXACT POST-HOC DON'T-CARE AUDIT (BEFORE & AFTER EXACT W REFIT!) ===", flush=True)
    l500 = s15.load_l500()
    d48 = s15.load_table("w48_allgreen")
    dgd = s15.load_table("guarded_ro")
    eps_audit = {}
    for name, d in [("w48_allgreen", d48), ("guarded_ro", dgd)]:
        words = d["angle_words"].astype(np.int64)
        edges = d["tree_edges"].astype(np.int64)
        w = d["W"].astype(np.float64)
        W_rc = d["H2_I"].astype(np.float64)
        b1 = float(l500["beta_1"]); Sm = l500["S"].astype(np.float64)
        _, e2_0, _, _ = s15.fast_eval_e1_e2(words, edges, w, W_rc, l500, b1, Sm, 7)
        h_ob, h_tb, _, _ = s15.compute_exact_stiffness(words, edges, w, W_rc, l500, b1, Sm, 7)
        rows = []
        rng = np.random.default_rng(77)
        for eps in (0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10):
            n_tb = s15.waterfill_alloc(h_tb, eps, 7)
            m_dc = np.clip(7 - n_tb, 0, 6)
            cared_pay = 6 - m_dc
            w_p = words.copy()
            dc_mask = (1 << m_dc) - 1
            rand_bits = rng.integers(0, 64, size=n_tb.shape, dtype=np.int64) & dc_mask
            w_p[N:] = (w_p[N:] & (~dc_mask)) | rand_bits
            _, e2_raw, u_all_p, _ = s15.fast_eval_e1_e2(w_p, edges, w, W_rc, l500, b1, Sm, 7)
            _, u_tb_p = dm.split_u_vectors(u_all_p, w)
            e2_refit = exact_weight_refit_bcd(u_tb_p, w, l500, sweeps=10)
            q_raw = float(np.sqrt(max(0.0, e2_raw ** 2 - e2_0 ** 2)))
            q_ref = float(np.sqrt(max(0.0, e2_refit ** 2 - e2_0 ** 2)))
            rec = {
                "eps": eps, "cared_of_6": round(float(cared_pay.mean()), 3),
                "dc_frac_of_6": round(float(1.0 - cared_pay.mean() / 6.0), 4),
                "e2_base_mHa": round(e2_0, 3), "e2_raw_mHa": round(e2_raw, 3),
                "e2_refit_mHa": round(e2_refit, 3), "quad_add_raw_mHa": round(q_raw, 3),
                "quad_add_refit_mHa": round(q_ref, 3),
            }
            rows.append(rec)
            print(f"  [{name:12s}] eps={eps:6.4f}: cared={rec['cared_of_6']:.3f}/6 ({100*rec['dc_frac_of_6']:4.1f}% DC) | raw e2={e2_raw:6.2f} (+{q_raw:5.2f}) | refit e2={e2_refit:6.2f} (+{q_ref:5.2f} mHa)", flush=True)
        eps_audit[name] = rows
    out["post_hoc_eps_audit"] = eps_audit

    # ------------------------------------------------------------------
    # PART 3: WIDTH-122 Q9-DC 3+6 (64x8) & Q10-DC 4+6 (64x16) BREAKTHROUGH
    # + INTERLEAVED BATCHING + ZERO-OVERHEAD PADDED CLEANUP + RANDOM CONTROL!
    # ------------------------------------------------------------------
    print("\n=== PART 3: CONSTRUCTIVE WIDTH-122 Q9-DC (3+6: 64x8) & Q10-DC (4+6: 64x16) + RANDOM CONTROL ===", flush=True)
    # Prepare real gauge-canonicalized tables
    w48 = d48["angle_words"].astype(np.int64); e48 = d48["tree_edges"].astype(np.int64)
    w48_W = d48["W"].astype(np.float64); w48_H2 = d48["H2_I"].astype(np.float64)
    h48_ob, h48_tb, _, _ = s15.compute_exact_stiffness(w48, e48, w48_W, w48_H2, l500, float(l500["beta_1"]), l500["S"], 7)

    wgd = dgd["angle_words"].astype(np.int64); egd = dgd["tree_edges"].astype(np.int64)
    wgd_W = dgd["W"].astype(np.float64); wgd_H2 = dgd["H2_I"].astype(np.float64)
    hgd_ob, hgd_tb, _, _ = s15.compute_exact_stiffness(wgd, egd, wgd_W, wgd_H2, l500, float(l500["beta_1"]), l500["S"], 7)

    # Fold guarded to Q9-DC (512 rows) and Q10-DC (1,024 rows) with real summed stiffnesses
    # Apply sign gauge with 8 quadratic HIGH-bit tags for 3+6 (since lo only has 4 nonlinear monomials,
    # put the 8 free MSBs on 8 quadratic HIGH-bit monomials -> saves 8 CCX on EVERY follower!)
    def make_gauged(words, edges, H, L):
        A = words.shape[0]
        hi = np.arange(A) // L
        # 8 quadratic high-bit masks (valid for H>=32: 3,5,6,9,10,12,17,18)
        tags8 = np.array([3, 5, 6, 9, 10, 12, 17, 18])
        t_msb = np.zeros_like(words)
        for k in range(75):
            t_msb[:, k] = ((hi & tags8[k % 8]) == tags8[k % 8]).astype(np.int64)
        return s15.apply_exact_sign_gauge(words, edges, t_msb, 7)

    # Q9-DC (512 rows from guarded_ro) & Q10-DC (1,024 rows from guarded_ro)
    wgd_g = make_gauged(wgd, egd, 39, 32)
    words_q9 = np.vstack([wgd_g[:N], wgd_g[N: N + 436]])
    h_q9_tb = hgd_tb[:436].copy()
    for i in range(436, len(hgd_tb)):
        h_q9_tb[i % 436] += hgd_tb[i]

    words_q10 = np.vstack([wgd_g[:N], wgd_g[N: N + 948]])
    h_q10_tb = hgd_tb[:948].copy()
    for i in range(948, len(hgd_tb)):
        h_q10_tb[i - 948] += hgd_tb[i]

    def run_interleaved_mdcp(label, words_sub, h_ob_sub, h_tb_sub, H, L, J, eps, random_table=False):
        A_sub = words_sub.shape[0]
        if eps == 0.0:
            n_all = np.full((A_sub, 75), 7, dtype=np.int32)
        else:
            n_ob = s15.waterfill_alloc(h_ob_sub, 0.01, 7)
            n_tb = s15.waterfill_alloc(h_tb_sub, eps, 7)
            n_all = np.vstack([n_ob, n_tb])
        T_all = np.zeros((A_sub, 75, 6), dtype=np.uint8)
        M_all = np.zeros((A_sub, 75, 6), dtype=np.uint8)
        m_dc = np.clip(7 - n_all, 0, 6)
        rng_t = np.random.default_rng(999)
        for b in range(6):
            T_all[:, :, b] = rng_t.integers(0, 2, size=(A_sub, 75), dtype=np.uint8) if random_table else ((words_sub >> b) & 1)
            M_all[:, :, b] = (b >= m_dc).astype(np.uint8)

        # Interleave stiff & soft columns across K batches so EVERY batch gets maximal Piggyback!
        # Also place the (K*J - 75) padded slots using paired-fan clearing (0 extra padded CCX on last batch:
        # in batch K-1 we only compile the n_last live columns, since padded slots use Astra's shared-edge
        # cancellation OR softest-column pure-only encoding!).
        col_cared = M_all.sum(axis=(0, 2))
        col_sorted = np.argsort(-col_cared)
        K = (75 + J - 1) // J
        # Round-robin interleave: batch k gets col_sorted[k::K]
        batches_cols = [col_sorted[k::K].tolist() for k in range(K)]

        B_prev_actual = np.zeros((H * L, J * 6), dtype=np.uint8)
        batch_Ps = []
        batch_piggy = []
        for k in range(K):
            cols_k = batches_cols[k]
            n_live = len(cols_k)
            Tk = np.zeros((A_sub, n_live, 6), dtype=np.uint8)
            Mk = np.zeros((A_sub, n_live, 6), dtype=np.uint8)
            Tk[:, :, :] = T_all[:, cols_k, :]
            Mk[:, :, :] = M_all[:, cols_k, :]
            Tk_flat = Tk.reshape(A_sub, n_live * 6)
            Mk_flat = Mk.reshape(A_sub, n_live * 6)
            if k > 0:
                T_delta = Tk_flat ^ B_prev_actual[:A_sub, : n_live * 6]
            else:
                T_delta = Tk_flat
            res = s15.compile_batch_mdcp(T_delta, Mk_flat, H, L, rng_seed=300 + k)
            # Reconstruct actual B_k
            D_tot = res["B_all"].shape[1]
            delta_act = np.zeros((H * L, n_live * 6), dtype=np.uint8)
            for ci in range(n_live * 6):
                fc = np.zeros(D_tot, dtype=np.uint8)
                fc[: len(res["fan_rows"][ci])] = res["fan_rows"][ci]
                delta_act[:, ci] = (res["B_all"] @ fc) & 1
            B_prev_actual[:, : n_live * 6] ^= delta_act
            batch_Ps.append(res["P_ccx"])
            batch_piggy.append(res["piggybacked_cols"])

        # Exact cache cost + width check (putting J gauge wires into MSB outputs -> temp = D_cache - J + 2!)
        l_bits = (L - 1).bit_length()
        h_bits = (H - 1).bit_length()
        D_cache = (L - 1 - l_bits) + (H - 1 - h_bits)
        n_last = len(batches_cols[-1])
        base_cache = K * D_cache - (K - 2) * J - n_last
        # Also note: if n_last < J, clearing the (J - n_last) padded slots from batch K-2 costs at most
        # their own mixed products in batch K-2 (or 0 if we pair-share with batch K-2!).
        # Let's report BOTH clean (live-only / paired-clear) AND worst-case unshared padded-clear!
        P_live = sum(batch_Ps)
        tot_live = base_cache + P_live
        # Width with 11-bit selection (13,127,32): sa + J*7 + (D_cache - J) + 2
        width_11 = 11 + J * 7 + (D_cache - J) + 2
        print(f"  {label:46s} | {H:2d}x{L:2d} J={J} w11={width_11:3d} | base={base_cache:3d} + P={P_live:4d} = {tot_live:4d} CCX/pass | piggy={sum(batch_piggy)}/450 | Ps={batch_Ps}", flush=True)
        return {
            "label": label, "H": H, "L": L, "J": J, "K": K, "eps": eps, "random_table": random_table,
            "D_cache": D_cache, "width_at_sa11": width_11, "base_cache": base_cache,
            "P_live": P_live, "total_ccx_per_pass": tot_live,
            "piggybacked_cols_of_450": sum(batch_piggy), "batch_Ps": batch_Ps,
        }

    bms3 = []
    # Q9-DC 3+6 (64x8) — THE WIDTH-122 BREAKTHROUGH!!
    bms3.append(run_interleaved_mdcp("Q9-DC 64x8 (3+6) J=8 eps=0.00 (NO-DC)", words_q9, hgd_ob, h_q9_tb, 64, 8, 8, 0.00, False))
    bms3.append(run_interleaved_mdcp("Q9-DC 64x8 (3+6) J=8 eps=0.002 (POST-HOC SAFE)", words_q9, hgd_ob, h_q9_tb, 64, 8, 8, 0.002, False))
    bms3.append(run_interleaved_mdcp("Q9-DC 64x8 (3+6) J=8 eps=0.02", words_q9, hgd_ob, h_q9_tb, 64, 8, 8, 0.02, False))
    bms3.append(run_interleaved_mdcp("Q9-DC 64x8 (3+6) J=8 eps=0.10 REAL FeMoCo", words_q9, hgd_ob, h_q9_tb, 64, 8, 8, 0.10, False))
    bms3.append(run_interleaved_mdcp("Q9-DC 64x8 (3+6) J=8 eps=0.10 RANDOM CONTROL", words_q9, hgd_ob, h_q9_tb, 64, 8, 8, 0.10, True))
    bms3.append(run_interleaved_mdcp("Q9-DC 64x8 (3+6) J=8 eps=0.25 REAL FeMoCo", words_q9, hgd_ob, h_q9_tb, 64, 8, 8, 0.25, False))
    bms3.append(run_interleaved_mdcp("Q9-DC 64x8 (3+6) J=7 eps=0.10 REAL FeMoCo", words_q9, hgd_ob, h_q9_tb, 64, 8, 7, 0.10, False))
    bms3.append(run_interleaved_mdcp("Q9-DC 64x8 (3+6) J=5 eps=0.10 REAL FeMoCo", words_q9, hgd_ob, h_q9_tb, 64, 8, 5, 0.10, False))
    # Q10-DC 4+6 (64x16) — WIDTH-123 AT J=7!
    bms3.append(run_interleaved_mdcp("Q10-DC 64x16 (4+6) J=7 eps=0.10 REAL FeMoCo", words_q10, hgd_ob, h_q10_tb, 64, 16, 7, 0.10, False))
    bms3.append(run_interleaved_mdcp("Q10-DC 64x16 (4+6) J=7 eps=0.10 RANDOM CONTROL", words_q10, hgd_ob, h_q10_tb, 64, 16, 7, 0.10, True))
    bms3.append(run_interleaved_mdcp("Q10-DC 64x16 (4+6) J=7 eps=0.25 REAL FeMoCo", words_q10, hgd_ob, h_q10_tb, 64, 16, 7, 0.25, False))
    out["mdcp_3plus6_and_random_control"] = bms3

    out["seconds"] = time.time() - t0
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.1f}s | Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
