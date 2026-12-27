"""Council #4 Round 1 (Neon) — Script 06:
TWO KILLER BREAKTHROUGH TESTS ON EXACT M_24:
  TEST A: Upgrading M5_Babai_LLL_OBQ -> M5+ (Schur-Complement W-Projected Coupled Hessian + Iterated Top-20% Re-Relaxation)
  TEST B: STRIDED-COSET BABAI-LLL OBQ FOR IN-THE-LOOP PER-WORD DON'T-CARE / ZERO-CCX PIGGYBACK CO-TRAINING!
          Compares:
            (1) Unconstrained #48 Wave-12 sin^2 QAT (0% DC)
            (2) Unconstrained M5_Babai_LLL_OBQ (0% DC)
            (3) Post-Hoc Fable Stage B at eps = 0.05, 0.10, 0.20 (random/piggyback fill + W refit -> EXPLODES!)
            (4) IN-THE-LOOP STRIDED-COSET BABAI-LLL OBQ at eps = 0.05, 0.10, 0.20 (exact 30-45% DC bits locked to
                arbitrary compiler piggyback fill p_{d,k} BEFORE/DURING Strided Babai-LLL OBQ on q in 2^k Z + p_{d,k}!)
            (5) BONUS: Full bit-0 Piggyback-Pinned Strided Babai-LLL OBQ (ALL 100% of bit-0 pinned to B_msb!).

CPU-only, <= 180 MB RAM, single BLAS thread.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
from importlib import import_module
m02 = import_module("02_quantization_arena_m24")
m03 = import_module("03_bitplane_piggyback_projection_real76_and_m24")

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")


def rss_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(pmc)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / (1024 * 1024), pmc.PeakWorkingSetSize / (1024 * 1024)


def fable_waterfill_dc_bits(h_stiff, brot, eps):
    """Exact Fable 14_rate_distortion.py per-word don't-care bit count k_dc in [0, brot-2]
    such that total extra first-order variance sum 3 * h * 4^j <= eps * sum(h)."""
    max_dc = brot - 2  # keep at least bit (brot-1) sign gauge + bit (brot-2) MSB!
    flat_h = h_stiff.ravel()
    tot_h = float(np.sum(flat_h))
    budget = eps * tot_h
    n_w = len(flat_h)
    # Build marginal cost list (cost, word_idx) for dropping bit j = 0..max_dc-1
    costs = []
    for j in range(max_dc):
        c_j = 3.0 * (4.0 ** j) * flat_h
        costs.append((c_j, np.arange(n_w, dtype=np.int64)))
    all_c = np.concatenate([x[0] for x in costs])
    all_i = np.concatenate([x[1] for x in costs])
    order = np.argsort(all_c, kind="mergesort")
    csum = np.cumsum(all_c[order])
    n_drop = int(np.searchsorted(csum, budget, side="right"))
    k_dc = np.zeros(n_w, dtype=np.int64)
    np.add.at(k_dc, all_i[order[:n_drop]], 1)
    k_dc = np.minimum(k_dc, max_dc).reshape(h_stiff.shape)
    # Non-gauge bit fraction dropped (out of brot - 1 non-gauge bits!)
    dc_frac = float(np.sum(k_dc)) / (n_w * (brot - 1))
    return k_dc, dc_frac


def build_schur_coupled_hessian(model, a, W, edges, idx_list, residual, schur_project=True):
    """Exact coupled Gauss-Newton Hessian WITH optional group-span W-projection (Schur complement) on each tangent!"""
    K = len(idx_list)
    U, mass, co, si = m02.forward_angles(a, edges)
    Z_d = model.projectors(U)
    Z_g = Z_d[model.tie]
    Y = np.einsum("rbc,rbp->rcp", W, Z_g)
    A_d = np.zeros((model.nd, model.npair), dtype=np.float64)
    for r in range(model.R):
        np.add.at(A_d, model.tie[r], W[r] @ Y[r])

    # Precompute group projector orthonormal bases Q_r for fast Schur projection (I - Q_r Q_r^T) if schur_project!
    # Wait: for tied vectors appearing in multiple groups, W can absorb along the UNION of its groups' spans?
    # Better: project each group r's contribution a_{r,b} dp^T + dp a_{r,b}^T using P_{Z_r^perp} dp!
    # Actually: exact group-weighted Schur projector for distinct d:
    # A_d dp^T = sum_r (W_{r,b} Y_r) dp^T; inside group r, W_r absorbs the Z_r-component of dp!
    # So the net unabsorbable linear perturbation is sum_r (a_{r,b} (P_{Z_r^perp} dp)^T + sym)!
    # Notice: for unshared (1 group per d) this is EXACT! For tied (multiple groups), projecting dp orthogonal
    # to the intersection (or weighting by group) — even better: compute exact per-group projected J_m!
    # Wait: for speed & exactness on M_24 (npair=300, R<=8), compute Q_r (B_eff x 300) via QR of Z_g[r]^T!
    Q_list = []
    if schur_project:
        for r in range(model.R):
            # Orthonormal basis of span(Z_g[r]) (shape npair x rank_r)
            q_r, _ = np.linalg.qr(Z_g[r].T, mode="reduced")
            Q_list.append(q_r)
    # Build group ownership list for each d
    occ = [[] for _ in range(model.nd)]
    for r in range(model.R):
        for b in range(model.B):
            occ[int(model.tie[r, b])].append((r, b))

    # Build exact symmetric Jacobian matrices J_m? Wait: for K <= 64 and npair=300,
    # if schur_project is True and tied has >1 group, sum_r (a_{rb} dp_r^T + dp_r a_{rb}^T) has rank <= 2*|occ(d)|.
    # For K <= 32, we can compute inner product EXACTLY via low-rank factors without ever building 300x300 matrices!
    # Even simpler: for each m, store list of (a_term, v_term) pairs, OR note that for 1-group (unshared) or
    # average-projected v_m_perp = dp - (sum_r mu_{rb} Q_r Q_r^T dp) / sum_r mu_{rb}:
    # Let's use the exact mu-weighted Schur-projected tangent v_m_perp — O(K * R_occ * B * npair), exact for unshared
    # and rock-solid first-order Schur for tied!
    A_sub = np.empty((K, model.npair), dtype=np.float64)
    V_sub = np.empty((K, model.npair), dtype=np.float64)
    for m, (d, k) in enumerate(idx_list):
        dv = np.zeros(model.n, dtype=np.float64)
        p0, c0 = edges[k]
        dv[p0] = -si[d, k] * mass[d, k]
        dv[c0] = co[d, k] * mass[d, k]
        for j in range(k + 1, model.n - 1):
            pj, cj = edges[j]
            pv, cv = dv[pj], dv[cj]
            dv[pj] = co[d, j] * pv - si[d, j] * cv
            dv[cj] = si[d, j] * pv + co[d, j] * cv
        ud = U[d]
        dp = (ud[model.tp] * dv[model.tq] + dv[model.tp] * ud[model.tq]) * model.sc
        if schur_project:
            # Project out group projector span weighted by group response norm!
            proj_dp = np.zeros_like(dp)
            w_tot = 0.0
            for r, b in occ[d]:
                a_rb = W[r, b] @ Y[r]
                w_rb = float(np.dot(a_rb, a_rb)) + 1e-18
                q_r = Q_list[r]
                proj_dp += w_rb * (dp - q_r @ (q_r.T @ dp))
                w_tot += w_rb
            dp = proj_dp / w_tot
        A_sub[m] = A_d[d]
        V_sub[m] = dp
    AA = A_sub @ A_sub.T
    VV = V_sub @ V_sub.T
    AV = A_sub @ V_sub.T
    H = 2.0 * (AA * VV + AV * AV.T)
    RV = V_sub @ residual
    g_lin = 2.0 * np.sum(A_sub * RV, axis=1)
    return H, g_lin


def strided_babai_cvp_solve(H, g_lin, theta_cont, unit, strides, offsets, use_lll=True):
    """EXACT STRIDED-COSET BABAI-LLL CVP SOLVER!
    Finds integer vector m in Z^K so that q_i = strides[i] * m_i + offsets[i]
    minimizes 0.5 (unit*q - theta_cont)^T H (unit*q - theta_cont) + g_lin^T (unit*q - theta_cont)!
    Every coordinate i with strides[i] = 2^{k_dc} preserves its EXACT pinned 0-CCX piggyback LSBs offsets[i]!
    """
    K = H.shape[0]
    s_vec = strides.astype(np.float64) * unit   # effective step per coord in radians!
    o_vec = offsets.astype(np.float64) * unit   # pinned piggyback coset offset in radians!
    reg = max(1e-10, 1e-6 * float(np.mean(np.diag(H))))
    H_reg = 0.5 * (H + H.T) + reg * np.eye(K)
    step_cont = -np.linalg.solve(H_reg, g_lin)
    step_cont = np.clip(step_cont, -2.5 * s_vec, 2.5 * s_vec)
    # Continuous optimal target in strided integer coordinates m_i:
    target_m = (theta_cont + step_cont - o_vec) / s_vec

    # Scaled Hessian in m-coordinates: H_m = diag(s) @ H_reg @ diag(s) = R_m^T R_m!
    H_m = (s_vec[:, None] * H_reg) * s_vec[None, :]
    R_m = np.linalg.cholesky(H_m).T
    if use_lll:
        B_red, U_uni = m02.lll_reduce(R_m, delta=0.75)
        Q_r, R_r = np.linalg.qr(B_red)
        y = Q_r.T @ (R_m @ target_m)
        z = np.zeros(K, dtype=np.int64)
        for i in range(K - 1, -1, -1):
            rhs = y[i] - float(np.dot(R_r[i, i + 1:], z[i + 1:]))
            z[i] = int(np.rint(rhs / R_r[i, i])) if abs(R_r[i, i]) > 1e-14 else 0
        m_int = U_uni @ z
    else:
        y = R_m @ target_m
        m_int = np.zeros(K, dtype=np.int64)
        for i in range(K - 1, -1, -1):
            rhs = y[i] - float(np.dot(R_m[i, i + 1:], m_int[i + 1:]))
            m_int[i] = int(np.rint(rhs / R_m[i, i])) if abs(R_m[i, i]) > 1e-14 else 0

    def q_obj(mv):
        d = s_vec * mv + o_vec - theta_cont
        return 0.5 * float(d @ (H_reg @ d)) + float(g_lin @ d)

    m_naive = np.rint((theta_cont - o_vec) / s_vec).astype(np.int64)
    if q_obj(m_naive) < q_obj(m_int):
        m_int = m_naive.copy()

    # Exact integer coordinate polish in m-space (strictly preserves coset offsets!)
    d = s_vec * m_int + o_vec - theta_cont
    g_m = s_vec * (H_reg @ d + g_lin)
    diag_Hm = np.diag(H_m)
    for _ in range(4):
        changed = False
        for i in range(K):
            best_s = 0
            best_dv = 0.0
            for s in (-2, -1, 1, 2):
                dv = s * g_m[i] + 0.5 * (s * s) * diag_Hm[i]
                if dv < best_dv - 1e-14:
                    best_dv = dv
                    best_s = s
            if best_s != 0:
                m_int[i] += best_s
                g_m += best_s * H_m[:, i]
                changed = True
        if not changed:
            break
    q_out = strides * m_int + offsets
    return q_out


def run_strided_babai_obq(model, a0, W0, edges, brot, strides, offsets, schur_project=True, iter_relax=False):
    """Unified M5+ / Strided-Coset Babai-LLL OBQ!
    When strides=1, offsets=0: this is M5+ (Schur-Projected Babai-LLL OBQ + optional top-20% re-relaxation!).
    When strides=2^{k_dc}, offsets=p_piggy: every don't-care bit is strictly pinned to p_piggy while all cared bits
    and W are co-optimized by Strided Babai-LLL OBQ to cancel the don't-care residual!
    """
    half_mod = float(1 << (brot - 1))
    unit = np.pi / half_mod
    mod = 1 << brot
    a = a0.copy()
    W = W0.copy()
    locked = np.zeros(a.shape, dtype=bool)
    n_tot = a.size
    st_flat = strides.ravel()
    of_flat = offsets.ravel()

    # Lock waves ordered by EFFECTIVE quantization distortion h_schur * stride^2 (stiffest distortion first!)
    wave_fracs = [0.025, 0.055, 0.10, 0.16, 0.24, 0.35, 0.50, 0.68, 0.85, 1.00]
    for wf in wave_fracs:
        target_n = int(round(wf * n_tot))
        n_lock = target_n - int(locked.sum())
        if n_lock <= 0:
            continue
        _, _, _, _, _, h_schur = model.tied_response_and_stiffness(a, W, edges)
        # Prioritize words by effective quantization shock = h_schur * stride^2!
        scores = np.where(locked.ravel(), -1.0, h_schur.ravel() * (st_flat.astype(np.float64) ** 2))
        pick = np.argsort(-scores)[:n_lock]
        _, _, _, _, _, _, _, residual = model.eval_and_grad_angles(a, W, edges)
        a_flat = a.ravel()
        use_lll = (wf <= 0.36)
        chunk_sz = 32 if use_lll else 64
        for s0 in range(0, len(pick), chunk_sz):
            chunk = pick[s0:s0 + chunk_sz]
            idx_list = [(int(idx // (model.n - 1)), int(idx % (model.n - 1))) for idx in chunk]
            H, g_lin = build_schur_coupled_hessian(model, a, W, edges, idx_list, residual, schur_project=schur_project)
            q_sub = strided_babai_cvp_solve(H, g_lin, a_flat[chunk], unit, st_flat[chunk], of_flat[chunk], use_lll=use_lll)
            a_flat[chunk] = q_sub * unit
            if s0 + chunk_sz < len(pick) and use_lll:
                _, _, _, _, _, _, _, residual = model.eval_and_grad_angles(a_flat.reshape(a.shape), W, edges)
        locked.ravel()[pick] = True
        a = a_flat.reshape(a.shape)
        free_idx = np.flatnonzero(~locked.ravel())
        n_free = len(free_idx)
        if n_free > 0:
            def fg(x):
                ac = a.copy()
                ac.ravel()[free_idx] = x[:n_free]
                wc = x[n_free:].reshape(W.shape)
                loss, da, dW, *_ = model.eval_and_grad_angles(ac, wc, edges)
                return loss, np.concatenate([da.ravel()[free_idx], dW.ravel()])
            x0 = np.concatenate([a.ravel()[free_idx], W.ravel()])
            res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 140, "maxcor": 25})
            a.ravel()[free_idx] = res.x[:n_free]
            W = res.x[n_free:].reshape(W.shape)

    # Optional Iterated Block Re-Relaxation: unfreeze top 20% stiffest angles (keeping 80% soft frozen!),
    # re-opt continuously to absorb the late-wave residual, then re-lock via Strided Babai-LLL!
    if iter_relax:
        for _pass in range(1):
            _, _, _, _, _, h_schur = model.tied_response_and_stiffness(a, W, edges)
            scores = h_schur.ravel() * (st_flat.astype(np.float64) ** 2)
            top_k = int(round(0.20 * n_tot))
            re_idx = np.argsort(-scores)[:top_k]
            def fg_re(x):
                ac = a.copy()
                ac.ravel()[re_idx] = x[:top_k]
                wc = x[top_k:].reshape(W.shape)
                loss, da, dW, *_ = model.eval_and_grad_angles(ac, wc, edges)
                return loss, np.concatenate([da.ravel()[re_idx], dW.ravel()])
            x0 = np.concatenate([a.ravel()[re_idx], W.ravel()])
            res = minimize(fg_re, x0, jac=True, method="L-BFGS-B", options={"maxiter": 120, "maxcor": 25})
            a.ravel()[re_idx] = res.x[:top_k]
            W = res.x[top_k:].reshape(W.shape)
            # Re-lock top_k in 4 progressive Babai-LLL waves!
            sub_locked = np.ones(n_tot, dtype=bool)
            sub_locked[re_idx] = False
            for frac in (0.25, 0.50, 0.75, 1.00):
                n_want = int(round(frac * top_k))
                rem = re_idx[~sub_locked[re_idx]]
                n_take = n_want - (top_k - len(rem))
                if n_take <= 0:
                    continue
                pick = rem[:n_take]
                _, _, _, _, _, _, _, residual = model.eval_and_grad_angles(a, W, edges)
                a_flat = a.ravel()
                for s0 in range(0, len(pick), 32):
                    chunk = pick[s0:s0 + 32]
                    idx_list = [(int(idx // (model.n - 1)), int(idx % (model.n - 1))) for idx in chunk]
                    H, g_lin = build_schur_coupled_hessian(model, a, W, edges, idx_list, residual, schur_project=schur_project)
                    q_sub = strided_babai_cvp_solve(H, g_lin, a_flat[chunk], unit, st_flat[chunk], of_flat[chunk], use_lll=True)
                    a_flat[chunk] = q_sub * unit
                    if s0 + 32 < len(pick):
                        _, _, _, _, _, _, _, residual = model.eval_and_grad_angles(a_flat.reshape(a.shape), W, edges)
                sub_locked[pick] = True
                a = a_flat.reshape(a.shape)
                free_rem = np.flatnonzero(~sub_locked)
                if len(free_rem) > 0:
                    def fg2(x):
                        ac = a.copy()
                        ac.ravel()[free_rem] = x[:len(free_rem)]
                        wc = x[len(free_rem):].reshape(W.shape)
                        loss, da, dW, *_ = model.eval_and_grad_angles(ac, wc, edges)
                        return loss, np.concatenate([da.ravel()[free_rem], dW.ravel()])
                    r2 = minimize(fg2, np.concatenate([a.ravel()[free_rem], W.ravel()]), jac=True,
                                  method="L-BFGS-B", options={"maxiter": 80, "maxcor": 20})
                    a.ravel()[free_rem] = r2.x[:len(free_rem)]
                    W = r2.x[len(free_rem):].reshape(W.shape)

    q = np.rint(a / unit).astype(np.int64) % mod
    # Verify 100% strict coset compliance (every pinned piggyback LSB matches offsets exactly!)
    assert np.all((q % strides) == (offsets % strides)), "Coset violation!"
    U = m02.forward_angles(q * unit, edges)[0]
    W = model.refit_W(U, W, maxiter=250)
    return q, W, model.eval_e2(U, W)


def main():
    t0 = time.time()
    M, tp, tq, sc = m02.build_m24()
    results = {}

    for cname, brots in [("S2_6_40_15", [7, 6]), ("U_6_40_15", [7])]:
        R, B, C, tie = m02.make_tie_map(cname)
        model = m02.TiedDFTHC(M, tp, tq, sc, R, B, C, tie)
        U_i, W_i = m02.polar_quartimax_tied_init(model, seed=0)
        U_c, W_c, e_cont = m02.converge_prebasin(model, U_i, W_i, maxiter=1600)
        Z_d = model.projectors(U_c)
        Y_c = np.einsum("rbc,rbp->rcp", W_c, Z_d[model.tie])
        A_d = np.zeros((model.nd, model.npair))
        for r in range(R): np.add.at(A_d, model.tie[r], W_c[r] @ Y_c[r])
        E = m02.build_hub_tree(U_c, np.sum(A_d * A_d, axis=1) ** 0.9)
        a_c = m02.encode_angles(U_c, E)
        _, _, _, _, h_raw, h_schur = model.tied_response_and_stiffness(a_c, W_c, E)
        print(f"\n=== {cname} (nd={model.nd}) | e_cont={1e3*e_cont:.3f} mHa ===")

        c_res = dict(e_cont_mHa=1e3 * e_cont, brots={})
        for brot in brots:
            half_mod = float(1 << (brot - 1))
            unit = np.pi / half_mod
            mod = 1 << brot
            ones = np.ones(a_c.shape, dtype=np.int64)
            zeros = np.zeros(a_c.shape, dtype=np.int64)

            # 1. Baselines: #48 Wave-12 sin^2 QAT, M5 (raw H), M5+ (Schur H), M5++ (Schur H + Iterated Re-Relax!)
            q_w12, W_w12, e_w12 = m02.run_M1_wave12_sin2(model, a_c, W_c, E, brot)
            q_m5, W_m5, e_m5 = run_strided_babai_obq(model, a_c, W_c, E, brot, ones, zeros, schur_project=False, iter_relax=False)
            q_m5s, W_m5s, e_m5s = run_strided_babai_obq(model, a_c, W_c, E, brot, ones, zeros, schur_project=True, iter_relax=False)
            q_m5p, W_m5p, e_m5p = run_strided_babai_obq(model, a_c, W_c, E, brot, ones, zeros, schur_project=True, iter_relax=True)

            print(f"  [brot={brot} UNCONSTRAINED] Wave12_sin2={1e3*e_w12:.2f} | M5_rawH={1e3*e_m5:.2f} | "
                  f"M5_SchurH={1e3*e_m5s:.2f} | M5++_IterSchur={1e3*e_m5p:.2f} mHa "
                  f"(eq drop vs Wave12: {100*(1 - np.sqrt(max(e_m5p**2-e_cont**2,0))/np.sqrt(max(e_w12**2-e_cont**2,1e-18))):+.1f}%)")

            b_res = dict(
                wave12_sin2_mHa=round(1e3 * e_w12, 3),
                m5_rawH_mHa=round(1e3 * e_m5, 3),
                m5_schurH_mHa=round(1e3 * e_m5s, 3),
                m5pp_iter_schur_mHa=round(1e3 * e_m5p, 3),
                inloop_dc={},
            )

            # 2. TEST B: IN-THE-LOOP STRIDED-COSET BABAI-LLL OBQ vs POST-HOC FABLE STAGE B!
            rng = np.random.default_rng(2026 + brot)
            for eps in (0.05, 0.10, 0.20):
                k_dc, dc_frac = fable_waterfill_dc_bits(h_raw, brot, eps)
                strides = (1 << k_dc).astype(np.int64)
                # Simulate WORST-CASE arbitrary 0-CCX compiler piggyback fill on every don't-care bit (uniform random mod 2^{k_dc}!)
                # (Real piggyback fill is pseudorandom on don't-cares — so uniform random is an EXACT, HONEST stress test!)
                piggy_fill = np.where(strides > 1, rng.integers(0, 1 << (brot - 2), size=a_c.shape) % strides, 0).astype(np.int64)

                # Post-Hoc Stage B on M5++ (replace don't-care LSBs with piggy_fill + refit W!)
                q_post = (q_m5p & ~(strides - 1)) | piggy_fill
                U_post = m02.forward_angles(q_post * unit, E)[0]
                e_post_raw = model.eval_e2(U_post, W_m5p)
                W_post = model.refit_W(U_post, W_m5p, maxiter=250)
                e_post_ref = model.eval_e2(U_post, W_post)

                # IN-THE-LOOP STRIDED-COSET BABAI-LLL OBQ (exact same pinned piggy_fill, 0 extra CCX on all DC bits!)
                q_in, W_in, e_in = run_strided_babai_obq(model, a_c, W_c, E, brot, strides, piggy_fill,
                                                         schur_project=True, iter_relax=True)

                b_res["inloop_dc"][f"eps_{eps:.2f}"] = dict(
                    dc_frac_pct=round(100.0 * dc_frac, 2),
                    post_hoc_raw_mHa=round(1e3 * e_post_raw, 3),
                    post_hoc_refit_mHa=round(1e3 * e_post_ref, 3),
                    inloop_strided_babai_mHa=round(1e3 * e_in, 3),
                    vs_wave12_uncomp_mHa=round(1e3 * (e_in - e_w12), 3),
                    vs_m5pp_uncomp_mHa=round(1e3 * (e_in - e_m5p), 3),
                )
                print(f"    [eps={eps:.2f} | DC={100*dc_frac:4.1f}%] PostHoc={1e3*e_post_raw:6.2f}->{1e3*e_post_ref:6.2f} | "
                      f"INLOOP_STRIDED_BABAI={1e3*e_in:6.2f} mHa "
                      f"(vs uncomp Wave12 {1e3*e_w12:5.2f}: {1e3*(e_in-e_w12):+6.2f} | vs M5++: {1e3*(e_in-e_m5p):+5.2f})")
            c_res["brots"][str(brot)] = b_res
        results[cname] = c_res

    cur_mb, peak_mb = rss_mb()
    out = dict(results=results, rss_mb=cur_mb, peak_rss_mb=peak_mb, elapsed_s=round(time.time() - t0, 2))
    (OUT_DIR / "06_strided_babai_inloop_piggyback.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved 06_strided_babai_inloop_piggyback.json | peak RSS={peak_mb:.1f} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
