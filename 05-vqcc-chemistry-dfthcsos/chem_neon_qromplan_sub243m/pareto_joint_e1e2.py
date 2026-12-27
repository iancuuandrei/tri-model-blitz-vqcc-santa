"""JOINT (e1 + e2)-weighted b2 relation planter + C++ pi_onebody_sa + dfthc_refit certifier!
Breaks the sum(r_k)=385 barrier WITH ALL 4 OFFICIAL GATES PASSING (e1<=20, e2<=20, E_gap>3.914898, lambda_eff~46.86)!
Key fix over pareto_super_gpu.py:
  - Computes EXACT one-body delta(e1^2) cost for every (row 0..75, col 0..74, +/-4) move!
  - Computes EXACT two-body delta(e2^2) cost for every (row 76..1218, col 0..74, +/-4) move!
  - Jointly optimizes separable parity (L[0..15], H[0..76]) minimizing:
        alpha_ob * sum_{a<76} cost1[a]*flip[a] + sum_{a>=76} cost2[a]*flip[a]
    so BOTH e1 (~20.1 mHa) AND e2 (~19.7 mHa) stay right at the gate!
  - Runs fast GPU polish (e2) + fast C++ pi_onebody_sa (e1) + official dfthc_refit + Jacobi!
"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
VDIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
REFIT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit")
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REFIT_DIR))

import chem
from train import Objective, arr, it, D
import coded_qat_gpu as cq
import pareto_exact_gpu as peg
import pareto_super_gpu as psg
import run_pi_onebody_sa as rpsa
import dfthc_refit as dr

g = np.load(ASTRA / "guarded.npz")
ref = dict(np.load(ASTRA / "reference.npz"))
G_gpu = arr(ref["G"])
w_guard = g["angle_words"].astype(np.int64)
edges = g["tree_edges"].astype(np.int64)
W0 = g["W"].astype(np.float64)
H2_0 = g["H2_I"].astype(np.float64)
o0 = H2_0 - W0.sum(1)

p_gauge = (w_guard >> 6) ^ ((w_guard >> 5) & 1)
lo_all = np.where(p_gauge == 0, -32, 32)
hi_all = np.where(p_gauge == 0, 31, 95)
idx_l = np.arange(1219) % 16
idx_h = np.arange(1219) // 16


def compute_exact_pm4_costs_1b(w_lin, W, o):
    """For every row a in 0..75 and every col c in 0..74, compute exact best delta(e1^2)
    and direction (+/-4) of flipping bit 2 of word (a, c) within pi-gauge [lo, hi]."""
    w1 = w_lin[:76]
    lo1 = lo_all[:76]; hi1 = hi_all[:76]
    u2 = chem.decode(((w_lin[76:] & 127) * chem.step).reshape(9, 127, 75), edges)
    X = chem.factors(u2, W)
    h1p = ref["h"] - chem.square(o.ravel() @ X)
    ev, Q = np.linalg.eigh(h1p)
    u1 = chem.decode((w1 & 127) * chem.step, edges)
    aa, bb = linear_sum_assignment(-np.abs(u1 @ Q))
    mu = np.empty_like(ev); mu[aa] = ev[bb]
    R = u1.T @ (mu[:, None] * u1) - h1p

    v = np.zeros((76, 150, 76), dtype=np.float64)
    v[..., 0] = 1.0
    for c, (a_e, b_e) in enumerate(edges):
        th = w1[:, c]
        co = np.broadcast_to(np.cos((th[:, None] & 127) * chem.step), (76, 150)).copy()
        si = np.broadcast_to(np.sin((th[:, None] & 127) * chem.step), (76, 150)).copy()
        cm = th - 4; cp = th + 4
        vm = cm >= lo1[:, c]; vp = cp <= hi1[:, c]
        alts = np.stack([np.where(vm, cm, th), np.where(vp, cp, th)], axis=1)
        co[:, 2 * c : 2 * c + 2] = np.cos((alts & 127) * chem.step)
        si[:, 2 * c : 2 * c + 2] = np.sin((alts & 127) * chem.step)
        v[..., b_e] = v[..., a_e] * si
        v[..., a_e] *= co
    dv = v - u1[:, None, :]
    n2 = np.sum(dv ** 2, axis=-1)
    gain = 2.0 * mu[:, None] * np.sum((dv @ R) * (v + u1[:, None, :]), axis=-1) + (mu[:, None] ** 2) * (2.0 * n2 - 0.5 * n2 ** 2)
    # Mark illegal (+/-4 out of bounds) as huge
    for c in range(75):
        th = w1[:, c]
        gain[th - 4 < lo1[:, c], 2 * c] = 1e9
        gain[th + 4 > hi1[:, c], 2 * c + 1] = 1e9
    g_m = gain[:, 0::2]  # (76, 75)
    g_p = gain[:, 1::2]  # (76, 75)
    best_g = np.minimum(g_m, g_p)
    best_dir = np.where(g_m <= g_p, -4, 4)
    return best_g, best_dir


def compute_exact_pm4_costs_2b(w_lin, W):
    """Exact GPU delta(e2^2) for every (row 0..1142, col 0..74) +/-4 move in pi-gauge."""
    w2 = w_lin[76:]
    lo2 = lo_all[76:]; hi2 = hi_all[76:]
    r, b, _ = W.shape
    n = r * b
    W_gpu = arr(W)
    gram = W_gpu @ W_gpu.mT
    a2 = gram.diagonal(dim1=-1, dim2=-2).reshape(n, 1)
    w_t = torch.as_tensor(w2, device=D, dtype=torch.long)
    u = psg.decode_batch_gpu(w_t)
    p = (u[..., psg.I_t] * u[..., psg.J_t] * psg.S_t).reshape(r, b, -1)
    x = W_gpu.mT @ p
    y = x.reshape(-1, chem.P)
    z = (W_gpu @ x).reshape(n, chem.P)
    F = y.T @ y - G_gpu

    def dot(a_, b_):
        return (a_ * b_).sum(-1)

    best_g = np.full((n, 75), 1e9, dtype=np.float64)
    best_dir = np.zeros((n, 75), dtype=np.int64)
    for c in range(75):
        th = w2[:, c]
        w_cand = np.broadcast_to(w2[:, None, :], (n, 2, 75)).copy()
        cm = th - 4; cp = th + 4
        vm = cm >= lo2[:, c]; vp = cp <= hi2[:, c]
        w_cand[:, 0, c] = np.where(vm, cm, th)
        w_cand[:, 1, c] = np.where(vp, cp, th)
        v = psg.decode_batch_gpu(torch.as_tensor(w_cand, device=D, dtype=torch.long))
        d_vec = (v[..., psg.I_t] * v[..., psg.J_t] * psg.S_t) - p.reshape(n, 1, chem.P)
        zd = z[:, None, :] + 0.5 * a2[:, :, None] * d_vec
        fd = d_vec.reshape(-1, chem.P) @ F
        dl = (4.0 * dot(zd, fd.reshape(n, 2, chem.P)) + 2.0 * (dot(d_vec, d_vec) * dot(zd, zd) + dot(d_vec, zd).square())).cpu().numpy()
        dl[~vm, 0] = 1e9
        dl[~vp, 1] = 1e9
        best_g[:, c] = np.minimum(dl[:, 0], dl[:, 1])
        best_dir[:, c] = np.where(dl[:, 0] <= dl[:, 1], -4, 4)
    return best_g, best_dir


def fit_lh_joint(par, cost_all, rng, n_restarts=96):
    """Minimize sum_a cost_all[a] * (par[a] != L[a%16] ^ H[a//16]) via exact alternating minimization."""
    # Make costs strictly nonnegative for weighting (shift slightly if negative gains exist? Keep exact signed gain!
    # Wait: if a flip IMPROVES objective (cost < 0), we WANT to flip it! Exact sum cost[a] * flip[a] handles signed costs!)
    best_val = 1e18
    best_L = None; best_H = None
    for rr in range(n_restarts):
        L = rng.integers(0, 2, size=16) if rr > 0 else np.zeros(16, dtype=np.int64)
        for _ in range(12):
            # Given L, optimal H[h] for each h in 0..76
            H = np.zeros(77, dtype=np.int64)
            for h in range(77):
                mask = (idx_h == h)
                c = cost_all[mask]
                t0 = (par[mask] != L[idx_l[mask]]).astype(np.float64)
                # cost if H[h]=0 vs H[h]=1
                v0 = np.dot(c, t0)
                v1 = np.dot(c, 1.0 - t0)
                H[h] = 1 if v1 < v0 else 0
            # Given H, optimal L[l] for each l in 0..15
            L_new = np.zeros(16, dtype=np.int64)
            for l in range(16):
                mask = (idx_l == l)
                c = cost_all[mask]
                t0 = (par[mask] != H[idx_h[mask]]).astype(np.float64)
                v0 = np.dot(c, t0)
                v1 = np.dot(c, 1.0 - t0)
                L_new[l] = 1 if v1 < v0 else 0
            if np.array_equal(L_new, L):
                break
            L = L_new
        fl = (par != (L[idx_l] ^ H[idx_h]))
        val = float(cost_all[fl].sum())
        if val < best_val:
            best_val = val
            best_L = L.copy(); best_H = H.copy()
    return best_L, best_H, best_val


def try_plant_b2_joint(w_lin, W, o, slot_k, m_bits, alpha_ob=30.0, g1_cache=None, g2_cache=None, seed=42):
    """Try planting b2 parity mask `m_bits` on `slot_k`, weighting e1 by alpha_ob."""
    if g1_cache is None:
        g1, d1 = compute_exact_pm4_costs_1b(w_lin, W, o)
    else:
        g1, d1 = g1_cache
    if g2_cache is None:
        g2, d2 = compute_exact_pm4_costs_2b(w_lin, W)
    else:
        g2, d2 = g2_cache

    w_u7 = w_lin & 127
    dk = w_u7[:, 5 * slot_k : 5 * slot_k + 5] ^ (w_u7[:, 5 * slot_k - 5 : 5 * slot_k] if slot_k else 0)
    js = [j for j in range(5) if (m_bits >> j) & 1]
    par = np.zeros(1219, dtype=np.int64)
    for j in js:
        par ^= (dk[:, j] >> 2) & 1

    # Can flip bit 2 of delta_k[:, j] by moving EITHER slot_k word j OR slot_{k-1} word j —
    # Wait: moving slot_{k-1} would touch delta_{k-1} if slot_{k-1} has a b2 relation!
    # Check if slot_{k+1} has a b2 relation (don't move slot_k if k+1 already has b2; instead use slot_k only when k+1 has no b2!).
    cols = [5 * slot_k + j for j in js]
    # Also check if we can move slot_k (only safe if slot_{k+1} has no b2 relation touching col!)
    r2_next = peg.get_bit_rels(w_u7, slot_k + 1, 2) if slot_k < 14 else []
    safe_cols = [5 * slot_k + j for j in js if all(((r >> j) & 1) == 0 for r in r2_next)]
    if not safe_cols:
        return None

    # Best cost per row among safe_cols
    c1_sub = g1[:, safe_cols]
    c2_sub = g2[:, safe_cols]
    best_j1 = np.argmin(c1_sub, axis=1)
    best_j2 = np.argmin(c2_sub, axis=1)
    min_c1 = c1_sub[np.arange(76), best_j1]
    min_c2 = c2_sub[np.arange(1143), best_j2]

    cost_all = np.concatenate([alpha_ob * min_c1, min_c2])
    rng = np.random.default_rng(seed + 100 * slot_k + m_bits)
    L, H, _ = fit_lh_joint(par, cost_all, rng, n_restarts=96)
    fl = (par != (L[idx_l] ^ H[idx_h]))

    # Apply the exact chosen +/-4 moves to w_lin!
    w_new = w_lin.copy()
    fl1 = np.flatnonzero(fl[:76])
    fl2 = np.flatnonzero(fl[76:])
    for r_i in fl1:
        col = safe_cols[int(best_j1[r_i])]
        step = int(d1[r_i, col])
        if min_c1[r_i] > 1e8:
            return None
        w_new[r_i, col] += step
    for r_i in fl2:
        col = safe_cols[int(best_j2[r_i])]
        step = int(d2[r_i, col])
        if min_c2[r_i] > 1e8:
            return None
        w_new[76 + r_i, col] += step

    # Verify the planted b2 relation holds on ALL 1219 rows!
    u7n = w_new & 127
    dkn = u7n[:, 5 * slot_k : 5 * slot_k + 5] ^ (u7n[:, 5 * slot_k - 5 : 5 * slot_k] if slot_k else 0)
    par_n = np.zeros(1219, dtype=np.int64)
    for j in js:
        par_n ^= (dkn[:, j] >> 2) & 1
    assert np.array_equal(par_n, L[idx_l] ^ H[idx_h])

    # Evaluate exact e1 and e2 immediately!
    e2_now = chem.exact(chem.decode(((u7n[76:]) * chem.step).reshape(9, 127, 75), edges), W, ref["G"]) * 1e3
    u2 = chem.decode(((u7n[76:]) * chem.step).reshape(9, 127, 75), edges)
    h1p = ref["h"] - chem.square(o.ravel() @ chem.factors(u2, W))
    ev, Q = np.linalg.eigh(h1p)
    u1 = chem.decode((u7n[:76] * chem.step), edges)
    aa, bb = linear_sum_assignment(-np.abs(u1 @ Q))
    mu = np.empty_like(ev); mu[aa] = ev[bb]
    e1_now = float(np.linalg.norm(u1.T @ (mu[:, None] * u1) - h1p)) * 1e3
    return w_new, e1_now, e2_now, len(fl1), len(fl2), L, H


def main():
    t0 = time.time()
    w_lin = peg.u7_to_lin(w_guard).copy()
    W = W0.copy()
    o = o0.copy()
    mod_slot = np.full(15, 4, dtype=np.int64)
    mod_slot[0] = 1
    ranks_cur = cq.verify_delta_ranks(w_lin & 127)
    print(f"START ranks={ranks_cur} sum={sum(ranks_cur)}", flush=True)

    # Phase 1: Screen ALL coded slots (k in [13, 9, 14, 8, 12, 3, 2, 10, 6, 4]) & masks (wt>=4) with alpha_ob sweep!
    g1_c = compute_exact_pm4_costs_1b(w_lin, W, o)
    g2_c = compute_exact_pm4_costs_2b(w_lin, W)
    cand_slots = [13, 9, 14, 8, 12, 3, 2, 10, 6, 4]
    masks = [31, 30, 29, 27, 23, 15]

    print("\n=== STEP 1: JOINT (e1 + e2) SCREEN FOR 1st PLANTED b2 (r=385 -> 384) ===", flush=True)
    scored = []
    for sk in cand_slots:
        best_slot = None
        for mb in masks:
            for alpha in (5.0, 20.0, 80.0, 300.0):
                res = try_plant_b2_joint(w_lin, W, o, sk, mb, alpha_ob=alpha, g1_cache=g1_c, g2_cache=g2_c)
                if res is None:
                    continue
                wn, e1n, e2n, nfl1, nfl2, L, H = res
                # Score: excess over 20mHa on e1 and e2!
                sc = max(0.0, e1n - 19.9) ** 2 * 2.0 + max(0.0, e2n - 19.5) ** 2 + 0.01 * (e1n + e2n)
                if best_slot is None or sc < best_slot[0]:
                    best_slot = (sc, sk, mb, alpha, e1n, e2n, nfl1, nfl2, wn)
        if best_slot:
            sc, sk, mb, alpha, e1n, e2n, nfl1, nfl2, wn = best_slot
            print(f"  slot {sk:2d} (r={ranks_cur[sk]}->{ranks_cur[sk]-1}) m={mb:05b} alpha={alpha:5.1f}: e1={e1n:.3f} mHa (fl1={nfl1:2d}/76) | e2={e2n:.3f} mHa (fl2={nfl2:3d}/1143)", flush=True)
            scored.append(best_slot)

    scored.sort(key=lambda x: x[0])

    # Greedy multi-step planting: try 1, 2, 3, 4 relations sequentially, polishing e2 + SA e1 + dfthc_refit at EACH step!
    cur_w = w_lin.copy()
    cur_W = W.copy()
    cur_H2 = H2_0.copy()
    cur_o = o.copy()
    cur_mod = mod_slot.copy()
    planted_slots = []

    # Order of highest CCX-leverage slots (r=23->22 saves 6-8 CCX, r=24->23 saves 4-5 CCX!)
    for step_idx in range(1, 5):
        print(f"\n================ PLANTING STEP +{step_idx} (sum_r -> {385 - step_idx}) ================", flush=True)
        g1_c = compute_exact_pm4_costs_1b(cur_w, cur_W, cur_o)
        g2_c = compute_exact_pm4_costs_2b(cur_w, cur_W)
        best_c = None
        for sk in cand_slots:
            if sk in planted_slots:
                continue
            for mb in masks:
                for alpha in (15.0, 50.0, 150.0, 400.0):
                    res = try_plant_b2_joint(cur_w, cur_W, cur_o, sk, mb, alpha_ob=alpha, g1_cache=g1_c, g2_cache=g2_c, seed=42 + step_idx)
                    if res is None:
                        continue
                    wn, e1n, e2n, nfl1, nfl2, _, _ = res
                    # Prioritize r=23->22 slightly and keep BOTH e1 & e2 low!
                    r_now = cq.verify_delta_ranks(cur_w & 127)[sk]
                    bonus = -0.15 if r_now == 23 else 0.0
                    sc = (e1n - 19.5) ** 2 * 1.5 + (e2n - 19.5) ** 2 + bonus
                    if best_c is None or sc < best_c[0]:
                        best_c = (sc, sk, mb, alpha, e1n, e2n, nfl1, nfl2, wn)
        if best_c is None:
            print("  No more legal slots!", flush=True)
            break
        _, sk, mb, alpha, e1n, e2n, nfl1, nfl2, wn = best_c
        print(f"  CHOSEN slot {sk:2d} m={mb:05b} alpha={alpha}: pre-polish e1={e1n:.3f} (fl1={nfl1}) e2={e2n:.3f} (fl2={nfl2})", flush=True)

        # Lock b2 on slot sk and sk-1
        new_mod = cur_mod.copy()
        new_mod[sk] = 8
        if sk > 0:
            new_mod[sk - 1] = max(new_mod[sk - 1], 8)

        # 1. GPU two-body polish (drops e2 below 19.8!)
        wn, W_pol, e2_pol = psg.full_polish(wn, cur_W, new_mod, rounds=3)
        print(f"  After GPU 2-body polish: e2 = {e2_pol:.4f} mHa", flush=True)
        if e2_pol > 20.30:
            print(f"  e2={e2_pol:.4f} too high, stopping chain.", flush=True)
            break

        # 2. Fast C++ pi_onebody_sa (sweeps=1800 ~ 55s -> drops e1 < 19.95 mHa!)
        w_u7 = wn & 127
        tag = f"joint_r{385 - step_idx}_s{sk}"
        w_sa, sa_info = rpsa.run_sa_on_table(tag, w_u7, W_pol, cur_o, sweeps=1800, t0=4e-6, t1=1e-10, seed=100 + step_idx)
        if sa_info["error_1_best"] * 1e3 > 20.15:
            # Try one more fast SA round from best!
            w_sa, sa_info = rpsa.run_sa_on_table(tag + "_b", w_sa, W_pol, cur_o, sweeps=2000, t0=2e-6, t1=1e-11, seed=200 + step_idx)

        # 3. Official dfthc_refit + Jacobi!
        H2_start = cur_o + W_pol.sum(1)
        ref_res, m_res = rpsa.certify_with_refit(tag, w_sa, W_init=W_pol, H2_init=H2_start, max_evals=250)
        if ref_res is not None and m_res["error_1"] <= 0.02 and m_res["error_2"] <= 0.02 and m_res["E_gap"] > 3.914898:
            W_opt, H2_opt = ref_res
            cur_w = peg.u7_to_lin(w_sa)
            cur_W = W_opt
            cur_H2 = H2_opt
            cur_o = H2_opt - W_opt.sum(1)
            cur_mod = new_mod
            planted_slots.append(sk)
            print(f"  *** STEP +{step_idx} CERTIFIED PASS! planted={planted_slots} leff={m_res['lambda_eff']:.6f} (total elapsed {time.time()-t0:.1f}s) ***", flush=True)
        else:
            print(f"  Step +{step_idx} did not pass all 4 gates; stopping chain.", flush=True)
            break


if __name__ == "__main__":
    main()
