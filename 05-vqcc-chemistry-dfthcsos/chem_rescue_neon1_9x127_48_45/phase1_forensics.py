# SPDX-License-Identifier: Apache-2.0
"""Phase 1: Exact Forensic Error Attribution for 9/127/48 and 9/127/45 near-misses.
CPU-only, <= 450 MB RSS, strictly read-only on upstream #146 and official verifier.
"""
import os
import sys
import json
import math
import time
import hashlib
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "Must run CPU-only"

import numpy as np
from scipy.optimize import linear_sum_assignment

UPSTREAM = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_146_rtx5050_r9_r8_lowA_sub243m")
VERIFIER = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon1_9x127_48_45")

sys.path.insert(0, str(VERIFIER))
sys.path.insert(0, str(UPSTREAM))

from working_set import peak_rss
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref

N = 76
I, J = np.tril_indices(N)
D = len(I)
SCALE = np.where(I == J, 1.0, np.sqrt(2.0))
STEP = np.pi / 64.0


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(h):
    return h[..., I, J] * SCALE


def unpack(z):
    h = np.empty(z.shape[:-1] + (N, N))
    h[..., I, J] = h[..., J, I] = z / SCALE
    return h


def decode_u(q, edges):
    v = np.zeros((len(q), N), dtype=np.float64)
    v[:, 0] = 1.0
    for k, (p, c) in enumerate(edges):
        t = q[:, k].astype(np.float64) * STEP
        vp = v[:, p].copy()
        v[:, c] = vp * np.sin(t)
        v[:, p] = vp * np.cos(t)
    v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)
    return v


def proj_u(u):
    return u[..., I] * u[..., J] * SCALE


def exact_refit_M(u, w, M, sweeps=6):
    """Exact block coordinate descent on W directly against M (no tilt, no lambda penalty)."""
    r, b, c = w.shape
    w = w.copy()
    uf = u.reshape(-1, N)
    K = (uf @ uf.T) ** 2
    K = K.reshape(r, b, r, b).transpose(0, 2, 1, 3)
    P = (u[:, :, I] * u[:, :, J] * SCALE).copy(order="C")
    # Compute proj[h] = P[h] @ M @ P[h].T without huge intermediates
    proj_M = np.empty((r, b, b), dtype=np.float64)
    for h in range(r):
        PM = P[h] @ M
        proj_M[h] = PM @ P[h].T
    del P
    for _ in range(sweeps):
        for h in range(r):
            a, V = np.linalg.eigh(K[h, h])
            live = a > max(a) * 1e-11
            B = V[:, live] / np.sqrt(a[live])
            cross = np.einsum("gij,gjc->igc", K[h], w)
            cross[:, h, :] = 0.0
            X = cross.reshape(b, -1)
            L = B.T @ (proj_M[h] - X @ X.T) @ B
            d, Z = np.linalg.eigh(0.5 * (L + L.T))
            new = B @ (Z[:, -c:] * np.sqrt(d[-c:].clip(0.0)))
            if new.shape[1] < c:
                new = np.pad(new, ((0, 0), (0, c - new.shape[1])))
            l, _, rt = np.linalg.svd(new.T @ K[h, h] @ w[h])
            w[h] = new @ (l @ rt)
    return w


def eval_fast(q, w, H2_I, edges, M, base, g0):
    r, b, c = w.shape
    all_u = decode_u(q, edges)
    one = all_u[:N]
    u = all_u[N:].reshape(r, b, N)
    o = H2_I - w.sum(axis=1)
    P = proj_u(u)
    Y = (w.transpose(0, 2, 1) @ P).reshape(-1, D)
    E = Y.T @ Y - M
    e2 = float(np.linalg.norm(E))
    H = base - unpack(o.ravel() @ Y)
    ev, V = np.linalg.eigh(H)
    idx = linear_sum_assignment(-np.abs(one @ V))[1]
    e1 = float(np.linalg.norm((one.T * ev[idx]) @ one - H))
    lam = float(np.abs(ev).sum() + 0.25 * np.sum((np.abs(w).sum(1) + np.abs(H2_I)) ** 2))
    gap = float(g0 - 2.0 * ev[ev < 0].sum() + 0.5 * np.sum(o * o))
    leff = math.sqrt(gap * (2.0 * lam - gap))
    return dict(e1_mHa=1000 * e1, e2_mHa=1000 * e2, E_gap=gap, Lambda=lam, lambda_eff=leff), E, Y, P, u, one, o


def chart_gradient_batch(q, edges, gu):
    th = q.astype(np.float64) * STEP
    c, s = np.cos(th), np.sin(th)
    u = np.zeros((len(q), N), dtype=np.float64)
    u[:, 0] = 1.0
    amp = np.empty_like(th)
    for k, (a, b) in enumerate(edges):
        amp[:, k] = u[:, a]
        u[:, a], u[:, b] = c[:, k] * amp[:, k], s[:, k] * amp[:, k]
    v = gu.copy()
    g = np.empty_like(th)
    for k in reversed(range(N - 1)):
        a, b = edges[k]
        g[:, k] = amp[:, k] * (c[:, k] * v[:, b] - s[:, k] * v[:, a])
        v[:, a] = c[:, k] * v[:, a] + s[:, k] * v[:, b]
    return g, amp


def analyze_table(label, path, M, base, g0, raw_ref, s_fixed, beta_fixed):
    print(f"\n================ {label} ({path.name}) ================", flush=True)
    with np.load(path, allow_pickle=False) as z:
        q = z["angle_words"].copy()
        w = z["W"].astype(np.float64).copy()
        H2_I = z["H2_I"].astype(np.float64).copy()
        edges = z["tree_edges"].copy()
        brot = int(z["brot"])
    o = H2_I - w.sum(axis=1)
    # 1. Official raw FCIDUMP evaluation
    m_off = dm.evaluate_dfthc_angle_words(
        q, w, o, s_fixed, beta_fixed, raw_ref, brot=brot, tree_edges=edges, energy_upper=ref.UPPER_ENERGY
    )
    print(
        f"OFFICIAL: e1={1000*m_off['error_1']:.6f} mHa, e2={1000*m_off['error_2']:.6f} mHa, "
        f"E_gap={m_off['E_gap']:.9f}, Lambda={m_off['Lambda']:.6f}, lambda_eff={m_off['lambda_eff']:.6f}, "
        f"gap_in_domain={m_off['gap_in_domain']}",
        flush=True,
    )
    # 2. Fast packed evaluation check
    m_fast, E, Y, P, u, one, o = eval_fast(q, w, H2_I, edges, M, base, g0)
    print(
        f"FAST_CHK: diff_e1={abs(m_fast['e1_mHa']-1000*m_off['error_1']):.2e}, "
        f"diff_e2={abs(m_fast['e2_mHa']-1000*m_off['error_2']):.2e}, "
        f"diff_gap={abs(m_fast['E_gap']-m_off['E_gap']):.2e}, "
        f"diff_leff={abs(m_fast['lambda_eff']-m_off['lambda_eff']):.2e}",
        flush=True,
    )

    # 3. Exact W-refit floor directly against M (no tilt, no lambda)
    w_refit = exact_refit_M(u, w, M, sweeps=8)
    Y_ref = (w_refit.transpose(0, 2, 1) @ P).reshape(-1, D)
    e2_refit_mHa = 1000.0 * float(np.linalg.norm(Y_ref.T @ Y_ref - M))
    # Also compute with gap retraction at AIM=3.914912 vs 3.914900
    from chemistry import Chemistry
    chem = Chemistry()
    w_c, o_c, m_c = chem.correct(u, w_refit, iterations=800, spin=100)
    Y_c = (w_c.transpose(0, 2, 1) @ P).reshape(-1, D)
    e2_c_mHa = 1000.0 * float(np.linalg.norm(Y_c.T @ Y_c - M))
    print(
        f"W_EXACT_REFIT_ON_FIXED_Q: raw_e2={e2_refit_mHa:.6f} mHa "
        f"(gain={m_fast['e2_mHa']-e2_refit_mHa:+.6f} mHa), "
        f"after_chem_correct(AIM=3.914912): e2={e2_c_mHa:.6f} mHa, leff={m_c['lambda_eff']:.6f}",
        flush=True,
    )

    # Check gap sensitivity: retracting to 3.914900 vs 3.914912 on current (w, o)
    H_cur = base - unpack(o.ravel() @ Y)
    ev_cur = np.linalg.eigvalsh(H_cur)
    rest_cur = g0 + np.abs(ev_cur).sum() - ev_cur.sum()
    print(f"GAP_DIAG: rest_spectral={rest_cur:.9f}, 0.5*||o||^2={0.5*np.sum(o*o):.9f}, E_gap={rest_cur+0.5*np.sum(o*o):.9f}", flush=True)
    for target_gap in (3.914912, 3.914904, 3.914900):
        ratio = math.sqrt(0.5 * np.sum(o * o) / (target_gap - rest_cur))
        e_dir = o / np.maximum(np.linalg.norm(o, axis=-1, keepdims=True), 1e-30)
        dw = (w @ e_dir[:, :, None]) * e_dir[:, None, :]
        w_t = w + (ratio - 1.0) * dw
        o_t = o / ratio
        Y_t = (w_t.transpose(0, 2, 1) @ P).reshape(-1, D)
        e2_t = 1000.0 * float(np.linalg.norm(Y_t.T @ Y_t - M))
        lam_t = float(np.abs(ev_cur).sum() + 0.25 * np.sum((np.abs(w_t).sum(1) + np.abs(o_t + w_t.sum(1))) ** 2))
        leff_t = math.sqrt(target_gap * (2.0 * lam_t - target_gap))
        print(f"  gap_target={target_gap:.6f} -> ratio={ratio:.7f}, e2={e2_t:.6f} mHa, leff={leff_t:.6f}", flush=True)

    # 4. Spectrum of E = Y^T Y - M
    e_evals = np.linalg.eigvalsh(E)
    abs_ev = np.sort(np.abs(e_evals))[::-1]
    e2_sq = float(np.sum(abs_ev ** 2))
    print(
        f"E_SPECTRUM: e2^2={e2_sq*1e6:.3f} mHa^2; top1={abs_ev[0]*1000:.4f}, top5_frac={np.sum(abs_ev[:5]**2)/e2_sq:.4f}, "
        f"top20_frac={np.sum(abs_ev[:20]**2)/e2_sq:.4f}, top50_frac={np.sum(abs_ev[:50]**2)/e2_sq:.4f}, "
        f"top100_frac={np.sum(abs_ev[:100]**2)/e2_sq:.4f}, pos_eigs_frac={np.sum(e_evals[e_evals>0]**2)/e2_sq:.4f}",
        flush=True,
    )

    # 5. Gradient & Boundary-Clamp Forensic Analysis on q2 = q[N:]
    r, b, c = w.shape
    q2 = q[N:]
    signed_q2 = ((q2.astype(int) + 64) % 128) - 64
    at_lo = signed_q2 == -32
    at_hi = signed_q2 == 31
    at_bound = at_lo | at_hi

    # Exact gradient of f = 0.25 * ||Y^T Y - M||_F^2 w.r.t. theta
    # df/dY = Y @ E; df/dP = W @ (Y @ E)
    gY = (Y @ E).reshape(r, c, D)
    gP = w @ gY  # (r, b, D)
    # Also compensated gP (projected orthogonal to span(P_r))
    K = (u @ u.transpose(0, 2, 1)) ** 2
    invK = np.linalg.inv(K)
    gP_comp = gP - (gP @ P.transpose(0, 2, 1)) @ invK @ P

    def gP_to_gu(gp_arr):
        H_mat = unpack(gp_arr)  # (r, b, N, N)
        # d(p)/du_m = 2 * H_mat @ u
        return 2.0 * np.einsum("rbij,rbj->rbi", H_mat, u).reshape(-1, N)

    gu_raw = gP_to_gu(gP)
    gu_comp = gP_to_gu(gP_comp)
    gt_raw, amp = chart_gradient_batch(q2, edges, gu_raw)
    gt_comp, _ = chart_gradient_batch(q2, edges, gu_comp)

    # Note: gt = d(0.25 * e2^2) / d(theta). Moving theta by dtheta = ±STEP changes e2^2 by 4 * gt * dtheta (first order)
    # Outward-blocked angles: at_lo (-32) with gt > 0 (wants to decrease to -33!), or at_hi (+31) with gt < 0 (wants to increase to +32!)
    blocked_raw = (at_lo & (gt_raw > 0)) | (at_hi & (gt_raw < 0))
    blocked_comp = (at_lo & (gt_comp > 0)) | (at_hi & (gt_comp < 0))
    lin_gain_raw = np.abs(gt_raw) * (4.0 * STEP) * 1e6  # in mHa^2
    lin_gain_comp = np.abs(gt_comp) * (4.0 * STEP) * 1e6

    print(
        f"BOUNDARY_AUDIT: total_angles={q2.size}, at_-32={int(at_lo.sum())}, at_+31={int(at_hi.sum())}, "
        f"blocked_raw={int(blocked_raw.sum())} (max_lin_gain={lin_gain_raw[blocked_raw].max() if blocked_raw.any() else 0:.4f} mHa^2, "
        f"sum_top50={np.sort(lin_gain_raw[blocked_raw])[-50:].sum() if blocked_raw.any() else 0:.4f} mHa^2), "
        f"blocked_comp={int(blocked_comp.sum())} (max_lin_gain={lin_gain_comp[blocked_comp].max() if blocked_comp.any() else 0:.4f} mHa^2, "
        f"sum_top50={np.sort(lin_gain_comp[blocked_comp])[-50:].sum() if blocked_comp.any() else 0:.4f} mHa^2)",
        flush=True,
    )

    # 6. Per-row & per-edge leverage distribution
    row_gnorm_raw = np.linalg.norm(gt_raw, axis=1) * 4 * STEP * 1e6
    row_gnorm_comp = np.linalg.norm(gt_comp, axis=1) * 4 * STEP * 1e6
    edge_gnorm_comp = np.linalg.norm(gt_comp, axis=0) * 4 * STEP * 1e6
    top_rows = np.argsort(-row_gnorm_comp)
    top_edges = np.argsort(-edge_gnorm_comp)
    print(
        f"ROW_LEVERAGE (comp grad norm): total_rows={len(row_gnorm_comp)}, "
        f"top10%={np.sum(row_gnorm_comp[top_rows[:114]]**2)/np.sum(row_gnorm_comp**2):.3f}, "
        f"top25%={np.sum(row_gnorm_comp[top_rows[:286]]**2)/np.sum(row_gnorm_comp**2):.3f}, "
        f"top50%={np.sum(row_gnorm_comp[top_rows[:572]]**2)/np.sum(row_gnorm_comp**2):.3f}",
        flush=True,
    )
    print(
        f"EDGE_LEVERAGE (top 10 edges by comp grad norm): "
        + ", ".join(f"k={int(k)}({edges[k,0]}-{edges[k,1]}):{edge_gnorm_comp[k]:.3f}" for k in top_edges[:10]),
        flush=True,
    )

    # 7. Exact single-angle scan on ALL 1143 rows x 75 angles x {±1, ±2} (NO canonical clamp!)
    # Wait: let's check exact delta e2^2 WITHOUT compensation and WITH compensation for top-200 angles by linear gain + all blocked angles!
    cand_gains = np.abs(gt_comp) * (4.0 * STEP)
    # Test top 400 (row, col) pairs from both comp and blocked
    flat_idx = np.argsort(-cand_gains.ravel())[:300]
    blocked_idx = np.flatnonzero(blocked_comp.ravel())
    if len(blocked_idx) > 200:
        blocked_idx = blocked_idx[np.argsort(-cand_gains.ravel()[blocked_idx])[:200]]
    test_idx = np.unique(np.concatenate([flat_idx, blocked_idx]))

    a_all = (w @ Y.reshape(r, c, D))  # (r, b, D)
    mu_all = np.sum(w * w, axis=-1)   # (r, b)
    h_all = np.sum(a_all * a_all, axis=-1)  # (r, b)

    n_improving_noclamp = 0
    n_improving_blocked = 0
    sum_single_gain_mHa2 = 0.0
    sum_blocked_gain_mHa2 = 0.0
    best_moves = []

    for fidx in test_idx:
        row = int(fidx // 75)
        col = int(fidx % 75)
        ri, bi = divmod(row, b)
        p0 = P[ri, bi]
        a_vec = a_all[ri, bi]
        mu = mu_all[ri, bi]
        h_val = h_all[ri, bi]
        inv_r = invK[ri]
        P_r = P[ri]
        best_df = 0.0
        best_step = 0
        for step in (-2, -1, 1, 2):
            qt = q2[row].copy()
            qt[col] = (int(qt[col]) + step) % 128
            u1 = decode_u(qt[None], edges)[0]
            p1 = proj_u(u1)
            d = p1 - p0
            # With W compensation
            v = (d @ P_r.T) @ inv_r
            den = 1.0 + v[bi]
            if den < 0.05:
                continue
            d_eff = (d - v @ P_r) / den
            Ed = E @ d_eff
            lin = float(Ed @ a_vec)
            dd = float(d_eff @ d_eff)
            ab = float(d_eff @ a_vec)
            dEd = float(Ed @ d_eff)
            df = 4.0 * lin + 2.0 * mu * dEd + 2.0 * h_val * dd + 2.0 * (ab + mu * dd) ** 2 - (mu * dd) ** 2
            if df < best_df:
                best_df = df
                best_step = step
        if best_df < -1e-12:
            n_improving_noclamp += 1
            gain_mHa2 = -best_df * 1e6
            sum_single_gain_mHa2 += gain_mHa2
            is_blk = bool(
                (signed_q2[row, col] == -32 and best_step < 0)
                or (signed_q2[row, col] == 31 and best_step > 0)
            )
            if is_blk:
                n_improving_blocked += 1
                sum_blocked_gain_mHa2 += gain_mHa2
            best_moves.append((gain_mHa2, row, col, int(signed_q2[row, col]), best_step, is_blk))

    best_moves.sort(reverse=True)
    print(
        f"EXACT_SINGLE_PROBE (on {len(test_idx)} angles): improving={n_improving_noclamp}, "
        f"sum_gain={sum_single_gain_mHa2:.4f} mHa^2; boundary_blocked_improving={n_improving_blocked}, "
        f"sum_blocked_gain={sum_blocked_gain_mHa2:.4f} mHa^2",
        flush=True,
    )
    for gm, row, col, sq, stp, blk in best_moves[:12]:
        print(f"  move: row={row:4d} col={col:2d} q={sq:+3d} step={stp:+d} blocked={blk} gain={gm:.5f} mHa^2", flush=True)

    # 8. Also check continuous U comparison (how far is quantized U from continuous input U?)
    cont_path = UPSTREAM / "inputs" / f"{label}.npz"
    if cont_path.exists():
        with np.load(cont_path, allow_pickle=False) as zc:
            uc = zc["U"].reshape(-1, N)
            wc = zc["W"]
        # Compare overlap row-by-row
        dots = np.abs(np.sum(u.reshape(-1, N) * uc, axis=-1))
        ang_dist = np.arccos(np.clip(dots, 0.0, 1.0)) * 180.0 / np.pi
        print(
            f"VS_CONTINUOUS_INPUT: median_angle={np.median(ang_dist):.3f} deg, "
            f"p90={np.percentile(ang_dist,90):.3f} deg, max={np.max(ang_dist):.3f} deg",
            flush=True,
        )

    return dict(
        label=label,
        official=m_off,
        fast=m_fast,
        w_refit_raw_e2_mHa=e2_refit_mHa,
        w_refit_corr_e2_mHa=e2_c_mHa,
        w_refit_corr_leff=m_c["lambda_eff"],
        n_at_bound=int(at_bound.sum()),
        n_blocked_comp=int(blocked_comp.sum()),
        n_improving_single_probe=n_improving_noclamp,
        sum_single_probe_mHa2=sum_single_gain_mHa2,
        n_improving_blocked=n_improving_blocked,
        sum_blocked_mHa2=sum_blocked_gain_mHa2,
    )


def main():
    t0 = time.perf_counter()
    M = np.load(UPSTREAM / "M.npy", mmap_mode="r")
    with np.load(UPSTREAM / "context.npz") as z:
        base = z["base"].astype(np.float64)
        g0 = float(z["g0"])
    f_fix = ref.load_fixed_shifts()
    s_fix = dm.symmetric_from_lower(f_fix["Hsym_lower"], N).astype(np.float64)
    beta_fix = float(f_fix["H1_I"].item()) - 0.5 * float(np.trace(s_fix))
    raw_ref = ref.load_reference(ref.check_fcidump())
    print(f"Loaded FCIDUMP + M.npy in {time.perf_counter()-t0:.2f}s, RSS={peak_rss()/1e6:.1f} MB", flush=True)

    # First quick table of ALL exports (base/one/fit0..3) for 9_127_48 and 9_127_45
    print("\n=== SUMMARY OF ALL #146 EXPORTS (FAST PACKED) ===", flush=True)
    for tag in ("9_127_48", "9_127_45"):
        for suf in ("base", "one", "fit0", "fit1", "fit2", "fit3"):
            p = UPSTREAM / "exports" / f"{tag}_{suf}.npz"
            with np.load(p, allow_pickle=False) as z:
                m, _, _, _, _, _, _ = eval_fast(z["angle_words"], z["W"].astype(float), z["H2_I"].astype(float), z["tree_edges"], M, base, g0)
            print(
                f"  {tag}_{suf:4s}: e1={m['e1_mHa']:.6f}, e2={m['e2_mHa']:.6f}, "
                f"gap={m['E_gap']:.9f}, lam={m['Lambda']:.4f}, leff={m['lambda_eff']:.6f}",
                flush=True,
            )

    res = {}
    res["9_127_48"] = analyze_table("9_127_48", UPSTREAM / "exports" / "9_127_48_fit2.npz", M, base, g0, raw_ref, s_fix, beta_fix)
    res["9_127_45"] = analyze_table("9_127_45", UPSTREAM / "exports" / "9_127_45_fit2.npz", M, base, g0, raw_ref, s_fix, beta_fix)
    print(f"\nDONE in {time.perf_counter()-t0:.2f}s, Peak RSS = {peak_rss()/1e6:.1f} MB", flush=True)
    (OUT_DIR / "phase1_forensics.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
