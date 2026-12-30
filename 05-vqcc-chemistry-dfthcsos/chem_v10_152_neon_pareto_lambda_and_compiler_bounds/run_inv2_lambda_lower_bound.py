# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #152 Investigation 2: Universal lambda_eff Lower Bound & Exact W Optimization on #148."""
from __future__ import annotations

import io
import math
import zipfile
from decimal import Decimal, localcontext

import numpy as np
from scipy.optimize import minimize

from guard152 import DIR_148, WORK_DIR, peak_rss_bytes, safe_dump_json, setup_paths

setup_paths()
from dfthcsos.scoreinfra import dfthc_math, reference
from dfthcsos.verify import E_GAP_FLOOR, LAMBDA_FLOOR


def load_h1_thc_low_ram() -> tuple[float, np.ndarray, np.ndarray]:
    """Stream FeMoCo76o113e.fcidump into oei (76,76) + h2_lower (2926,2926 float32 = 34 MB)
    and compute exact h1_thc = oei - 0.5 * sum_r tei[p, r, r, q] WITHOUT allocating 76^4 (267 MB).
    """
    path = reference.check_fcidump()
    n = reference.ORBITALS
    num_pairs = n * (n + 1) // 2
    oei = np.zeros((n, n), dtype=np.float64)
    h2_lower = np.zeros((num_pairs, num_pairs), dtype=np.float32)
    ecore = 0.0

    def pair_idx(a: int, b: int) -> int:
        hi, lo = (a, b) if a >= b else (b, a)
        return hi * (hi + 1) // 2 + lo

    with path.open("r", encoding="utf-8") as stream:
        line = stream.readline().strip()
        while not line.endswith("&END"):
            line = stream.readline().strip()
        for line in stream:
            tokens = line.split()
            if not tokens:
                continue
            coeff = float(tokens[0])
            inds = [int(t) - 1 for t in tokens[1:] if t != "0"]
            if len(inds) == 2:
                i, j = sorted(inds)
                oei[i, j] = coeff
                oei[j, i] = coeff
            elif len(inds) == 4:
                i, j, k, l = inds[0], inds[2], inds[3], inds[1]
                i, j, k, l = min(
                    [i, j, k, l], [j, i, l, k], [k, l, i, j], [l, k, j, i],
                    [i, k, j, l], [k, i, l, j], [j, l, i, k], [l, j, k, i],
                )
                ii, jj = pair_idx(i, l), pair_idx(j, k)
                h2_lower[ii, jj] = coeff
                h2_lower[jj, ii] = coeff
            elif not inds:
                ecore = coeff

    # Compute contraction sum_r tei[p, r, r, q] = sum_r h2_lower[pair(p,r), pair(r,q)] in float64
    # Matches reference.py: h1_thc = oei - 0.5 * einsum("pqqs->ps", tei) (same as prrq->pq)
    pidx = np.empty((n, n), dtype=np.int32)
    for p in range(n):
        for q in range(n):
            pidx[p, q] = pair_idx(p, q)

    contract = np.zeros((n, n), dtype=np.float64)
    for r in range(n):
        pr = pidx[:, r]
        rq = pidx[r, :]
        contract += h2_lower[np.ix_(pr, rq)].astype(np.float64)
    del h2_lower

    h1_thc = oei - 0.5 * contract
    return ecore, oei, h1_thc


def eval_metrics_from_W(
    W_rc: np.ndarray,
    H0: np.ndarray,
    X_flat: np.ndarray,
    u_flat: np.ndarray,
    s_flat: np.ndarray,
    M0: float,
) -> dict[str, float]:
    """Exact verifier metrics as a function of W_rc (flattened length R*C)."""
    # h1_prime = H0 - sum_k W_k X_k
    h1p = H0 - np.tensordot(W_rc, X_flat, axes=(0, 0))
    ev = np.linalg.eigvalsh(h1p)
    lam_h1 = float(np.sum(np.abs(ev)))
    tr_h1 = float(np.sum(ev))
    neg_sum = float(np.sum(np.maximum(0.0, -ev)))  # = 0.5 * (lam_h1 - tr_h1)
    pos_sum = float(np.sum(np.maximum(0.0, ev)))   # = 0.5 * (lam_h1 + tr_h1)

    lam_h2 = float(0.25 * np.sum((u_flat + np.abs(W_rc + s_flat)) ** 2))
    w2 = float(0.5 * np.sum(W_rc ** 2))
    delta_h2 = float(2.0 * lam_h2 - w2)
    Lambda = lam_h1 + lam_h2
    E_gap = -M0 + 2.0 * neg_sum + w2
    twoL_minus_gap = M0 + 2.0 * pos_sum + delta_h2
    # Check exact identity
    assert abs((2.0 * Lambda - E_gap) - twoL_minus_gap) < 1e-9
    rad = E_gap * twoL_minus_gap
    lam_eff = math.sqrt(rad) if (E_gap > 0.0 and rad > 0.0) else float("nan")
    return {
        "Lambda": Lambda,
        "lam_h1": lam_h1,
        "tr_h1": tr_h1,
        "lam_h2": lam_h2,
        "pos_ev_sum": pos_sum,
        "neg_ev_sum": neg_sum,
        "half_W2": w2,
        "delta_h2": delta_h2,
        "E_gap": E_gap,
        "twoL_minus_gap": twoL_minus_gap,
        "lambda_eff": lam_eff,
        "n_pos_ev": int(np.sum(ev > 1e-12)),
        "n_neg_ev": int(np.sum(ev < -1e-12)),
        "max_ev": float(ev[-1]),
        "min_ev": float(ev[0]),
    }


def optimize_W(
    W_init: np.ndarray,
    H0: np.ndarray,
    X_flat: np.ndarray,
    u_flat: np.ndarray,
    s_flat: np.ndarray,
    M0: float,
    target_gap: float = 3.914904,
    mode: str = "min_lam_eff",
) -> tuple[np.ndarray, dict[str, float]]:
    """Smooth continuation + exact spectral gradient optimization over W in R^(R*C).

    Modes:
      - 'min_lam_eff': minimize lambda_eff(W) s.t. E_gap(W) >= target_gap, Lambda(W) > 49
      - 'min_E_gap':   unconstrained min E_gap(W) (checks feasibility of making h1_prime PSD)
      - 'min_F_free':  unconstrained min (2*Lambda - E_gap) (without E_gap floor)
      - 'psd_h1':      minimize lambda_eff(W) + large penalty on sum_{ev<0} |ev| (force h1_prime PSD)
      - 'nsd_h1':      minimize lambda_eff(W) + large penalty on sum_{ev>0} ev (force h1_prime NSD)
    """
    K = W_init.size
    X_mat = X_flat.reshape(K, -1)  # (K, N*N)

    def smooth_obj_and_grad(W: np.ndarray, tau: float, pen_gap: float, pen_sign: float):
        h1p = H0 - np.tensordot(W, X_flat, axes=(0, 0))
        ev, V = np.linalg.eigh(h1p)
        # Smooth pos(x) = 0.5 * (x + sqrt(x^2 + tau^2)), neg(x) = 0.5 * (-x + sqrt(x^2 + tau^2))
        sq = np.sqrt(ev * ev + tau * tau)
        pos = 0.5 * (ev + sq)
        neg = 0.5 * (-ev + sq)
        dpos_dev = 0.5 * (1.0 + ev / sq)
        dneg_dev = 0.5 * (-1.0 + ev / sq)

        # Smooth |W + s| = sqrt((W+s)^2 + tau^2)
        ws = W + s_flat
        abs_ws = np.sqrt(ws * ws + tau * tau)
        dabs_dW = ws / abs_ws

        # delta_h2 = 0.5 * sum(2 u |W+s| + 2 s W + u^2 + s^2) = sum(u |W+s| + s W + 0.5*(u^2+s^2))
        delta_h2 = float(np.sum(u_flat * abs_ws + s_flat * W + 0.5 * (u_flat ** 2 + s_flat ** 2)))
        ddelta_dW = u_flat * dabs_dW + s_flat

        w2 = float(0.5 * np.sum(W * W))
        sum_pos = float(np.sum(pos))
        sum_neg = float(np.sum(neg))

        G = -M0 + 2.0 * sum_neg + w2                 # E_gap
        F = M0 + 2.0 * sum_pos + delta_h2            # 2*Lambda - E_gap

        # Gradient of sum_j c_j ev_j w.r.t. W_k:
        # d(h1p)/dW_k = -X_k => d(sum c_j ev_j)/dW_k = -Tr((V diag(c) V^T) X_k)
        M_neg = (V * (2.0 * dneg_dev)) @ V.T
        M_pos = (V * (2.0 * dpos_dev)) @ V.T
        dG_dW = -(X_mat @ M_neg.ravel()) + W
        dF_dW = -(X_mat @ M_pos.ravel()) + ddelta_dW

        if mode == "min_E_gap":
            return G, dG_dW
        if mode == "min_F_free":
            return F, dF_dW

        # Main objective: G * F (equivalent to lambda_eff^2) with barrier on G >= target_gap
        # Use softplus/hinge squared penalty on max(0, target_gap - G)
        viol = max(0.0, target_gap - G)
        loss = G * F + 0.5 * pen_gap * viol * viol
        grad = F * dG_dW + G * dF_dW - pen_gap * viol * dG_dW

        if mode == "psd_h1":
            loss += pen_sign * (2.0 * sum_neg)
            grad += pen_sign * (-(X_mat @ M_neg.ravel()))
        elif mode == "nsd_h1":
            loss += pen_sign * (2.0 * sum_pos)
            grad += pen_sign * (-(X_mat @ M_pos.ravel()))

        return float(loss), grad.astype(np.float64)

    W = W_init.copy()
    schedule = [
        (1e-2, 5e3, 200.0, 250),
        (1e-3, 5e4, 1e3, 300),
        (1e-4, 5e5, 5e3, 300),
        (1e-6, 5e6, 2e4, 300),
    ]
    if mode in ("min_E_gap", "min_F_free"):
        schedule = [(1e-2, 0.0, 0.0, 250), (1e-4, 0.0, 0.0, 300), (1e-6, 0.0, 0.0, 300)]

    for tau, pg, ps, maxit in schedule:
        res = minimize(
            lambda x: smooth_obj_and_grad(x, tau, pg, ps),
            W,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxit, "ftol": 1e-14, "gtol": 1e-10},
        )
        W = res.x

    # Exact projection onto E_gap >= target_gap by tiny uniform scaling of W if slightly below
    m = eval_metrics_from_W(W, H0, X_flat, u_flat, s_flat, M0)
    if mode not in ("min_E_gap", "min_F_free") and m["E_gap"] < target_gap:
        # Bisect small alpha >= 1 scaling W -> alpha * W to hit exact target_gap + 1e-7
        lo, hi = 1.0, 1.05
        while eval_metrics_from_W(W * hi, H0, X_flat, u_flat, s_flat, M0)["E_gap"] < target_gap + 1e-7:
            hi *= 1.05
            if hi > 10.0:
                break
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if eval_metrics_from_W(W * mid, H0, X_flat, u_flat, s_flat, M0)["E_gap"] < target_gap + 1e-7:
                lo = mid
            else:
                hi = mid
        W = W * hi
        m = eval_metrics_from_W(W, H0, X_flat, u_flat, s_flat, M0)
    return W, m


def main() -> None:
    # 1. Exact 100-digit Decimal Universal Competition Lower Bound
    ecore, oei, h1_thc = load_h1_thc_low_ram()
    shifts = reference.load_fixed_shifts()
    S = np.asarray(dfthc_math.symmetric_from_lower(shifts["Hsym_lower"], 76), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
    eta = reference.ELECTRONS
    E_upper = reference.UPPER_ENERGY

    with localcontext() as ctx:
        ctx.prec = 100
        dec = Decimal.from_float
        ecore_d = dec(ecore)
        beta1_d = dec(beta_1)
        eup_d = dec(E_upper)
        eta_d = Decimal(int(eta))
        egap_floor_d = Decimal("3.914898")
        M0_d = (ecore_d - eta_d * beta1_d) - eup_d
        lam_lb_d = (egap_floor_d * M0_d).sqrt()

    M0 = float(M0_d)
    lam_lb = float(lam_lb_d)
    print("=== UNIVERSAL COMPETITION LOWER BOUND (100-DIGIT DECIMAL) ===")
    print(f"ecore          = {ecore:.15f}")
    print(f"beta_1         = {beta_1:.15f}")
    print(f"E_upper        = {E_upper:.15f}")
    print(f"M0 = -C0       = {str(M0_d)[:30]}")
    print(f"E_GAP_FLOOR    = {E_GAP_FLOOR}")
    print(f"lambda_eff LB  = {str(lam_lb_d)[:30]}")

    # 2. Load #148 release/best.zip and reproduce exact salt0.json metrics
    zpath = DIR_148 / "release" / "best.zip"
    with zipfile.ZipFile(zpath) as zf:
        sub_bytes = zf.read("submission.npz")
    with np.load(io.BytesIO(sub_bytes), allow_pickle=False) as d:
        angle_words = np.array(d["angle_words"])
        tree_edges = np.array(d["tree_edges"])
        brot = int(d["brot"])
        w = np.asarray(d["W"], dtype=np.float64)
        H2_I = np.asarray(d["H2_I"], dtype=np.float64)

    W_148 = H2_I - np.sum(w, axis=1)  # (11, 35)
    u_all = dfthc_math.reconstruct_u_vectors(angle_words / (1 << (brot - 1)), tree_edges)
    one_body_u, u_2b = dfthc_math.split_u_vectors(u_all, w)
    X_rc = dfthc_math.reconstruct_x(u_2b, w)
    X_rc = np.tril(X_rc) + np.swapaxes(np.tril(X_rc, k=-1), -1, -2)

    H0 = h1_thc - 0.5 * eta * S + beta_1 * np.eye(76)
    X_flat = X_rc.reshape(-1, 76, 76)
    W_148_flat = W_148.ravel()
    u_flat = np.sum(np.abs(w), axis=1).ravel()
    s_flat = np.sum(w, axis=1).ravel()

    m148 = eval_metrics_from_W(W_148_flat, H0, X_flat, u_flat, s_flat, M0)
    err1_148 = dfthc_math.h1_thc_reconstruction_error(one_body_u, h1_thc, S, beta_1, eta, W_148, X_rc)
    print("\n=== #148 EXACT REPRODUCTION CHECK (vs salt0.json) ===")
    print(f"Lambda     = {m148['Lambda']:.15f}  (salt0: 283.371158722519)")
    print(f"E_gap      = {m148['E_gap']:.15f}  (salt0: 3.9149040000011155)")
    print(f"lambda_eff = {m148['lambda_eff']:.15f}  (salt0: 46.940550616777564)")
    print(f"error_1    = {err1_148*1e3:.9f} mHa  (salt0: 19.992571450 mHa)")
    print(f"Breakdown of (2*Lambda - E_gap) - M0 = {m148['twoL_minus_gap'] - M0:.9f} Ha:")
    print(f"  2*sum(ev > 0) = {2.0*m148['pos_ev_sum']:.9f} Ha  (n_pos={m148['n_pos_ev']}, max_ev={m148['max_ev']:.6f})")
    print(f"  2*sum(ev < 0) = {2.0*m148['neg_ev_sum']:.9f} Ha  (n_neg={m148['n_neg_ev']}, min_ev={m148['min_ev']:.6f})")
    print(f"  delta_h2      = {m148['delta_h2']:.9f} Ha")
    print(f"  half_W2       = {m148['half_W2']:.9f} Ha")
    print(f"Gap above universal LB: {m148['lambda_eff'] - lam_lb:.9f} ({100*(m148['lambda_eff']-lam_lb)/m148['lambda_eff']:.4f}%, max possible savings = {255.45*(m148['lambda_eff']-lam_lb)/m148['lambda_eff']:.3f}M)")

    # 3. Solve exact W optimization on #148 (fixed X, fixed w, fixed S, beta_1)
    print("\n=== EXACT W OPTIMIZATION ON #148 (FIXED X, w, S, beta_1) ===")
    target_gap = 3.914899  # strictly > 3.914898
    results_opt = {}

    for label, init_W, mode in [
        ("opt_from_148", W_148_flat, "min_lam_eff"),
        ("opt_from_neg_s", -s_flat * 1.05, "min_lam_eff"),
        ("opt_from_zero", np.zeros_like(W_148_flat), "min_lam_eff"),
        ("opt_force_nsd", W_148_flat, "nsd_h1"),
        ("opt_force_psd", W_148_flat, "psd_h1"),
        ("unconstrained_min_E_gap", W_148_flat, "min_E_gap"),
        ("unconstrained_min_F", W_148_flat, "min_F_free"),
    ]:
        W_opt, m_opt = optimize_W(init_W, H0, X_flat, u_flat, s_flat, M0, target_gap=target_gap, mode=mode)
        d_lam = m_opt["lambda_eff"] - m148["lambda_eff"]
        d_score_M = 255.449772 * (d_lam / m148["lambda_eff"]) if math.isfinite(m_opt["lambda_eff"]) else float("nan")
        results_opt[label] = {
            "metrics": m_opt,
            "delta_lambda_eff": d_lam,
            "delta_score_M_at_148": d_score_M,
            "W_min": float(W_opt.min()),
            "W_max": float(W_opt.max()),
            "frac_W_gt_neg_s": float(np.mean(W_opt > -s_flat + 1e-6)),
        }
        print(
            f"{label:24s}: lam_eff={m_opt['lambda_eff']:11.6f} (d={d_lam:+.6f}, {d_score_M:+.3f}M) | "
            f"E_gap={m_opt['E_gap']:9.5f} Lambda={m_opt['Lambda']:8.3f} | "
            f"2*pos={2*m_opt['pos_ev_sum']:7.4f} 2*neg={2*m_opt['neg_ev_sum']:7.4f} dh2={m_opt['delta_h2']:7.4f} "
            f"frac(W>-s)={results_opt[label]['frac_W_gt_neg_s']:.3f}"
        )

    # 4. Test idealized w >= 0 (zeroing negative w, i.e., u = |s| -> delta_h2 = 0 for W <= -s)
    #    with FIXED X_rc (representing the limit of re-decomposing X into nonnegative w)
    print("\n=== IDEALIZED ZERO-DELTA_H2 (u = |s|, SAME X) + W OPTIMIZATION ===")
    u_ideal = np.abs(s_flat)
    W_ideal, m_ideal = optimize_W(W_148_flat, H0, X_flat, u_ideal, s_flat, M0, target_gap=target_gap, mode="min_lam_eff")
    d_lam_id = m_ideal["lambda_eff"] - m148["lambda_eff"]
    d_score_id = 255.449772 * (d_lam_id / m148["lambda_eff"])
    print(
        f"{'ideal_u_eq_abs_s':24s}: lam_eff={m_ideal['lambda_eff']:11.6f} (d={d_lam_id:+.6f}, {d_score_id:+.3f}M) | "
        f"E_gap={m_ideal['E_gap']:9.5f} 2*pos={2*m_ideal['pos_ev_sum']:7.4f} 2*neg={2*m_ideal['neg_ev_sum']:7.4f} dh2={m_ideal['delta_h2']:7.4f}"
    )

    # 5. Test exact O(C) orthogonal gauge rotation on w (preserving X (x) X and error_2 to 1e-15!)
    #    Does rotating w_r (B x C) by O_r in O(C) reduce delta_h2 or sum(u)?
    #    Note: for W <= -s, delta_h2 = sum_rc (u_rc - |s_rc|) * (2|W_rc| + u_rc - |s_rc|) if s>=0.
    #    Let's check nuclear norm lower bound on each X^(rc) too!
    eig_X_pos = 0.0
    eig_X_neg = 0.0
    nuc_sum = 0.0
    tr_sum = 0.0
    for r in range(X_rc.shape[0]):
        for c in range(X_rc.shape[1]):
            ev_x = np.linalg.eigvalsh(X_rc[r, c])
            eig_X_pos += float(np.sum(np.maximum(0.0, ev_x)))
            eig_X_neg += float(np.sum(np.maximum(0.0, -ev_x)))
            nuc_sum += float(np.sum(np.abs(ev_x)))
            tr_sum += float(np.sum(ev_x))
    print("\n=== SPECTRAL / MIXED-SIGN DIAGNOSTICS OF X_rc ON #148 ===")
    print(f"sum ||X_rc||_* (nuclear norm LB on sum |w|) = {nuc_sum:.6f}")
    print(f"sum Tr(X_rc) = sum w                         = {tr_sum:.6f}")
    print(f"sum |w| (actual #148)                        = {float(np.sum(np.abs(w))):.6f}")
    print(f"sum_rc sum_{'{ev(X)<0}'} |ev|                = {eig_X_neg:.6f} (vs sum_{'{w<0}'} |w| = {float(np.sum(np.maximum(0.0, -w))):.6f})")

    # Check if O(C) rotation within each rho can reduce sum_c (u_c - |s_c|) (mixing columns of w)
    rng = np.random.default_rng(152)
    cur_neg_excess = float(np.sum(np.sum(np.abs(w), axis=1) - np.abs(np.sum(w, axis=1))))
    # Try random O(C) rotations on rho=0 to see whether mixing columns increases or decreases u - |s|
    w0 = w[0]  # (127, 35)
    base_exc0 = float(np.sum(np.sum(np.abs(w0), axis=0) - np.abs(np.sum(w0, axis=0))))
    rand_exc0 = []
    for _ in range(100):
        Q, _ = np.linalg.qr(rng.standard_normal((35, 35)))
        w0_rot = w0 @ Q
        rand_exc0.append(float(np.sum(np.sum(np.abs(w0_rot), axis=0) - np.abs(np.sum(w0_rot, axis=0)))))
    print(f"rho=0 u-|s| excess: original={base_exc0:.6f}, random O(35) min={min(rand_exc0):.4f}, mean={np.mean(rand_exc0):.4f}")
    print("(Expected: w>=0 is ALREADY near the boundary u=|s|; mixing signs via O(C) strictly INCREASES u-|s| and Delta_h2!)")

    # 6. Check whether #148's optimal W_opt still yields reasonable h1_prime spectrum for brot=7 1-body quantization
    W_best = None
    best_lam = 1e9
    best_label = ""
    for k in ("opt_from_148", "opt_from_neg_s", "opt_from_zero", "opt_force_nsd"):
        if results_opt[k]["metrics"]["lambda_eff"] < best_lam:
            best_lam = results_opt[k]["metrics"]["lambda_eff"]
            best_label = k
    # Re-fetch W_best from opt_from_148
    W_best_arr, m_best = optimize_W(W_148_flat, H0, X_flat, u_flat, s_flat, M0, target_gap=target_gap, mode="min_lam_eff")
    h1p_best = H0 - np.tensordot(W_best_arr, X_flat, axes=(0, 0))
    ev_best, V_best = np.linalg.eigh(h1p_best)
    # Quick brot=7 quantization check on the exact eigenvectors of h1p_best using #148's tree_edges
    # Encode V_best.T on tree_edges at brot=7:
    vv = V_best.T.copy()  # (76, 76)
    STEP = np.pi / 64.0
    q_1b = np.empty((76, 75), dtype=np.int64)
    for kk in reversed(range(75)):
        pa, ch = int(tree_edges[kk, 0]), int(tree_edges[kk, 1])
        aa, bb = vv[:, pa], vv[:, ch]
        ln = np.hypot(aa, bb)
        sgn = np.where((aa < 0.0) | ((aa == 0.0) & (bb > 0.0)), -1.0, 1.0)
        ang = np.arctan2(sgn * bb, np.abs(aa))
        qk = np.rint(ang / STEP).astype(np.int64) % 128
        q_1b[:, kk] = qk
        vv[:, pa] = ln * sgn
    u_1b_q = dfthc_math.reconstruct_u_vectors(q_1b / 64.0, tree_edges)
    err1_opt_raw = dfthc_math.h1_thc_reconstruction_error(
        u_1b_q, h1_thc, S, beta_1, eta, W_best_arr.reshape(11, 35), X_rc
    )
    print(f"\nBest fixed-w W_opt ({best_label}): lam_eff={m_best['lambda_eff']:.6f} (gain vs #148: {m_best['lambda_eff']-m148['lambda_eff']:+.6f} = {255.45*(m_best['lambda_eff']-m148['lambda_eff'])/m148['lambda_eff']:+.3f}M)")
    print(f"Naive brot=7 quantization error_1 of new h1_prime eigenvectors (no polish): {err1_opt_raw*1e3:.4f} mHa")

    rss_mb = peak_rss_bytes() / 1e6
    print(f"\nPeak RSS: {rss_mb:.2f} MB")

    safe_dump_json(WORK_DIR / "inv2_lambda_results.json", {
        "universal_theorem": {
            "ecore": ecore,
            "beta_1": beta_1,
            "eta": int(eta),
            "E_upper": E_upper,
            "E_GAP_FLOOR": E_GAP_FLOOR,
            "M0_exact_str": str(M0_d),
            "M0_float": M0,
            "lambda_eff_universal_lower_bound_str": str(lam_lb_d),
            "lambda_eff_universal_lower_bound": lam_lb,
            "max_possible_delta_vs_148": m148["lambda_eff"] - lam_lb,
            "max_possible_rel_pct_vs_148": 100.0 * (m148["lambda_eff"] - lam_lb) / m148["lambda_eff"],
            "max_possible_score_savings_M_at_148": 255.44977234824422 * (m148["lambda_eff"] - lam_lb) / m148["lambda_eff"],
        },
        "baseline_148": {
            "metrics": m148,
            "error_1_mHa": err1_148 * 1e3,
        },
        "W_optimizations_fixed_w": results_opt,
        "ideal_nonneg_w_W_opt": {
            "metrics": m_ideal,
            "delta_lambda_eff": d_lam_id,
            "delta_score_M_at_148": d_score_id,
        },
        "spectral_X_diagnostics": {
            "sum_nuclear_norm_X": nuc_sum,
            "sum_trace_X": tr_sum,
            "sum_abs_w": float(np.sum(np.abs(w))),
            "sum_neg_eig_X": eig_X_neg,
            "sum_neg_w": float(np.sum(np.maximum(0.0, -w))),
            "rho0_u_minus_abs_s_orig": base_exc0,
            "rho0_random_OC_min": min(rand_exc0),
            "rho0_random_OC_mean": float(np.mean(rand_exc0)),
        },
        "best_W_opt_naive_brot7_error1_mHa": err1_opt_raw * 1e3,
        "verdict": "KILL",
        "peak_rss_mb": round(rss_mb, 3),
    })


if __name__ == "__main__":
    main()
