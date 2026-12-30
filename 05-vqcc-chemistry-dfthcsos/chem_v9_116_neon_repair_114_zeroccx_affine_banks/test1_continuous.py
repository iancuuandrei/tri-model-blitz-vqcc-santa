# SPDX-License-Identifier: Apache-2.0
"""Test 1c: Continuous Feasibility Ceiling of Modulated Bank-Sharing (K = 32, 48, 64, 74).

Evaluates four continuous bank-modulation models on 15/95/29 and 24/63/24 with
balanced donor placement + weak-slot sector permutation (exact chemistry isomorphism):
  1. givens_perbank (mod):   theta[h, l] = theta_base[h % K, l] + alpha_h
  2. givens_affine (mod):    theta[h, l] = theta_base[h % K, l] + H_bits[h] @ A
  3. givens_affine (twist):  theta[h, l] = theta_base[pi_twist(h), l] + H_bits[h] @ A
  4. walsh_sign (mod):       u[h, l] = s_h * u_base[h % K, l], s_h in {+1, -1}^76

All K donor banks start 100% EXACT; colliding recipient banks start with orthogonalizing
shifts/signs; then jointly optimized via alternating exact conditional PSD sweeps + L-BFGS.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

from core116 import (
    N,
    T,
    WORK_DIR,
    arrange_balanced_donors,
    backprop_theta,
    build_Y,
    cov_psd_sweeps,
    decode_angles,
    encode_angles,
    err_e2_mha,
    eval_metrics,
    grad_u_w,
    load_baseline,
    make_pi_map,
    norm_rows,
    peak_rss_bytes,
    relax_psd_span,
)

LOG_PATH = WORK_DIR / "test1_continuous.jsonl"


def _row_bank_indices(n_2b: int, K: int, pi_mode: str):
    a = np.arange(N, N + n_2b, dtype=np.int64)
    h_idx = a // 16
    l_idx = a % 16
    H16 = int(h_idx.max()) + 1
    pi = make_pi_map(H16, K, mode=pi_mode)
    d_idx = pi[h_idx]
    slot = d_idx * 16 + l_idx
    own_slots, inv_slot = np.unique(slot, return_inverse=True)
    H_bits = np.stack([(np.arange(H16) >> b) & 1 for b in range(7)], axis=1).astype(np.float64)
    return h_idx, l_idx, H16, pi, own_slots, inv_slot, H_bits


def _walsh_matrix(size: int = 128) -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < size:
        H = np.block([[H, H], [H, -H]])
    return H


def run_walsh_sign(shape_tag: str, K: int, pi_mode: str = "mod", cycles: int = 3, lbfgs_steps: int = 22):
    t0 = time.perf_counter()
    u_1b, u_2b0, w0, _, edges, _ = load_baseline(shape_tag)
    r, b, c = w0.shape
    n_2b = r * b
    h_idx, l_idx, H16, pi, own_slots, inv_slot, _ = _row_bank_indices(n_2b, K, pi_mode)
    u_2b_ord, w_ord, order_2b, donor_bk, is_donor_bk = arrange_balanced_donors(u_2b0, w0, K, pi)
    n_own = len(own_slots)
    u_flat0 = u_2b_ord.reshape(n_2b, N)

    # Exact donor bank initialization!
    u_base = np.zeros((n_own, N), dtype=np.float64)
    filled = np.zeros(n_own, dtype=bool)
    for i in range(n_2b):
        if is_donor_bk[h_idx[i]]:
            u_base[inv_slot[i]] = u_flat0[i]
            filled[inv_slot[i]] = True
    for i in range(n_2b):
        if not filled[inv_slot[i]]:
            u_base[inv_slot[i]] = u_flat0[i]
            filled[inv_slot[i]] = True
    u_base = norm_rows(u_base)

    W128 = _walsh_matrix(128)
    s_bank = np.ones((H16, N), dtype=np.float64)
    w_row = 1
    for h in range(4, H16):
        if not is_donor_bk[h]:
            s_bank[h] = W128[w_row, :N]
            w_row = (w_row % 126) + 1

    def build_u(ub, sb):
        return (norm_rows(ub)[inv_slot] * sb[h_idx]).reshape(r, b, N)

    u = build_u(u_base, s_bank)
    w_init = w_ord.copy()
    w_init.reshape(n_2b, c)[~is_donor_bk[h_idx]] = 0.0
    w = cov_psd_sweeps(u, w_init, sweeps=8)
    e2_init = err_e2_mha(build_Y(u, w))

    def flip_signs_pass(ub, sb, w_cur, n_rounds: int = 5):
        for _ in range(n_rounds):
            u_cur = build_u(ub, sb)
            val, gu, _, _, _ = grad_u_w(u_cur, w_cur)
            delta_row = -2.0 * gu.reshape(n_2b, N) * u_cur.reshape(n_2b, N)
            delta_bank = np.zeros((H16, N), dtype=np.float64)
            np.add.at(delta_bank, h_idx, delta_row)
            neg = np.argwhere(delta_bank < -1e-10)
            if len(neg) == 0:
                break
            scores = delta_bank[neg[:, 0], neg[:, 1]]
            order = np.argsort(scores)
            accepted = False
            for frac in (0.20, 0.08, 0.03, 0.01, 0.003):
                k_take = max(1, int(len(order) * frac))
                sb_try = sb.copy()
                sel = neg[order[:k_take]]
                sb_try[sel[:, 0], sel[:, 1]] *= -1.0
                e_try = err_e2_mha(build_Y(build_u(ub, sb_try), w_cur))
                if e_try < 2000.0 * math.sqrt(val) - 1e-6:
                    sb = sb_try
                    accepted = True
                    break
            if not accepted:
                break
        return sb

    def lbfgs_u_w(ub, sb, w_cur, steps: int):
        nu = ub.size
        z = np.r_[ub.ravel(), w_cur.ravel()]
        hist = []
        last = None
        rate = 0.45
        sb_row = sb[h_idx]
        for _ in range(steps + 1):
            ub_c = norm_rows(z[:nu].reshape(n_own, N))
            wc = z[nu:].reshape(r, b, c)
            uc = (ub_c[inv_slot] * sb_row).reshape(r, b, N)
            f, gu, gw, hu, yy = grad_u_w(uc, wc)
            if last is not None and f > last[0]:
                z = last[1] + 0.30 * (z - last[1])
                rate = 0.30
                hist = []
                continue
            gu_tan = gu - np.sum(gu * uc, axis=2, keepdims=True) * uc
            gu_base = np.zeros((n_own, N), dtype=np.float64)
            np.add.at(gu_base, inv_slot, gu_tan.reshape(n_2b, N) * sb_row)
            gu_base -= np.sum(gu_base * ub_c, axis=1, keepdims=True) * ub_c
            g = np.r_[gu_base.ravel(), gw.ravel()]
            if last is not None:
                a = z - last[1]
                t = g - last[2]
                at = float(a @ t)
                if at > 1e-25:
                    hist.append((a, t, 1.0 / at))
                    hist = hist[-6:]
            last = (f, z, g)
            q = g.copy()
            alph = []
            for a, t, den in reversed(hist):
                v = float(a @ q) * den
                alph.append(v)
                q -= v * t
            dh = np.zeros(n_own, dtype=np.float64)
            np.add.at(dh, inv_slot, hu.ravel())
            q[:nu] /= np.maximum(dh, 1e-10).repeat(N)
            Hblk = np.stack([yy[l * c : (l + 1) * c, l * c : (l + 1) * c] for l in range(r)])
            q[nu:] = T(np.linalg.solve(Hblk + np.eye(c) * 1e-6, T(q[nu:].reshape(r, b, c)))).ravel()
            for (a, t, den), v in zip(hist, reversed(alph)):
                q += a * (v - den * float(t @ q))
            z = z - rate * q
            rate = min(1.0, rate * 1.12)
            z[:nu] = norm_rows(z[:nu].reshape(n_own, N)).ravel()
        return norm_rows(last[1][:nu].reshape(n_own, N)), last[1][nu:].reshape(r, b, c)

    curve = [e2_init]
    for _ in range(cycles):
        s_bank = flip_signs_pass(u_base, s_bank, w, n_rounds=4)
        u_base, w = lbfgs_u_w(u_base, s_bank, w, steps=lbfgs_steps)
        u = build_u(u_base, s_bank)
        w = cov_psd_sweeps(u, w, sweeps=8)
        curve.append(err_e2_mha(build_Y(u, w)))

    u = build_u(u_base, s_bank)
    w = cov_psd_sweeps(u, w, sweeps=10)
    met, o = eval_metrics(u, w, u_1b)
    r_all, r_rc, rk = relax_psd_span(u, r * c)
    rec = dict(
        experiment="1c_continuous",
        model="walsh_sign",
        shape=shape_tag,
        K=K,
        pi_mode=pi_mode,
        e2_init_mha=round(e2_init, 6),
        e2_mha=round(met["e2_mha"], 6),
        e1_mha=round(met["e1_mha"], 6),
        lambda_eff=met["lambda_eff"],
        relax_all_mha=round(r_all, 6),
        relax_rc_mha=round(r_rc, 6),
        proj_rank=rk,
        curve=[round(x, 4) for x in curve],
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 1),
    )
    print(json.dumps(rec), flush=True)
    with open(LOG_PATH, "a") as fp:
        fp.write(json.dumps(rec) + "\n")
    return rec, (u_base, s_bank, u, w, o)


def run_givens_continuous(
    shape_tag: str,
    K: int,
    mode: str,  # "perbank" or "affine"
    pi_mode: str = "mod",
    cycles: int = 3,
    lbfgs_steps: int = 25,
    save_npz: bool = False,
):
    t0 = time.perf_counter()
    u_1b, u_2b0, w0, _, edges, _ = load_baseline(shape_tag)
    r, b, c = w0.shape
    n_2b = r * b
    h_idx, l_idx, H16, pi, own_slots, inv_slot, H_bits = _row_bank_indices(n_2b, K, pi_mode)
    u_2b_ord, w_ord, order_2b, donor_bk, is_donor_bk = arrange_balanced_donors(u_2b0, w0, K, pi)
    n_own = len(own_slots)
    th_target = encode_angles(u_2b_ord.reshape(n_2b, N), edges)

    # Exact donor-preserving initialization:
    # For EVERY donor bank h_donor, theta_base[slot] + alpha[h_donor] == th_target[h_donor] EXACTLY!
    rng = np.random.default_rng(1160 + K + (0 if mode == "perbank" else 100))
    if mode == "perbank":
        P_mat = np.zeros((H16, N - 1), dtype=np.float64)
        for h in range(4, H16):
            if not is_donor_bk[h]:
                # Orthogonalizing quadrant/sign shifts on top 35 tree edges + small diversity
                P_mat[h, :35] = rng.choice([-math.pi / 2, 0.0, math.pi / 2, math.pi], size=35)
                P_mat[h, 35:] = rng.choice([-math.pi / 4, 0.0, math.pi / 4, math.pi / 2], size=N - 1 - 35)
        al_init = P_mat
    else:
        P_mat = np.zeros((7, N - 1), dtype=np.float64)
        # Set orthogonalizing shifts on all 7 affine bit rows (or active high bits)
        for bit in range(7):
            P_mat[bit, :35] = rng.choice([-math.pi / 2, 0.0, math.pi / 2, math.pi], size=35)
            P_mat[bit, 35:] = rng.choice([-math.pi / 4, 0.0, math.pi / 4, math.pi / 2], size=N - 1 - 35)
        al_init = H_bits @ P_mat

    # Set tb so EVERY exact donor bank reproduces th_target with ZERO error!
    tb = np.zeros((n_own, N - 1), dtype=np.float64)
    filled = np.zeros(n_own, dtype=bool)
    for i in range(n_2b):
        if is_donor_bk[h_idx[i]]:
            tb[inv_slot[i]] = th_target[i] - al_init[h_idx[i]]
            filled[inv_slot[i]] = True
    for i in range(n_2b):
        if not filled[inv_slot[i]]:
            tb[inv_slot[i]] = th_target[i] - al_init[h_idx[i]]
            filled[inv_slot[i]] = True

    al = P_mat if mode == "perbank" else (H_bits @ P_mat)
    u = decode_angles(tb[inv_slot] + al[h_idx], edges).reshape(r, b, N)
    w_init = w_ord.copy()
    w_init.reshape(n_2b, c)[~is_donor_bk[h_idx]] = 0.0
    w = cov_psd_sweeps(u, w_init, sweeps=8)
    e2_init = err_e2_mha(build_Y(u, w))

    ntb = tb.size
    np_mat = P_mat.size
    H_bits_row = H_bits[h_idx]

    def lbfgs_joint(tb_c, P_c, w_c, steps: int):
        z = np.r_[tb_c.ravel(), P_c.ravel(), w_c.ravel()]
        hist = []
        last = None
        rate = 0.50
        for _ in range(steps + 1):
            tbm = z[:ntb].reshape(n_own, N - 1)
            Pm = z[ntb : ntb + np_mat].reshape(P_c.shape)
            wm = z[ntb + np_mat :].reshape(r, b, c)
            alc = Pm if mode == "perbank" else (H_bits @ Pm)
            th = tbm[inv_slot] + alc[h_idx]
            u_flat, amp = decode_angles(th, edges, return_amp=True)
            uc = u_flat.reshape(r, b, N)
            f, gu, gw, hu, yy = grad_u_w(uc, wm)
            if last is not None and f > last[0]:
                z = last[1] + 0.30 * (z - last[1])
                rate = 0.30
                hist = []
                continue
            gt, ht = backprop_theta(th, edges, gu, amp, hu)
            g_tb = np.zeros((n_own, N - 1), dtype=np.float64)
            h_tb = np.zeros((n_own, N - 1), dtype=np.float64)
            np.add.at(g_tb, inv_slot, gt)
            np.add.at(h_tb, inv_slot, ht)
            if mode == "perbank":
                g_P = np.zeros((H16, N - 1), dtype=np.float64)
                h_P = np.zeros((H16, N - 1), dtype=np.float64)
                np.add.at(g_P, h_idx, gt)
                np.add.at(h_P, h_idx, ht)
            else:
                g_P = H_bits_row.T @ gt
                h_P = H_bits_row.T @ ht
            g = np.r_[g_tb.ravel(), g_P.ravel(), gw.ravel()]
            if last is not None:
                a = z - last[1]
                t = g - last[2]
                at = float(a @ t)
                if at > 1e-25:
                    hist.append((a, t, 1.0 / at))
                    hist = hist[-8:]
            last = (f, z, g)
            q = g.copy()
            alph = []
            for a, t, den in reversed(hist):
                v = float(a @ q) * den
                alph.append(v)
                q -= v * t
            q[:ntb] /= np.maximum(h_tb.ravel(), 1e-8)
            q[ntb : ntb + np_mat] /= np.maximum(h_P.ravel(), 1e-8)
            Hblk = np.stack([yy[l * c : (l + 1) * c, l * c : (l + 1) * c] for l in range(r)])
            q[ntb + np_mat :] = T(
                np.linalg.solve(Hblk + np.eye(c) * 1e-6, T(q[ntb + np_mat :].reshape(r, b, c)))
            ).ravel()
            for (a, t, den), v in zip(hist, reversed(alph)):
                q += a * (v - den * float(t @ q))
            z = z - rate * q
            rate = min(1.0, rate * 1.12)
        zf = last[1]
        return (
            zf[:ntb].reshape(n_own, N - 1),
            zf[ntb : ntb + np_mat].reshape(P_c.shape),
            zf[ntb + np_mat :].reshape(r, b, c),
        )

    curve = [e2_init]
    for _ in range(cycles):
        tb, P_mat, w = lbfgs_joint(tb, P_mat, w, steps=lbfgs_steps)
        alc = P_mat if mode == "perbank" else (H_bits @ P_mat)
        u = decode_angles(tb[inv_slot] + alc[h_idx], edges).reshape(r, b, N)
        w = cov_psd_sweeps(u, w, sweeps=8)
        curve.append(err_e2_mha(build_Y(u, w)))

    alc = P_mat if mode == "perbank" else (H_bits @ P_mat)
    u = decode_angles(tb[inv_slot] + alc[h_idx], edges).reshape(r, b, N)
    w = cov_psd_sweeps(u, w, sweeps=10)
    met, o = eval_metrics(u, w, u_1b)
    r_all, r_rc, rk = relax_psd_span(u, r * c)
    if save_npz:
        np.savez(
            WORK_DIR / f"cont_{shape_tag}_K{K}_{mode}_{pi_mode}.npz",
            tb=tb, P_mat=P_mat, U=u, W=w, o=o, edges=edges, pi=pi, order=order_2b,
        )
    rec = dict(
        experiment="1c_continuous",
        model=f"givens_{mode}",
        shape=shape_tag,
        K=K,
        pi_mode=pi_mode,
        e2_init_mha=round(e2_init, 6),
        e2_mha=round(met["e2_mha"], 6),
        e1_mha=round(met["e1_mha"], 6),
        lambda_eff=met["lambda_eff"],
        relax_all_mha=round(r_all, 6),
        relax_rc_mha=round(r_rc, 6),
        proj_rank=rk,
        curve=[round(x, 4) for x in curve],
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 1),
    )
    print(json.dumps(rec), flush=True)
    with open(LOG_PATH, "a") as fp:
        fp.write(json.dumps(rec) + "\n")
    return rec, (tb, P_mat, u, w, o)


def main():
    done = set()
    if LOG_PATH.exists():
        for line in LOG_PATH.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                done.add((d["shape"], d["K"], d["model"], d["pi_mode"]))

    for shape_tag in ("15_95_29", "24_63_24"):
        for K in (64, 48, 32, 74):
            if (shape_tag, K, "givens_perbank", "mod") not in done:
                run_givens_continuous(shape_tag, K, mode="perbank", pi_mode="mod", cycles=3, lbfgs_steps=25, save_npz=(K in (32, 48, 64)))
            if (shape_tag, K, "givens_affine", "mod") not in done:
                run_givens_continuous(shape_tag, K, mode="affine", pi_mode="mod", cycles=3, lbfgs_steps=25)
            if (shape_tag, K, "givens_affine", "twist") not in done:
                run_givens_continuous(shape_tag, K, mode="affine", pi_mode="twist", cycles=3, lbfgs_steps=25)
            if (shape_tag, K, "walsh_sign", "mod") not in done:
                run_walsh_sign(shape_tag, K, pi_mode="mod", cycles=3, lbfgs_steps=22)


if __name__ == "__main__":
    main()
