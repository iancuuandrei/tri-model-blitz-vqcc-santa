# SPDX-License-Identifier: Apache-2.0
"""Deep Convergence Study for Continuous Modulated Bank-Sharing (K = 48, 64, 74).

Runs 12 cycles x 35 preconditioned L-BFGS steps (420 exact-gradient steps) + 12x8 exact
conditional PSD sweeps on the top candidates from Test 1c to determine the true asymptotic
unrestricted PSD and grouped PSD ceilings — and runs official raw FCIDUMP replay on any
candidate reaching e2 < 30 mHa.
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
    verify_raw_fcidump,
)
from test1_continuous import _row_bank_indices, _walsh_matrix

LOG_PATH = WORK_DIR / "test1_deep_converge.jsonl"


def run_deep_givens(
    shape_tag: str,
    K: int,
    mode: str,
    pi_mode: str = "mod",
    cycles: int = 12,
    lbfgs_steps: int = 35,
):
    t0 = time.perf_counter()
    u_1b, u_2b0, w0, _, edges, _ = load_baseline(shape_tag)
    r, b, c = w0.shape
    n_2b = r * b
    h_idx, l_idx, H16, pi, own_slots, inv_slot, H_bits = _row_bank_indices(n_2b, K, pi_mode)
    u_2b_ord, w_ord, order_2b, donor_bk, is_donor_bk = arrange_balanced_donors(u_2b0, w0, K, pi)
    n_own = len(own_slots)
    th_target = encode_angles(u_2b_ord.reshape(n_2b, N), edges)

    # Check if warm-start checkpoint exists from Test 1c
    warm_path = WORK_DIR / f"cont_{shape_tag}_K{K}_{mode}_{pi_mode}.npz"
    if warm_path.exists():
        zw = np.load(warm_path)
        tb = zw["tb"].copy()
        P_mat = zw["P_mat"].copy()
        w = zw["W"].copy()
        warm_used = True
    else:
        warm_used = False
        rng = np.random.default_rng(1160 + K + (0 if mode == "perbank" else 100))
        if mode == "perbank":
            P_mat = np.zeros((H16, N - 1), dtype=np.float64)
            for h in range(4, H16):
                if not is_donor_bk[h]:
                    P_mat[h, :35] = rng.choice([-math.pi / 2, 0.0, math.pi / 2, math.pi], size=35)
                    P_mat[h, 35:] = rng.choice([-math.pi / 4, 0.0, math.pi / 4, math.pi / 2], size=N - 1 - 35)
            al_init = P_mat
        else:
            P_mat = np.zeros((7, N - 1), dtype=np.float64)
            for bit in range(7):
                P_mat[bit, :35] = rng.choice([-math.pi / 2, 0.0, math.pi / 2, math.pi], size=35)
                P_mat[bit, 35:] = rng.choice([-math.pi / 4, 0.0, math.pi / 4, math.pi / 2], size=N - 1 - 35)
            al_init = H_bits @ P_mat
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
        alc = P_mat if mode == "perbank" else (H_bits @ P_mat)
        u = decode_angles(tb[inv_slot] + alc[h_idx], edges).reshape(r, b, N)
        w_init = w_ord.copy()
        w_init.reshape(n_2b, c)[~is_donor_bk[h_idx]] = 0.0
        w = cov_psd_sweeps(u, w_init, sweeps=8)

    ntb = tb.size
    np_mat = P_mat.size
    H_bits_row = H_bits[h_idx]

    def lbfgs_joint(tb_c, P_c, w_c, steps: int):
        z = np.r_[tb_c.ravel(), P_c.ravel(), w_c.ravel()]
        hist = []
        last = None
        rate = 0.55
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
                z = last[1] + 0.32 * (z - last[1])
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
                    hist = hist[-10:]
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
            rate = min(1.0, rate * 1.15)
        zf = last[1]
        return (
            zf[:ntb].reshape(n_own, N - 1),
            zf[ntb : ntb + np_mat].reshape(P_c.shape),
            zf[ntb + np_mat :].reshape(r, b, c),
        )

    alc = P_mat if mode == "perbank" else (H_bits @ P_mat)
    u = decode_angles(tb[inv_slot] + alc[h_idx], edges).reshape(r, b, N)
    curve = [round(err_e2_mha(build_Y(u, w)), 4)]
    relax_trace = []

    for cyc in range(cycles):
        tb, P_mat, w = lbfgs_joint(tb, P_mat, w, steps=lbfgs_steps)
        alc = P_mat if mode == "perbank" else (H_bits @ P_mat)
        u = decode_angles(tb[inv_slot] + alc[h_idx], edges).reshape(r, b, N)
        w = cov_psd_sweeps(u, w, sweeps=8)
        e_now = err_e2_mha(build_Y(u, w))
        curve.append(round(e_now, 4))
        if (cyc + 1) % 4 == 0 or cyc == cycles - 1:
            ra, rrc, rk = relax_psd_span(u, r * c)
            relax_trace.append([cyc + 1, round(e_now, 4), round(ra, 4), round(rrc, 4)])
            print(
                f"  [deep {shape_tag} K={K} {mode}] cyc={cyc+1}/{cycles} e2={e_now:.4f} relax_all={ra:.4f} rk={rk} rss={peak_rss_bytes()/1e6:.1f}MB",
                flush=True,
            )

    w = cov_psd_sweeps(u, w, sweeps=12)
    met, o = eval_metrics(u, w, u_1b)
    r_all, r_rc, rk = relax_psd_span(u, r * c)
    raw_replay = None
    if met["e2_mha"] < 30.0:
        raw_replay = verify_raw_fcidump(u_1b, u, w, o)

    art = f"deep_{shape_tag}_K{K}_{mode}_{pi_mode}.npz"
    np.savez(WORK_DIR / art, tb=tb, P_mat=P_mat, U=u, W=w, o=o, edges=edges, pi=pi, order=order_2b)

    rec = dict(
        experiment="1c_deep_converge",
        model=f"givens_{mode}",
        shape=shape_tag,
        K=K,
        pi_mode=pi_mode,
        warm_used=warm_used,
        cycles=cycles,
        lbfgs_steps_per_cycle=lbfgs_steps,
        e2_mha=round(met["e2_mha"], 6),
        e1_mha=round(met["e1_mha"], 6),
        lambda_eff=met["lambda_eff"],
        relax_all_mha=round(r_all, 6),
        relax_rc_mha=round(r_rc, 6),
        proj_rank=rk,
        curve=curve,
        relax_trace=relax_trace,
        raw_fcidump_replay=raw_replay,
        artifact=art,
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 1),
    )
    print(json.dumps(rec), flush=True)
    with open(LOG_PATH, "a") as fp:
        fp.write(json.dumps(rec) + "\n")
    return rec


def main():
    done = set()
    if LOG_PATH.exists():
        for line in LOG_PATH.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                done.add((d["shape"], d["K"], d["model"], d["pi_mode"]))

    targets = [
        ("15_95_29", 74, "perbank", "mod", 14, 35),
        ("15_95_29", 74, "affine", "mod", 14, 35),
        ("24_63_24", 74, "affine", "twist", 14, 35),
        ("24_63_24", 74, "perbank", "twist", 14, 35),
        ("15_95_29", 64, "perbank", "mod", 14, 35),
        ("15_95_29", 64, "affine", "mod", 14, 35),
        ("24_63_24", 64, "affine", "twist", 14, 35),
        ("24_63_24", 64, "perbank", "twist", 14, 35),
        ("15_95_29", 48, "perbank", "mod", 10, 35),
        ("24_63_24", 48, "perbank", "mod", 10, 35),
    ]
    for shape_tag, K, mode, pi_mode, cyc, steps in targets:
        if (shape_tag, K, f"givens_{mode}", pi_mode) not in done:
            run_deep_givens(shape_tag, K, mode, pi_mode, cycles=cyc, lbfgs_steps=steps)


if __name__ == "__main__":
    main()
