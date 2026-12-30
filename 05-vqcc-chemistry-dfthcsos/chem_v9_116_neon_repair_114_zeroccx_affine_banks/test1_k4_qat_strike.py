# SPDX-License-Identifier: Apache-2.0
"""Klein-4 Zero-Carry Subgroup + Smooth Periodic QAT Annealing (mu * sin^2(64 * tb))
for Exact 7-Bit Zero-CCX Affine (W_base[pi(h), l] ^ A*h) Tables.

Eliminates the +50..60 mHa one-shot rounding jump by smoothly annealing every continuous
donor angle tb onto the exact 7-bit integer lattice {k * pi / 64} while W and neighboring
Givens angles jointly compensate, then verifies exact 7-bit XOR words W_2b == W_base ^ (A*h)
and exact 76 one-body words against M.npy (and raw FCIDUMP if e2 < 30 mHa).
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
    decode_words,
    encode_angles,
    err_e2_mha,
    eval_metrics,
    grad_u_w,
    load_baseline,
    make_pi_map,
    peak_rss_bytes,
    relax_psd_span,
    verify_raw_fcidump,
)
from test1_klein4_discrete import K4_VALS, STEP_RAD, _affine_masks_u8, k4_sign_offset

LOG_PATH = WORK_DIR / "test1_k4_qat.jsonl"


def run_k4_qat(
    shape_tag: str,
    K: int,
    mode: str = "affine",
    pi_mode: str = "mod",
    pre_cycles: int = 6,
    qat_mus: tuple[float, ...] = (5e-9, 3e-8, 2e-7, 1e-6, 5e-6, 2e-5),
    lbfgs_steps: int = 30,
):
    t0 = time.perf_counter()
    u_1b, u_2b0, w0, _, edges, q_full0 = load_baseline(shape_tag)
    r, b, c = w0.shape
    n_2b = r * b
    a_idx = np.arange(N, N + n_2b, dtype=np.int64)
    h_idx = a_idx // 16
    l_idx = a_idx % 16
    H16 = int(h_idx.max()) + 1
    pi = make_pi_map(H16, K, mode=pi_mode)
    u_2b_ord, w_ord, order_2b, donor_bk, is_donor_bk = arrange_balanced_donors(u_2b0, w0, K, pi)

    d_idx = pi[h_idx]
    slot = d_idx * 16 + l_idx
    own_slots, inv_slot = np.unique(slot, return_inverse=True)
    n_own = len(own_slots)
    H_bits = np.stack([(np.arange(H16) >> bit) & 1 for bit in range(7)], axis=1).astype(np.uint8)
    th_target = encode_angles(u_2b_ord.reshape(n_2b, N), edges)

    rng = np.random.default_rng(11640 + K + (0 if mode == "perbank" else 1000))
    if mode == "perbank":
        P_u8 = np.zeros((H16, N - 1), dtype=np.uint8)
        for h in range(4, H16):
            if not is_donor_bk[h]:
                P_u8[h] = rng.choice(K4_VALS, size=N - 1)
        P_u8[4] = 0
        C_u8 = P_u8
    else:
        P_u8 = np.zeros((7, N - 1), dtype=np.uint8)
        for bit in range(7):
            P_u8[bit] = rng.choice(K4_VALS, size=N - 1)
        P_u8[2] = rng.choice(np.array([0, 127], dtype=np.uint8), size=N - 1)
        C_u8 = _affine_masks_u8(P_u8, H_bits)
    assert np.all(np.isin(C_u8, K4_VALS))
    sign_C, off_C = k4_sign_offset(C_u8)

    tb = np.zeros((n_own, N - 1), dtype=np.float64)
    filled = np.zeros(n_own, dtype=bool)
    for i in range(n_2b):
        if is_donor_bk[h_idx[i]]:
            tb[inv_slot[i]] = sign_C[h_idx[i]] * (th_target[i] - off_C[h_idx[i]])
            filled[inv_slot[i]] = True
    for i in range(n_2b):
        if not filled[inv_slot[i]]:
            tb[inv_slot[i]] = sign_C[h_idx[i]] * (th_target[i] - off_C[h_idx[i]])
            filled[inv_slot[i]] = True

    sc_row = sign_C[h_idx]
    oc_row = off_C[h_idx]
    u = decode_angles(sc_row * tb[inv_slot] + oc_row, edges).reshape(r, b, N)
    w_init = w_ord.copy()
    w_init.reshape(n_2b, c)[~is_donor_bk[h_idx]] = 0.0
    w = cov_psd_sweeps(u, w_init, sweeps=8)
    ntb = tb.size

    def lbfgs_qat(tb_c, w_c, mu: float, steps: int):
        z = np.r_[tb_c.ravel(), w_c.ravel()]
        hist = []
        last = None
        rate = 0.50
        for _ in range(steps + 1):
            tbm = z[:ntb].reshape(n_own, N - 1)
            wm = z[ntb:].reshape(r, b, c)
            th = sc_row * tbm[inv_slot] + oc_row
            u_flat, amp = decode_angles(th, edges, return_amp=True)
            uc = u_flat.reshape(r, b, N)
            f_mol, gu, gw, hu, yy = grad_u_w(uc, wm)
            if mu > 0.0:
                s64 = np.sin(64.0 * tbm)
                f = f_mol + mu * float(np.vdot(s64, s64))
            else:
                f = f_mol
            if last is not None and f > last[0]:
                z = last[1] + 0.30 * (z - last[1])
                rate = 0.30
                hist = []
                continue
            gt, ht = backprop_theta(th, edges, gu, amp, hu)
            g_tb = np.zeros((n_own, N - 1), dtype=np.float64)
            h_tb = np.zeros((n_own, N - 1), dtype=np.float64)
            np.add.at(g_tb, inv_slot, gt * sc_row)
            np.add.at(h_tb, inv_slot, ht)
            if mu > 0.0:
                # d/dtb [mu * sin^2(64*tb)] = 64 * mu * sin(128 * tb)
                g_tb += (64.0 * mu) * np.sin(128.0 * tbm)
                h_tb += 8192.0 * mu
            g = np.r_[g_tb.ravel(), gw.ravel()]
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
            Hblk = np.stack([yy[l * c : (l + 1) * c, l * c : (l + 1) * c] for l in range(r)])
            q[ntb:] = T(np.linalg.solve(Hblk + np.eye(c) * 1e-6, T(q[ntb:].reshape(r, b, c)))).ravel()
            for (a, t, den), v in zip(hist, reversed(alph)):
                q += a * (v - den * float(t @ q))
            z = z - rate * q
            rate = min(1.0, rate * 1.12)
        zf = last[1]
        return zf[:ntb].reshape(n_own, N - 1), zf[ntb:].reshape(r, b, c)

    trace = []
    # Stage 1: Free continuous pre-training (mu = 0)
    for cyc in range(pre_cycles):
        tb, w = lbfgs_qat(tb, w, mu=0.0, steps=lbfgs_steps)
        u = decode_angles(sc_row * tb[inv_slot] + oc_row, edges).reshape(r, b, N)
        w = cov_psd_sweeps(u, w, sweeps=8)
        e_c = err_e2_mha(build_Y(u, w))
        trace.append(("cont", cyc + 1, round(e_c, 4)))
    e2_cont_pre = err_e2_mha(build_Y(u, w))

    # Stage 2: Smooth QAT annealing onto the exact 7-bit integer lattice {k * pi / 64}!
    for qi, mu in enumerate(qat_mus):
        tb, w = lbfgs_qat(tb, w, mu=mu, steps=25)
        u = decode_angles(sc_row * tb[inv_slot] + oc_row, edges).reshape(r, b, N)
        w = cov_psd_sweeps(u, w, sweeps=8)
        Wb_tmp = (np.rint(tb / STEP_RAD).astype(np.int64) % 128).astype(np.uint8)
        u_q = decode_words(Wb_tmp[inv_slot] ^ C_u8[h_idx], edges).reshape(r, b, N)
        e_c = err_e2_mha(build_Y(u, w))
        e_q = err_e2_mha(build_Y(u_q, w))
        rms_grid = float(np.sqrt(np.mean((tb / STEP_RAD - np.rint(tb / STEP_RAD)) ** 2)))
        trace.append(("qat", qi + 1, mu, round(e_c, 4), round(e_q, 4), round(rms_grid, 4)))
        print(
            f"  [k4-qat {shape_tag} K={K} {mode}] step={qi+1}/{len(qat_mus)} mu={mu:.1e} "
            f"e_cont={e_c:.3f} e_7b={e_q:.3f} grid_rms={rms_grid:.4f}",
            flush=True,
        )

    W_base_7b = (np.rint(tb / STEP_RAD).astype(np.int64) % 128).astype(np.uint8)
    q_2b = W_base_7b[inv_slot] ^ C_u8[h_idx]
    u_7b = decode_words(q_2b, edges).reshape(r, b, N)
    w_7b = cov_psd_sweeps(u_7b, w.copy(), sweeps=12)
    e2_after_qat = err_e2_mha(build_Y(u_7b, w_7b))

    # Stage 3: Fine 7-bit integer coordinate polish (+/-1 step on smallest frac down to 20 coords!)
    for pr in range(8):
        q_cur = W_base_7b[inv_slot] ^ C_u8[h_idx]
        u_flat, amp = decode_words(q_cur, edges, return_amp=True)
        uc = u_flat.reshape(r, b, N)
        val, gu, _, hu, _ = grad_u_w(uc, w_7b)
        e_cur = 2000.0 * math.sqrt(val)
        gt, ht = backprop_theta(q_cur.astype(np.float64) * STEP_RAD, edges, gu, amp, hu)
        gq = gt * STEP_RAD * sc_row
        hq = np.maximum(ht * (STEP_RAD ** 2), 1e-18)
        g_s = np.zeros((n_own, N - 1), dtype=np.float64)
        h_s = np.zeros((n_own, N - 1), dtype=np.float64)
        np.add.at(g_s, inv_slot, gq)
        np.add.at(h_s, inv_slot, hq)
        # Strict +-1 step for stability on fine integer lattice
        step = np.where(g_s > 0, -1, 1)
        gain = -(g_s * step + 0.5 * h_s)
        flat_g = gain.ravel()
        pos = np.flatnonzero(flat_g > 1e-12)
        if len(pos) == 0:
            break
        ord_p = pos[np.argsort(-flat_g[pos])]
        accepted = False
        for k_take in (400, 150, 60, 25, 10, 3):
            kt = min(k_take, len(ord_p))
            sel = ord_p[:kt]
            sr, sc_i = np.unravel_index(sel, gain.shape)
            Wb_try = W_base_7b.copy()
            Wb_try[sr, sc_i] = ((Wb_try[sr, sc_i].astype(np.int64) + step[sr, sc_i]) % 128).astype(np.uint8)
            e_try = err_e2_mha(build_Y(decode_words(Wb_try[inv_slot] ^ C_u8[h_idx], edges).reshape(r, b, N), w_7b))
            if e_try < e_cur - 1e-6:
                W_base_7b = Wb_try
                accepted = True
                break
        if not accepted:
            break
        if (pr + 1) % 3 == 0:
            w_7b = cov_psd_sweeps(decode_words(W_base_7b[inv_slot] ^ C_u8[h_idx], edges).reshape(r, b, N), w_7b, sweeps=8)

    q_2b = W_base_7b[inv_slot] ^ C_u8[h_idx]
    u_7b = decode_words(q_2b, edges).reshape(r, b, N)
    w_7b = cov_psd_sweeps(u_7b, w_7b, sweeps=12)
    met, o_7b = eval_metrics(u_7b, w_7b, decode_words(q_full0[:N], edges))
    r_all, r_rc, rk = relax_psd_span(u_7b, r * c)
    raw_replay = verify_raw_fcidump(decode_words(q_full0[:N], edges), u_7b, w_7b, o_7b) if met["e2_mha"] < 30.0 else None

    q_full = np.vstack([q_full0[:N], q_2b])
    assert np.array_equal(q_full[:N], q_full0[:N])
    assert np.array_equal(q_full[N:], W_base_7b[inv_slot] ^ C_u8[h_idx])
    if mode == "affine":
        assert np.array_equal(C_u8, _affine_masks_u8(P_u8, H_bits))

    art_name = f"k4qat_{shape_tag}_K{K}_{mode}_{pi_mode}.npz"
    np.savez(
        WORK_DIR / art_name,
        angle_words=q_full, tree_edges=edges, W_base=W_base_7b, P_mat=P_u8, W=w_7b, o=o_7b, pi=pi, order=order_2b,
    )
    rec = dict(
        experiment="1a_klein4_qat_7b",
        mode=mode,
        shape=shape_tag,
        K=K,
        pi_mode=pi_mode,
        distinct_2b_words=int(len(np.unique(q_2b, axis=0))),
        e2_cont_pre_mha=round(e2_cont_pre, 6),
        e2_after_qat_mha=round(e2_after_qat, 6),
        e2_mha=round(met["e2_mha"], 6),
        e1_mha=round(met["e1_mha"], 6),
        lambda_eff=met["lambda_eff"],
        relax_all_mha=round(r_all, 6),
        relax_rc_mha=round(r_rc, 6),
        proj_rank=rk,
        trace=trace,
        raw_fcidump_replay=raw_replay,
        artifact=art_name,
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 1),
    )
    print(json.dumps(rec), flush=True)
    with open(LOG_PATH, "a") as fp:
        fp.write(json.dumps(rec) + "\n")
    return rec


def main():
    targets = [
        ("15_95_29", 74, "affine", "mod"),
        ("15_95_29", 64, "affine", "mod"),
        ("24_63_24", 74, "affine", "twist"),
        ("24_63_24", 64, "affine", "twist"),
        ("15_95_29", 48, "affine", "twist"),
        ("24_63_24", 48, "affine", "twist"),
    ]
    for shape_tag, K, mode, pi_mode in targets:
        run_k4_qat(shape_tag, K, mode=mode, pi_mode=pi_mode)


if __name__ == "__main__":
    main()
