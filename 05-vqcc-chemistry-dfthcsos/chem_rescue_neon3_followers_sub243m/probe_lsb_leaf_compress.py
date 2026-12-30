# SPDX-License-Identifier: Apache-2.0
"""BREAKTHROUGH PROBE: Zero-Collision Invariant-Delta LSB Compression on Soft Leaves (B13, B11, B9)
and Regular Followers (B8, B5, B7, B4) of 11/127/35 H1 (19.748 / 19.744)!

Pinning only bit 0 & bit 1 (+-1..+-3 bins, ZERO 90-deg flips!) on B13 (shifting W_13 & W_14 together
so B14 stays exact L12!) drops B13 from Dense 270 CCX -> m=20 225 CCX (-45 CCX each!).
B13 + B11 + B9 = -135 CCX -> 3,461 CCX (~250.3M, -5.1M below #148)!
"""
from __future__ import annotations

import copy
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "-1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np

from core_neon3 import (
    AIM,
    HERE,
    N,
    SRC143,
    SRC144,
    CompactRaw,
    check_rss,
    continuation_opt,
    copy_scale_opt,
    decode,
    derive_and_verify_spec,
    load_table,
    matched,
    physical7,
    planted_shift,
    signed6,
    store_npz,
    unpack,
    y_of,
)
from rescue_solver import compute_two_body_state, super_one_body_sweep
from compiler_shim import install_readonly_guard143

install_readonly_guard143(max_rss_bytes=450_000_000)
from v10_mega_compile_v143 import compute_walk_score, inspect_batch_structure


def compress_group_lsb(
    q_in: np.ndarray,
    g_full: np.ndarray,
    h_full: np.ndarray,
    groups: list[list[int]],  # e.g. [[13,14]], [[11,12],[13,14]], [[9,10],[11,12],[13,14]], [[6,7,8],[9,10],...]
    n_lsb_per_lane: tuple[int, ...] = (2, 2, 2, 2, 2),  # 10 bits -> m=20!
):
    """Pin lowest n_lsb_per_lane[j] bits of delta_k = W_{k-1} ^ W_k to H[a//16] ^ L[a%16]
    by shifting ALL batches in group `grp` (starting at k = grp[0]) TOGETHER by the SAME small c in 0..(1<<nb)-1!
    Preserves ALL internal transitions W_j ^ W_{j+1} inside `grp` 100% BIT-FOR-BIT IDENTICALLY!
    """
    q = q_in.copy()
    A = len(q)
    off = planted_shift(A)
    n_banks = (A + 15) // 16

    for grp in sorted(groups, key=lambda x: x[0]):
        k = grp[0]
        prev_s = slice(5 * (k - 1), 5 * k)
        x_prev = q[:, prev_s] ^ off[:, prev_s]
        x_grp = [q[:, slice(5 * b, 5 * (b + 1))] ^ off[:, slice(5 * b, 5 * (b + 1))] for b in grp]
        g_grp = [g_full[:, slice(5 * b, 5 * (b + 1))] for b in grp]
        h_grp = [h_full[:, slice(5 * b, 5 * (b + 1))] for b in grp]

        for lane in range(5):
            nb = n_lsb_per_lane[lane]
            if nb <= 0:
                continue
            S = 1 << nb
            mask = S - 1
            d0 = (x_prev[:, lane] ^ x_grp[0][:, lane]) & mask  # (A,)
            t_arr = np.arange(S, dtype=np.uint8)
            c_mat = d0[:, None] ^ t_arr[None, :]  # (A, S)
            cost = np.zeros((A, S), dtype=np.float64)
            for xg, gg, hg in zip(x_grp, g_grp, h_grp):
                ds = signed6(xg[:, lane : lane + 1] ^ c_mat) - signed6(xg[:, lane : lane + 1])
                cost += gg[:, lane : lane + 1] * ds + hg[:, lane : lane + 1] * (ds ** 2)

            pad_c = np.zeros((n_banks * 16, S), dtype=np.float64)
            pad_c[:A] = cost
            pad_c = pad_c.reshape(n_banks, 16, S)
            L_vec = np.zeros(16, dtype=np.uint8)
            H_vec = np.zeros(n_banks, dtype=np.uint8)
            for _ in range(8):
                tot_H = sum(pad_c[:, l_i, t_arr ^ L_vec[l_i]] for l_i in range(16))
                H_vec = tot_H.argmin(axis=1).astype(np.uint8)
                tot_L = np.zeros((16, S), dtype=np.float64)
                for hb in range(n_banks):
                    tot_L += pad_c[hb][:, t_arr ^ H_vec[hb]]
                L_vec = tot_L.argmin(axis=1).astype(np.uint8)
                L_vec ^= L_vec[0]
            tot_H = sum(pad_c[:, l_i, t_arr ^ L_vec[l_i]] for l_i in range(16))
            H_vec = tot_H.argmin(axis=1).astype(np.uint8)

            target_t = (H_vec[np.arange(A) // 16] ^ L_vec[np.arange(A) % 16]).astype(np.uint8)
            c_best = d0 ^ target_t
            for idx_b, b in enumerate(grp):
                q[:, 5 * b + lane] = physical7(x_grp[idx_b][:, lane] ^ c_best, q[:, 5 * b + lane])
    return q


def main():
    raw = CompactRaw()
    p_h1 = SRC144 / "extensions/11_127_35_H1_relax/step0.npz"
    q0, w0, o0, e = load_table(p_h1)
    m0 = raw.exact_metrics(q0, w0, o0, e)
    print(f"H1_relax/step0: e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} lam={m0['lambda_eff']:.5f}")

    # Compute exact linear gradient g_full & stiffness h_full for BOTH 1-body and 2-body
    st = compute_two_body_state(raw, q0, w0, o0, e, alpha=0.05, use_tilt=True)
    g_full = np.zeros_like(q0, dtype=np.float64)
    h_full = np.ones_like(q0, dtype=np.float64) * 1e-6
    g_full[N:] = st["g"]
    h_full[N:] = np.maximum(st["h"], 1e-12)
    rows1 = decode(q0[:N], e)
    H1 = raw.base - unpack(o0.ravel() @ st["y"])
    err1, _, _, vals1, _ = matched(H1, rows1)
    from core_neon3 import chart_gradient, STEP
    g1, amp1 = chart_gradient(q0[:N], e, vals1[:, None] * (rows1 @ err1))
    g_full[:N] = (g1 / STEP) * 0.45
    h_full[:N] = np.maximum(0.5 * (amp1 * vals1[:, None]) ** 2, 1e-12) * 0.45
    del st
    gc.collect()

    tests = [
        ("H1_plus_B13_m20",              [[13, 14]],                                     (2, 2, 2, 2, 2), 3551.0),
        ("H1_plus_B13_m18",              [[13, 14]],                                     (3, 3, 2, 2, 2), 3541.0),
        ("H1_plus_B11_B13_m20",          [[11, 12], [13, 14]],                           (2, 2, 2, 2, 2), 3506.0),
        ("H1_plus_B9_B11_B13_m20",       [[9, 10], [11, 12], [13, 14]],                  (2, 2, 2, 2, 2), 3461.0),
        ("H1_plus_B6_B9_B11_B13_m20",    [[6, 7, 8], [9, 10], [11, 12], [13, 14]],       (2, 2, 2, 2, 2), 3416.0),
        ("H1_plus_B3_B6_B9_B11_B13_m20", [[3, 4, 5], [6, 7, 8], [9, 10], [11, 12], [13, 14]], (2, 2, 2, 2, 2), 3371.0),
        ("H1_plus_B1..B13_m20",          [[1], [2], [3, 4, 5], [6, 7, 8], [9, 10], [11, 12], [13, 14]], (2, 2, 2, 2, 2), 3281.0),
        ("H1_plus_B9_B11_B13_m22",       [[9, 10], [11, 12], [13, 14]],                  (2, 2, 2, 1, 1), 3491.0),
    ]
    for tag, groups, nb_tup, exp_ccx in tests:
        t0 = time.monotonic()
        q1 = compress_group_lsb(q0, g_full, h_full, groups, n_lsb_per_lane=nb_tup)
        m1 = raw.exact_metrics(q1, w0, o0, e)
        ml = []
        for k in range(15):
            prev = np.zeros((len(q1), 5), dtype=np.uint8) if k == 0 else q1[:, 5 * (k - 1) : 5 * k]
            nxt = q1[:, 5 * k : 5 * (k + 1)]
            sk = inspect_batch_structure(prev, nxt)
            ml.append((k, sk["m"], sk["L"]))
        print(f"\n=== {tag} (est {exp_ccx:.0f} CCX) ===")
        print(f"  Batch (m,L): {ml}")
        print(f"  RAW PROJ ({time.monotonic()-t0:.1f}s): e1={m1['error_1']*1000:.4f} e2={m1['error_2']*1000:.4f} lam={m1['lambda_eff']:.5f} PASS={m1['passes']}")
        w1, o1, _ = continuation_opt(raw, q1, w0, o0, e, alpha=18.0, eta=2e-8, cut=0.01992, maxiter=320, e2_cut=0.01992, w2_extra=18.0)
        m2 = raw.exact_metrics(q1, w1, o1, e)
        print(f"  AFTER CONT ({time.monotonic()-t0:.1f}s): e1={m2['error_1']*1000:.4f} e2={m2['error_2']*1000:.4f} lam={m2['lambda_eff']:.5f} PASS={m2['passes']}")
        out_d = HERE / f"runs/{tag}"
        out_d.mkdir(parents=True, exist_ok=True)
        if m2["passes"]:
            w2, o2, m3 = copy_scale_opt(raw, q1, w1, o1, e, goal=3.914904)
            sc = compute_walk_score((11, 127, 35), exp_ccx, m3["lambda_eff"])
            store_npz(raw, q1, w2, o2, e, out_d / "best.npz")
            print(
                f"  *** SMASHED!! PASS & SCALED!! e1={m3['error_1']*1000:.4f} e2={m3['error_2']*1000:.4f} "
                f"lam={m3['lambda_eff']:.5f} Egap={m3['E_gap']:.6f} -> PROJ SCORE = {sc['walk_score']:,.2f} (vs #148 255,449,772) ***"
            )
        else:
            store_npz(raw, q1, w1, o1, e, out_d / "post_cont.npz")
        print(f"  rss={check_rss(tag):.1f}MB", flush=True)


if __name__ == "__main__":
    main()
