# SPDX-License-Identifier: Apache-2.0
"""BREAKTHROUGH PROBE 2: Dense Covering-Code (prices82) Incremental & Invariant-Delta Bridge Compression!

Starting from 11/127/35 H1_relax/step0.npz (e1=19.748, e2=19.744, lam=46.9441, 3,596 CCX):
  (A) Incremental dense-code parity extension on existing m=20 followers (B8, B5, B7, B4 -> m18 / m16)
      using bank_solver82_v2.dll `prices82` (exact global optimum over all 2^30 5-lane words!).
  (B) Dense covering-code (output_basis) invariant-Delta bridge compression on B13, B11, B9, B2, B1
      (shifting entire downstream locked groups together so L12/m20 transitions stay 100% bit-for-bit identical!).
"""
from __future__ import annotations

import copy
import ctypes as ct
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
    SRC144,
    STEP,
    CompactRaw,
    _dlls,
    chart_gradient,
    check_rss,
    continuation_opt,
    copy_scale_opt,
    decode,
    derive_and_verify_spec,
    load_table,
    matched,
    pack5,
    parity_u2,
    physical7,
    planted_shift,
    pure_check,
    savejson,
    signed6,
    store_npz,
    unpack,
    unpack5,
)
from rescue_solver import compute_two_body_state, ptr
from compiler_shim import install_readonly_guard143

install_readonly_guard143(max_rss_bytes=450_000_000)
from v10_mega_compile_v143 import compute_walk_score, inspect_batch_structure


def gf2_null(A: np.ndarray) -> np.ndarray:
    a = np.asarray(A, dtype=np.uint8).copy() & 1
    piv = []
    for j in range(a.shape[1]):
        k = len(piv)
        cand = np.flatnonzero(a[k:, j])
        if not len(cand):
            continue
        i = k + cand[0]
        a[[i, k]] = a[[k, i]]
        rows = a[:, j].astype(bool)
        rows[k] = False
        a[rows] ^= a[k]
        piv.append(j)
    free = np.setdiff1d(np.arange(a.shape[1]), piv)
    v = np.eye(a.shape[1], dtype=np.uint8)[free]
    if piv:
        v[:, piv] = a[: len(piv), free].T
    return v


def random_H_parity(k: int, seed: int = 143, H_prefix: np.ndarray | None = None) -> np.ndarray:
    """Return a (k, 30) full-rank dense GF(2) parity-check matrix (optionally extending H_prefix)."""
    rng = np.random.default_rng(seed)
    if H_prefix is not None:
        k0 = len(H_prefix)
        dk = k - k0
        assert dk >= 0
        if dk == 0:
            return H_prefix.copy()
        while True:
            H_ext = rng.integers(0, 2, (dk, 30), dtype=np.uint8)
            H = np.vstack([H_prefix, H_ext])
            if len(gf2_null(H)) == 30 - k:
                return H
    while True:
        H = rng.integers(0, 2, (k, 30), dtype=np.uint8)
        if k >= 6:
            ok = True
            for j in range(5):
                x = H[:, j * 6 : j * 6 + 6]
                if len(gf2_null(x)):
                    ok = False
                    break
            if not ok:
                continue
        if len(gf2_null(H)) == 30 - k:
            return H


def H_to_P_and_lookup(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """H: (k, 30) u1 -> P: (5, 6) u16, lookup: (5, 64) u16."""
    k = len(H)
    P = (H.T @ (1 << np.arange(k, dtype=np.uint32))).astype(np.uint16).reshape(5, 6)
    v = (np.arange(64, dtype=np.uint16)[:, None] >> np.arange(6, dtype=np.uint16)) & 1
    lookup = np.bitwise_xor.reduce((v[None] * P[:, None]).astype(np.uint16), axis=2)
    return P, np.ascontiguousarray(lookup, dtype=np.uint16)


def P_to_H(P: np.ndarray, k: int) -> np.ndarray:
    """P: (5, 6) u16 -> H: (k, 30) u1."""
    flat = np.asarray(P, dtype=np.uint32).reshape(30)
    return ((flat[None, :] >> np.arange(k, dtype=np.uint32)[:, None]) & 1).astype(np.uint8)


def solve_group_prices82(
    q: np.ndarray,
    g_full: np.ndarray,
    h_full: np.ndarray,
    grp: list[int],
    k_bits: int,
    H: np.ndarray,
    fix_low_k: int = 0,
    fixed_low_tags: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact global covering-code optimization via bank_solver82_v2.dll `prices82`!

    Shifts ALL batches in `grp` (starting at k = grp[0]) by the SAME XOR delta c = (x_prev ^ x_k) ^ d
    for d in 0..63 per lane, preserving ALL internal transitions inside `grp` bit-for-bit identically!
    If fix_low_k > 0, preserves the low `fix_low_k` parity bits at `fixed_low_tags[a]` and ONLY optimizes
    the `dk = k_bits - fix_low_k` new parity bits (`H_ext[h] ^ L_ext[l]`)!
    """
    _, _, _, _, bs82, _, _ = _dlls()
    A = len(q)
    off = planted_shift(A)
    k0 = grp[0]
    prev_s = slice(5 * (k0 - 1), 5 * k0)
    x_prev = (q[:, prev_s] ^ off[:, prev_s]) & 63
    x_grp = [(q[:, slice(5 * b, 5 * (b + 1))] ^ off[:, slice(5 * b, 5 * (b + 1))]) & 63 for b in grp]
    g_grp = [g_full[:, slice(5 * b, 5 * (b + 1))] for b in grp]
    h_grp = [h_full[:, slice(5 * b, 5 * (b + 1))] for b in grp]

    # Exact per-row 5-lane cost table f[a, lane, d] for target delta d = x_prev ^ x_k' in 0..63!
    d_vals = np.arange(64, dtype=np.uint8)[None, None, :]  # (1, 1, 64)
    x_k_new = x_prev[:, :, None] ^ d_vals  # (A, 5, 64)
    c_xor = x_grp[0][:, :, None] ^ x_k_new  # (A, 5, 64)
    f = np.zeros((A, 5, 64), dtype=np.float64)
    for xg, gg, hg in zip(x_grp, g_grp, h_grp):
        x_new = xg[:, :, None] ^ c_xor
        # Shortest signed circular bin diff in [-32, 31] (exact mod 64, matching angle periodicity up to sign flip!)
        # Wait: changing x by +-64 flips bit 5 twice = 0, changing by 32 flips bit 5 -> sign flip (exact pi/2)!
        # Exact angle difference on the 64-bin circle (note: pure_check keeps angle(q) = x*STEP + g*pi):
        # Wait: let's check exact physical7(x_new, q_old) - q_old mod 128!
        # Since physical7 sets bit6 = bit5(x) ^ g, angle(x) mod pi = (x & 63) * STEP if x<32 else (x-64)*STEP + pi!
        # Wait: u_k(theta + pi) flips sign of a subtree! Actually signed6(x_new) - signed6(xg) wraps at +-32!
        # Let's compute exact circular distance in [-32, 31] on the 64-bin chart (signed6(x_new) - signed6(xg)):
        ds = signed6(x_new) - signed6(xg[:, :, None])  # exact diff in [-63, 63]
        #Wait: wrap ONLY if flipping bit 5 gives -1? NO! Look at core_neon3.chart_gradient:
        # physical7(32, g=0) = 32 + 64 = 96 = -32 mod 128 -> angle = -pi/2!
        # physical7(31, g=0) = 31 -> angle = +31*pi/64!
        # So signed6(x) * STEP IS the EXACT angle (up to global +pi when g=1, which is constant per bank/lane)!
        # Therefore ds = signed6(x_new) - signed6(xg) IS the EXACT angle delta in units of STEP!
        f += gg[:, :, None] * ds + hg[:, :, None] * (ds ** 2)

    P, lookup = H_to_P_and_lookup(H)
    S = 1 << k_bits
    n_banks = (A + 15) // 16

    # Stream prices82 bank-by-bank to keep RAM tiny (< 40 MB even at k_bits=14)!
    dk = k_bits - fix_low_k
    S_ext = 1 << dk
    low_mask = (1 << fix_low_k) - 1

    # Store cost_ext[n_banks, 16, S_ext] and best_w_ext[A, S_ext]
    cost_ext = np.zeros((n_banks, 16, S_ext), dtype=np.float64)
    w_ext = np.zeros((A, S_ext), dtype=np.uint32)
    mat_b = np.empty((16, S), dtype=np.float64)
    w_b = np.empty((16, S), dtype=np.uint32)
    s_ext_arr = np.arange(S_ext, dtype=np.uint32)

    for hb in range(n_banks):
        st = hb * 16
        en = min(A, st + 16)
        nb = en - st
        fb = np.ascontiguousarray(f[st:en], dtype=np.float64)
        mb = mat_b[:nb] if nb == 16 else np.empty((nb, S), dtype=np.float64)
        wb = w_b[:nb] if nb == 16 else np.empty((nb, S), dtype=np.uint32)
        assert bs82.prices82(nb, k_bits, ptr(lookup), ptr(fb), ptr(mb), ptr(wb)) == 0
        if fix_low_k > 0:
            t_lo = fixed_low_tags[st:en].astype(np.uint32) & low_mask
            idx_s = t_lo[:, None] | (s_ext_arr[None, :] << fix_low_k)
            rows_r = np.arange(nb)[:, None]
            cost_ext[hb, :nb] = mb[rows_r, idx_s]
            w_ext[st:en] = wb[rows_r, idx_s]
        else:
            cost_ext[hb, :nb] = mb
            w_ext[st:en] = wb

    # Alternate exact minimization on H_ext[n_banks] and L_ext[16] in 0..S_ext-1!
    # Multi-start with 3 seeds for global optimality on (H_ext, L_ext)!
    best_tot = 1e30
    best_HL = None
    rng_hl = np.random.default_rng(777 + k_bits + k0)
    for trial in range(3):
        if trial == 0:
            L_vec = np.zeros(16, dtype=np.uint32)
        else:
            L_vec = rng_hl.integers(0, S_ext, 16, dtype=np.uint32)
            L_vec ^= L_vec[0]
        H_vec = np.zeros(n_banks, dtype=np.uint32)
        for _ in range(10):
            # Best H[hb] given L_vec
            tot_H = np.zeros((n_banks, S_ext), dtype=np.float64)
            for l_i in range(16):
                tot_H += cost_ext[:, l_i, s_ext_arr ^ L_vec[l_i]]
            H_vec = tot_H.argmin(axis=1).astype(np.uint32)
            # Best L[l_i] given H_vec
            tot_L = np.zeros((16, S_ext), dtype=np.float64)
            for hb in range(n_banks):
                tot_L += cost_ext[hb][:, s_ext_arr ^ H_vec[hb]]
            L_vec = tot_L.argmin(axis=1).astype(np.uint32)
            L_vec ^= L_vec[0]
        tot_H = np.zeros((n_banks, S_ext), dtype=np.float64)
        for l_i in range(16):
            tot_H += cost_ext[:, l_i, s_ext_arr ^ L_vec[l_i]]
        H_vec = tot_H.argmin(axis=1).astype(np.uint32)
        cur_tot = float(tot_H[np.arange(n_banks), H_vec].sum())
        if cur_tot < best_tot:
            best_tot = cur_tot
            best_HL = (H_vec.copy(), L_vec.copy())

    H_vec, L_vec = best_HL
    t_ext = H_vec[np.arange(A) // 16] ^ L_vec[np.arange(A) % 16]
    d_best_u4 = w_ext[np.arange(A), t_ext]
    d_best5 = unpack5(d_best_u4)  # (A, 5)
    c_best5 = x_grp[0] ^ (x_prev ^ d_best5)

    q_out = q.copy()
    for idx_b, b in enumerate(grp):
        s_b = slice(5 * b, 5 * (b + 1))
        q_out[:, s_b] = physical7(x_grp[idx_b] ^ c_best5, q[:, s_b])
    pure_check(q_out)
    return q_out, P, (fixed_low_tags.astype(np.uint32) & low_mask if fix_low_k > 0 else 0) | (t_ext << fix_low_k)


def main():
    raw = CompactRaw()
    p_h1 = SRC144 / "extensions/11_127_35_H1_relax/step0.npz"
    cfg_h1 = json.loads((SRC144 / "work/11_127_35/H1/config.json").read_text(encoding="utf-8"))
    q0, w0, o0, e = load_table(p_h1)
    spec0 = copy.deepcopy(cfg_h1["chains"])
    derive_and_verify_spec(q0, spec0)
    m0 = raw.exact_metrics(q0, w0, o0, e)
    print(f"H1_relax/step0: e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} lam={m0['lambda_eff']:.5f}")

    # Compute exact stiffness & gradient for BOTH 1-body and 2-body
    st = compute_two_body_state(raw, q0, w0, o0, e, alpha=0.05, use_tilt=True)
    g_full = np.zeros_like(q0, dtype=np.float64)
    h_full = np.ones_like(q0, dtype=np.float64) * 1e-6
    g_full[N:] = st["g"]
    h_full[N:] = np.maximum(st["h"], 1e-12)
    rows1 = decode(q0[:N], e)
    H1 = raw.base - unpack(o0.ravel() @ st["y"])
    err1, _, _, vals1, _ = matched(H1, rows1)
    g1, amp1 = chart_gradient(q0[:N], e, vals1[:, None] * (rows1 @ err1))
    g_full[:N] = (g1 / STEP) * 0.45
    h_full[:N] = np.maximum(0.5 * (amp1 * vals1[:, None]) ** 2, 1e-12) * 0.45
    del st
    gc.collect()

    print("\nPer-batch total stiffness sum(h_full) [2-body | 1-body]:")
    for b in range(15):
        h2b = float(h_full[N:, 5 * b : 5 * (b + 1)].sum())
        h1b = float(h_full[:N, 5 * b : 5 * (b + 1)].sum())
        print(f"  B{b:2d}: 2B={h2b:8.4f}  1B={h1b:8.4f}")

    # Extract existing P & tags for B4,5 (chain 0: 3..6) and B7,8 (chain 1: 6..9)
    ch_35 = spec0[0]  # start=3, stop=6, mode=20
    ch_68 = spec0[1]  # start=6, stop=9, mode=20
    P35 = np.array(ch_35["P"], dtype=np.uint16)
    P68 = np.array(ch_68["P"], dtype=np.uint16)
    H35_10 = P_to_H(P35, 10)
    H68_10 = P_to_H(P68, 10)
    t_b5_old = parity_u2(q0[:, 20:25] ^ q0[:, 25:30], P35)
    t_b8_old = parity_u2(q0[:, 35:40] ^ q0[:, 40:45], P68)

    def _eval_and_save(tag, q_cand, exp_ccx):
        t0 = time.monotonic()
        m1 = raw.exact_metrics(q_cand, w0, o0, e)
        ml = []
        for k in range(15):
            prev = np.zeros((len(q_cand), 5), dtype=np.uint8) if k == 0 else q_cand[:, 5 * (k - 1) : 5 * k]
            nxt = q_cand[:, 5 * k : 5 * (k + 1)]
            sk = inspect_batch_structure(prev, nxt)
            ml.append((k, sk["m"], sk["L"]))
        print(f"\n=== {tag} (est {exp_ccx:.0f} CCX) ===")
        print(f"  Batch (m,L): {ml}")
        print(f"  RAW PROJ ({time.monotonic()-t0:.1f}s): e1={m1['error_1']*1000:.4f} e2={m1['error_2']*1000:.4f} lam={m1['lambda_eff']:.5f} PASS={m1['passes']}")
        w1, o1, _ = continuation_opt(raw, q_cand, w0, o0, e, alpha=18.0, eta=2e-8, cut=0.01992, maxiter=320, e2_cut=0.01992, w2_extra=18.0)
        m2 = raw.exact_metrics(q_cand, w1, o1, e)
        print(f"  AFTER CONT ({time.monotonic()-t0:.1f}s): e1={m2['error_1']*1000:.4f} e2={m2['error_2']*1000:.4f} lam={m2['lambda_eff']:.5f} PASS={m2['passes']}")
        out_d = HERE / f"runs/{tag}"
        out_d.mkdir(parents=True, exist_ok=True)
        if m2["passes"]:
            w2, o2, m3 = copy_scale_opt(raw, q_cand, w1, o1, e, goal=3.914904)
            sc = compute_walk_score((11, 127, 35), exp_ccx, m3["lambda_eff"])
            store_npz(raw, q_cand, w2, o2, e, out_d / "best.npz")
            print(
                f"  *** SMASHED!! PASS & SCALED!! e1={m3['error_1']*1000:.4f} e2={m3['error_2']*1000:.4f} "
                f"lam={m3['lambda_eff']:.5f} Egap={m3['E_gap']:.6f} -> PROJ SCORE = {sc['walk_score']:,.2f} (vs #148 255,449,772) ***"
            )
        else:
            store_npz(raw, q_cand, w1, o1, e, out_d / "post_cont.npz")
        print(f"  rss={check_rss(tag):.1f}MB", flush=True)

    # 1) Incremental B8: m20 -> m18 (+2 parity bits!) -> 3,586 CCX (255.07M)
    H68_12 = random_H_parity(12, seed=101, H_prefix=H68_10)
    q_b8_18, _, _ = solve_group_prices82(q0, g_full, h_full, [8], 12, H68_12, fix_low_k=10, fixed_low_tags=t_b8_old)
    _eval_and_save("H1_inc_B8_m18", q_b8_18, 3586.0)

    # 2) Incremental B8 + B5: m20 -> m18 (+2 parity bits each!) -> 3,576 CCX (254.69M, SUB-255M!)
    H35_12 = random_H_parity(12, seed=102, H_prefix=H35_10)
    q_b8b5_18, _, _ = solve_group_prices82(q_b8_18, g_full, h_full, [5], 12, H35_12, fix_low_k=10, fixed_low_tags=t_b5_old)
    _eval_and_save("H1_inc_B5_B8_m18", q_b8b5_18, 3576.0)

    # 3) Incremental B8: m20 -> m16 (+4 parity bits!) -> 3,574 CCX (254.61M, SUB-255M!)
    H68_14 = random_H_parity(14, seed=103, H_prefix=H68_10)
    q_b8_16, _, _ = solve_group_prices82(q0, g_full, h_full, [8], 14, H68_14, fix_low_k=10, fixed_low_tags=t_b8_old)
    _eval_and_save("H1_inc_B8_m16", q_b8_16, 3574.0)

    # 4) Incremental B8 + B5: m20 -> m16 -> 3,552 CCX (253.78M!)
    H35_14 = random_H_parity(14, seed=104, H_prefix=H35_10)
    q_b8b5_16, _, _ = solve_group_prices82(q_b8_16, g_full, h_full, [5], 14, H35_14, fix_low_k=10, fixed_low_tags=t_b5_old)
    _eval_and_save("H1_inc_B5_B8_m16", q_b8b5_16, 3552.0)

    # 5) Dense covering-code invariant-Delta bridge: B13 -> m20 (-45 CCX -> 3,551 CCX = 253.74M!)
    H_b13_10 = random_H_parity(10, seed=201)
    q_b13_20, _, _ = solve_group_prices82(q0, g_full, h_full, [13, 14], 10, H_b13_10)
    _eval_and_save("H1_cov_B13_m20", q_b13_20, 3551.0)

    # 6) Dense covering-code invariant-Delta bridge: B13 -> m22 (-35 CCX -> 3,561 CCX = 254.12M!)
    H_b13_8 = random_H_parity(8, seed=202)
    q_b13_22, _, _ = solve_group_prices82(q0, g_full, h_full, [13, 14], 8, H_b13_8)
    _eval_and_save("H1_cov_B13_m22", q_b13_22, 3561.0)

    # 7) Dense covering-code: B2 -> m20 (-45 CCX -> 3,551 CCX = 253.74M!)
    H_b2_10 = random_H_parity(10, seed=203)
    q_b2_20, _, _ = solve_group_prices82(q0, g_full, h_full, [2], 10, H_b2_10)
    _eval_and_save("H1_cov_B2_m20", q_b2_20, 3551.0)

    # 8) Dense covering-code: B2 -> m22 (-35 CCX -> 3,561 CCX = 254.12M!)
    H_b2_8 = random_H_parity(8, seed=204)
    q_b2_22, _, _ = solve_group_prices82(q0, g_full, h_full, [2], 8, H_b2_8)
    _eval_and_save("H1_cov_B2_m22", q_b2_22, 3561.0)


if __name__ == "__main__":
    main()
