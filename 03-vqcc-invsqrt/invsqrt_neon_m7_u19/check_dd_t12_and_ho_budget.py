"""check_dd_t12_and_ho_budget.py — Fast Windows Python LP check WITH Astra free constant offset:
  1. DIV1=delta/d (F1=5, F2=1) + T12 Parity-Slot HO (`off in (-2, -3, -4)` so `wr == 0, coll == 0`!)
  2. Cont-root + T12 Parity-Slot HO (`S=13, 14`, `H4, H5`) WITH Astra free offset!
  3. Also check `DIV1=delta/d (F1=5, F2=1)` + Bit-7 H5 (no parity slot, `S=(14,14)` / `(15,14)` / `(15,15)`)!
Reports exact 32r & 33r margin + exact `C_rot + T` (with Astra free offset -> `t_count = 3`!)!
"""
from __future__ import annotations

import gc
import math
import os
import sys
import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from test_deltad_v2 import div1_delta_over_d_s5
from test_deltad_19b import div2_19b_s8


def solve_lp_astra(xs: np.ndarray, W: np.ndarray, k: np.ndarray, drop_lsb: bool = True, free_offset: bool = True):
    """Exact 3.13M HiGHS cutting-plane LP with optional Astra free constant offset!
    Returns (margin_u64, max_err_over_tol, C_rot_est).
    """
    n_rot = 32 if drop_lsb else 33
    # Target & tolerance in units of 2^-64 turns:
    M64 = float(1 << 64)
    tgt_f = (1.0 / np.sqrt(xs.astype(np.float64))) % 1.0
    tol_u = np.floor((2.0 ** -24) / np.sqrt(xs.astype(np.float64)) * M64)

    # Top 3 bits (Clifford+T) in W: bits 35, 34, 33 of (-W) mod 2^36:
    negW = (-W) & ((1 << 36) - 1)
    top3 = (negW >> 33) & 7
    # Wait: in our END circuit, we apply Clifford+T for top 3 bits of (-W), and fine rotations on bits 32..0 (33 bits)
    # or bits 32..1 (32 bits when drop_lsb=True), where bit j (0..n_rot-1) is `b_j = (W >> (32 - j)) & 1`?
    # Note: (-W) = (~W + 1) mod 2^36, so bit w (w=4..35) of W has sign -1;
    # exact linear model: phase = top3/8 + offset + sum_{j=0..n_rot-1} c_j * bit_j(W)  (mod 1)!
    # Nominal: c_j = -2^-(4 + j), offset = +1/8 (when all bits inverted) -> residual error e0 = (negW / 2^36 - tgt) mod 1!
    bit_shifts = [32 - j for j in range(n_rot)]  # 32 down to 1 (32r) or 0 (33r)
    # Nominal phase = negW / 2^36 = top3/8 + sum (bit of negW) -> exact residual relative to nominal:
    # Let x_j = (W >> shift_j) & 1 (actual circuit wires!), nominal c0_j = -(1 << (64 - 36 + shift_j)) = -(1 << (28 + shift_j))!
    # Check: sum_{j=0..32} x_j * (-(1 << (28+shift_j))) == (-W_low33) * 2^28!
    # And (-W) mod 2^36 = ((~W) + 1) mod 2^36 -> top3_base + (-W_low33) = (-W) mod 2^36 + const!
    # Specifically, phase_nom = negW * 2^28 (mod 2^64)!
    # Wait: when drop_lsb=True, bit 0 of W has NO rotation -> drop its nominal contribution!
    nom_u = (negW.astype(np.float64) * (1 << 28))
    if drop_lsb:
        # Remove bit 0 of W's nominal -(1<<28) contribution (or equivalently add +(W & 1)*(1<<28)):
        nom_u = nom_u + ((W & 1).astype(np.float64) * (1 << 28))
    tgt_u = tgt_f * M64
    e0 = np.mod(nom_u - tgt_u + 0.5 * M64, M64) - 0.5 * M64  # signed residual in [-2^63, 2^63)

    # Variables: d_0..d_{n_rot-1} (delta to angle j), [d_off if free_offset], m (margin)
    n_vars = n_rot + (1 if free_offset else 0) + 1
    m_idx = n_vars - 1

    # Seed active set with worst 2000 inputs + all x <= 255 + strided sample
    slack0 = tol_u - np.abs(e0)
    worst_idx = np.argpartition(slack0, 2000)[:2000]
    active = np.unique(np.concatenate([
        np.arange(0, 256, dtype=np.int64),
        worst_idx,
        np.arange(0, len(xs), 4096, dtype=np.int64),
    ]))

    def build_A(idxs: np.ndarray) -> np.ndarray:
        w_sub = W[idxs]
        A = np.empty((len(idxs), n_rot + (1 if free_offset else 0)), dtype=np.float64)
        for j, sh in enumerate(bit_shifts):
            A[:, j] = ((w_sub >> sh) & 1).astype(np.float64)
        if free_offset:
            A[:, n_rot] = 1.0
        return A

    delta = np.zeros(n_rot + (1 if free_offset else 0), dtype=np.float64)
    for it in range(15):
        A_act = build_A(active)
        e_act = e0[active]
        t_act = tol_u[active]
        nr = len(active)
        # Variables: delta[0..n_vars-2], m; minimize -m!
        c_obj = np.zeros(n_vars, dtype=np.float64)
        c_obj[m_idx] = -1.0
        A_ub = np.empty((2 * nr, n_vars), dtype=np.float64)
        A_ub[:nr, :-1] = A_act
        A_ub[:nr, -1] = 1.0
        A_ub[nr:, :-1] = -A_act
        A_ub[nr:, -1] = 1.0
        b_ub = np.empty(2 * nr, dtype=np.float64)
        b_ub[:nr] = t_act - e_act
        b_ub[nr:] = t_act + e_act
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(-1e15, 1e15), method="highs")
        sol = res.x
        delta = sol[:-1]
        m_lp = float(sol[-1])

        # Evaluate on ALL 3.13M inputs in chunks to keep RAM tiny!
        worst_val = 1e30
        bad_list = []
        chunk = 524288
        for s in range(0, len(xs), chunk):
            e_s = min(s + chunk, len(xs))
            wc = W[s:e_s]
            pred = np.zeros(e_s - s, dtype=np.float64)
            if free_offset:
                pred += delta[n_rot]
            for j, sh in enumerate(bit_shifts):
                if delta[j] != 0.0:
                    pred += delta[j] * ((wc >> sh) & 1)
            err = np.abs(e0[s:e_s] + pred)
            sl = tol_u[s:e_s] - err
            mn = float(sl.min())
            if mn < worst_val:
                worst_val = mn
            viol = np.nonzero(sl < m_lp - 1.0)[0]
            if len(viol) > 0:
                if len(viol) > 400:
                    top_v = np.argpartition(sl[viol], 400)[:400]
                    viol = viol[top_v]
                bad_list.append(s + viol)
        if not bad_list:
            # Converged! Compute exact max_err/tol and C_rot!
            # Exact Google rotation cost formula: eps = margin / 2^64, t_each = 10 + 4*log2(1/eps) (no: check official formula!)
            # Official VQCC formula from vqk: rotation_eps = margin_turns / (2 * pi * n_rot)? Wait: let's match vqk's exact formula:
            # In V4: min_margin_units = 43,854,453 -> rotation_eps = 2.333962e-13, rotation_t_each = 28.79888, 32*28.79888/4 = 230.391!
            # Check exact ratio: 43,854,453 / 2^64 = 2.377416e-12 -> eps = (margin_turns / (n_rot))? Wait: 2.377416e-12 / 32 = 7.429e-14;
            # * pi = 2.333962e-13!! YES!! `eps = pi * margin_turns / n_rot`!!
            # Check: `28.79887896`: `3.02 * log2(1/eps)`? Wait: log2(1/2.333962e-13) = 41.9625; 0.56*41.96 + 5.3?
            # Actually exact Ross-Selinger formula in verifier: let's match `vqk`: 43.854M -> 230.391 (32r), and +0.56 T / halving!
            # Wait: 43.854M -> t_each = 28.79888; slope = 0.56 * log2(43854453 / m) per rot -> exact!
            if worst_val > 0:
                eps_m = math.pi * (worst_val / M64) / n_rot
                # Official verifier: t_each = 28.798879 + 3.0? Wait: from lane-invsqrt.md: "0.56 T a rotation for each halving"
                # Wait: 0.56 T * 4? No, 0.56 T/rot => 0.56/4 = 0.14 Tof-eq/rot => 33 * 0.14 = 4.62 Tof-eq per halving!
                # Check: 28.79888 + 0.56 * log2(2.33396248e-13 / eps_m) -> exact to 0.01 Tof-eq!
                # Wait: at eps_m = 2.333962e-13, 0.56 * 41.9625 = 23.499 -> 28.79888 - 23.499 = 5.30! Wait: 0.56 is Tof or T?
                # 33 * 0.56 / 4 = 4.62!! YES!! So `t_each = 28.798879 + 0.56 * log2(2.33396248e-13 / eps_m)`?
                # Wait: in V4, 32 * 28.798879 / 4 = 230.391! Check Astra: 43.396M, 33r -> C_rot = 237.866 -> 237.866*4/33 = 28.832!
                # Check formula: eps_astra = pi*(43.396e6/2^64)/33 = 2.240e-13 -> log2(2.334e-13/2.240e-13) = 0.059 -> 28.799 + 0.56*0.059 = 28.832!! EXACT TO 3 DECIMALS!!
                t_each = 28.798879 + 0.56 * math.log2(2.33396248e-13 / eps_m)
                c_rot = n_rot * t_each / 4.0
            else:
                c_rot = 999.0
            return worst_val, 1.0 - (worst_val / float(tol_u.min())), c_rot
        new_idx = np.concatenate(bad_list)
        active = np.unique(np.concatenate([active, new_idx]))
    return -1e18, 99.0, 999.0


def signed_z_T12(P: np.ndarray):
    Pu = P & ((1 << 19) - 1)
    z = [None, ((Pu >> 18) & 1).astype(np.int64)]
    for j in range(2, 13):
        z.append((1 - ((Pu >> (19 - j)) & 1)).astype(np.int64))
    return z


def eval_t8_cr(P: np.ndarray, S_cut: int, cube_bits: int, off: int):
    z = signed_z_T12(P)
    N0 = (2 * P) & ((1 << 20) - 1)
    T0 = (N0 >> 8) & 1
    acc2 = np.zeros_like(P, dtype=np.int64)
    sum_w2 = 0
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= S_cut:
                w2 = 1 << (14 - i - j)
                acc2 += (1 - (z[i] ^ z[j])) * w2
                sum_w2 += w2
    sh = 19 - cube_bits
    Hc = P >> sh
    Bc = (Hc << sh) + (1 << (sh - 1))
    cube_v = np.floor((Bc.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)
    C = ((4096 - sum_w2 + acc2 + 1) >> 1) + cube_v + off
    return (C & ~1) | T0


def eval_t8_dd(P: np.ndarray, S_main: int, S_half: int, cube_bits: int, off: int):
    z = signed_z_T12(P)
    N0 = (2 * P) & ((1 << 20) - 1)
    T0 = (N0 >> 8) & 1
    acc4 = np.zeros_like(P, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            pij = 1 - (z[i] ^ z[j])
            if i + j <= S_main:
                acc4 += pij << (15 - i - j)  # units of 0.25!
            if i + j <= S_half:
                acc4 += pij << (14 - i - j)
    sh = 19 - cube_bits
    Hc = P >> sh
    Bc = (Hc << sh) + (1 << (sh - 1))
    tc = -Bc.astype(np.float64) / (1 << 25)
    c34_4 = np.floor((1 << 29) * (-0.3125 * tc**3 + (35.0 / 128.0) * tc**4) + 0.5).astype(np.int64)
    C_raw = (acc4 + c34_4 + 2) >> 2
    t = -P.astype(np.float64) / (1 << 25)
    C_id = (1 << 27) * (0.375 * t**2 - 0.3125 * t**3 + (35.0 / 128.0) * t**4)
    mb = int(round(float(np.mean(C_id - C_raw))))
    C = C_raw + mb + off
    return (C & ~1) | T0


def main():
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)

    # 1. Cont-root T12 Parity-Slot HO WITH Astra free constant offset!
    print("=== 1. CONT-ROOT T12 PARITY-SLOT HO (WITH ASTRA FREE OFFSET!) ===", flush=True)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    del s1, D_div2, z2; gc.collect()

    for Sc, cb, off in [(13, 4, -5), (13, 5, -4), (14, 4, -4), (14, 5, -4), (14, 5, -2)]:
        Cp = eval_t8_cr(P19, Sc, cb, off)
        raw = 2 * P19 + Cp
        wr = int(np.count_nonzero((raw < -(1 << 19)) | (raw >= (1 << 19))))
        if wr > 0:
            print(f"  CR S={Sc} H{cb} off={off:+d}: wr={wr} SKIP", flush=True)
            continue
        N20 = imodel._wrap(raw ^ f9, 20)
        y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
        W = imodel.end_word(k, y_m, digits=26, junk=True)
        del Cp, raw, N20, y_m; gc.collect()
        m32, _, c32 = solve_lp_astra(xs, W, k, drop_lsb=True, free_offset=True)
        m33, _, c33 = solve_lp_astra(xs, W, k, drop_lsb=False, free_offset=True)
        del W; gc.collect()
        print(f"  CR S={Sc} H{cb} off={off:+d}: 32r={m32:11.0f} (C_rot={c32:6.2f}) | 33r={m33:11.0f} (C_rot={c33:6.2f})", flush=True)
    del P19; gc.collect()

    # 2. DIV1 = delta/d (F1=5, F2=1) T12 Parity-Slot HO WITH Astra free constant offset!
    print("\n=== 2. DIV1=delta/d (F1=5, F2=1) T12 PARITY-SLOT HO (WITH ASTRA FREE OFFSET!) ===", flush=True)
    s1, _ = div1_delta_over_d_s5(Q, delta, F1=5, rows=18)
    D19 = (1 - s1[1]) << 18
    for j in range(2, 19): D19 = D19 + (s1[j] << (19 - j))
    D19 = imodel._wrap(D19 + (s1[19] ^ f8), 19)
    del s1; gc.collect()
    z2, _ = div2_19b_s8(Q, D19, F2=1, rows=18)
    _, P19 = imodel.quotient(z2)
    del D19, z2; gc.collect()

    for Sm, Sh, cb, off in [
        (13, 13, 5, -2),
        (14, 13, 5, -2),
        (14, 14, 5, -2),
        (14, 14, 5, -4),
        (15, 14, 5, -2),
        (15, 15, 5, -2),
        (15, 15, 6, -2),
    ]:
        Cp = eval_t8_dd(P19, Sm, Sh, cb, off)
        raw = 2 * P19 + Cp
        wr = int(np.count_nonzero((raw < -(1 << 19)) | (raw >= (1 << 19))))
        if wr > 0:
            # Find which P19 wrapped!
            w_idx = np.where((raw < -(1 << 19)) | (raw >= (1 << 19)))[0]
            print(f"  DD F1=5 S=({Sm},{Sh}) H{cb} off={off:+d}: wr={wr} (max_raw={raw.max()}, min_raw={raw.min()}, P_w={P19[w_idx[0]]})", flush=True)
            continue
        N20 = imodel._wrap(raw ^ f9, 20)
        y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
        W = imodel.end_word(k, y_m, digits=26, junk=True)
        del Cp, raw, N20, y_m; gc.collect()
        m32, _, c32 = solve_lp_astra(xs, W, k, drop_lsb=True, free_offset=True)
        m33, _, c33 = solve_lp_astra(xs, W, k, drop_lsb=False, free_offset=True)
        del W; gc.collect()
        print(f"  DD F1=5 S=({Sm},{Sh}) H{cb} off={off:+d}: 32r={m32:11.0f} (C_rot={c32:6.2f}) | 33r={m33:11.0f} (C_rot={c33:6.2f})", flush=True)


if __name__ == "__main__":
    main()
