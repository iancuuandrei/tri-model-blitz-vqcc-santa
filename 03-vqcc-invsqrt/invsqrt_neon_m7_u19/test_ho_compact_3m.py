"""test_ho_compact_3m.py — Test ultra-compact H10 / H11 / 2-tier HO tables on DIV1 = delta/d (F1=5,F2=1 & F1=4,F2=1)
and on continued-root across ALL 3,133,452 inputs with exact HiGHS LP (32r & 33r) + injectivity + c12/c9 recovery!
"""
from __future__ import annotations

import gc
import sys
import time
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from test_deltad_v2 import div1_delta_over_d_s5
from test_deltad_19b import div2_19b_s8
from test_deltad_3m_lp import solve_lp_exact


def eval_ideal_C(P: np.ndarray, mode: str) -> np.ndarray:
    t = -P.astype(np.float64) / (1 << 25)
    if mode == "deltad":
        return (1 << 27) * (0.375 * t**2 - 0.3125 * t**3 + (35.0 / 128.0) * t**4)
    else:
        # continued-root: t_cr = -P / 2^26 => 2^27 * (t_cr^2 - t_cr^3) = P^2/2^25 + P^3/2^51
        tcr = -P.astype(np.float64) / (1 << 26)
        return (1 << 27) * (tcr**2 - tcr**3)


def test_arch(xs, k, Q, delta, mode: str, F1: int = 5, F2: int = 1):
    print(f"\n=======================================================================", flush=True)
    print(f"ARCH: {mode} (F1={F1}, F2={F2})", flush=True)
    print(f"=======================================================================", flush=True)
    if mode == "deltad":
        s1, _ = div1_delta_over_d_s5(Q, delta, F1=F1, rows=18)
        D19 = (1 - s1[1]) << 18
        for j in range(2, 19):
            D19 = D19 + (s1[j] << (19 - j))
        D19 = imodel._wrap(D19 + (s1[19] ^ (k >= 8).astype(np.int64)), 19)
        del s1; gc.collect()
        z2, _ = div2_19b_s8(Q, D19, F2=F2, rows=18)
        _, P19 = imodel.quotient(z2)
        del D19, z2; gc.collect()
    else:
        f8 = ((k == 8) | (k == 9)).astype(np.int64)
        s1, _ = imodel.div1(Q, delta, rows=17)
        D18 = (1 - s1[1]) << 17
        for j in range(2, 18):
            D18 = D18 + (s1[j] << (18 - j))
        D18 = imodel._wrap(D18 + (s1[18] ^ f8), 18)
        del s1; gc.collect()
        z2, _ = imodel.div2(Q, D18, rows=18)
        _, P19 = imodel.quotient(z2)
        del D18, z2; gc.collect()

    # Collect unique reachable P19!
    uP = np.unique(P19)
    print(f"  Unique reachable P19: {len(uP):,d}, range=[{uP.min()}, {uP.max()}]", flush=True)

    # Test top-K bit approximations of C(P19) (ONLY reading top K bits of P19: N20[20-K .. 19]!)
    # Notice: P19 = (H_K << (19 - K)) + L_{19-K}, with centered midpoint P_hat = (H_K << (19-K)) + (1 << (18-K))!
    # Also test 2-tier H8 + H11 linear (C_H8 + C_lin(H8, z9..z11))!
    C_exact_u = eval_ideal_C(uP, mode)

    for K in (9, 10, 11, 12):
        sh = 19 - K
        # In 2*P19 on N20[0..19]: P19 bits [sh..18] sit on N20[sh+1 .. 19]!
        # Centered P_hat from top K bits of P19:
        HK_u = uP >> sh
        P_hat_u = (HK_u << sh) + (1 << (sh - 1))
        C_K_u = np.floor(eval_ideal_C(P_hat_u, mode) + 0.5).astype(np.int64)
        err = C_K_u - C_exact_u

        # Check bijectivity on ALL reachable uP for offsets -2..+1!
        for off in (-1, 0):
            raw_u = 2 * uP + C_K_u + off
            wr = int(np.count_nonzero((raw_u < -(1 << 19)) | (raw_u >= (1 << 19))))
            coll = len(uP) - len(np.unique(raw_u))
            if wr > 0 or coll > 0:
                print(f"  [H{K:2d} off={off:+d}] err=[{err.min():+.2f},{err.max():+.2f}] rms={np.sqrt(np.mean(err**2)):.2f} | wr={wr} coll={coll} (SKIP)", flush=True)
                continue
            # Full 3.13M LP test!
            HK = P19 >> sh
            P_hat = (HK << sh) + (1 << (sh - 1))
            C_K = np.floor(eval_ideal_C(P_hat, mode) + 0.5).astype(np.int64)
            raw_N = 2 * P19 + C_K + off
            N20 = imodel._wrap(raw_N ^ ((k == 9) | (k == 10)).astype(np.int64), 20)
            y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
            W = imodel.end_word(k, y_m, digits=26, junk=True)
            del N20, y_m, raw_N, C_K, HK, P_hat; gc.collect()
            sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
            sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
            del W; gc.collect()
            print(
                f"  [H{K:2d} off={off:+d}] err=[{err.min():+.2f},{err.max():+.2f}] rms={np.sqrt(np.mean(err**2)):.2f} coll=0 wr=0 | "
                f"33r={sl33:11.0f} ({mr33:.4f}x, C~{cr33:.1f}) | 32r={sl32:11.0f} ({mr32:.4f}x, C~{cr32:.1f})",
                flush=True,
            )

    # Also test EXACT 2-tier (H8 + C_lin(H8, N20[9..11])) = 12 linear pairs + H8-only square/cube!
    # Check c_12 recovery rule: [lo12' < g(H8')] == c_12!
    H8_u = uP >> 11
    L11_u = uP & 2047
    # L11_hi3 = top 3 bits of L11 = N20[9..11] (bits 8..10 of L11 -> centered +128)
    L11_q = ((L11_u >> 8) << 8) + 128
    scale = 1.5 if mode == "deltad" else 1.0
    # Center P = 2^11 * H8 + L11_q:
    # C_H8(H8) = round(scale * (2^11 * H8)^2 / 2^25 + c3 * (2^11 * H8)^3 / 2^51 + ...)
    # C_lin(H8, L11_q) = round(scale * 2 * (2^11 * H8) * L11_q / 2^25) + 48 (shifted positive into [0, 96]!)
    C_H8_u = np.floor(eval_ideal_C(H8_u << 11, mode) + 0.5).astype(np.int64)
    # Linear term shifted positive so it's in [0, 95] (or [0, 63]):
    # Note: for H8 in [-128, 127], L11_q in [128, 1920]:
    #   scale * H8 * L11_q / 2^13:
    #   deltad (scale=1.5): [-45.0, +44.6] -> +48 => [3, 93] (< 128 = 2^7!)
    #   cont-root (scale=1.0): [-30.0, +29.8] -> +32 => [2, 62] (< 64 = 2^6!)
    shift_lin = 48 if mode == "deltad" else 32
    C_lin_u = np.floor(scale * H8_u.astype(np.float64) * L11_q.astype(np.float64) / (1 << 13) + 0.5).astype(np.int64) + shift_lin
    C_H8_adj_u = C_H8_u - shift_lin  # can be slightly negative at H8=0; shift by +shift_lin?
    # Wait: keep C_H8_adj >= 0 by using C_lin signed OR adding +shift_lin to C_H8_adj -> no, we want total = C_H8 + C_lin - shift_lin!
    # Check c_12 recovery for L_mid = (2*L11 + C_lin) mod 4096 (Wait: L_mid can wrap 4096? Check!):
    # Actually test directly: Stage 1 adds C_lin (signed or shifted) to N20[0..8], Stage 2 adds C_H8_adj to N20[0..11]!
    raw_2t = 2 * uP + (C_H8_u + C_lin_u - shift_lin)
    err_2t = (C_H8_u + C_lin_u - shift_lin) - C_exact_u
    print(f"  [2-tier H8+3b] err=[{err_2t.min():+.2f},{err_2t.max():+.2f}] rms={np.sqrt(np.mean(err_2t**2)):.2f}, C_lin rng=[{C_lin_u.min()},{C_lin_u.max()}]", flush=True)
    # Test c_12 rule on (2*L11 + C_lin - shift_lin) + C_H8:
    # Suppose Stage 1 adds (C_lin - shift_lin) signed into N20[0..11] (no, wait: if signed, borrow at bit 12?!)
    # Better: keep BOTH positive! C_lin_pos in [0, 93], C_H8_pos = C_H8 - shift_lin? Wait: at H8=0, C_H8=0 -> C_H8 - 48 = -48 < 0!
    # Instead: shift L11_q by -1024 -> L11_c = L11_q - 1024 in [-896, +896]!
    # Then C_H8(H8 + 0.5) = ideal_C((H8 << 11) + 1024) >= 0 ALWAYS, AND |C_lin_c| <= 1.5*128*896/8192 = 21.0!!
    # WHOA!! CHECK THAT!! WITH CENTERED H8+0.5, |C_lin_c| <= 21 (HALF AS BIG!!)!
    C_H8c_u = np.floor(eval_ideal_C((H8_u << 11) + 1024, mode) + 0.5).astype(np.int64)
    C_linc_u = np.floor(scale * (H8_u + 0.5) * (L11_q - 1024.0) / (1 << 13) + 0.5).astype(np.int64)
    # Check if L_mid = 2*L11 + C_linc EVER goes < 0 or >= 4096!
    L_mid_u = 2 * L11_u + C_linc_u
    neg_lm = int(np.count_nonzero(L_mid_u < 0))
    ovf_lm = int(np.count_nonzero(L_mid_u >= 4096))
    # Check c_12 = [L_mid + C_H8c >= 4096] vs [L_new < C_H8c(H8')]!
    L_new_u = (L_mid_u + C_H8c_u) & 4095
    c12_true = ((L_mid_u + C_H8c_u) >> 12)
    H8_new = H8_u + c12_true
    C_H8c_new = np.floor(eval_ideal_C((H8_new << 11) + 1024, mode) + 0.5).astype(np.int64)
    c12_pred = (L_new_u < C_H8c_new).astype(np.int64)
    c12_mis = int(np.count_nonzero(c12_pred != c12_true))
    print(f"  [Centered H8+0.5] C_linc rng=[{C_linc_u.min()},{C_linc_u.max()}] | L_mid<0:{neg_lm}, >=4096:{ovf_lm} | c12_rule [L_new < g(H8')] mismatches={c12_mis}/{len(uP)}!!", flush=True)


def main():
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    test_arch(xs, k, Q, delta, "deltad", F1=5, F2=1)
    test_arch(xs, k, Q, delta, "deltad", F1=4, F2=1)
    test_arch(xs, k, Q, delta, "controot")


if __name__ == "__main__":
    main()
