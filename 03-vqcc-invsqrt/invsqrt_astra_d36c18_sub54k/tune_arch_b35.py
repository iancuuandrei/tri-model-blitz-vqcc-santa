"""Lightning-fast (<10s) stage-by-stage error breakdown + LP tuning of ARCH B-35 (Q=35, m=7, delta/d + U19)!"""
from __future__ import annotations

import os
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import fast_diag_t22 as f
from compare_q35_champions import MAX_X, norm_root_m, nr_div_exact, eval_word_and_lp
from test_theorem28_arch_b35 import div1_delta_d_trunc, div2_from_q1_trunc_fixed, _wrap


def h1_eps_pairs(z: dict, S: int = 14, cube_digits: int = 5, const: float = 0.0) -> np.ndarray:
    """Exact signed-digit pair sum for d_eps = 1.5*P_eff^2/2^26 + 2.5*P_eff^3/2^52 on 18-bit P18 (z[1..18])!
    Note: 1.5 * P_eff^2 / 2^26 = 1536 - sum_{1<=i<j<=18} (z_i ^ z_j) * 3 * 2^{11 - i - j}!
    """
    g = max(S - 11, 0)
    A = np.zeros(len(z[1]), dtype=np.int64)
    left_out = 0.0
    for i in range(1, 19):
        for j in range(i + 1, 19):
            if i + j <= S:
                # 3 * 2^{11 + g - i - j} = 3 << (11 + g - i - j)
                A += (z[i] ^ z[j]) * (np.int64(3) << (11 + g - i - j))
            else:
                left_out += 0.5 * 3.0 * (2.0 ** (11 - i - j))
    Pc = np.zeros(len(z[1]), dtype=np.float64)
    for j in range(1, cube_digits + 1):
        Pc += (1 - 2 * z[j]) * (2.0 ** (18 - j))
    cube = np.floor(2.5 * (Pc ** 3) / float(1 << 52) + 0.5).astype(np.int64)
    sq = np.floor(((1536 << g) - A + (const - left_out) * (1 << g)) / (1 << g) + 0.5).astype(np.int64)
    return sq + cube


def h1_eps_ideal(P18: np.ndarray) -> np.ndarray:
    Pf = (2 * P18 + 1).astype(np.float64)
    eps = -2.0 * Pf / float(1 << 26)
    return np.floor((1 << 26) * (0.375 * eps**2 - 0.3125 * eps**3 + (35/128) * eps**4) + 0.5).astype(np.int64)


def raw_err_ratio(xs: np.ndarray, W: np.ndarray):
    xf = xs.astype(np.float64)
    y0 = 1.0 / np.sqrt(xf)
    r_err = 1.0 - xf * (y0 * y0)
    ph = ((-W) & ((np.int64(1) << 36) - 1)).astype(np.float64) * (2.0 ** -36)
    dt = ph - y0 - 0.5 * y0 * r_err
    dt -= np.round(dt)
    tol = y0 * (2.0 ** -24)
    rr = np.abs(dt) / tol
    wi = int(np.argmax(rr))
    return float(rr[wi]), int(xs[wi]), int(np.count_nonzero(rr >= 1.0))


def main():
    t0 = time.perf_counter()
    xs_samp = np.unique(np.concatenate([
        np.arange(1, 4097, dtype=np.int64),
        np.arange(1_040_400, 1_048_576, dtype=np.int64),
        np.arange(1, MAX_X + 1, 21, dtype=np.int64),
    ]))
    mask64 = xs_samp >= 64
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_samp, m=7)

    # Exact reference P_true = -2^26 * (delta / (32 d^2))
    eps_true = delta7.astype(np.float64) / (16.0 * (d7.astype(np.float64) ** 2))
    P_true = -float(1 << 26) * 0.5 * eps_true
    N_true = float(1 << 26) * ((1.0 + eps_true) ** -0.5 - 1.0)

    print("=== 1. STAGE-BY-STAGE ERROR BREAKDOWN (in N_reg19 LSBs, 1 LSB = 0.25x tol!) ===", flush=True)
    for r1 in (17, 18, 19):
        _, Q1_ex, _ = nr_div_exact(delta7, d7, shift_top=5, rows=r1)
        q1_true = delta7.astype(np.float64) / d7.astype(np.float64)
        for F1 in (2, 3, 4, 5):
            for rule1 in ("0and", "1and"):
                s1, Q1, tof1 = div1_delta_d_trunc(Q7, delta7, rows=r1, F1=F1, rule=rule1)
                q1_hat = (2 * Q1 + 1).astype(np.float64) * (2.0 ** (5 - r1))
                # Contribution of DIV1 error to N_reg19 = -2^26 * (q1_err) / (32 * d):
                n_err1 = -float(1 << 26) * (q1_hat - q1_true) / (32.0 * d7.astype(np.float64))
                print(
                    f"  DIV1 r1={r1} F1={F1} {rule1}: tof_f={tof1:3d} | "
                    f"N_err in [{n_err1[mask64].min():+6.2f}, {n_err1[mask64].max():+6.2f}], rms={np.sqrt(np.mean(n_err1[mask64]**2)):.3f}",
                    flush=True,
                )

    print("\n=== 2. DIV2 TRUNCATION ERROR BREAKDOWN (F2 = 0, 1, 2 on r1=18 F1=4 1and) ===", flush=True)
    s1, Q1, tof1 = div1_delta_d_trunc(Q7, delta7, rows=18, F1=4, rule="1and")
    for F2 in (0, 1, 2):
        z2, P18, tof2 = div2_from_q1_trunc_fixed(Q7, Q1, k7, rows1=18, rows2=17, F2=F2, fold_k8=True)
        n_err12 = (2 * P18 + 1).astype(np.float64) - P_true
        print(
            f"  DIV1(18,4)+DIV2(17,F2={F2}): tof1={tof1} tof2={tof2} | "
            f"P_err in [{n_err12[mask64].min():+6.2f}, {n_err12[mask64].max():+6.2f}], rms={np.sqrt(np.mean(n_err12[mask64]**2)):.3f}",
            flush=True,
        )

    print("\n=== 3. GLOBAL 2^18 INJECTIVITY & ACCURACY OF SIGNED-DIGIT PAIRS H1 (d_eps) ===", flush=True)
    idx18 = np.arange(1 << 18, dtype=np.int64)
    z_a = {j: (idx18 >> (j - 1)) & 1 for j in range(1, 19)}
    P_a = -(z_a[1] << 17)
    for j in range(2, 19):
        P_a = P_a + ((1 - z_a[j]) << (18 - j))
    reach = (P_a >= -130_815) & (P_a <= 130_308)
    d_id_a = h1_eps_ideal(P_a)
    for S, cd in [(13, 4), (13, 5), (14, 5), (15, 5), (15, 6)]:
        d_p = h1_eps_pairs(z_a, S=S, cube_digits=cd)
        N_p = 2 * P_a + d_p + 1
        c_all = (1 << 18) - len(np.unique(N_p))
        c_rch = int(np.sum(reach)) - len(np.unique(N_p[reach]))
        e_p = d_p[reach] - d_id_a[reach]
        print(
            f"  pairs(S={S:2d}, c={cd}): coll_all={c_all:3d}/262,144 (reach={c_rch:3d}) | "
            f"d_err in [{e_p.min():+3d}, {e_p.max():+3d}], rms={np.sqrt(np.mean(e_p**2)):.3f} N-LSB",
            flush=True,
        )

    print("\n=== 4. END-TO-END RAW + LP33/LP32 FOR PASSING ARCH B-35 CONFIGS (160k sample, x>=64) ===", flush=True)
    for r1, F1, rule1, F2 in [
        (18, 3, "1and", 1),
        (18, 4, "0and", 1),
        (18, 4, "1and", 1),
        (18, 4, "1and", 2),
        (19, 4, "1and", 1),
        (18, 5, "1and", 1),
    ]:
        s1, Q1, tof1 = div1_delta_d_trunc(Q7, delta7, rows=r1, F1=F1, rule=rule1)
        z2, P18, tof2 = div2_from_q1_trunc_fixed(Q7, Q1, k7, rows1=r1, rows2=17, F2=F2, fold_k8=True)
        for h_tag, d_u in [
            ("ideal",    h1_eps_ideal(P18)),
            ("pairs14_5", h1_eps_pairs(z2, S=14, cube_digits=5)),
            ("pairs15_5", h1_eps_pairs(z2, S=15, cube_digits=5)),
        ]:
            # Quick offset scan on raw_r first!
            best_off, best_rr = 0, 999.0
            for off in (-2, -1, 0, 1, 2):
                Nraw = 2 * P18 + d_u + 1 + off
                wr = int(np.count_nonzero((Nraw[mask64] < -(1 << 18)) | (Nraw[mask64] >= (1 << 18))))
                if wr > 0:
                    continue
                y_bm, _ = f.bm_u19_fast(Q7, Nraw, tail=8, mode="1wire_frac")
                W = f.build_word_36(k7, y_bm, digits=26)
                rr, _, _ = raw_err_ratio(xs_samp[mask64], W[mask64])
                if rr < best_rr:
                    best_rr, best_off = rr, off
            Nraw = 2 * P18 + d_u + 1 + best_off
            y_bm, _ = f.bm_u19_fast(Q7, Nraw, tail=8, mode="1wire_frac")
            W = f.build_word_36(k7, y_bm, digits=26)
            if best_rr < 1.8:
                r33 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=33, max_iter=8)
                r32 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=32, max_iter=8)
                print(
                    f"  r1={r1} F1={F1} {rule1:4s} F2={F2} (d1={tof1:3d} d2={tof2:3d}) {h_tag:9s}({best_off:+d}): raw={best_rr:.3f} | "
                    f"33r: f={r33['fail']} m={r33['m']:12,.0f} C={r33['c_rot']:6.2f} | "
                    f"32r: f={r32['fail']:2d} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f}",
                    flush=True,
                )
            else:
                print(f"  r1={r1} F1={F1} {rule1:4s} F2={F2} (d1={tof1:3d} d2={tof2:3d}) {h_tag:9s}({best_off:+d}): raw={best_rr:.3f} (SKIP LP)", flush=True)

    print(f"\nDone in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
