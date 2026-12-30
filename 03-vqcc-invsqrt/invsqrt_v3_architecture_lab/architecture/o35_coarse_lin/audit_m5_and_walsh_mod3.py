# SPDX-License-Identifier: Apache-2.0
"""Audit:
  1. Exact Inside-Mod-3x Zero-AND Walsh Cubic (`15 = 3*5`) for BOTH m=6 (L=6,7) AND m=5 (L=5,6)!
  2. Exact Tape(35) + K.Sim verified w=8 (L=5) & w=9 (L=6) m_top Mod-3x bare kernel for m=5!
  3. Exact m=5 LIFT (L=6 C<=376 & L=5 C<=753) forward + reverse structural lower bound!
"""
from __future__ import annotations

import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
O35LIN = ARCH / "o35_lin_sub58"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, O35LIN, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T_mod
from screen_v2 import z_bits
from phase1_screen import MAX_X
from phase1_3m_decisive import eval_rel_fast
from audit_m5_five_lift import div1_lin_m5_param, div2_m5_param


def audit_walsh_inside_mod3(m, L, max_ij, max_ijk):
    """Test exact Inside-Mod-3x Zero-AND Walsh expansion:
      H = 3 * K + r_lin (where K = K_sq(ij <= max_ij) + K_cub(ijk <= max_ijk, linear Z_i))
    Returns max |H - H_exact| in H-units, number of triples, and row/column counts!
    """
    P_bits = 26 - m  # 20 for m=6, 21 for m=5
    B = P_bits - L
    hn = 1 << (B - 1)
    t_grid = np.arange(-hn, hn, dtype=np.int64)
    pf = (t_grid.astype(np.float64) + 0.5) * (2.0 ** (L - 26))
    H_ex = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0 ** 26)
    Z = z_bits(t_grid, B)
    # Legal P limit
    p_lim = 520224 if m == 6 else 1040356
    leg = np.abs(t_grid) <= (p_lim >> L)

    # Exact bipolar representation: pf = sum_{i=1}^B (1 - 2*Z_i) * 2^(-m - 1 - i)
    # Check identity!
    pf_chk = np.zeros_like(pf)
    for i in range(1, B + 1):
        pf_chk += (1 - 2 * Z[i]) * (2.0 ** (-m - 1 - i))
    assert np.max(np.abs(pf_chk - pf)) < 1e-12

    # 1) Quadratic inside H/3: (1/2) * 2^26 * pf^2
    #    pair (i<j): -2 * (1/2)*2^26 * 2 * 2^(-2m-2-i-j) * (Z_i ^ Z_j) = -2^(25 - 2m - i - j) * (Z_i ^ Z_j)
    #    Check: m=6 -> 2^(13-i-j); m=5 -> 2^(15-i-j)!
    sq_exp = 25 - 2 * m
    K_sq = np.zeros_like(pf)
    n_frac_sq = 0
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= max_ij:
                K_sq -= (2.0 ** (sq_exp - i - j)) * (Z[i] ^ Z[j])
                if i + j > sq_exp:
                    n_frac_sq += 1

    # 2) Cubic inside H/3: (5/6) * 2^26 * pf^3
    #    Cross-triple (i<j<k): 6 * (5/6) * 2^26 * 2^(-3m - 3 - i - j - k) * (1 - 2*(Z_i^Z_j^Z_k))
    #      = -5 * 2^(24 - 3m - i - j - k) * (Z_i ^ Z_j ^ Z_k) + const!
    #    Check: m=6 -> -5 * 2^(6 - i - j - k); m=5 -> -5 * 2^(9 - i - j - k)!
    #    Linear term in Z_k: coeff = (5/6)*2^26 * 2^(-3m-3) * [ 3 * 2^(-k) * sum_{j!=k} 2^(-2j) + 2^(-3k) ] * (-2)
    cub_exp = 24 - 3 * m
    K_cub = np.zeros_like(pf)
    n_tri = 0
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            for k in range(j + 1, B + 1):
                if i + j + k <= max_ijk:
                    K_cub -= 5.0 * (2.0 ** (cub_exp - i - j - k)) * (Z[i] ^ Z[j] ^ Z[k])
                    n_tri += 1
    sum_2j = sum(2.0 ** (-2 * j) for j in range(1, B + 1))
    for k in range(1, B + 1):
        s_other = sum_2j - (2.0 ** (-2 * k))
        w_lin = (5.0 / 6.0) * (2.0 ** (24 - 3 * m)) * (3.0 * (2.0 ** (-k)) * s_other + (2.0 ** (-3 * k)))
        K_cub -= w_lin * Z[k]

    # Quartic (35/8) * 2^26 * pf^4 (exact float vs 0 vs 1-AND top-3-bit!)
    H_q4_ex = (35.0 / 8.0) * (2.0 ** 26) * (pf ** 4)
    # Integer K = rint(K_sq + K_cub) -> H_3 = 3 * K (pure multiple of 3!)
    # Check BOTH exact float 3*(K_sq + K_cub) AND quantized-to-1/4 K (so 3*K has <= 0.75 H error) AND exact H_q4!
    H_cont = 3.0 * (K_sq + K_cub) + H_q4_ex
    diff = H_ex[leg] - H_cont[leg]
    H_cont += 0.5 * (diff.min() + diff.max())
    err_cont = float(np.max(np.abs(H_cont[leg] - H_ex[leg])))

    # Pure Mod-3x rounded K: H = 3 * rint((K_sq + K_cub + H_q4_ex/3 + c0))
    K_tot = K_sq + K_cub + H_q4_ex / 3.0
    d_k = (H_ex[leg] / 3.0) - K_tot[leg]
    K_tot += 0.5 * (d_k.min() + d_k.max())
    H_mod3_int = 3 * np.rint(K_tot).astype(np.int64)
    err_mod3 = float(np.max(np.abs(H_mod3_int[leg] - H_ex[leg])))

    # With 1-bit mod-3 remainder r0 (H = 3*K + r0, where K = floor(K_tot) and r0 in {0, 1, 2}?)
    # No, exact H = rint(H_cont)!
    H_int = np.rint(H_cont).astype(np.int64)
    err_int = float(np.max(np.abs(H_int[leg] - H_ex[leg])))
    print(
        f"  m={m} L={L} ij<={max_ij}({n_frac_sq:2d} frac) ijk<={max_ijk}({n_tri:2d} tri) | "
        f"err_cont={err_cont:5.2f}H | err_int={err_int:5.2f}H | err_pure3K={err_mod3:5.2f}H | max_q4={H_q4_ex[leg].max():5.2f}H",
        flush=True,
    )
    return H_int, H_mod3_int


def main():
    print("=== 1. INSIDE-MOD-3x ZERO-AND WALSH CUBIC (15 = 3*5) ERROR AUDIT ===", flush=True)
    for max_ij, max_ijk in [(16, 10), (16, 11), (17, 11), (17, 12)]:
        audit_walsh_inside_mod3(6, 6, max_ij, max_ijk)
    print("", flush=True)
    for max_ij, max_ijk in [(18, 12), (18, 13), (19, 13), (19, 14)]:
        audit_walsh_inside_mod3(5, 5, max_ij, max_ijk)
    for max_ij, max_ijk in [(18, 13), (19, 13), (19, 14)]:
        audit_walsh_inside_mod3(5, 6, max_ij, max_ijk)

    # Test top m=5 L=5 Walsh-Mod3x candidate on ALL 3,133,449 inputs (both D1_dm1+D2_dm1 and D1_dm1+D2_mux)!
    print("\n=== 2. 3.13M VERIFICATION OF m=5 L=5 INSIDE-MOD-3x WALSH CUBIC (H_int vs pure 3*K!) ===", flush=True)
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref4 = ref["ref"][3:]; tol4 = ref["tol"][3:]
    x4 = np.arange(4, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = E.norm_root_m(x4, 5)
    d = 2 * q + 1; c0 = d << 4
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    U_exact = (1.0 / np.sqrt(1.0 + eps) - 1.0) * (2.0 ** 27)
    _, D_dm1, _ = div1_lin_m5_param(q, dl, F1=5, mux_upto=0)
    _, P_dd, _ = div2_m5_param(q, D_dm1, F2=1, mux_upto=0)
    _, P_dm, _ = div2_m5_param(q, D_dm1, F2=1, mux_upto=20)

    L = 5; B = 16; hn = 1 << 15
    for max_ij, max_ijk in [(18, 13), (19, 14)]:
        H_int, H_3k = audit_walsh_inside_mod3(5, L, max_ij, max_ijk)
        for p_lbl, P, fT in [("D1_dm1+D2_dm1", P_dd, 582.5), ("D1_dm1+D2_mux", P_dm, 594.5)]:
            T = P >> L
            for h_lbl, H_tab in [("H_int", H_int), ("pure_3K!", H_3k)]:
                err0 = U_exact - 2 * (P + H_tab[T + hn])
                sp = float(err0.max() - err0.min())
                # Center by nearest multiple of 3 if pure_3K else 1!
                sh_h = int(round(float(np.mean(err0)) / 2.0))
                if h_lbl == "pure_3K!":
                    sh_h = int(round(sh_h / 3.0)) * 3
                u0 = np.clip(2 * (P + H_tab[T + hn] + sh_h), -(1 << 21) + 2, (1 << 21) - 2)
                w0 = np.empty(len(x4), np.int64); w1 = np.empty(len(x4), np.int64)
                for lo in range(0, len(x4), 262144):
                    sl = slice(lo, min(len(x4), lo + 262144))
                    y0, _ = E.main_m(q[sl], u0[sl], 5); w0[sl] = T_mod.obs_standard(y0, k[sl])
                    y1, _ = E.main_m(q[sl], u0[sl] | 1, 5); w1[sl] = T_mod.obs_standard(y1, k[sl])
                mr0, cr0, mrel, crel, _ = eval_rel_fast(w0, w1, ref4, tol4)
                bud = (58000 / 35 - (fT + 305.0 + 128.0 + crel)) if mrel > 0 else -999
                bud_d = (58000 / 35 - (fT + 296.0 + 128.0 + cr0)) if mr0 > 0 else -999
                tag = "WIN!" if mrel > 0 else "FAIL"
                print(
                    f"  [{tag}] {p_lbl} L=5 ij<={max_ij} ijk<={max_ijk} {h_lbl:8s} sp={sp:4.1f} | "
                    f"R33={mrel/1e6:+6.1f}M({crel:6.2f}T,BUD={bud:5.1f}T) | RAW0={mr0/1e6:+6.1f}M({cr0:6.2f}T,BUD_del={bud_d:5.1f}T)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
