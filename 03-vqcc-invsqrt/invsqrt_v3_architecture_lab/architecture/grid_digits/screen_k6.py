"""Detailed screen of A/B/C at k=4,5,6 with f=5,6 and continued-root DIV1,
plus exact error breakdown (DIV1 error vs DIV2 error vs curvature approx error).
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
sys.path.insert(0, str(ARCH / "chair" / "fusion36"))
sys.path.insert(0, str(ARCH / "new_linear"))

from screen import inputx, tapered, second, N
from numeric import main
from screen_grid import ideal_u_from_p, exact_p_of_u, div1_linear, div2_curved_A, div2_split_B, div2_post_C


def run():
    rng = np.random.default_rng(12345)
    S = 65536
    x = np.arange(1, S + 1, dtype=np.int64)
    x[512:] = rng.integers(513, N + 1, S - 512)
    k, n, q, d, g = inputx(x)
    h_ideal = float(1 << 27) * (4.0 * d / np.sqrt(n) - 1.0)
    tol = float(1 << 12) / np.sqrt(n)
    ref_y = float(1 << 36) / np.sqrt(n)
    m = x >= 4

    for f in (5, 6):
        D = div1_linear(g, d, f=f)
        P_lin = second(D, d, more=False)
        U_ideal_P = np.rint(ideal_u_from_p(P_lin + 0.5)).astype(np.int64)
        print(f"\n=== LINEAR DIV1 f={f} ===", flush=True)
        cases = [
            (f"baseline_ideal_f{f}", lambda U=U_ideal_P: (U, {})),
            (f"A_k5_ex1_f{f}",       lambda: div2_curved_A(D, d, k=5, extra_lsb=1, mode="exact_warp", n_tail_extra=1)),
            (f"A_k5_w7_ex1_f{f}",    lambda: div2_curved_A(D, d, k=5, r_shift=7, extra_lsb=1, mode="warp", n_tail_extra=1)),
            (f"A_k5_w8_ex1_f{f}",    lambda: div2_curved_A(D, d, k=5, r_shift=8, extra_lsb=1, mode="warp", n_tail_extra=1)),
            (f"A_k6_ex1_f{f}",       lambda: div2_curved_A(D, d, k=6, extra_lsb=1, mode="exact_warp", n_tail_extra=1)),
            (f"A_k6_w7_ex1_f{f}",    lambda: div2_curved_A(D, d, k=6, r_shift=7, extra_lsb=1, mode="warp", n_tail_extra=1)),
            (f"A_k6_lin7_ex1_f{f}",  lambda: div2_curved_A(D, d, k=6, r_shift=7, extra_lsb=1, mode="warp_linear_eta", n_tail_extra=1)),
            (f"A_k6_dd4_ex1_f{f}",   lambda: div2_curved_A(D, d, k=6, extra_lsb=1, mode="delta_d", frac_d=4, n_tail_extra=1)),
            (f"B_k5_w7_ex1_f{f}",    lambda: div2_split_B(D, d, k=5, r_shift=7, extra_lsb=1, mode="warp", n_tail_extra=1)),
            (f"B_k6_ex1_f{f}",       lambda: div2_split_B(D, d, k=6, extra_lsb=1, mode="exact_warp", n_tail_extra=1)),
            (f"B_k6_w7_ex1_f{f}",    lambda: div2_split_B(D, d, k=6, r_shift=7, extra_lsb=1, mode="warp", n_tail_extra=1)),
            (f"B_k6_lin7_ex1_f{f}",  lambda: div2_split_B(D, d, k=6, r_shift=7, extra_lsb=1, mode="warp", n_tail_extra=1, linear_eta=True)),
            (f"B_k6_lin8_ex1_f{f}",  lambda: div2_split_B(D, d, k=6, r_shift=8, extra_lsb=1, mode="warp", n_tail_extra=1, linear_eta=True)),
            (f"C_k5_t6_f{f}",        lambda: div2_post_C(D, d, k=5, tail_bits=6)),
            (f"C_k6_t5_lin_f{f}",    lambda: div2_post_C(D, d, k=6, tail_bits=5, linear_eta=True)),
            (f"C_k6_t6_lin_f{f}",    lambda: div2_post_C(D, d, k=6, tail_bits=6, linear_eta=True)),
            (f"C_k6_t5_f{f}",        lambda: div2_post_C(D, d, k=6, tail_bits=5, linear_eta=False)),
        ]
        for name, fn in cases:
            U, info = fn()
            oob = int(np.sum(((U < -(1 << 19)) | (U >= (1 << 19))) & m))
            Uc = np.clip(U, -(1 << 19), (1 << 19) - 1)
            y, _ = main(q, Uc)
            err = np.abs(y - ref_y)
            ratio = err / tol
            ue = np.abs(U - h_ideal)
            # Also check U - U_ideal_P (pure curvature error!)
            ce = np.abs(U - U_ideal_P)
            print(f"{name:20s} | max_ce={ce[m].max():5.1f} | max_ue={ue[m].max():5.2f} | ratio={ratio[m].max():6.4f} | bad={int(np.sum((ratio>1)&m)):4d} | oob={oob}", flush=True)


if __name__ == "__main__":
    run()
