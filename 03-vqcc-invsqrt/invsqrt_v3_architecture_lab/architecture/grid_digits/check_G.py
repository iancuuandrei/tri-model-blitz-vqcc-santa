"""Check fixed Arch G (signed-digit 3/2 P^2) on full 3,133,452 domain + 33-angle LP
and realistic FIVE-style low-accumulator GF(2) rank bounds on 65,536 inputs.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, json, math, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
sys.path.insert(0, str(ARCH / "chair" / "fusion36"))
sys.path.insert(0, str(ARCH / "new_linear"))

from screen import inputx, tapered, second, N
from numeric import main
from router import observable
from full_screen import load_ref, lp_fit_full
from rank_and_verify import gf2_rank


def arch_G_exact(P, depth=14, cubic_bits=4, shift=0):
    """Correct signed-digit expansion of U = 2P + 1 + (3/2)(P+0.5)^2/2^25 + (5/4)(P+0.5)^3/2^50.
    Exact identity:
      (3/2)*(P+0.5)^2/2^25 = 3072 - sum_{1<=i<j} 3 * (z_i ^ z_j) * 2^(12 - i - j)
    """
    def z(i):
        return (P < 0).astype(np.int64) if i == 1 else ((~P) >> (19 - i)) & 1

    frac = max(0, depth - 12)
    w_sc = np.full_like(P, 3072 << frac, dtype=np.int64)
    rows_w = []
    for i in range(1, depth):
        zi = z(i)
        rw = np.zeros_like(P, dtype=np.int64)
        for j in range(i + 1, depth + 1 - i):
            rw += (zi ^ z(j)) << (12 + frac - i - j)
        w_sc -= 3 * rw
        if i <= 6:
            rows_w.append(rw)
    w = (w_sc + (1 << (frac - 1))) >> frac if frac > 0 else w_sc
    u_top = np.zeros(len(P), dtype=np.float64)
    for j in range(1, cubic_bits + 1):
        u_top += (1 - 2 * z(j)) * (2.0 ** (18 - j))
    cub = np.rint(1.25 * (u_top ** 3) / float(1 << 50)).astype(np.int64)
    return 2 * P + 1 + w + cub + shift, rows_w


def run():
    # First calibrate shifts on 65,536 sample and check FIVE-style low-accumulator rank bounds
    x = np.arange(1, 65537, dtype=np.int64)
    k_arr, n, q, d, g = inputx(x)
    h_ideal = float(1 << 27) * (4.0 * d / np.sqrt(n) - 1.0)
    D5 = ~tapered(g, d, 5, 12, 5, "round")[0]
    P5 = second(D5, d, more=False)
    ones = np.ones_like(x)
    k_sat = np.minimum(k_arr, 7)

    print("=== ARCH G CALIBRATION & FIVE-STYLE RANK BOUNDS ===", flush=True)
    ranks = {}
    shifts = {}
    for depth in (12, 13, 14):
        U0, rows_w = arch_G_exact(P5, depth=depth, cubic_bits=4, shift=0)
        sh = -int(np.rint(np.mean((U0 - h_ideal)[x >= 4])))
        shifts[depth] = sh
        U_g, _ = arch_G_exact(P5, depth=depth, cubic_bits=4, shift=sh)
        ue = np.abs(U_g - h_ideal)[x >= 4].max()

        in_G = [(P5, 19), (q, 7), (k_sat, 3), (ones, 1)]
        out_G = [(U_g, 20), (q, 7), (k_sat, 3), (ones, 1)]
        r_in = gf2_rank(in_G)
        r_out = gf2_rank(out_G)
        r_bb = gf2_rank(in_G + out_G)

        # FIVE-style narrow accumulator: ONLY 8-bit low accumulator (bits 0..7 + 2 carries = 9..10 bits!)
        # for rows i=1..4 (using 2*W_i + W_i = 8 narrow rows, or 3*W_i = 4 narrow rows + forming 3*W_i)
        frac = max(0, depth - 12)
        acc_narrow_3w = (P5 & 127) << 1
        t_n3w = []
        for rw in rows_w[:4]:
            w_int = (3 * rw + (1 << (frac - 1))) >> frac if frac > 0 else 3 * rw
            acc_narrow_3w = acc_narrow_3w - w_int
            t_n3w.append((acc_narrow_3w, 9))
        r_n3w = gf2_rank(in_G + out_G + t_n3w)

        acc_narrow_21 = (P5 & 127) << 1
        t_n21 = []
        for rw in rows_w[:4]:
            w1 = (rw + (1 << (frac - 1))) >> frac if frac > 0 else rw
            w2 = (2 * rw + (1 << (frac - 1))) >> frac if frac > 0 else 2 * rw
            acc_narrow_21 = acc_narrow_21 - w2
            t_n21.append((acc_narrow_21, 9))
            acc_narrow_21 = acc_narrow_21 - w1
            t_n21.append((acc_narrow_21, 9))
        r_n21 = gf2_rank(in_G + out_G + t_n21)

        # Also check: accumulate S = sum_{i=1..4} W_i in 9-bit low accumulator (4 rows), then add 3*S
        acc_s = np.zeros_like(x)
        t_ns = []
        for rw in rows_w[:4]:
            w1 = (rw + (1 << (frac - 1))) >> frac if frac > 0 else rw
            acc_s = acc_s + w1
            t_ns.append((acc_s, 10))
        r_ns = gf2_rank(in_G + out_G + t_ns)

        ranks[f"d{depth}"] = dict(
            shift=sh, sample_max_ue=round(float(ue), 3),
            lb_bb=2 * r_bb - r_in - r_out,
            lb_narrow_4x3W=2 * r_n3w - r_in - r_out,
            lb_narrow_8xW=2 * r_n21 - r_in - r_out,
            lb_narrow_S=2 * r_ns - r_in - r_out,
        )
        print(f"G depth={depth} (sh={sh:+d}, max_ue={ue:.2f}): bb={ranks[f'd{depth}']['lb_bb']}, 4x3W={ranks[f'd{depth}']['lb_narrow_4x3W']}, 8xW={ranks[f'd{depth}']['lb_narrow_8xW']}, S={ranks[f'd{depth}']['lb_narrow_S']}", flush=True)

    # Full-domain 3,133,452-input check for G_d13 and G_d14 (f=5)
    target_all, tol_all = load_ref()
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    full_out = []
    for depth in (12, 13, 14):
        t0 = time.time()
        w_all = np.empty(N, np.int64)
        e_all = np.empty(N, np.int64)
        oob = 0
        sh = shifts[depth]
        for i in range(0, N, 65536):
            xx = np.arange(i + 1, min(i + 65536, N) + 1, dtype=np.int64)
            ka, nn, qq, dd, gg = inputx(xx)
            code = code_arr[np.maximum(0, ka - 7)]
            D = ~tapered(gg, dd, 5, 12, 5, "round")[0]
            P = second(D, dd, more=False) ^ code
            U, _ = arch_G_exact(P, depth=depth, cubic_bits=4, shift=sh)
            oob += int(np.sum((U < -(1 << 19)) | (U >= (1 << 19))))
            Uc = np.clip(U, -(1 << 19), (1 << 19) - 1)
            y, _ = main(qq, Uc)
            obs = observable(y, ka) ^ (((1 ^ (y >> 5) ^ (y >> 6) ^ (y >> 13) ^ (y >> 14)) & (ka == 9)) << 11)
            e_all[i : i + len(xx)] = ((obs.astype(np.uint64) << 28) - target_all[i : i + len(xx)]).view(np.int64)
            w_all[i : i + len(xx)] = obs
        fit = lp_fit_full(w_all, e_all, tol_all)
        rec = dict(depth=depth, shift=sh, oob=oob, secs=round(time.time() - t0, 1), **fit)
        full_out.append(rec)
        print(f"FULL G d={depth} f=5 | oob={oob} | fail={fit.get('actual_failed',-1):4d} | slack={fit.get('min_slack',-1):11d} | charge={str(fit.get('charge')):>10s} | ratio={fit.get('max_ratio',-1):.4f}", flush=True)
        del w_all, e_all

    (HERE / "arch_G.json").write_text(json.dumps(dict(ranks=ranks, full=full_out), indent=2) + "\n")


if __name__ == "__main__":
    run()
