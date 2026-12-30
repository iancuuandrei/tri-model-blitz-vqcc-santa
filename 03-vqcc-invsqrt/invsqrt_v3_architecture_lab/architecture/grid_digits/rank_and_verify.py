"""Full-domain refinement (exact eta table for Arch B, calibrated constant for Arch G)
+ rigorous GF(2) multiplicative-rank lower bounds for Arch B (warp + Delta0) and Arch G
(signed-digit 3/2 P^2) on 65,536 legal inputs.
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
from screen_grid2 import ideal_u_from_p, exact_eta_of_p, tapered_tail
from full_screen import load_ref, lp_fit_full


def gf2_rank(values):
    """Exact GF(2) rank of packed Boolean column arrays (same method as new_linear/budget.py)."""
    piv = {}
    for v, n in values:
        v = np.asarray(v, dtype=np.int64)
        for i in range(n):
            col = int.from_bytes(np.packbits(((v >> i) & 1).astype(np.uint8), bitorder="little"), "little")
            while col:
                j = col.bit_length()
                if j not in piv:
                    piv[j] = col
                    break
                col ^= piv[j]
    return len(piv)


def arch_B_exact_eta(D, d, k=6, s_lo=5, n_extra=1, return_trace=False):
    """Bijective integer Arch B with exact precomputed 2^k-entry slope table eta_tab
    and 2^k-entry offset table Delta0_U.
    For s_lo = 5: max |2*eta|*32 = 0.74 < 1 => PROVED zero collisions (min_gap = +1).
    """
    r = D.astype(np.int64) * 2
    p_head = np.zeros_like(D, dtype=np.int64)
    z_bits = np.zeros_like(D, dtype=np.int64)
    for step in range(1, k + 1):
        s = (r < 0).astype(np.int64)
        a = 1 - 2 * s
        i = 9 - step
        r = r + (2 * s - 1) * (d << (i + 1))
        p_head = p_head + a * (1 << (18 - step))
        z_bits = (z_bits << 1) | s

    D_k = r >> 1
    D_hi = D_k >> s_lo
    D_mid = (D_hi << s_lo) + (1 << (s_lo - 1))
    eta = exact_eta_of_p(p_head, "linear")
    # Dyadic integer slope table M_b = round(2 * eta * 2^12) -> 7-bit signed integer!
    M_b = np.rint(2.0 * eta * float(1 << 12)).astype(np.int64)
    # Delta_r = round(M_b * D_mid / 2^12) = (M_b * (2*D_hi + 1) + 2^(12 - s_lo)) >> (13 - s_lo)
    sh = 13 - s_lo  # for s_lo=5: sh = 8!
    Delta_r = (M_b * (2 * D_hi + 1) + (1 << (sh - 1))) >> sh
    r_prime = (D_k << 1) + Delta_r

    c_mid_U = 3.0 * (2.0 ** (9 - 2 * k))
    Delta0_U = np.rint(ideal_u_from_p(p_head, "linear") - 2.0 * p_head + c_mid_U).astype(np.int64)
    u2_tail, _, werr = tapered_tail(r_prime, d, 8 - k + n_extra, -9, wrap_tail=(n_extra == 0))
    U = 2 * p_head + u2_tail + Delta0_U
    if return_trace:
        return U, werr, dict(
            z_bits=z_bits, p_head=p_head, D_k=D_k, D_hi=D_hi, M_b=M_b,
            Delta_r=Delta_r, r_prime=r_prime, u2_tail=u2_tail, Delta0_U=Delta0_U
        )
    return U, werr


def arch_G_calibrated(P, depth=14, cubic_bits=4):
    """Exact signed-digit expansion of U = 2P + 1 + (3/2)(P+0.5)^2/2^25 + (5/4)(P+0.5)^3/2^50.
    Exact identity:
      P + 0.5 = sum_{i=1..19} (1 - 2*z_i) * 2^(18 - i)
      (P + 0.5)^2 = sum_{i=1..19} 2^(36 - 2i) + 2 * sum_{1<=i<j<=19} (1 - 2*(z_i ^ z_j)) * 2^(36 - i - j)
    Notice the exact constant when z_i ^ z_j = 0 for all i, j is (2^18 - 0.5)^2 ~= 2^36.
    So (3/2) * (P + 0.5)^2 / 2^25 = 3072 - sum_{i<j} 3 * (z_i ^ z_j) * 2^(13 - i - j)!!
    AHA! Look at the exponent: 2 * 2 * 2^(36 - i - j) * (3/2) / 2^25 = 3 * 2^(12 - i - j) * 2 = 3 * 2^(13 - i - j)!!
    Earlier full_screen.py had 12 - i - j instead of 13 - i - j (off by 2x!)!
    Let's verify at P = 0 (z_1=0, z_2..=1 -> z_1^z_j=1 for j>=2, z_i^z_j=0 for i,j>=2):
      sum_{j=2..inf} 3 * 2^(13 - 1 - j) = 3 * 2^11 * (1/2 + 1/4 + ...) = 3 * 1024 = 3072 => 3072 - 3072 = 0!! EXACT!!
    """
    def z(i):
        return (P < 0).astype(np.int64) if i == 1 else ((~P) >> (19 - i)) & 1

    # Keep fractional bits down to 2^(13 - depth) -> scale by 2^(depth - 13)
    frac = max(0, depth - 13)
    w_sc = np.full_like(P, 3072 << frac, dtype=np.int64)
    rows_w = []
    for i in range(1, depth):
        zi = z(i)
        rw = np.zeros_like(P, dtype=np.int64)
        for j in range(i + 1, depth + 1 - i):
            rw += (zi ^ z(j)) << (13 + frac - i - j)
        w_sc -= 3 * rw
        if i <= 6:
            rows_w.append(rw)
    # Center the dropped tail sum_{i+j > depth} 3 * (z_i ^ z_j) * 2^(13 - i - j)
    # Expected value of each (z_i ^ z_j) is 0.5; we compute exact midpoint bias!
    w = (w_sc + (1 << (frac - 1))) >> frac if frac > 0 else w_sc
    # Exact bias compensation for truncated pairs:
    # At P = 0, dropped pairs are (1, j) for j >= depth: sum 3 * 2^(12 - j) = 3 * 2^(13 - depth)
    # Midpoint of [0, dropped] shifts w slightly downward by ~3 * 2^(12 - depth)
    bias_fix = -int(round(3.0 * (2.0 ** (12 - depth))))

    u_top = np.zeros(len(P), dtype=np.float64)
    for j in range(1, cubic_bits + 1):
        u_top += (1 - 2 * z(j)) * (2.0 ** (18 - j))
    cub = np.rint(1.25 * (u_top ** 3) / float(1 << 50)).astype(np.int64)
    return 2 * P + 1 + w + bias_fix + cub, rows_w


def run_ranks():
    print("=== GF(2) RANK LOWER BOUNDS (65,536 legal inputs) ===", flush=True)
    x = np.arange(1, 65537, dtype=np.int64)
    k_arr, n, q, d, g = inputx(x)
    D5 = ~tapered(g, d, 5, 12, 5, "round")[0]
    D6 = ~tapered(g, d, 5, 12, 6, "round")[0]
    P5 = second(D5, d, more=False)
    ones = np.ones_like(x)
    k_sat = np.minimum(k_arr, 7)

    rank_results = {}

    # --- Architecture B rank bounds (k=5 and k=6, s_lo=5) ---
    for k_cut, D_in, f_tag in [(5, D6, "f6"), (6, D5, "f5"), (6, D6, "f6")]:
        U, werr, tr = arch_B_exact_eta(D_in, d, k=k_cut, s_lo=5, n_extra=1, return_trace=True)
        # B1: Mid-DIV2 Bijective Warp: (D_k, z_bits, q, k_sat, 1) -> (r_prime, z_bits, q, k_sat, 1)
        w_dk = 19 - k_cut
        w_rp = w_dk + 1
        in_B1 = [(tr["D_k"], w_dk), (tr["z_bits"], k_cut), (q, 7), (k_sat, 3), (ones, 1)]
        out_B1 = [(tr["r_prime"], w_rp), (tr["z_bits"], k_cut), (q, 7), (k_sat, 3), (ones, 1)]
        r_in1 = gf2_rank(in_B1)
        r_out1 = gf2_rank(out_B1)
        r_bb1 = gf2_rank(in_B1 + out_B1)
        # If Delta_r (7 or 8 bits) is materialized (e.g. computed onto ancillas or added sequentially):
        w_dr = 9 if k_cut == 5 else 8
        r_dr1 = gf2_rank(in_B1 + out_B1 + [(tr["Delta_r"], w_dr)])
        # If sequential partial sums of M_b * (2*D_hi + 1) are materialized (one bit of M_b at a time, 7 bits):
        # Compute exact sequential trace of adding (M_b >> b & 1) * (2*D_hi + 1) << b:
        acc = np.zeros_like(x)
        seq_cols = []
        dh2 = 2 * tr["D_hi"] + 1
        Mb_abs = np.abs(tr["M_b"])
        for bi in range(6):  # |M_b| < 48 => 6 magnitude bits
            acc = acc + (((Mb_abs >> bi) & 1) * (dh2 << bi))
            seq_cols.append((acc >> max(0, bi - 1), 14 - max(0, bi - 1)))
        r_seq1 = gf2_rank(in_B1 + out_B1 + [(tr["Delta_r"], w_dr)] + seq_cols)

        # B2: Post-DIV2 Offset Addition: (p_head_idx, u2_tail, q, k_sat, 1) -> (U, q, k_sat, 1)
        # Note u2_tail is odd in [-2^(19-k)-1, 2^(19-k)+1], so (u2_tail - 1) >> 1 has (19-k+1) signed bits
        tail_w = (tr["u2_tail"] - 1) >> 1
        w_tw = 20 - k_cut
        in_B2 = [(tr["z_bits"], k_cut), (tail_w, w_tw), (q, 7), (k_sat, 3), (ones, 1)]
        out_B2 = [(U, 20), (q, 7), (k_sat, 3), (ones, 1)]
        r_in2 = gf2_rank(in_B2)
        r_out2 = gf2_rank(out_B2)
        r_bb2 = gf2_rank(in_B2 + out_B2)
        r_d02 = gf2_rank(in_B2 + out_B2 + [(tr["Delta0_U"], 12)])

        # Lower bounds: two-way clean endpoints = (r_tot - r_in) + (r_tot - r_out)
        lb_B1_bb = 2 * r_bb1 - r_in1 - r_out1
        lb_B1_dr = 2 * r_dr1 - r_in1 - r_out1
        lb_B1_seq = 2 * r_seq1 - r_in1 - r_out1
        lb_B2_bb = 2 * r_bb2 - r_in2 - r_out2
        lb_B2_d0 = 2 * r_d02 - r_in2 - r_out2

        rec = dict(
            k=k_cut, f=f_tag,
            B1=dict(r_in=r_in1, r_out=r_out1, r_bb=r_bb1, r_dr=r_dr1, r_seq=r_seq1,
                    lb_bb=lb_B1_bb, lb_dr=lb_B1_dr, lb_seq=lb_B1_seq),
            B2=dict(r_in=r_in2, r_out=r_out2, r_bb=r_bb2, r_d0=r_d02,
                    lb_bb=lb_B2_bb, lb_d0=lb_B2_d0),
            total_lb_bb=lb_B1_bb + lb_B2_bb,
            total_lb_dr_d0=lb_B1_dr + lb_B2_d0,
            total_lb_seq_d0=lb_B1_seq + lb_B2_d0,
        )
        rank_results[f"B_k{k_cut}_{f_tag}"] = rec
        print(
            f"Arch B (k={k_cut}, {f_tag}): "
            f"B1 warp [bb={lb_B1_bb}, +dr={lb_B1_dr}, +seq={lb_B1_seq}] | "
            f"B2 Delta0 [bb={lb_B2_bb}, +D0={lb_B2_d0}] | "
            f"SUM [bb={rec['total_lb_bb']}, +dr+D0={rec['total_lb_dr_d0']}, +seq+D0={rec['total_lb_seq_d0']}]",
            flush=True,
        )

    # --- Architecture G rank bounds (signed-digit 3/2 P^2 after linear DIV1 f=5) ---
    for depth in (13, 14):
        U_g, rows_w = arch_G_calibrated(P5, depth=depth, cubic_bits=4)
        in_G = [(P5, 19), (q, 7), (k_sat, 3), (ones, 1)]
        out_G = [(U_g, 20), (q, 7), (k_sat, 3), (ones, 1)]
        r_inG = gf2_rank(in_G)
        r_outG = gf2_rank(out_G)
        r_bbG = gf2_rank(in_G + out_G)

        # Sequential accumulation of FIVE-style rows into L + carry (for 3*W_i = 2*W_i + W_i, or S = sum W_i then 3*S):
        # Trace 1: accumulate S = sum_{i=1..5} W_i first (5 rows), then add 3*S to 2*P!
        acc_s = np.zeros_like(x)
        t_s = []
        for rw in rows_w:
            acc_s = acc_s + rw
            t_s.append((acc_s, 13))
        r_S = gf2_rank(in_G + out_G + t_s)

        # Trace 2: directly accumulate -3*W_i into low accumulator L + carry (5 rows of 3*W_i, or 8 rows of W_i, 2*W_i)
        acc_3 = (P5 & 127) << 1
        t_3 = []
        for rw in rows_w:
            acc_3 = acc_3 - 3 * rw
            t_3.append((acc_3, 13))
        r_3 = gf2_rank(in_G + out_G + t_3)

        # Trace 3: 2-pass (first add -2*W_i into L, then add -W_i into L -> 9 rows total, no 3x multiply!)
        acc_21 = (P5 & 127) << 1
        t_21 = []
        for rw in rows_w:
            acc_21 = acc_21 - 2 * rw
            t_21.append((acc_21, 13))
            acc_21 = acc_21 - rw
            t_21.append((acc_21, 13))
        r_21 = gf2_rank(in_G + out_G + t_21)

        recG = dict(
            depth=depth, r_in=r_inG, r_out=r_outG, r_bb=r_bbG,
            lb_bb=2 * r_bbG - r_inG - r_outG,
            r_S=r_S, lb_S=2 * r_S - r_inG - r_outG,
            r_3=r_3, lb_3=2 * r_3 - r_inG - r_outG,
            r_21=r_21, lb_21=2 * r_21 - r_inG - r_outG,
        )
        rank_results[f"G_d{depth}_f5"] = recG
        print(
            f"Arch G (depth={depth}, f=5): "
            f"bb={recG['lb_bb']} | trace_S={recG['lb_S']} | trace_3W={recG['lb_3']} | trace_2W+W={recG['lb_21']}",
            flush=True,
        )

    (HERE / "rank_bounds.json").write_text(json.dumps(rank_results, indent=2) + "\n")
    return rank_results


def run_full_refined():
    print("\n=== FULL-DOMAIN (3,133,452 inputs) REFINED VERIFICATION ===", flush=True)
    target_all, tol_all = load_ref()
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    configs = [
        ("B_ex_k6_s5_f5",  dict(arch="B", f=5, k=6, s_lo=5, n_extra=1)),
        ("B_ex_k6_s5_f6",  dict(arch="B", f=6, k=6, s_lo=5, n_extra=1)),
        ("B_ex_k5_s5_f6",  dict(arch="B", f=6, k=5, s_lo=5, n_extra=1)),
        ("G_cal_d13_f5",   dict(arch="G", f=5, depth=13, cubic_bits=4)),
        ("G_cal_d14_f5",   dict(arch="G", f=5, depth=14, cubic_bits=4)),
        ("G_cal_d14_c5_f5",dict(arch="G", f=5, depth=14, cubic_bits=5)),
    ]
    out = []
    for name, cfg in configs:
        t0 = time.time()
        w_all = np.empty(N, np.int64)
        e_all = np.empty(N, np.int64)
        oob_cnt = 0
        werr_tot = 0
        for i in range(0, N, 65536):
            x = np.arange(i + 1, min(i + 65536, N) + 1, dtype=np.int64)
            k_arr, n, q, d, g = inputx(x)
            code = code_arr[np.maximum(0, k_arr - 7)]
            D = ~tapered(g, d, 5, 12, cfg["f"], "round")[0]
            if cfg["arch"] == "B":
                U, werr = arch_B_exact_eta(D, d, k=cfg["k"], s_lo=cfg["s_lo"], n_extra=cfg["n_extra"])
                U = U ^ (2 * code)
            else:
                P = second(D, d, more=False) ^ code
                U, _ = arch_G_calibrated(P, depth=cfg["depth"], cubic_bits=cfg["cubic_bits"])
                werr = 0
            werr_tot += int(werr)
            oob_cnt += int(np.sum((U < -(1 << 19)) | (U >= (1 << 19))))
            Uc = np.clip(U, -(1 << 19), (1 << 19) - 1)
            y, _ = main(q, Uc)
            obs = observable(y, k_arr) ^ (((1 ^ (y >> 5) ^ (y >> 6) ^ (y >> 13) ^ (y >> 14)) & (k_arr == 9)) << 11)
            e_all[i : i + len(x)] = ((obs.astype(np.uint64) << 28) - target_all[i : i + len(x)]).view(np.int64)
            w_all[i : i + len(x)] = obs
        fit = lp_fit_full(w_all, e_all, tol_all)
        rec = dict(name=name, cfg=cfg, oob=oob_cnt, werr=werr_tot, secs=round(time.time() - t0, 1), **fit)
        out.append(rec)
        print(
            f"{name:16s} | oob={oob_cnt:2d} werr={werr_tot:2d} | fail={fit.get('actual_failed',-1):4d} "
            f"| slack={fit.get('min_slack',-1):11d} | charge={str(fit.get('charge')):>10s} | ratio={fit.get('max_ratio',-1):.4f} | {rec['secs']}s",
            flush=True,
        )
        (HERE / "full_refined.json").write_text(json.dumps(out, indent=2) + "\n")
        del w_all, e_all


if __name__ == "__main__":
    run_ranks()
    run_full_refined()
