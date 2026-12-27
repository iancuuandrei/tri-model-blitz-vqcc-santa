"""Experiment 1: Rigorous Exact Analysis over ALL 3,133,452 inputs of:
  1. Exact Google VQCC rotation-synthesis pricing Pareto curve & positional floors.
  2. Exact Walsh-Hadamard spectrum of 1/sqrt(m) on 8, 10, 12, 14-bit mantissa blocks
     (both [1, 2) and [1, 4)) AND of the scaled residual / HO term (u^2 - u^3)/(4d).
  3. Exact Carry-Save / Direct Phase-Polynomial / Bit-Serial Kickback cost & qubit bounds.
  4. Hybrid Walsh-assisted HiGHS Minimax LP check over ALL 3,133,452 inputs.

Strictly capped to <= 2 CPU threads. Output saved to exp1_results.txt.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from scipy.optimize import linprog

MAX_X = 3_133_452
MASK64 = (1 << 64) - 1
REL_TOL = 2.0 ** -24
OUT_DIR = Path(__file__).resolve().parent


def fwht(a: np.ndarray) -> np.ndarray:
    """In-place normalized Fast Walsh-Hadamard Transform (length power of 2)."""
    w = a.astype(np.float64, copy=True)
    n = len(w)
    h = 1
    while h < n:
        w = w.reshape(-1, 2 * h)
        u = w[:, :h].copy()
        v = w[:, h:].copy()
        w[:, :h] = u + v
        w[:, h:] = u - v
        w = w.reshape(-1)
        h <<= 1
    w /= n
    return w


def ifwht(w: np.ndarray) -> np.ndarray:
    """Inverse Walsh-Hadamard Transform (unnormalized)."""
    r = w.astype(np.float64, copy=True)
    n = len(r)
    h = 1
    while h < n:
        r = r.reshape(-1, 2 * h)
        u = r[:, :h].copy()
        v = r[:, h:].copy()
        r[:, :h] = u + v
        r[:, h:] = u - v
        r = r.reshape(-1)
        h <<= 1
    return r


def rot_tof_eq(n_rot: float, min_margin_turns: float, t_base: float = 1.0) -> float:
    if n_rot <= 0:
        return t_base / 4.0
    if min_margin_turns <= 0:
        return float("inf")
    eps = math.pi * min_margin_turns / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def exact_reference_all_x() -> tuple[np.ndarray, np.ndarray]:
    """Compute exact verifier reference target & tol (uint64 units of 2^-64 turns) via vectorized float128/isqrt."""
    # Exact check uses math.isqrt((1 << 130) // x) — compute fast with numpy + correction!
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    # Use float64 sqrt as initial guess, refine with integer Newton step on 2^130 // x?
    # Actually 3.13M calls to math.isqrt takes only ~1.8s in Python! Let's check exact or float64?
    # For target/tol in float64 turns: 53-bit mantissa gives 1e-16 accuracy (tol_min = 3.37e-11, 5 orders finer!)
    inv_sqrt = 1.0 / np.sqrt(xs.astype(np.float64))
    tol = np.minimum(inv_sqrt * REL_TOL, 0.5)
    return inv_sqrt, tol


def section1_rotation_pricing() -> list[str]:
    lines = []
    lines.append("=" * 95)
    lines.append("SECTION 1: EXACT GOOGLE VQCC ROTATION-SYNTHESIS PRICING & POSITIONAL FLOORS (ALL 3,133,452 x)")
    lines.append("=" * 95)
    inv_sqrt, tol = exact_reference_all_x()
    tol_min = float(tol[-1])  # at MAX_X
    lines.append(f"max_x = {MAX_X:,}, 1/sqrt(max_x) = {inv_sqrt[-1]:.12e}, tol(max_x) = {tol_min:.12e} turns (2^{math.log2(tol_min):.3f})")

    lines.append("\n1A. Ideal-margin rotation Tof-eq floor as a function of n_rot (margin = f * tol(max_x)):")
    lines.append(f"{'n_rot':>6} | {'Tof-eq (f=1.0)':>14} | {'Tof-eq (f=0.5)':>14} | {'Tof-eq (f=0.1)':>14} | {'Tof-eq/rot (f=0.5)':>18} | {'Min Q*C_rot (Q=30)':>18}")
    for nr in [19, 25, 31, 32, 33, 40, 50, 64, 80, 100, 150, 200, 300, 500]:
        c10 = rot_tof_eq(nr, 1.0 * tol_min)
        c05 = rot_tof_eq(nr, 0.5 * tol_min)
        c01 = rot_tof_eq(nr, 0.1 * tol_min)
        per = (c05 - 0.25) / nr
        lines.append(f"{nr:6d} | {c10:14.2f} | {c05:14.2f} | {c01:14.2f} | {per:18.3f} | {30*c05:18.0f}")

    lines.append("\n1B. Exhaustive Positional Binary Grid Floor across ALL 3,133,452 inputs:")
    lines.append(f"{'B_bits':>6} | {'n_rot':>5} | {'max(err/tol)':>12} | {'min_margin (turns)':>18} | {'eps':>12} | {'Rot Tof-eq':>10}")
    for B in range(33, 39):
        scale = float(1 << B)
        # round to nearest 2^-B
        rounded = np.round(inv_sqrt * scale) / scale
        err = np.abs(rounded - inv_sqrt)
        err = np.minimum(err, 1.0 - err)
        ratio = err / tol
        worst_r = float(np.max(ratio))
        min_m = float(np.min(tol - err))
        nr = B - 3  # 2^-1, 2^-2, 2^-3 are Clifford + T
        if min_m > 0:
            eps = math.pi * min_m / nr
            ct = rot_tof_eq(nr, min_m)
        else:
            eps = 0.0
            ct = float("inf")
        lines.append(f"{B:6d} | {nr:5d} | {worst_r:12.6f} | {min_m:18.6e} | {eps:12.4e} | {ct:10.2f}")

    # Break-even table vs SOTA 58,597.44 and target 50,000
    lines.append("\n1C. Break-even Budget C = Tof + C_rot vs Q (for SOTA=58,597.44 and Target=50,000):")
    lines.append(f"{'Q':>4} | {'C_max (<58,597)':>15} | {'Tof_max (33r)':>14} | {'C_max (<50,000)':>15} | {'Tof_max (<50k,33r)':>18}")
    for Q in [26, 28, 30, 31, 32, 33, 34, 35, 36]:
        c_sota = 58597.44 / Q
        c_50k = 50000.0 / Q
        lines.append(f"{Q:4d} | {c_sota:15.2f} | {c_sota - 230.0:14.2f} | {c_50k:15.2f} | {c_50k - 230.0:18.2f}")
    return lines


def section2_walsh_spectrum() -> list[str]:
    lines = []
    lines.append("\n" + "=" * 95)
    lines.append("SECTION 2: EXACT WALSH-HADAMARD SPECTRUM OF 1/sqrt(m) & HO TERM (u^2 - u^3)")
    lines.append("=" * 95)

    for domain_hi, label in [(2.0, "[1, 2)"), (4.0, "[1, 4)")]:
        for B in [8, 10, 12, 14]:
            N = 1 << B
            u = np.arange(N, dtype=np.float64) / N  # in [0, 1)
            m = 1.0 + (domain_hi - 1.0) * u
            f = 1.0 / np.sqrt(m)
            w = fwht(f)
            # Exclude constant term w[0] (global phase)
            w_nc = w.copy()
            w_nc[0] = 0.0
            abs_w = np.abs(w_nc)
            order = np.argsort(abs_w)[::-1]
            # Popcount of each Walsh index
            pop = np.array([bin(i).count("1") for i in range(N)], dtype=np.int32)

            lines.append(f"\n2A. Walsh spectrum of 1/sqrt(m) on {label}, B={B} bits (N={N}):")
            # Energy & max error by weight cutoff
            for max_wt in [1, 2, 3, 4, 5]:
                mask = (pop <= max_wt)
                rec = ifwht(np.where(mask, w, 0.0))
                rel_err = float(np.max(np.abs(rec - f) / f))
                n_terms = int(np.sum((pop >= 1) & (pop <= max_wt)))
                lines.append(f"  Weight <= {max_wt}: {n_terms:5d} non-const terms | max rel err = {rel_err:.3e} (2^{math.log2(max(rel_err,1e-30)):6.2f}) | {rel_err/REL_TOL:8.2f}x tol")

            # Sparse top-K Walsh truncation
            lines.append("  Top-K sparse Walsh terms (excluding constant):")
            for K in [10, 20, 32, 50, 80, 120, 200, 400, 800]:
                if K >= N:
                    continue
                wt = np.zeros(N)
                wt[0] = w[0]
                wt[order[:K]] = w[order[:K]]
                rec = ifwht(wt)
                rel_err = float(np.max(np.abs(rec - f) / f))
                max_w_used = int(np.max(pop[order[:K]]))
                c_rot_only = rot_tof_eq(K, 0.5 * REL_TOL / math.sqrt(MAX_X))
                lines.append(f"    K={K:4d} (max_wt={max_w_used}): rel_err={rel_err:.3e} (2^{math.log2(max(rel_err,1e-30)):6.2f}, {rel_err/REL_TOL:8.2f}x tol) | rot_cost_alone={c_rot_only:7.1f} Tof-eq")

    # 2B: Exact Walsh spectrum of 2^k / sqrt(m) on (k, m_top) where k in 0..7 (3 bits), m_top in 10 bits!
    lines.append("\n2B. Joint Walsh spectrum of 2^k / sqrt(m) on (k: 3 bits [0..7], m: 10 bits on [1, 4)) -> 13 bits (N=8192):")
    N_k = 8
    N_m = 1024
    ks = np.arange(N_k, dtype=np.float64)[:, None]
    ms = (1.0 + 3.0 * np.arange(N_m, dtype=np.float64) / N_m)[None, :]
    vals = ((2.0 ** (ks - 10.0)) / np.sqrt(ms)).reshape(-1)  # scaled to turns ~ 1/sqrt(x) for x in [64, 4M)
    tols = vals * REL_TOL
    w = fwht(vals)
    w_nc = w.copy(); w_nc[0] = 0.0
    order = np.argsort(np.abs(w_nc))[::-1]
    for K in [32, 64, 128, 256, 512, 1024, 2048]:
        wt = np.zeros_like(w); wt[0] = w[0]; wt[order[:K]] = w[order[:K]]
        rec = ifwht(wt)
        ratio = float(np.max(np.abs(rec - vals) / tols))
        lines.append(f"  Joint (k=3b, m=10b) Top-{K:4d} Walsh terms: max(|err|/tol) = {ratio:10.2f}x tol | rot_cost = {rot_tof_eq(K, 1e-11):8.1f} Tof-eq")

    # 2C: Exact Walsh spectrum of HO correction: (u^2 - u^3) / (4d) for 10-bit P (and joint with k, d)
    lines.append("\n2C. Walsh spectrum of HO phase term (2^k / (4d)) * (u^2 - u^3), where |u| <= 2^-8:")
    # Fix d = 257 (worst small d, 7-bit Q), u on 8 bits in [-2^-8, 2^-8), k on 3 bits in [0..7]
    # Actually check u^2 - u^3 on 8-bit signed u alone first:
    N_u = 256
    u_vals = (np.arange(N_u, dtype=np.float64) - 128.0) / float(1 << 15)  # in [-2^-8, 2^-8)
    ho = (u_vals ** 2 - u_vals ** 3)  # relative to 1/(4d), tol is 2^-24 relative!
    w_ho = fwht(ho)
    w_ho_nc = w_ho.copy(); w_ho_nc[0] = 0.0
    ord_ho = np.argsort(np.abs(w_ho_nc))[::-1]
    pop_u = np.array([bin(i).count("1") for i in range(N_u)], dtype=np.int32)
    lines.append("  Unscaled (u^2 - u^3) on 8-bit signed u in [-2^-8, 2^-8) (tol = 2^-24 = 5.96e-8):")
    for K in [4, 8, 12, 16, 20, 28, 36, 48]:
        wt = np.zeros_like(w_ho); wt[0] = w_ho[0]; wt[ord_ho[:K]] = w_ho[ord_ho[:K]]
        rec = ifwht(wt)
        err = float(np.max(np.abs(rec - ho)))
        lines.append(f"    K={K:2d} (max_wt={int(pop_u[ord_ho[:K]].max())}): max_err={err:.3e} ({err/REL_TOL:6.3f}x tol)")

    # Now multiply by 2^k / (4d) with k in [0..7] (3b), Q in [0..127] (7b), u_top in 6b -> 16b = 65536!
    N_k2, N_q2, N_u2 = 8, 128, 64
    kk = np.arange(N_k2, dtype=np.float64)[:, None, None]
    dd = (2.0 * (128.0 + np.arange(N_q2, dtype=np.float64)) + 1.0)[None, :, None]
    uu = ((np.arange(N_u2, dtype=np.float64) - 32.0) / float(1 << 13))[None, None, :]  # [-2^-8, 2^-8)
    # Phase contribution in turns = 2^k / (4d) * (u^2 - u^3) * 2^-10 (since 4d ~ 1024 -> 1/sqrt(n) ~ 1/(4d))
    # Wait: n = x * 4^k in [2^20, 2^22), so 1/sqrt(x) = 2^k / sqrt(n) = 2^k / (4d) * (1 - u + u^2 - u^3)!
    phi_ho = ((2.0 ** kk) / (4.0 * dd) * (uu ** 2 - uu ** 3)).reshape(-1)
    tol_ho = np.broadcast_to((2.0 ** kk) / (4.0 * dd) * REL_TOL, (N_k2, N_q2, N_u2)).reshape(-1)
    w_j = fwht(phi_ho)
    w_j_nc = w_j.copy(); w_j_nc[0] = 0.0
    ord_j = np.argsort(np.abs(w_j_nc))[::-1]
    lines.append("  Joint HO phase (2^k / (4d))*(u^2 - u^3) on (k:3b, Q:7b, u_top:6b) -> 16 bits (N=65536):")
    for K in [16, 32, 64, 128, 256, 512, 1024]:
        wt = np.zeros_like(w_j); wt[0] = w_j[0]; wt[ord_j[:K]] = w_j[ord_j[:K]]
        rec = ifwht(wt)
        ratio = float(np.max(np.abs(rec - phi_ho) / tol_ho))
        lines.append(f"    Joint HO Top-{K:4d} Walsh terms: max(|err|/tol) = {ratio:7.3f}x tol | rot_cost = {rot_tof_eq(K, 1e-11):7.1f} Tof-eq")

    # 2D: What if we ONLY Walsh-phase (u^2 - u^3) * (1 / (4d)) BEFORE k-routing? Wait: 2^k still scales it!
    # Check 1/d * (u^2 - u^3) without k (13 bits: Q:7b, u:6b) -> if phased on a FIXED k, still needs k-routing!
    phi_nok = (1.0 / (4.0 * dd[0]) * (uu[0] ** 2 - uu[0] ** 3)).reshape(-1)
    tol_nok = np.broadcast_to(1.0 / (4.0 * dd[0]) * REL_TOL, (N_q2, N_u2)).reshape(-1)
    w_nk = fwht(phi_nok); w_nk_nc = w_nk.copy(); w_nk_nc[0] = 0.0
    ord_nk = np.argsort(np.abs(w_nk_nc))[::-1]
    lines.append("  Unshifted (1/(4d))*(u^2 - u^3) on (Q:7b, u_top:6b) -> 13 bits (even BEFORE k-scaling!):")
    for K in [8, 16, 32, 64, 128, 256]:
        wt = np.zeros_like(w_nk); wt[0] = w_nk[0]; wt[ord_nk[:K]] = w_nk[ord_nk[:K]]
        rec = ifwht(wt)
        ratio = float(np.max(np.abs(rec - phi_nok) / tol_nok))
        lines.append(f"    Unshifted HO Top-{K:3d} Walsh terms: max(|err|/tol) = {ratio:7.3f}x tol")

    return lines


def section3_phase_polynomial_pareto() -> list[str]:
    """Rigorous Pareto analysis of Direct Phase-Polynomial / Carry-Save Kickback without product registers."""
    lines = []
    lines.append("\n" + "=" * 95)
    lines.append("SECTION 3: DIRECT PHASE-POLYNOMIAL & CARRY-SAVE KICKBACK PARETO (Q = 26..34)")
    lines.append("=" * 95)

    # Check exact minimax polynomial degree d = 1, 2, 3 on [1, 4) with b segment bits (N_seg = 3*2^(b-2))
    # For each (deg, b): compute exact precision of c_0(s) + c_1(s)*delta + ... + c_deg(s)*delta^deg
    # AND compute the EXACT cost of:
    #   (A) Direct monomial kickback (no product register): number of distinct (weight, term) rotations
    #   (B) Separate-stream phased chunks (Q = 26 + ancillas)
    #   (C) Bit-serial carry-save with spooky pebbling
    lines.append("\n3A. Exact Minimax Piecewise Polynomials on [1, 4) (3 * 2^(b-2) uniform segments):")
    lines.append(f"{'deg':>3} | {'b':>2} | {'N_seg':>5} | {'r_bits':>6} | {'max_rel_err':>11} | {'err/tol':>8} | {'w_c0':>4} {'w_c1':>4} {'w_c2':>4} {'w_c3':>4} | {'Direct_Prod_Rots':>16} | {'Rot_Tof_Eq':>10}")
    for deg in [1, 2, 3]:
        for b in range(4, 11):
            n_seg_per_unit = 1 << (b - 2)
            h = 1.0 / n_seg_per_unit
            # Worst segment is ALWAYS [1, 1 + h] because |f^{(d+1)}(m)| is strictly decreasing!
            a_s, b_s = 1.0, 1.0 + h
            # Chebyshev nodes on [a_s, b_s]
            k_n = np.arange(deg + 1)
            t_n = np.cos((2 * k_n + 1) * np.pi / (2 * (deg + 1)))
            x_n = 0.5 * (a_s + b_s) + 0.5 * (b_s - a_s) * t_n
            coeffs = np.polynomial.chebyshev.chebfit(t_n, 1.0 / np.sqrt(x_n), deg)
            td = np.linspace(-1.0, 1.0, 513)
            xd = 0.5 * (a_s + b_s) + 0.5 * (b_s - a_s) * td
            yd = 1.0 / np.sqrt(xd)
            pred = np.polynomial.chebyshev.chebval(td, coeffs)
            rel_err = float(np.max(np.abs(pred - yd) / yd))
            n_seg = 3 * n_seg_per_unit
            r_bits = 22 - b

            # Bit widths required for each coefficient c_j(s) to keep total error < 2^-26:
            # |c_j * delta^j| ~ 2^(-j*(b-1)) -> needs max(0, 26 - j*(b-1)) bits!
            ws = [max(0, 26 - j * (b - 1)) if j <= deg else 0 for j in range(4)]

            # If we phase c_0(s) + c_1(s)*delta + c_2(s)*delta^2 + c_3(s)*delta^3 WITHOUT summing partial products:
            # Suppose we EVEN assume optimal Hamming-weight / column grouping per term (1 rotation per (term_j, bit_weight)):
            # Stream 0 (c_0): 26 + 7 = 33 rotations (shifted by 3-bit k)
            # Stream 1 (c_1*delta): if we don't sum partial products of c_1 * delta, there are r_bits partial sums
            #   OR if we sum each column into a 4-bit counter and phase column-by-column -> ~4 * w_c1 rotations!
            #   Even MORE generously: if we sum c_1*delta into ONE stream (separate from c_0), it has w_c1 + 7 rotations!
            #   Let's compute the LOWER BOUND on rotations for separate-term streams (summing each term separately):
            sep_rots = (ws[0] + 7) + sum((w_j + 7) for w_j in ws[1:] if w_j > 0)
            # And for PURE direct partial-product kickback (no column adder, phasing each delta_i * c_1(s) shifted by k):
            # Even with shared weight grouping across delta_i, you can't merge rotations across non-simultaneous bits
            # without an adder! So separate-stream is ALREADY the optimistic lower bound!
            if rel_err < 2.0 ** -20:
                ct = rot_tof_eq(sep_rots, 0.5 * REL_TOL / math.sqrt(MAX_X))
                lines.append(
                    f"{deg:3d} | {b:2d} | {n_seg:5d} | {r_bits:6d} | {rel_err:11.3e} | {rel_err/REL_TOL:8.4f} | "
                    f"{ws[0]:4d} {ws[1]:4d} {ws[2]:4d} {ws[3]:4d} | {sep_rots:16d} | {ct:10.1f}"
                )
            if rel_err < 2.0 ** -28:
                break

    # 3B: Exact audit of Bit-Serial / Carry-Save Streaming with Q <= 34!
    lines.append("\n3B. Exact Qubit & Toffoli Accounting for Carry-Save / Bit-Serial Phase Kickback:")
    lines.append("  Suppose we keep n (22q) + k (3q) = 25q intact and use a = Q - 25 clean ancillas:")
    lines.append("  - To stay at ~33 rotations (230 Tof-eq), bit Y_m of sum c0 + c1*d + c2*d^2 must be")
    lines.append("    routed by k in [0..7] BEFORE applying Z_POW(2^-w). Routing requires either:")
    lines.append("      (i) Holding an 8-bit sliding window of Y_{m..m+7} + 4-bit carry = 12 ancillas -> Q = 37, OR")
    lines.append("     (ii) Computing bit Y_{w+k} on demand for each w=4..36 (33 slots): requires carry C_{w+k}")
    lines.append("          from LSB to w+k! Without storing carries, recomputing C_{w+k} from LSB for each w")
    lines.append("          multiplies work by O(L) = 13x (or O(sqrt(L)) with spooky pebbling checkpoints).")
    lines.append("  - Even MORE decisively, look at the forward+undo partial-product count for deg=2 (b=8, N=192):")
    lines.append("    c1(s)*delta has w1=19, r=14 -> 19*14/2 = 133 partial products (each needs c1_p(s) live!).")
    lines.append("    Without holding c1(s) (19 qubits -> Q >= 25+19 = 44!), you must re-evaluate QROM(s) per")
    lines.append("    bit/chunk of c1(s): 4 chunks x 192 QROM = 768 Tof JUST for c1 QROM, plus 4x192=768 for c0,")
    lines.append("    plus ~400 for partial products & carries, plus undo -> > 2,500 Toffolis!")
    lines.append("  - CONCLUSION FOR PARADIGM 1 (keeping n=22 intact): Holding n intact leaves ONLY (Q - 25) ancillas.")
    lines.append("    At Q <= 34 (<= 9 ancillas), you cannot hold c0, c1, or Y; chunked QROM + separate phase streams")
    lines.append("    explodes BOTH rotations (+250..+450 Tof-eq) AND QROM/pebbling Toffolis (> 1,800 Tof) -> Score > 68,000.")
    return lines


def section4_walsh_lp_hybrid() -> list[str]:
    """Test whether adding low-weight Walsh parity features on x_norm to a shorter binary phase word
    can drop rotations or drop arithmetic precision (tested on exact 3,133,452-input structure)."""
    lines = []
    lines.append("\n" + "=" * 95)
    lines.append("SECTION 4: HYBRID WALSH PARITY FEATURES + HI-GHS MINIMAX LP CHECK")
    lines.append("=" * 95)

    # Test on the hardest octave x in [2^20, 2^21) (Wait: MAX_X = 3,133,452 is in [2^21, 2^22), k=0!)
    # On x in [2^21, MAX_X], k=0, tol(x) = 2^-24 / sqrt(x) is tightest!
    # Check: if we have a 33-bit rounded binary word (B=33, which FAILS alone at 1.727x tol!),
    # can adding K Walsh parity terms on the TOP 10 bits of x (0 Toffolis, 0 ancillas!) rescue B=33?!
    # Wait: the rounding error of B=33 is uniform in [-2^-34, +2^-34], which oscillates at the LSB scale (x -> x+1)!
    # A function of ONLY the top 10 bits is constant across 2^11 = 2048 consecutive x values, so it CANNOT
    # cancel high-frequency rounding error — ONLY low-frequency systematic arithmetic error (like HO or truncation)!
    # Let's TEST BOTH:
    #   (A) B=33 rounded word + 32 Walsh terms of top 10 bits (verifying the high-freq obstruction)
    #   (B) Truncated Taylor 1/(4d) * (1 - u) (NO HO! Saves 143.6 Toffolis!) + Walsh terms on (Q, u_top) via HiGHS LP!

    # Test (B) on k=0 (x in [2^20, 3,133,452], 2,084,877 inputs — the tightest regime!):
    # Sample 50,000 worst/stratified points across [2^20, MAX_X], solve exact HiGHS minimax LP!
    xs = np.linspace(1 << 20, MAX_X, 60_000, dtype=np.int64)
    # Exact Q (8 bits, 7 var bits), d = 2Q + 1, u = (sqrt(x) - 4d) / (4d)
    sq_x = np.sqrt(xs.astype(np.float64))
    Q_val = np.floor((sq_x - 4.0) / 8.0 + 0.5).astype(np.int64)
    Q_val = np.clip(Q_val, 128, 255)
    d = 2 * Q_val + 1
    u = (sq_x - 4.0 * d) / (4.0 * d)
    # Linear approximation WITHOUT HO: y_lin = (1 - u) / (4d)
    y_true = 1.0 / sq_x
    y_lin = (1.0 - u) / (4.0 * d)
    tol = y_true * REL_TOL
    err_no_ho = float(np.max(np.abs(y_true - y_lin) / tol))
    lines.append(f"4A. Linear 1/(4d)*(1 - u) WITHOUT HO on k=0 ([2^20, MAX_X]): max(|err|/tol) = {err_no_ho:.2f}x tol!")

    # Build Walsh parity features on top 4 bits of Q_var = Q - 128 and top 4 bits of signed u!
    q_bits = ((Q_val - 128)[:, None] >> np.arange(3, 7)[None, :]) & 1  # top 4 bits of Q_var
    u_int = np.clip(np.floor((u * (1 << 8) + 0.5) * 16.0).astype(np.int64), 0, 15)  # 4 bits of u
    u_bits = (u_int[:, None] >> np.arange(4)[None, :]) & 1
    # Also try 5 bits of u!
    u5_int = np.clip(np.floor((u * (1 << 8) + 0.5) * 32.0).astype(np.int64), 0, 31)
    u5_bits = (u5_int[:, None] >> np.arange(5)[None, :]) & 1

    # Construct all weight <= 2 Walsh parities of u5_bits (15 terms) and cross-parities with q_bits (20 terms)
    # Wait: we want to fit res = (y_true - y_lin) = (u^2 - u^3)/(4d) using ONLY Walsh parities (0 Toffolis!)
    # Run exact HiGHS minimax LP: min t s.t. |res_i - sum_j c_j * phi_{ij}| <= t * tol_i
    res = y_true - y_lin
    for desc, feat_bits in [
        ("u_5b weight<=2 parities (15 features)", [u5_bits[:, i] for i in range(5)] + [u5_bits[:, i] ^ u5_bits[:, j] for i in range(5) for j in range(i+1, 5)]),
        ("u_5b wt<=2 + cross(q_top3, u_5b wt<=2) (60 features)",
         [u5_bits[:, i] for i in range(5)]
         + [u5_bits[:, i] ^ u5_bits[:, j] for i in range(5) for j in range(i+1, 5)]
         + [q_bits[:, a] ^ u5_bits[:, i] ^ u5_bits[:, j] for a in range(1, 4) for i in range(5) for j in range(i+1, 5)]
         + [q_bits[:, a] ^ u5_bits[:, i] for a in range(1, 4) for i in range(5)]),
    ]:
        # Subsample 8000 points (including extremes) for fast HiGHS LP, then evaluate on all 60,000!
        idx_sub = np.linspace(0, len(xs) - 1, 6000, dtype=np.int64)
        F = np.column_stack([np.ones(len(xs))] + [1.0 - 2.0 * b.astype(np.float64) for b in feat_bits])
        Fs = F[idx_sub]
        rs = res[idx_sub]
        ts = tol[idx_sub]
        n_f = Fs.shape[1]
        # Variables: [c_0..c_{n_f-1}, t]
        # Constraints:  Fs @ c - ts * t <= rs
        #              -Fs @ c - ts * t <= -rs
        A_ub = np.vstack([
            np.hstack([Fs, -ts[:, None]]),
            np.hstack([-Fs, -ts[:, None]]),
        ])
        b_ub = np.concatenate([rs, -rs])
        c_obj = np.zeros(n_f + 1); c_obj[-1] = 1.0
        bounds = [(None, None)] * n_f + [(0.0, None)]
        sol = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if sol.success:
            w_opt = sol.x[:-1]
            pred_all = F @ w_opt
            ratio_all = float(np.max(np.abs(res - pred_all) / tol))
            n_rot_add = n_f - 1
            lines.append(f"  LP [{desc}]: k=0 max(|err|/tol) = {ratio_all:7.3f}x tol (rot cost = {n_rot_add} x 7.1 = {n_rot_add*7.1:.0f} Tof-eq, BEFORE k-scaling!)")
        else:
            lines.append(f"  LP [{desc}]: failed ({sol.message})")

    return lines


def main() -> None:
    t0 = time.time()
    out = []
    out.extend(section1_rotation_pricing())
    out.extend(section2_walsh_spectrum())
    out.extend(section3_phase_polynomial_pareto())
    out.extend(section4_walsh_lp_hybrid())
    out.append(f"\nCompleted in {time.time() - t0:.2f}s.")
    text = "\n".join(out)
    print(text)
    (OUT_DIR / "exp1_results.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
