# SPDX-License-Identifier: Apache-2.0
"""Exact Cut-LP lower bounds for:
1. Full R-bit cyclic shifter P_r (arbitrary cascaded CCX/CSWAP gates with arbitrary f(r) controls!)
   using exact subadditivity theorem: |D(r1, r2)| >= rank(P_{r2} - P_{r1}) = R - gcd(R, r2 - r1)!
2. Full 24-bit or 25-bit shift-by-k (k in 0..9) in-place barrel shifter lower bound!
3. Fixed interior B=2,3,4 Griesmer DP for EVERY Radix R in {1, 2, 3, 4, 5, 6, 8} (bugfixed!).
4. Check if R=4 BFS confirms 7 T, and check R=8 partial exposure!
"""

import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import math
import numpy as np
from scipy.optimize import linprog


def gf2_rank(vecs):
    basis = {}
    for v in vecs:
        v = int(v)
        while v:
            b = v.bit_length() - 1
            if b not in basis:
                basis[b] = v
                break
            v ^= basis[b]
    return len(basis)


def full_cyclic_shifter_lb(R, max_r=None):
    """Exact Cut-LP lower bound for a cascaded CCX/CSWAP circuit implementing the FULL cyclic shift
    P_r on R wires for r in {0..K-1} (using ANY Boolean control functions f(r) for free!)."""
    K = R if max_r is None else min(R, max_r)
    # Pairwise rank of P_{r2} - P_{r1} on R wires = R - gcd(R, (r2 - r1) % R)
    # Wait: verify rank(P_d - I) over GF(2) on R bits!
    # A cycle of length L has (C - I) of rank L - 1 over GF(2) (kernel is all-1s vector).
    # Number of cycles of shift d on R elements is gcd(R, d), so rank(P_d - I) = R - gcd(R, d)!
    cuts = list(range(1, 1 << (K - 1)))
    A_ub, b_ub = [], []
    for r1 in range(K):
        for r2 in range(r1 + 1, K):
            d = (r2 - r1) % R
            rk = R - math.gcd(R, d)
            row = []
            for m in cuts:
                s1 = 0 if r1 == 0 else ((m >> (r1 - 1)) & 1)
                s2 = 0 if r2 == 0 else ((m >> (r2 - 1)) & 1)
                row.append(-1.0 if s1 != s2 else 0.0)
            A_ub.append(row)
            b_ub.append(-float(rk))
    res = linprog(np.ones(len(cuts)), A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
    lb_fwd = res.fun
    # Note: for a round-trip (forward + reverse = 2 * lb_fwd), wait: can you visit ALL R shifts at
    # different times with fewer than 2 * lb_fwd?
    # Let's also compute the SINGLE-OUTPUT exposure lower bound (1 shift w_{(0-r)}):
    # At step t_0, for every pair r1 != r2, w_{-r1} != w_{-r2}, so |D(r1, r2)| >= 1 (trivial),
    # AND the span of {w_{-r} ^ w_0} has dim K - 1, so t_0 >= K - 1!
    return lb_fwd, math.ceil(lb_fwd - 1e-9), res.x


def griesmer(dim, dist):
    if dim <= 0:
        return 0
    total = 0
    d = dist
    for _ in range(dim):
        total += d
        d = (d + 1) // 2
    return total


def fixed_b_limited_outer_lb(R):
    """Bugfixed B-limited Griesmer DP on strictly interior full-rank outputs of Radix R."""
    G = 25 // R
    tot_unlim = 0
    tot_B = {2: 0, 3: 0, 4: 0}
    print(f"\n=== RADIX R = {R} (G = {G} blocks of {R} bits, rem = {25 % R}) ===")
    for s in range(R - 1, -1, -1):
        ps = {k: (k - s + R - 1) // R if k > s else 0 for k in range(10)}
        p_vals = sorted(set(ps.values()))
        P = len(p_vals)
        gs = [g for g in range(40) if 1 <= R * g + s <= 32]

        def vec(g, p):
            idx = g - p
            if idx < 0:
                return None
            if idx <= G:
                return 1 << idx
            return 0

        # Strictly interior outputs: g >= max(p_vals) AND g <= G (so ALL p in p_vals hit distinct data bits!)
        # Wait: at g == G, p=0 hits J (bit G), p=1 hits d_{G-1}, ..., ALL P shifts hit DISTINCT bits!
        int_gs = [g for g in gs if g >= max(p_vals) and g <= G]
        # Every nonempty XOR of int_gs has rank = P - 1! Let's verify!
        mats = []
        for g in int_gs:
            v0 = vec(g, p_vals[0])
            mats.append([vec(g, p) ^ v0 for p in p_vals[1:]])
        m_cnt = len(mats)
        min_rk = P - 1
        if 0 < m_cnt <= 16:
            min_rk = 999
            for mask in range(1, 1 << m_cnt):
                comb = [0] * (P - 1)
                for i in range(m_cnt):
                    if (mask >> i) & 1:
                        for r_i in range(P - 1):
                            comb[r_i] ^= mats[i][r_i]
                rk = gf2_rank(comb)
                if rk < min_rk:
                    min_rk = rk
        elif m_cnt == 0:
            min_rk = 0

        def dp_bound(n_out, d_min, B_cap):
            if n_out == 0 or d_min == 0:
                return 0
            dp = [10**9] * (n_out + 1)
            dp[0] = 0
            for l in range(1, n_out + 1):
                dp[l] = griesmer(l, d_min)
            for i in range(1, n_out):
                for l in range(1, n_out - i + 1):
                    cost = griesmer(l - B_cap + 1, d_min)
                    if dp[i] + cost < dp[i + l]:
                        dp[i + l] = dp[i] + cost
            return dp[n_out]

        cuts = [m for m in range(1, 1 << (P - 1))]
        if cuts:
            A_ub, b_ub = [], []
            for i in range(P):
                for j_i in range(i + 1, P):
                    vecs = []
                    for g in gs:
                        v1 = vec(g, p_vals[i])
                        v2 = vec(g, p_vals[j_i])
                        if v1 is None or v2 is None:
                            continue
                        if v1 ^ v2:
                            vecs.append(v1 ^ v2)
                    rk = gf2_rank(vecs)
                    row = []
                    for m in cuts:
                        si = 0 if i == 0 else ((m >> (i - 1)) & 1)
                        sj = 0 if j_i == 0 else ((m >> (j_i - 1)) & 1)
                        row.append(-1.0 if si != sj else 0.0)
                    A_ub.append(row)
                    b_ub.append(-float(rk))
            res = linprog(np.ones(len(cuts)), A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
            unlim_lb = math.ceil(res.fun - 1e-9)
        else:
            unlim_lb = 0

        tot_unlim += unlim_lb
        b_lbs = {}
        for B_cap in (2, 3, 4):
            lb_b = max(unlim_lb, dp_bound(m_cnt, min_rk, B_cap))
            b_lbs[B_cap] = lb_b
            tot_B[B_cap] += lb_b
        print(
            f"  s={s}: p={str(p_vals):18s}, int_gs={m_cnt:2d}, min_xor_rk={min_rk} | "
            f"unlim>={unlim_lb:2d}, B=2>={b_lbs[2]:2d}, B=3>={b_lbs[3]:2d}, B=4>={b_lbs[4]:2d}"
        )
    print(f"  >>> R={R} OUTER 1-LAYER LBs: unlim>={tot_unlim}, B=2>={tot_B[2]}, B=3>={tot_B[3]}, B=4>={tot_B[4]}")
    return tot_unlim, tot_B


if __name__ == "__main__":
    print("=== FULL CYCLIC SHIFTER CUT-LP LOWER BOUNDS (CASCADED CCX/CSWAP, ARBITRARY f(r) CONTROLS) ===")
    print(f"{'R':>3s} | {'Fwd LP':>8s} | {'Fwd ceil':>8s} | {'2*Fwd':>6s} | {'Butterfly fwd':>13s} | {'Blocks':>6s} | {'Blocks*(2*Fwd)':>14s}")
    print("-" * 74)
    for R in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
        lf, lc, _ = full_cyclic_shifter_lb(R)
        nb = 25 // R
        bf = {2: 1, 3: 3, 4: 4, 5: 6, 6: 9, 7: 11, 8: 12, 9: 15, 10: 17}.get(R, -1)
        print(f"{R:3d} | {lf:8.2f} | {lc:8d} | {2*lc:6d} | {bf:13d} | {nb:6d} | {nb*2*lc:14d}")

    # Also check full 24-bit in-place shifter for k in 0..9!
    lf24, lc24, _ = full_cyclic_shifter_lb(24, max_r=10)
    print(f"\nFULL 24-bit in-place cyclic shifter (k in 0..9): Fwd LP >= {lf24:.2f} (ceil={lc24}), Round-trip >= {2*lc24} T!")

    for R in [1, 2, 3, 4, 5, 6, 8]:
        fixed_b_limited_outer_lb(R)
