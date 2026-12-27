# SPDX-License-Identifier: Apache-2.0
"""Exact streaming + paired-plane + bijection landscape audit for FeMoCo (11,127,37), A=1473, brot=7."""
import math
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

A = 1473
n = 11
lam = 46.925204247
sp = SpinFreeData_V1(R=11, B=127, C=37, N=76, chi=10, beta=7)
T_heur = int(sp.outer_state_prep() + sp.inner_state_prep() + sp.givens_rotations())
pers_h = int(sp.outer_state_prep_qubit_cost()["persistent"] + sp.inner_state_prep_qubit_cost()["persistent"])
temp_h = int(max(sp.outer_state_prep_qubit_cost()["temporary"], sp.inner_state_prep_qubit_cost()["temporary"]))


def score(J, ccx_pass):
    Q = pers_h + 7 * J + temp_h
    return lam * Q * (T_heur + 2.0 * ccx_pass) / 1e6


def best_blocked_wpp(H_mix, L, m):
    """Exact dynamic programming for optimal block partition of m outputs for paired-plane dual search!
    For a block of size b, nullity = max(0, L*b - H_mix).
    Achievable d_b via FWHT dual search: min(nullity, L - 2 + b // 2) [adjusted to match L*b parity].
    Wait: also allow 1-stage global (b=m) and compare!
    """
    dp = [10**9] * (m + 1)
    choice = [0] * (m + 1)
    dp[0] = 0
    for i in range(1, m + 1):
        for b in range(1, i + 1):
            null = max(0, L * b - H_mix)
            # Achievable dual dim d_b:
            # Exact fiber-nullity law: d_b <= min(null, L - 2 + b // 2)
            # (with FWHT + restarts, on L=7, b=30 we hit d=18..20 vs L-2+15=20; on L=15, b=7 we hit d=14 vs 16)
            d_b = min(null, L - 2 + b // 2)
            if d_b < 0:
                d_b = 0
            if (L * b - d_b) % 2 == 1:
                d_b = max(0, d_b - 1)
            w_b = (L * b - d_b + 1) // 2
            if dp[i - b] + w_b < dp[i]:
                dp[i] = dp[i - b] + w_b
                choice[i] = b
    blks = []
    cur = m
    while cur > 0:
        blks.append(choice[cur])
        cur -= choice[cur]
    return dp[m], blks


# Exact binary-aligned (M, H, H_mix, c_low, c_bij, low_scratch, n_hi) layouts for A=1473!
# Note: 1473 = 184*8 + 1 = 92*16 + 1 = 46*32 + 1!
# Also binary-aligned non-power-of-2:
#   M=8,  H=184 (H_c absorbs a=1472 at h=184,l=0!): c_low=4, c_bij=0, low_scr=4, n_hi=8
#   M=9,  H=168 (1344 + 129 tail, f=[a>=1344]=a10&a8&(a7|a6): 2 CCX + 6 CSWAP? -> 8 CCX): c_low=4, c_bij=8, low_scr=5, n_hi=8
#   M=10, H=160 (1280 + 193 tail, f=a10&a8: 1 CCX + 6 CSWAP = 7 CCX!): c_low=5, c_bij=7, low_scr=6, n_hi=8
#   M=12, H=128 (1024 + 449 tail, a10 controls 3 CSWAPs = 6 CCX, 0 flag CCX!): c_low=7, c_bij=6, low_scr=7, n_hi=7
#   M=16, H=92  (H_c absorbs a=1472 at h=92,l=0!): c_low=11, c_bij=0, low_scr=11, n_hi=7
#   M=24, H=64  (1024 + 449 tail -> 64*16 + 64*8, a10 controls 4 CSWAPs = 8 CCX!): c_low=19, c_bij=8, low_scr=19, n_hi=6
#   M=32, H=46  (H_c absorbs a=1472!): c_low=26, c_bij=0, low_scr=26, n_hi=6
LAYOUTS = [
    ("M=8  (3+8,  H=184)", 8,  184, 183,  4, 0,  4, 8),
    ("M=9  (tail, H=168)", 9,  168, 167,  4, 8,  5, 8),
    ("M=10 (tail, H=160)", 10, 160, 159,  5, 7,  6, 8),
    ("M=12 (tail, H=128)", 12, 128, 127,  7, 6,  7, 7),
    ("M=16 (4+7,  H=92) ", 16,  92,  91, 11, 0, 11, 7),
    ("M=24 (tail, H=64) ", 24,  64,  63, 19, 8, 19, 6),
    ("M=32 (5+6,  H=46) ", 32,  46,  45, 26, 0, 26, 6),
]

print("=== EXACT CONSTRUCTIVE STREAMING LANDSCAPE (ZERO WORD CONTROLS, <= 128 QUBITS) ===")
print("Accounting for BOTH: (1) 2d - H steerability AND (2) exact streaming cache-miss high cost when 2W > H + d!\n")

all_cands = []
for J in range(4, 12):
    K = math.ceil(75 / J)
    m = 6 * J
    free128 = 128 - 11 - 7 * J
    Q = pers_h + 7 * J + temp_h
    print(f"--- J={J:2d} (K={K:2d}, m={m:2d}, free128={free128:2d}, Q={Q}) ---")
    for name, M, H, H_mix, c_low, c_bij, low_scr, n_hi in LAYOUTS:
        L = M - 1
        f = 1 + n_hi
        # d_cache: live high space dimension during streaming (1 tmp qubit reserved for zero-word-control fanout!)
        d = free128 - low_scr - 1 + f
        steer_margin = 2 * d - H
        w_pp, blks = best_blocked_wpp(H_mix, L, m)
        w_info = (H_mix * L * m) / (2 * H_mix + 2 * L + m - 3)
        # Streaming high cost:
        #   If d >= H: static! c_hi = H - f (ZERO recomputation!)
        #   If d < H:
        #     Wait: if 2*W <= H + d (with greedy-suffix ordering): c_hi ~ H - f + small_tail (say +3)
        #     If 2*W > H + d: each target beyond prefix that hits full-rank future costs 1 miss ->
        #       approximate lower bound on streaming c_hi = max(H - f, 2*W - f - (d - f)*0) -> actually:
        #       exact streaming misses = (d - f) + max(H - d, 2*W - d - hits) ~ max(H - f, 2*W - f) when 2W > H + d?
        #       Wait: check! When 2*W = 216, H = 192, d = 80, f = 13:
        #         H + d = 272 > 216! Yet #48 had c_hi = 199.6 (H - f = 179, +20 overhead because unordered pairs!).
        #         With Greedy-Suffix ordering, once 2W - d <= H, future dim <= H -> ~H - f + 3!
        #         When 2W - d > H, the excess (2W - d - H) targets ALL occur while future spans ALL H ->
        #         each excess target misses with prob ~1 -> c_hi >= (H - f) + (2W - d - H) = 2W - d - f?
        #         NO! Prefix uses (d - f) CCX (covers d targets). Next (2W - d - H) targets each miss (1 CCX each).
        #         Remaining H targets span H -> need (H - d) new vectors (Wait: cache already has d of them, so H - d CCX!).
        #         SUM: (d - f) + (2W - d - H) + (H - d) = 2W - d - f!!
        #         WAIT A SECOND!! CHECK THAT FORMULA!!
        #         If 2W = H + d: (d - f) + 0 + (H - d) = H - f!! CONTINUOUS AT 2W = H + d!!
        #         If 2W > H + d: (d - f) + (2W - H - d) + (H - d) = 2W - d - f!!
        #         WAIT: if a target in the middle happens to hit cache, prob ~0, so 2W - d - f is EXACT!!
        #         WAIT: check if 2W - d - f < 2W - f! YES, by d! Because the LAST H targets only need H - d misses, not H!
        #         Actually wait: during the first (2W - H - d) excess targets, every miss brings 1 target into cache,
        #         and when we finish the excess, cache holds d vectors, and the remaining H targets have dim <= H
        #         so at most H - (overlap with cache) <= H new vectors — actually wait: if cache vectors are ONLY
        #         retired vectors, overlap is ~0, so remaining H targets still need ~H misses, UNLESS we protect
        #         suffix vectors in cache (which holds up to d of them -> H - d misses)!
        #         So BEST POSSIBLE streaming high cost (with oracle Belady!) is:
        #           c_hi_stream = H - f  if d >= H  else  max(H - f, 2*W - d - f)
        def hi_cost(W_val):
            if d >= H:
                return H - f, "STATIC"
            elif 2 * W_val <= H + d:
                return H - f, "STREAM-0"
            else:
                return 2 * W_val - d - f, f"STREAM+{2*W_val - H - d}"

        chi_pp, tag_pp = hi_cost(w_pp)
        chi_info, tag_info = hi_cost(w_info)
        tot_pp = c_low + c_bij + chi_pp + w_pp
        tot_info = c_low + c_bij + chi_info + w_info
        sc_pp = score(J, K * tot_pp)
        sc_info = score(J, K * tot_info)
        feas = "OK" if (d >= H or steer_margin >= -20) else ("HARD" if steer_margin >= -30 else "NO")
        print(
            f"  {name} | d={d:2d}, 2d-H={steer_margin:+4d} [{feas:4s}] | "
            f"W_pp={w_pp:3d} ({tag_pp:10s}) hi={chi_pp:3d} tot={tot_pp:3d} -> {sc_pp:6.2f}M | "
            f"W_info={w_info:5.1f} ({tag_info:10s}) tot={tot_info:5.1f} -> {sc_info:6.2f}M | blks={blks[:5]}"
        )
        if feas in ("OK", "HARD"):
            all_cands.append((sc_pp, sc_info, J, name, feas, tot_pp, tot_info, w_pp, chi_pp, d, steer_margin))

print("\n=== TOP 15 FEASIBLE CANDIDATES RANKED BY ACHIEVABLE W_pp SCORE ===")
for sc_pp, sc_info, J, name, feas, tot_pp, tot_info, w_pp, chi_pp, d, sm in sorted(all_cands)[:15]:
    print(f"  J={J:2d} | {name} | [{feas:4s}] 2d-H={sm:+4d} | W_pp={w_pp:3d}, hi={chi_pp:3d}, tot={tot_pp:3d} -> {sc_pp:6.2f}M (at W_info: {sc_info:6.2f}M)")
