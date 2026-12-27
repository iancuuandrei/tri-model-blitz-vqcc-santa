#!/usr/bin/env python3
"""
Exact ALL-3,133,452-input integer model & cutting-plane HiGHS LP explorer
for m=6 (Q=35 / Q=34) and m=5 (Q=34) plain delta/d DIV1 + DIV2 + H1 + MAIN(BM) + END(W26).

Apache-2.0 clean-from-source mathematical exploration.
"""
import math
import os
import time
from fractions import Fraction

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from scipy.optimize import linprog

MAX_X = 3133452
MASK64 = (1 << 64) - 1
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
REF_CACHE = os.path.join(OUT_DIR, "ref_exact_3133452.npz")


def get_reference():
    if os.path.exists(REF_CACHE):
        z = np.load(REF_CACHE)
        return z["target"], z["tol"]
    print("Computing exact verifier reference_values for all 3,133,452 inputs...", flush=True)
    t0 = time.time()
    num = 1 << 130
    shift = 25  # precision_bits + 1
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.uint64)
    isqrt = math.isqrt
    for x in range(1, MAX_X + 1):
        r = isqrt(num // x)
        target[x - 1] = ((r + 1) >> 1) & MASK64
        t = r >> shift
        tol[x - 1] = t if t < (1 << 63) else (1 << 63)
    np.savez(REF_CACHE, target=target, tol=tol)
    print(f"  done in {time.time() - t0:.2f}s", flush=True)
    return target, tol


def ref_norm(x):
    # n = x * 4^k in [2^20, 2^22), k in 0..10
    # bit_length of x in [1..22]; 4^k shifts left by 2k
    # floor(log2(x)) = bl - 1; want bl - 1 + 2k in {20, 21} => 2k = 20 or 21 - (bl - 1)
    # Specifically k = (22 - bl) // 2
    # Vectorized bit_length via frexp or lookup:
    # Since x <= 3133452 < 2^22:
    bl = np.floor(np.log2(x.astype(np.float64))).astype(np.int64) + 1
    # Fix any float boundary rounding just in case:
    bl = np.where((1 << (bl - 1)) > x, bl - 1, bl)
    bl = np.where((1 << bl) <= x, bl + 1, bl)
    k = (22 - bl) >> 1
    n = x << (2 * k)
    return n, k


def ref_root(n, m):
    sh = 2 * (10 - m)
    Np = n >> sh
    rem = ((Np >> (2 * m)) & 3) - 1
    Q = np.ones_like(n)
    for j in range(m - 1, -1, -1):
        pair = (Np >> (2 * j)) & 3
        neg = rem < 0
        rem = np.where(neg, 4 * rem + pair + 4 * Q + 3, 4 * rem + pair - 4 * Q - 1)
        Q = 2 * Q + (rem >= 0).astype(np.int64)
    return Q, rem


def tail_dt(d, kk):
    if kk == 0:
        return d
    V = d >> 1
    Av = (((V >> (kk + 1)) + ((V >> kk) & 1)) << (kk + 1)) - (V & 1)
    return 2 * Av + 1


def nr_div_line(R_init, d, a, sched, F_shift=0):
    """
    Exact non-restoring division of R_init << F_shift by d:
      exact rows t = a, a-1, ..., 0 (subtracting/adding d << t)
      tail rows k = 1..len(sched) using tapered divisor tail_dt(d, sched[k-1]) at shift -k
    Returns:
      sig_list: list of sign arrays (1 if R < 0 else 0) in MSB-to-LSB order [a..0, -1..-len(sched), fin]
      theta_int: signed integer representing quotient in units of 2^(-len(sched)):
        Wait: quotient Q = sum_{t=a}^{-len(sched)} (1 - 2*s_t) * 2^t
        So Q * 2^len(sched) is an odd integer in [-2^(a+1+len), 2^(a+1+len)).
    """
    FS = len(sched) + 2
    R = (R_init.astype(np.int64) << F_shift) << FS
    sigs = []
    for t in range(a, -1, -1):
        neg = R < 0
        s = np.where(neg, -1, 1)
        R = R - s * (d << (t + FS))
        sigs.append(neg.astype(np.int64))
    for k, kk in enumerate(sched, start=1):
        neg = R < 0
        s = np.where(neg, -1, 1)
        R = R - s * (tail_dt(d, kk) << (FS - k))
        sigs.append(neg.astype(np.int64))
    sigs.append((R < 0).astype(np.int64))
    # Assemble integer value:
    # Let n_digits = len(sigs) = (a + 1) + len(sched) + 1.
    # Actually the quotient from rows a..-L has n_rows = a + 1 + L signs,
    # PLUS fin gives the rounding bit!
    # In standard Family-C (div2_input):
    # theta_int = sum_{j=0}^{n_rows-1} (1 - 2*sig[j]) * 2^(n_rows - 1 - j) ... wait:
    # Check invsqrt_fc_g8.div2_input:
    # order has n = a + 1 + len(sched) + 1 entries (including 'fin'!).
    # R2 = [1, NOT sig[n-1], NOT sig[n-2], ..., NOT sig[1], sig[0]] in two's complement!
    # Value of that (n+1)-bit two's complement integer:
    # bit 0 = 1
    # bits 1..n-1 = NOT sig[n-pos] = 1 - sig[n-pos]
    # bit n (sign bit, weight -2^n) = sig[0]
    # Let B = sum_{j=1}^{n-1} (1 - sig[j]) * 2^(n-1-j) + (1 - sig[0]) * 2^(n-1)
    # Wait: 2B + 1 - 2^n = 1 + 2*sum_{j=1}^{n-1}(1 - sig[j]) 2^(n-1-j) + (1 - 2*sig[0])*2^(n-1)...
    # Let's compute the exact integer value directly from the bit formula of div2_input:
    n = len(sigs)
    val = np.ones_like(R_init, dtype=np.int64)
    for pos in range(1, n):
        val += (1 - sigs[n - pos]) << pos
    val -= sigs[0] << n
    return sigs, val


def ref_main_w26(N_c, d, m, bt=6):
    """
    Exact MAIN divider producing 26-bit word Y = sum_{j=0}^{25} w_j 2^j
    for N_c / d, where N_c = 2^26 + U (for m=6: U in [-2^19, 2^19), d in [129, 255]).
    Check scaling:
      N_c = 2^26 + U => N_c / d in [2^26/255, 2^26/129] = [263169, 520225] = [2^18, 2^19) for m=6!
      Wait: 2^18 = 262144, 2^19 = 524288!
      For 26-bit quotient Y in [2^25, 2^26), we want Y = round(2^7 * N_c / d) for m=6 (2^(m+1) * N_c / d)!
      Wait: check!
        m=7: d in [257, 511], 2^26 / d in [2^17, 2^18), so 2^8 * N_c / d in [2^25, 2^26)!
        m=6: d in [129, 255], 2^26 / d in [2^18, 2^19), so 2^7 * N_c / d in [2^25, 2^26)!
        m=5: d in [65, 127],  2^26 / d in [2^19, 2^20), so 2^6 * N_c / d in [2^25, 2^26)!
      IN GENERAL: Y = round(2^(m+1) * N_c / d) in [2^25, 2^26) for ANY m!
      Let's run exact 26-row non-restoring division on N_full = (N_c << (m+1)) = 2^(27+m) + 2^(m+1) U
      with exact rows b = 25 .. bt+1, and tapered line-tail rows b = bt .. 0!
      Wait: non-restoring division of N_full by d:
        Start R = N_full
        Row b = 25..0:
          neg = (R < 0)
          s = -1 if neg else +1
          db = d if b > bt else tail_dt(d, bt - b)
          R = R - s * (db << b)
          sig[b] = neg
        Final sign: fin = (R < 0)
      Wait: let's check the quotient value of 26 non-restoring rows b = 25..0 + fin!
        At b = 25: R = N_full > 0, so sig[25] = 0 (always!), R_25 = N_full - 2^25 * d.
        Since N_full / d in [2^25, 2^26), N_full - 2^25 * d in [0, 2^25 * d) => sig[24] = 0 ALWAYS?
        WAIT: let's check! If R_25 = N_full - 2^25 * d > 0, then row 24 subtracts 2^24 * d,
        so R_24 = N_full - (2^25 + 2^24) * d = N_full - 1.5 * 2^25 * d!
        So sig[25] = 0 ALWAYS, sig[24] = 0 ALWAYS! Wait: THAT'S const_y = 2!!
        And the 26-bit quotient Y in [2^25, 2^26) is:
          Y = sum_{b=25}^0 (1 - 2*sig[b]) * 2^(b-1)? NO!
          Sum_{b=25}^0 (1 - 2*sig[b]) * 2^b = 2^26 - 1 - 2*sum_{b=25}^0 sig[b] 2^b,
          Wait: N_full = sum_{b=25}^0 (1 - 2*sig[b]) * 2^b * d + R_0
          Because at b=25 we subtracted 2^25 * d, at b=24 we subtracted 2^24 * d, ...
          Wait: if N_full / d = 2^25 + eps, then:
            b=25: R = (2^25 + eps)d - 2^25 d = eps d > 0 (sig[25]=0)
            b=24: R = eps d - 2^24 d < 0 (sig[24]=0, NEXT sig[23]=1!)
            Then sum_{b=25}^0 (1-2*sig[b]) 2^b = 2^25 + 2^24 - 2^23 - ... = 2^25 + eps!
          Wait: what are the binary bits w[0..25] of Y = 2^25 + ... = sum_{j=0}^{25} w_j 2^j?
          In non-restoring binary conversion:
            sum_{b=25}^0 (1 - 2*sig[b]) 2^b + (1 - 2*fin) * 0.5 ...
            Let's use the exact identity:
            2^26 - 1 - 2 * sum_{b=25}^0 sig[b] 2^b = (2^25 + ... )
            Notice:
              b=25 has sig[25]=0, contributes +2^25.
              b=24 has sig[24]=0, contributes +2^24.
              Wait: (1 - 2*sig[b]) = 1 if sig[b]=0 else -1.
              Note that (2^25 + sum_{b=24}^0 (1 - 2*sig[b]) 2^b) + (1 - 2*fin)
              = 2^25 + (2^25 - 1) - 2*sum_{b=24}^0 sig[b] 2^b + 1 - 2*fin
              = 2^26 - 2*sum_{b=24}^0 sig[b] 2^b - 2*fin
              Divide by 2? No, wait:
              Let's check directly with N_full / d = 2^25 * 1.5 = 1.5 * 2^25:
                b=25: sig[25]=0, R = 0.5 * 2^25 * d
                b=24: sig[24]=0, R = -0.5 * 2^25 * d + ... wait 0.5*2^25 - 2^24 = 0!
                Actually R_25 = 0.5*2^25*d = 2^24*d, so b=24: sig[24]=0, R_24 = 0!
                b=23: sig[23]=0, R_23 = -2^23*d
                b=22: sig[22]=1, R_22 = -2^22*d
                ...
                b=0: sig[0]=1, R_0 = -d, fin = 1!
              Check sum (1 - 2*sig[b])*2^b:
                2^25 + 2^24 + 2^23 - 2^22 - 2^21 - ... - 1 = 2^25 + 2^24 + 1!
              And the binary number formed by [~fin, ~sig[0], ~sig[1], ..., ~sig[24]]:
                sig[24]=0 => bit 25 = 1!
                sig[23]=0 => bit 24 = 1!
                sig[22]=1 => bit 23 = 0!
                ...
                sig[0]=1  => bit 1  = 0!
                fin=1     => bit 0  = 0!
                Binary value = 11000...00_2 = 2^25 + 2^24 = 1.5 * 2^25 EXACTLY!
      OH!! OF COURSE!!
        For ANY non-restoring quotient in [0, 2^26),
        Y = sum_{b=0}^{24} (1 - sig[b]) * 2^(b+1) + (1 - fin) = (1 - fin) + sum_{j=1}^{25} (1 - sig[j-1]) 2^j!!
        Wait: check!
          2 * sum_{b=0}^{24} (1 - sig[b]) 2^b + (1 - fin)
          = 2*(2^25 - 1 - sum_{b=0}^{24} sig[b] 2^b) + 1 - fin
          = 2^26 - 1 - 2*sum_{b=0}^{24} sig[b] 2^b - fin
          And sum_{b=25}^{0} (1 - 2*sig[b]) 2^b = 2^25 + (2^25 - 1) - 2*sum_{b=0}^{24} sig[b] 2^b
          = 2^26 - 1 - 2*sum_{b=0}^{24} sig[b] 2^b!!
        So Y = Q_nr - fin, where w[0] = 1 - fin, w[j] = 1 - sig[j-1] for j = 1..25!
        Wait: then w[25] = 1 - sig[24] = 1 ALWAYS (since sig[24] = 0 ALWAYS!!)!
        Let's verify sig[25] and sig[24] on all 3.13M inputs!
    """
    R = N_c.astype(np.int64) << (m + 1)
    sigs = {}
    # Note: to avoid overflow of int64: N_c << 7 ~ 2^33 << 2^62, completely safe!
    # For line-tail rows b <= bt, shift left by bt+2 to avoid integer truncation
    SH = bt + 2
    R = R << SH
    for b in range(25, -1, -1):
        neg = R < 0
        s = np.where(neg, -1, 1)
        db = d if b > bt else tail_dt(d, bt - b)
        R = R - s * (db << (b + SH))
        sigs[b] = neg.astype(np.int64)
    fin = (R < 0).astype(np.int64)
    # Build 26-bit word w[0..25] (w[j] weight 2^j, Y = sum w_j 2^j)
    Y = (1 - fin)
    for b in range(25):
        Y = Y + ((1 - sigs[b]) << (b + 1))
    return Y, sigs, fin


def solve_lp_w26(Y, k, target, tol, n_tun_wraps=7):
    """
    Cutting-plane HiGHS minimax LP for 26-slot cyclic ring + n_tun_wraps tunable wraps
    (with wraps 7, 8, 9 fixed to Clifford/T: 2^61, 2^62, 2^63).
    Total tunable rotations = 26 + n_tun_wraps (33 when n_tun_wraps=7).
    """
    N = len(Y)
    # Compute firing matrix for 26 slots + 10 wraps
    # Token j (j=0..25) has bit w_j = (Y >> j) & 1.
    # Routed cyclically by k: token j lands at slot p = (j + k) % 26.
    # Equivalently, slot p holds token j = (p - k) % 26!
    # Wrap p occurs when slot p holds a wrapped token, i.e., p < k (k >= p + 1) for p = 0..9!
    # Ideal phase:
    #   slot p: 2^(p + 28)
    #   wrap p (p < 7): (2^(p + 54) - 2^(p + 28)) mod 2^64
    #   wrap 7 (T): 2^61 (fixed!)
    #   wrap 8 (S): 2^62 (fixed!)
    #   wrap 9 (Z): 2^63 (fixed!)
    # Wait: let's check ideal phase of wrap 7, 8, 9 vs (2^(p+54) - 2^(p+28)):
    #   In Clifford wrap mode, the -2^(p+28) part is NOT subtracted at wrap 7, 8, 9 (or absorbed into error for x<=63!).
    #   Let's check exact ideal phase!
    phase = np.zeros(N, dtype=np.uint64)
    fire_slots = np.empty((26, N), dtype=np.uint8)
    for p in range(26):
        j = (p - k) % 26
        bit = ((Y >> j) & 1).astype(np.uint8)
        fire_slots[p] = bit
        phase += bit.astype(np.uint64) * np.uint64(1 << (p + 28))

    fire_wraps = np.empty((10, N), dtype=np.uint8)
    for p in range(10):
        cond = (k > p).astype(np.uint8)
        bit = (fire_slots[p] & cond).astype(np.uint8)
        fire_wraps[p] = bit
        if p < n_tun_wraps:
            ang = ((1 << (p + 54)) - (1 << (p + 28))) & MASK64
        else:
            # Fixed Clifford / T: 2^(p+54) (p=7->2^61 T, p=8->2^62 S, p=9->2^63 Z)
            ang = (1 << (p + 54)) & MASK64
        phase += bit.astype(np.uint64) * np.uint64(ang)

    # Signed error in units of 2^-64 turns:
    diff = (phase - target).view(np.int64).astype(np.float64)
    tol_f = tol.astype(np.float64)

    # Check raw (un-tuned) margin:
    raw_margin = np.min(tol_f - np.abs(diff))
    raw_worst_ratio = np.max(np.abs(diff) / tol_f)

    # Stack tunable features (26 + n_tun_wraps)
    F = np.vstack([fire_slots, fire_wraps[:n_tun_wraps]])  # (M, N) uint8
    M = F.shape[0]

    # Cutting-plane HiGHS LP:
    # Maximize margin t s.t. for all x:
    #   |diff[x] + sum_i F[i, x] * d_i| <= tol_f[x] - t
    # Scale by SCALE = 1e-11 so values are O(1..1000) for HiGHS numerical stability.
    SCALE = 1e-11
    diff_s = diff * SCALE
    tol_s = tol_f * SCALE

    # Initial active set: worst 300 by (|diff| - tol) + worst 100 by |diff|/tol + stratified by k
    margin_vec = tol_s - np.abs(diff_s)
    idx_bad = np.argpartition(margin_vec, 300)[:300]
    idx_rat = np.argpartition(-np.abs(diff_s) / tol_s, 150)[:150]
    active = set(idx_bad.tolist()) | set(idx_rat.tolist())
    # Add small x <= 63 explicitly!
    for xx in range(64):
        active.add(xx)

    d_cur = np.zeros(M, dtype=np.float64)
    best_real_margin = raw_margin
    best_d = np.zeros(M, dtype=np.int64)

    for it in range(15):
        act_arr = np.array(sorted(active), dtype=np.int64)
        Fa = F[:, act_arr].T.astype(np.float64)  # (K, M)
        da = diff_s[act_arr]
        ta = tol_s[act_arr]
        K = len(act_arr)

        # Variables: [d_0..d_{M-1}, t] (M+1 vars), minimize -t
        c_obj = np.zeros(M + 1, dtype=np.float64)
        c_obj[M] = -1.0

        # Constraints:
        #   +Fa @ d + t <= ta - da
        #   -Fa @ d + t <= ta + da
        A_ub = np.empty((2 * K, M + 1), dtype=np.float64)
        A_ub[:K, :M] = Fa
        A_ub[:K, M] = 1.0
        A_ub[K:, :M] = -Fa
        A_ub[K:, M] = 1.0

        b_ub = np.empty(2 * K, dtype=np.float64)
        b_ub[:K] = ta - da
        b_ub[K:] = ta + da

        bounds = [(-1e5, 1e5)] * M + [(-1e6, 1e6)]
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            break
        d_cur = res.x[:M]
        t_lp = res.x[M]

        # Evaluate rounded integer perturbation on ALL N inputs
        d_int = np.round(d_cur / SCALE).astype(np.int64)
        # Fast matrix-vector product via chunks or direct float64
        delta_all = (F.T.astype(np.float64) @ d_int.astype(np.float64))
        new_err = diff + delta_all
        margins = tol_f - np.abs(new_err)
        min_m = float(np.min(margins))
        if min_m > best_real_margin:
            best_real_margin = min_m
            best_d = d_int.copy()

        # Check gap between LP bound and real margin
        lp_m = t_lp / SCALE
        if lp_m - min_m < max(1e5, 0.005 * abs(lp_m)):
            break

        # Add 150 most violating points
        worst = np.argpartition(margins, 150)[:150]
        added = 0
        for idx in worst.tolist():
            if idx not in active:
                active.add(idx)
                added += 1
        if added == 0:
            break

    # Final exact uint64 check
    delta_final = np.zeros(N, dtype=np.int64)
    for i in range(M):
        if best_d[i] != 0:
            delta_final += F[i].astype(np.int64) * best_d[i]
    final_phase = (phase + delta_final.view(np.uint64))
    final_diff = np.abs((final_phase - target).view(np.int64)).astype(np.float64)
    final_margin = float(np.min(tol_f - final_diff))
    worst_idx = int(np.argmin(tol_f - final_diff))
    worst_ratio = float(np.max(final_diff / tol_f))
    worst_rat_idx = int(np.argmax(final_diff / tol_f))

    n_rot = M
    n_fix_t = 1 if n_tun_wraps <= 7 else 0
    if final_margin > 0:
        t_per_rot = 0.56 * math.log2(n_rot * (2.0 ** 64) / (math.pi * final_margin)) + 5.3
        c_rot = (n_rot * t_per_rot + n_fix_t) / 4.0
    else:
        t_per_rot = float("nan")
        c_rot = float("inf")

    return dict(
        raw_margin=raw_margin,
        raw_worst_ratio=raw_worst_ratio,
        final_margin=final_margin,
        worst_x=worst_idx + 1,
        worst_ratio=worst_ratio,
        worst_rat_x=worst_rat_idx + 1,
        n_rot=n_rot,
        t_per_rot=t_per_rot,
        c_rot=c_rot,
        d_int=best_d,
    )


def run_m_sweep(m, x, target, tol, configs):
    print(f"\n==================== m = {m} ====================", flush=True)
    n, k = ref_norm(x)
    Q, rnr = ref_root(n, m)
    d = 2 * Q + 1
    S = 9 - m
    delta = n - (4 ** S) * d * d
    print(f"d range: [{d.min()}, {d.max()}] ({int(d.max()).bit_length()} bits, v has {m} bits)")
    print(f"delta range: [{delta.min()}, {delta.max()}] (signed bits needed: {max(abs(int(delta.min())), abs(int(delta.max()))).bit_length() + 1})")

    # Exact mathematical U_ideal = 2^26 * (1/sqrt(1 + eps) - 1) where eps = delta / (4^S * d^2)
    eps = delta.astype(np.float64) / ((4 ** S) * (d.astype(np.float64) ** 2))
    u_lin_exact = -0.5 * eps * (2.0 ** 26)
    u_full_exact = ((1.0 / np.sqrt(1.0 + eps)) - 1.0) * (2.0 ** 26)
    h_exact = u_full_exact - u_lin_exact
    print(f"|eps| max = {np.max(np.abs(eps)):.6f}")
    print(f"u_lin_exact range:  [{u_lin_exact.min():.1f}, {u_lin_exact.max():.1f}]")
    print(f"u_full_exact range: [{u_full_exact.min():.1f}, {u_full_exact.max():.1f}] (limit +-2^{26-m} = +- {1<<(26-m)})")
    print(f"h_exact range:      [{h_exact.min():.1f}, {h_exact.max():.1f}]")

    for name, cfg in configs:
        t0 = time.time()
        F1 = cfg["F1"]
        a1 = cfg["a1"]
        sched1 = cfg["sched1"]
        a2 = cfg["a2"]
        sched2 = cfg["sched2"]
        bt = cfg["bt"]
        h_mode = cfg.get("h_mode", "ideal")
        h_kdrop = cfg.get("h_kdrop", 0)
        h_kcub = cfg.get("h_kcub", 7)
        s3_park = cfg.get("s3_park", False)

        # DIV1: delta << F1 divided by d
        # Note: theta_int from nr_div_line has value ~= (delta << F1) / d * 2^(len(sched1)+1)
        # Check exact scaling:
        # In nr_div_line: rows t = a1..0, -1..-L1, plus fin => n1 = a1 + L1 + 2 digits.
        # val1 = 2 * B + 1 - 2^n1 ~= ((delta << F1) / d) * 2^(L1 + 1).
        # Let's check exact scale of val1:
        sigs1, val1 = nr_div_line(delta, d, a1, sched1, F_shift=F1)
        # Check overflow of DIV1! Max |delta << F1| / d must be < 2^(a1+1)
        max_q1 = np.max(np.abs((delta.astype(np.float64) * (1 << F1)) / d.astype(np.float64)))
        if max_q1 >= (1 << (a1 + 1)):
            print(f"  [{name}] DIV1 OVERFLOW! max_q1={max_q1:.2f} >= 2^{a1+1}={1<<(a1+1)}")
            continue

        # Optional 3-wire k>=8 parking on DIV2's LSB:
        val1_in = val1.copy()
        if s3_park:
            val1_in = val1_in ^ (k >= 8).astype(np.int64)

        # DIV2: val1_in divided by d
        # Desired: U_lin = -(delta / (2 * 4^S * d^2)) * 2^26
        # We have val1 ~= (delta / d) * 2^(F1 + L1 + 1)
        # Dividing val1 by d gives P = val2 ~= (val1 / d) * 2^(L2 + 1)
        #   ~= (delta / d^2) * 2^(F1 + L1 + L2 + 2)
        # We want U_lin = - (delta / d^2) * 2^(25 - 2*S)  (since 2^26 / (2 * 4^S) = 2^(25 - 2*S))
        # Wait: for m=6, S=3, 25 - 2*3 = 19!
        # For m=7, S=2, 25 - 2*2 = 21!
        # For m=5, S=4, 25 - 2*4 = 17!
        # Wait: check! U_lin = -0.5 * (delta / (4^S d^2)) * 2^26 = -(delta / d^2) * 2^(25 - 2*S).
        # Let's check: if val2 ~= (delta / d^2) * 2^(F1 + L1 + L2 + 2),
        # then U_lin = -(val2 + 1) // 2 requires F1 + L1 + L2 + 1 = 25 - 2*S!
        # Wait: for m=7 (S=2): F1 + L1 + L2 + 1 = 21 => F1 + L1 + L2 = 20! (e.g. F1=5, L1=7, L2=8 => 20!)
        # For m=6 (S=3): F1 + L1 + L2 + 1 = 19 => F1 + L1 + L2 = 18! (e.g. F1=5, L1=6, L2=7 => 18! OR F1=4, L1=7, L2=7 => 18!)
        # For m=5 (S=4): F1 + L1 + L2 + 1 = 17 => F1 + L1 + L2 = 16! (e.g. F1=4, L1=6, L2=6 => 16!)
        L1 = len(sched1)
        L2 = len(sched2)
        target_exp = 25 - 2 * S
        actual_exp = F1 + L1 + L2 + 1  # after -(val2 + 1) // 2
        assert actual_exp == target_exp, f"Scale mismatch: F1+L1+L2+1={actual_exp} != {target_exp}"

        sigs2, val2 = nr_div_line(val1_in, d, a2, sched2, F_shift=0)
        max_q2 = np.max(np.abs(val1_in.astype(np.float64) / d.astype(np.float64)))
        if max_q2 >= (1 << (a2 + 1)):
            print(f"  [{name}] DIV2 OVERFLOW! max_q2={max_q2:.2f} >= 2^{a2+1}={1<<(a2+1)}")
            continue

        U = -(val2 + 1) >> 1  # exact negation of odd val2: bit j = sig2[...], MSB = ~sig2[0]
        # Check bit width of U:
        u_bits = max(abs(int(U.min())), abs(int(U.max()))).bit_length() + 1

        # Higher-order H1:
        # U_lin ~= -0.5 * eps * 2^26 => eps ~= -2 * U / 2^26 = -U / 2^25
        # h(U) = 2^26 * (3/8 eps^2 - 5/16 eps^3 + 35/128 eps^4 - 63/256 eps^5)
        #      = 3/2 * U^2/2^26 + 5/2 * U^3/2^52 + 35/8 * U^4/2^78 + ...
        if h_mode == "ideal":
            uf = U.astype(np.float64)
            hf = (1.5 * (uf ** 2) / (2.0 ** 26)
                  + 2.5 * (uf ** 3) / (2.0 ** 52)
                  + 4.375 * (uf ** 4) / (2.0 ** 78)
                  + 7.875 * (uf ** 5) / (2.0 ** 104))
            h_int = np.rint(hf).astype(np.int64)
        elif h_mode == "trunc_mid":
            # Truncate U to top bits by dropping bottom h_kdrop bits (using folded magnitude + sign)
            # In hardware: s = (U < 0), Tf = (U ^ -s) >> h_kdrop (unsigned folded top bits!)
            # Midpoint reconstruction: U_hat = ((Tf << h_kdrop) + (1 << (h_kdrop - 1)) - 0.5) * (-1 if s else 1)
            # Specifically in two's complement: U = (-s)*2^W + u_lo; U ^ (-s) = |U| if U>=0 else |U|-1!
            # So folded value T = np.where(U < 0, ~U, U) >= 0, and U = T if s==0 else -(T+1)!
            # Dropping bottom kdrop bits of T gives T_hi = T >> kdrop, midpoint T_mid = (T_hi << kdrop) + (1 << (kdrop-1)) - 0.5
            # So U_hat = T_mid if s==0 else -(T_mid + 1) = (T_hi + 0.5) * 2^kdrop * (1 - 2*s) - 0.5*s
            s = (U < 0).astype(np.int64)
            T = np.where(U < 0, ~U, U)
            T_hi = T >> h_kdrop
            T_mid = (T_hi.astype(np.float64) + 0.5) * (1 << h_kdrop)
            uf = np.where(s == 0, T_mid - 0.5, -(T_mid + 0.5))
            # Split quadratic (uses T_hi) and cubic (uses only top h_kcub bits of T)
            # Wait: check exact T bit width: for m=6, T in [0, 2^19), so 19 bits; T_hi has 19 - h_kdrop bits!
            t_width = 26 - m - 1  # 19 for m=6, 20 for m=5, 18 for m=7
            k_cub_drop = t_width - h_kcub
            T_cub = T >> k_cub_drop
            Tc_mid = (T_cub.astype(np.float64) + 0.5) * (1 << k_cub_drop)
            uc = np.where(s == 0, Tc_mid - 0.5, -(Tc_mid + 0.5))
            h_quad = 1.5 * (uf ** 2) / (2.0 ** 26)
            h_cub = 2.5 * (uc ** 3) / (2.0 ** 52) + 4.375 * (uc ** 4) / (2.0 ** 78) + 7.875 * (uc ** 5) / (2.0 ** 104)
            h_int = np.rint(h_quad + h_cub).astype(np.int64)
        else:
            raise ValueError(h_mode)

        U_tot = U + h_int
        if s3_park:
            # Park [k == 9] on U_tot LSB
            U_tot = U_tot ^ (k == 9).astype(np.int64)

        u_tot_min, u_tot_max = int(U_tot.min()), int(U_tot.max())
        u_tot_bits = max(abs(u_tot_min), abs(u_tot_max)).bit_length() + 1
        # Check wraps if U_tot is stored in (26-m) signed bits (20 bits for m=6, 21 for m=5):
        lim = 1 << (26 - m - 1)
        n_wraps = int(np.sum((U_tot < -lim) | (U_tot >= lim)))

        # MAIN: N_c = 2^26 + U_tot
        N_c = (1 << 26) + U_tot
        Y, sigs_m, fin_m = ref_main_w26(N_c, d, m, bt=bt)

        # Check const_y and BM q_top
        s25_any = int(np.sum(sigs_m[25] != 0))
        s24_any = int(np.sum(sigs_m[24] != 0))
        # Check BM reduction mod 2^(20-m) d?
        # For m=6: u_lo14 = 14 bits, mod 2^14 * d:
        # Wait: N_c = 2^26 + U_tot, dividing by d << 14 => q_top = N_c / (2^14 d) = 4096 / d in [16, 32)
        lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
        dt = time.time() - t0
        print(
            f"  [{name:28s}] U:[{U.min()},{U.max()}]({u_bits}b) Utot:[{u_tot_min},{u_tot_max}]({u_tot_bits}b,wrap={n_wraps}) "
            f"s25={s25_any},s24={s24_any} | raw={lp['raw_worst_ratio']:.3f}x "
            f"LP_margin={lp['final_margin']:.3e} ({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}) "
            f"C_rot={lp['c_rot']:.2f} ({dt:.1f}s)",
            flush=True,
        )


def main():
    target, tol = get_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)

    # m = 6: S = 3, target F1 + L1 + L2 = 18!
    # Check max |delta| <= 32704 < 2^15.
    # For F1=5: max |(delta<<5)/d| = 32704*32/129 = 8112.6 < 2^13 = 8192 => a1 = 12! (13 exact rows 12..0)
    # Wait: if F1=4: max |(delta<<4)/d| = 4056.3 < 2^12 = 4096 => a1 = 11! (12 exact rows 11..0)
    # Wait: if F1=3: max |(delta<<3)/d| = 2028.2 < 2^11 = 2048 => a1 = 10! (11 exact rows 10..0)
    # Check DIV1 output bits: n1 = a1 + 1 + L1 + 1 = a1 + L1 + 2.
    #   If F1=5, a1=12, L1=6 => n1 = 20 digits (val1 in [-2^20, 2^20), max |val1|/d = 2^20/129 = 8128 < 2^13? Wait:
    #   actually |val1| ~= |delta|*2^(5+7)/d <= 32704*4096/129 = 1.038e6, |val1|/d <= 1.038e6/129 = 8050 < 2^13 = 8192 => a2 = 12!)
    #   Wait: n2 = a2 + 1 + L2 + 1. With L2=7, a2=12 => n2 = 21 digits => U = -(val2+1)>>1 has 20 bits!
    #   Check F1=4, a1=11, L1=7, L2=7: a1+L1+2 = 20 digits! Wait: F1+L1 = 11 either way!
    #   WHAT IF F1+L1 = 10, L2 = 8 (e.g. F1=4, a1=11, L1=6, L2=8)?
    #   Then n1 = 11 + 6 + 2 = 19 digits (ONLY 19 WIRES IN DIV1!!), max |val1|/d <= 4025 < 2^12 => a2 = 11, L2 = 8 => n2 = 21 digits (20-bit U)!
    #   WHAT IF F1=3, a1=10, L1=6, L2=9 (or F1=4, a1=11, L1=5, L2=9)?
    #   Then n1 = 10 + 6 + 2 = 18 digits (ONLY 18 WIRES IN DIV1 => 7 FREE CARRY WIRES @ Q=35!!)!
    m6_cfgs = [
        ("m6_F5_L6_L7_ideal_bt6", dict(F1=5, a1=12, sched1=[0,0,1,2,3,4], a2=12, sched2=[0,0,1,2,3,4,5], bt=6, h_mode="ideal")),
        ("m6_F4_L6_L8_ideal_bt6", dict(F1=4, a1=11, sched1=[0,0,1,2,3,4], a2=11, sched2=[0,0,1,2,3,4,5,6], bt=6, h_mode="ideal")),
        ("m6_F3_L6_L9_ideal_bt6", dict(F1=3, a1=10, sched1=[0,0,1,2,3,4], a2=10, sched2=[0,0,1,2,3,4,5,6,6], bt=6, h_mode="ideal")),
        ("m6_F4_L6_L8_t8_c6_bt6", dict(F1=4, a1=11, sched1=[0,0,1,2,3,4], a2=11, sched2=[0,0,1,2,3,4,5,6], bt=6, h_mode="trunc_mid", h_kdrop=8, h_kcub=6)),
        ("m6_F4_L6_L8_t8_c7_bt6", dict(F1=4, a1=11, sched1=[0,0,1,2,3,4], a2=11, sched2=[0,0,1,2,3,4,5,6], bt=6, h_mode="trunc_mid", h_kdrop=8, h_kcub=7)),
        ("m6_F4_L6_L8_t7_c6_bt6", dict(F1=4, a1=11, sched1=[0,0,1,2,3,4], a2=11, sched2=[0,0,1,2,3,4,5,6], bt=6, h_mode="trunc_mid", h_kdrop=7, h_kcub=6)),
        ("m6_F4_L6_L8_t7_c7_bt5", dict(F1=4, a1=11, sched1=[0,0,1,2,3,4], a2=11, sched2=[0,0,1,2,3,4,5,6], bt=5, h_mode="trunc_mid", h_kdrop=7, h_kcub=7)),
        ("m6_F4_L6_L8_t7_c7_bt6", dict(F1=4, a1=11, sched1=[0,0,1,2,3,4], a2=11, sched2=[0,0,1,2,3,4,5,6], bt=6, h_mode="trunc_mid", h_kdrop=7, h_kcub=7)),
        ("m6_F4_L6_L8_t7_c7_bt7", dict(F1=4, a1=11, sched1=[0,0,1,2,3,4], a2=11, sched2=[0,0,1,2,3,4,5,6], bt=7, h_mode="trunc_mid", h_kdrop=7, h_kcub=7)),
        ("m6_F4_L6_L8_s3park_t7c7", dict(F1=4, a1=11, sched1=[0,0,1,2,3,4], a2=11, sched2=[0,0,1,2,3,4,5,6], bt=6, h_mode="trunc_mid", h_kdrop=7, h_kcub=7, s3_park=True)),
        ("m6_F5_L6_L7_t7_c6_bt6", dict(F1=5, a1=12, sched1=[0,0,1,2,3,4], a2=12, sched2=[0,0,1,2,3,4,5], bt=6, h_mode="trunc_mid", h_kdrop=7, h_kcub=6)),
    ]
    run_m_sweep(6, x, target, tol, m6_cfgs)

    # m = 5: S = 4, target F1 + L1 + L2 = 16!
    # d in [65, 127], max |delta| <= 256 * 255 = 65280 < 2^16 => 17 bits signed!
    # For F1=4: max |(delta<<4)/d| = 65280*16/65 = 16068.9 < 2^14 => a1 = 13!
    # With L1=5, L2=7 => F1+L1+L2 = 16, n1 = 13+5+2 = 20 digits, max |val1|/d = 65280*1024/65^2 = 15821 < 2^14 => a2 = 13, n2 = 22 => 21-bit U!
    m5_cfgs = [
        ("m5_F4_L5_L7_ideal_bt5", dict(F1=4, a1=13, sched1=[0,0,1,2,3], a2=13, sched2=[0,0,1,2,3,4,4], bt=5, h_mode="ideal")),
        ("m5_F3_L5_L8_ideal_bt5", dict(F1=3, a1=12, sched1=[0,0,1,2,3], a2=12, sched2=[0,0,1,2,3,4,4,4], bt=5, h_mode="ideal")),
        ("m5_F4_L5_L7_t8_c8_bt5", dict(F1=4, a1=13, sched1=[0,0,1,2,3], a2=13, sched2=[0,0,1,2,3,4,4], bt=5, h_mode="trunc_mid", h_kdrop=8, h_kcub=8)),
        ("m5_F4_L5_L7_t7_c7_bt5", dict(F1=4, a1=13, sched1=[0,0,1,2,3], a2=13, sched2=[0,0,1,2,3,4,4], bt=5, h_mode="trunc_mid", h_kdrop=7, h_kcub=7)),
    ]
    run_m_sweep(5, x, target, tol, m5_cfgs)


if __name__ == "__main__":
    main()
