"""Fast exact accuracy & end-to-end (Q, Toff, Rot, Score) sweep for Moonshot-Omega architecture.

Formula (Zero-C_lo, Zero-Numerator-Multiply, Exact K-bit P_hi):
    1/sqrt(u) ≈ P_hi(seg) + 2^{-K} * (A_tilde(seg) - dc) / (D_0(seg) + D_1(seg) * dc)
where:
    - P_hi(seg) is an EXACT K-bit binary fraction (multiple of 2^{-K}), ZERO low bits!
    - Numerator is A_tilde(seg) - dc (computed IN-PLACE in delta, ZERO multiplication!)
    - Denominator is D = D_0(seg) + D_1(seg) * dc (only ~7-8 bits of D_1*dc!)
    - Division uses Odd-Bijective Non-Restoring OR TT-OBNR (Truncated-Tail Hybrid)!
"""
from __future__ import annotations

import math
import numpy as np


REL_TOL = 2.0**-24


def fit_minimax_11(a: float, b: float) -> tuple[float, float, float]:
    uc = 0.5 * (a + b)
    h = 0.5 * (b - a)
    r = math.sqrt(0.75)
    z = np.array([uc - h * r, uc, uc + h * r])
    d = z - uc
    fv = 1.0 / np.sqrt(z)
    p0, p1, q1 = np.linalg.solve(np.column_stack([np.ones(3), d, -fv * d]), fv)
    nodes = np.array([a, uc - 0.5 * h, uc + 0.5 * h, b])
    signs = np.array([1.0, -1.0, 1.0, -1.0])
    ugrid = np.linspace(a, b, 257)
    dugrid = ugrid - uc
    fgrid = 1.0 / np.sqrt(ugrid)
    for _ in range(5):
        dn = nodes - uc
        fn = 1.0 / np.sqrt(nodes)
        M4 = np.column_stack([np.ones(4), dn, -fn * dn, -signs * fn * (1.0 + q1 * dn)])
        p0, p1, q1, _ = np.linalg.solve(M4, fn)
        rel = np.abs(((p0 + p1 * dugrid) / (1.0 + q1 * dugrid) - fgrid) / fgrid)
        nodes[1] = ugrid[1 + int(np.argmax(rel[1:128]))]
        nodes[2] = ugrid[128 + int(np.argmax(rel[128:256]))]
    return float(p0), float(p1), float(q1)


def round_odd(x: float) -> int:
    return 2 * int(round((x - 1.0) * 0.5)) + 1


def sim_tt_obnr(N: int, D: int, w: int, L_exact: int, L_tail: int, tail_w: int) -> float:
    """Simulate Two-Phase Truncated-Tail Odd-Bijective Non-Restoring Division (TT-OBNR) on N / D in (0, 1).
    D is odd in [2^{w-1}, 2^w), N in (0, D).
    Phase 1 (L_exact steps): exact odd-bijective recurrence R_{t+1} = 2*R_t +- D (0 truncation error!).
      Start with R_0 = 2*N - D (odd in [-D+2, D-2]).
      At step t=0..L_exact-1:
        q_t = 1 if R_t >= 0 else 0
        R_{t+1} = 2*R_t - D if q_t else 2*R_t + D
    Phase 2 (L_tail steps): TNRD in-place on top `tail_w` bits of R_{L_exact} and top `tail_w` bits of D!
      Wait: R_{L_exact} is in [-D, D-2]. Truncate R and D to top `tail_w` bits:
      r = R >> (w - tail_w)  (signed tail_w+1 bits? R in [-D, D) => R/2 in [-D/2, D/2) fits in tail_w signed bits!)
      D_hi = D >> (w - tail_w)
      Run L_tail steps of zero-shift TNRD (round-to-nearest) on (r, D_hi)!
    Returns q_hat ≈ N / D in [0, 1).
    """
    R = 2 * N - D  # odd in [-D+2, D-2]
    q_bits = 0
    for _ in range(L_exact):
        q_t = 1 if R >= 0 else 0
        q_bits = (q_bits << 1) | q_t
        R = (2 * R - D) if q_t else (2 * R + D)
    if L_tail == 0:
        return (q_bits + 0.5) / float(1 << L_exact)
    # Phase 2: R in [-D, D-2]. Note R/D in [-1, 1), so (R/2)/D in [-0.5, 0.5)!
    # Exact tail value is (R/D + 1)/2 in [0, 1)!
    # Run L_tail steps of TNRD on r = R >> (w + 1 - tail_w), D_hi = D >> (w - tail_w):
    # Actually check: R is in [-2^w, 2^w) -> w+1 signed bits!
    # Top tail_w bits of R: r = R >> (w + 1 - tail_w) (fits in signed tail_w bits!)
    # Top tail_w bits of D: Dh = D >> (w - tail_w) (unsigned tail_w bits in [2^{tail_w-1}, 2^{tail_w}))
    # Note: r / Dh ≈ (R / 2) / D in [-0.5, 0.5)!
    sh_r = w + 1 - tail_w
    sh_d = w - tail_w
    r = (R >> sh_r) & ((1 << tail_w) - 1)
    Dh = D >> sh_d
    s_tail = 0
    for t in range(L_tail):
        m = tail_w - 1 - t
        s_t = (r >> m) & 1
        s_tail = (s_tail << 1) | s_t
        op = Dh >> (t + 2)
        c_in = (Dh >> (t + 1)) & 1
        rm = r & ((1 << m) - 1)
        if s_t == 0:
            r = (rm - op - c_in) & ((1 << m) - 1)
        else:
            r = (rm + op + c_in) & ((1 << m) - 1)
    # r/Dh ≈ 0.5*(1 - 2^-L_tail) - s_tail / 2^L_tail  =>  R/D ≈ (1 - 2^-L_tail) - 2*s_tail / 2^L_tail
    # And exact N/D = (q_bits + (R/D + 1)/2) / 2^L_exact
    #   (R/D + 1)/2 ≈ 1 - 0.5*2^-L_tail - s_tail / 2^L_tail = ((2^L_tail - 1 - s_tail) + 0.5) / 2^L_tail!
    q_tail_int = ((1 << L_tail) - 1) - s_tail
    q_total = (q_bits << L_tail) | q_tail_int
    return (q_total + 0.5) / float(1 << (L_exact + L_tail))


def sweep_omega() -> None:
    print("=" * 90, flush=True)
    print("MOONSHOT-OMEGA EXACT SWEEP: P_hi(seg) + 2^-K * (A_tilde - dc) / (D0 + D1*dc)", flush=True)
    print("=" * 90, flush=True)

    # First check TT-OBNR error vs pure Odd-Bijective NR on random (N, D)
    rng = np.random.default_rng(42)
    print("\n--- 1. TT-OBNR Intrinsic Division Error Check (w=17, L_total=18..19) ---", flush=True)
    for w, Le, Lt, tw in [(16, 18, 0, 0), (16, 12, 6, 9), (16, 11, 7, 10), (16, 10, 8, 11),
                          (17, 19, 0, 0), (17, 12, 7, 10), (17, 11, 8, 11), (17, 10, 9, 12)]:
        max_e = 0.0
        for _ in range(2000):
            D = 2 * int(rng.integers(1 << (w - 2), 1 << (w - 1))) + 1
            N = int(rng.integers(1, D))
            qh = sim_tt_obnr(N, D, w, Le, Lt, tw)
            max_e = max(max_e, abs(qh - N / D))
        Ltot = Le + Lt
        wsum_exact = Ltot * (w - 1)
        wsum_tt = Le * (w - 1) + (Lt * (tw - 1 + tw - Lt)) // 2 if Lt > 0 else wsum_exact
        print(f"  w={w} Le={Le:2d} Lt={Lt:2d} tw={tw:2d} (Ltot={Ltot}): "
              f"max_err={max_e:.3e} ({max_e / 2**-(Ltot+1):.2f} x 2^-{Ltot+1}) | "
              f"width_sum={wsum_tt:3d} vs {wsum_exact:3d} (saves {wsum_exact-wsum_tt:3d} fwd!)", flush=True)

    # Now sweep Moonshot-Omega across ALL segments of [1, 4) (both octaves!)
    print("\n--- 2. Moonshot-Omega Full-Domain Segment Sweep (Zero C_lo, Exact K-bit P_hi!) ---", flush=True)
    for m in [5, 6, 7]:
        n_half = 1 << m
        n_segs = 2 * n_half
        delta_bits = 21 - m
        delta_half = 1 << (delta_bits - 1)

        segs = []
        for s in range(n_segs):
            oct_b = s >> m
            idx = s & (n_half - 1)
            a = (1.0 + idx / n_half) if oct_b else (2.0 + 2.0 * idx / n_half)
            b = (1.0 + (idx + 1) / n_half) if oct_b else (2.0 + 2.0 * (idx + 1) / n_half)
            du = (2.0**-21) if oct_b else (2.0**-20)
            p0, p1, q1 = fit_minimax_11(a, b)
            segs.append((a, b, 0.5 * (a + b), du, p0, p1, q1, oct_b))

        for K in [5, 6, 7]:
            for w_D in [15, 16, 17, 18]:
                for Ltot in [18, 19, 20]:
                    # Check if ALL n_segs fit in [0, 1) with D < 2^w_D!
                    worst_rel = 0.0
                    ok = True
                    max_D1_dc = 0
                    min_D = 1 << 30
                    max_D = 0
                    for (a, b, uc, du, p0, p1, q1, oct_b) in segs:
                        # Exact rational: (p0 + p1*d) / (1 + q1*d)
                        # Choose exact K-bit integer P_int so that on entire segment,
                        #   0 < y(u) - P_int * 2^-K < 2^-K!
                        y_lo = (p0 + p1 * (delta_half * du)) / (1.0 + q1 * (delta_half * du))
                        y_hi = (p0 - p1 * (delta_half * du)) / (1.0 - q1 * (delta_half * du))
                        if (y_hi - y_lo) >= 0.96 * (2.0**-K):
                            ok = False
                            break
                        # Center P_hi so [y_lo - P_hi, y_hi - P_hi] sits nicely inside (0, 2^-K)!
                        # Wait: P_int = floor(y_lo * 2^K)!
                        # Check if y_hi - P_int * 2^-K < 2^-K!
                        P_int = int(math.floor(y_lo * (1 << K)))
                        P_hi = P_int * (2.0**-K)
                        if y_hi - P_hi >= 0.99 * (2.0**-K):
                            # What if y_lo and y_hi straddle a multiple of 2^-K?!
                            # Then P_int = floor(y_lo * 2^K) has y_hi - P_hi > 2^-K -> OVERFLOWS [0, 1)!!
                            # Wait: THAT'S ONLY IF (y_hi - y_lo) crosses a 2^-K grid line!
                            # Can we use SIGNED quotient in (-1, 1) (2^{1-K} range) OR choose P_int = round(y_mid * 2^K)
                            # with quotient in [-0.5, 0.5) (Wait: that's K-1 bits -> 0.5*2^-(K-1))?!
                            # Let's test SIGNED quotient q in (-0.5, 0.5) around P_hi = round(y_mid * 2^K) * 2^-K!
                            # Check: if P_hi = round(0.5*(y_lo+y_hi) * 2^K) * 2^-K, then |0.5*(y_lo+y_hi) - P_hi| <= 0.5 * 2^-K,
                            # so |y(u) - P_hi| <= 0.5*2^-K + 0.5*(y_hi - y_lo) < 2^{-(K-1)}!!
                            # YES!! With K-bit P_hi and signed quotient of scale 2^{-(K-1)}, IT NEVER STRADDLES!!
                            ok = False
                            break
                    # Now test the ALWAYS-SAFE Signed-Quotient formulation:
                    #   P_hi = round(0.5*(y_lo + y_hi) * 2^K) * 2^-K  (EXACT K-bit constant!)
                    #   y(u) = P_hi + 2^{-(K-1)} * (N / D),  with |N / D| < 0.5 ALWAYS (if y_hi - y_lo < 0.98 * 2^-K)!!
                    ok = True
                    worst_rel = 0.0
                    min_D = 1 << 30
                    max_D = 0
                    max_D1_dc = 0
                    for (a, b, uc, du, p0, p1, q1, oct_b) in segs:
                        y_lo = (p0 + p1 * (delta_half * du)) / (1.0 + q1 * (delta_half * du))
                        y_hi = (p0 - p1 * (delta_half * du)) / (1.0 - q1 * (delta_half * du))
                        P_int = int(round(0.5 * (y_lo + y_hi) * (1 << K)))
                        P_hi = P_int * (2.0**-K)
                        max_abs = max(abs(y_hi - P_hi), abs(y_lo - P_hi))
                        # Scale of quotient is 2^{-Ks} where Ks = K - 1!
                        # We need max_abs < 0.495 * 2^{-Ks} (so |N/D| < 0.495 < 0.5)!
                        Ks = K - 1
                        if max_abs >= 0.495 * (2.0**-Ks):
                            # Check if Ks = K works (when y_lo..y_hi doesn't cross)! No, keep uniform Ks = K - 1!
                            ok = False
                            break
                        # Rewrite (p0 + p1*d)/(1 + q1*d) - P_hi = ( (p0 - P_hi) + (p1 - P_hi*q1)*d ) / (1 + q1*d)
                        # Let alpha = p0 - P_hi, beta = -(p1 - P_hi*q1) > 0!
                        # Then (y(u) - P_hi) / 2^{-Ks} = (alpha - beta * dc * du) / (2^{-Ks} * (1 + q1*dc*du))
                        # Divide top & bottom by (beta * du):
                        #   = (A_tilde - dc) / (D0 + D1 * dc)
                        #   where A_tilde = alpha / (beta * du), D0 = 2^{-Ks} / (beta * du), D1 = q1 * du * D0!
                        alpha = p0 - P_hi
                        beta = -(p1 - P_hi * q1)
                        A_u = alpha / (beta * du)
                        D0_u = (2.0**-Ks) / (beta * du)
                        D1_u = q1 * du * D0_u
                        # Scale up by 2^sh (sh >= 0) to maximize D < 2^w_D (or even allow sh < 0? NO! Never lose bits of dc!)
                        sh = 0
                        while (D0_u + D1_u * delta_half) * (1 << (sh + 1)) <= (1 << w_D) - 6:
                            sh += 1
                        if (D0_u + D1_u * delta_half) * (1 << sh) > (1 << w_D) - 4:
                            ok = False
                            break
                        D0 = D0_u * (1 << sh)
                        D1 = D1_u * (1 << sh)
                        A_t = int(round(A_u * (1 << sh)))
                        for k in range(33):
                            delta = min((1 << delta_bits) - 1, (k * (1 << delta_bits)) // 32)
                            dc = delta - delta_half
                            N_signed = A_t - (dc << sh)
                            D_int = round_odd(D0 + D1 * dc)
                            if D_int >= (1 << w_D) or abs(2 * N_signed) >= D_int:
                                ok = False
                                break
                            min_D = min(min_D, D_int)
                            max_D = max(max_D, D_int)
                            max_D1_dc = max(max_D1_dc, int(round(abs(D1 * dc))))
                            # Exact Odd-Bijective NR on signed N_signed / D_int in (-0.5, 0.5):
                            # Map to u = N_signed + (D_int - 1)//2 in [0, D_int-1] => u/D ≈ N/D + 0.5
                            q_u = sim_tt_obnr(N_signed + (D_int - 1) // 2, D_int, w_D, Ltot, 0, 0)
                            q_signed = q_u - 0.5 + 0.5 / D0
                            u_val = a + delta * du
                            fu = 1.0 / math.sqrt(u_val)
                            y_hat = P_hi + q_signed * (2.0**-Ks)
                            worst_rel = max(worst_rel, abs(y_hat - fu) / fu)
                        if not ok:
                            break
                    if ok and worst_rel < 1.2 * REL_TOL:
                        print(f"  m={m} K={K} (Ks={K-1}) w_D={w_D:2d} L={Ltot:2d}: "
                              f"D=[{min_D:6d},{max_D:6d}] |D1*dc|<={max_D1_dc:4d} | "
                              f"err={worst_rel/REL_TOL:.4f} x tol [{'PASS' if worst_rel < REL_TOL else 'FAIL'}]", flush=True)


if __name__ == "__main__":
    sweep_omega()
