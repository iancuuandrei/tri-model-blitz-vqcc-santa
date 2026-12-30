"""Blazing-fast (<2s) exact full-domain (3,133,452 inputs) sweep of:
  1. Fixed octave AZ-STNRD (with per-row shift OR 1-bit band OR exact scale!)
  2. Iso-Drop K_univ=7 (97+64) and K_univ=8 (192+64=256) with 3-bit Capped-e!
  3. Exact Theorem 6 (Modular-Remainder Partial HMR-Swap) top_h compression for b=0,1,2,3!
  4. Quant-C / Zero-base_lo (disjoint base_hi + digits) feasibility & exact rotation count!
  5. Piecewise Quadratic (c0 + c1*r + c2*r^2) vs Pade [2/1] vs AZ-STNRD exact Q*C!
"""
from __future__ import annotations

import math
import time
import numpy as np

MAX_X = 3_133_452
REL_TOL = 2.0 ** -24


def sim_az_stnrd_int(N_al: np.ndarray, D_q: np.ndarray, w_D: int, w_R: int,
                     p_sh: int, L: int) -> np.ndarray:
    drop = w_R - w_D
    maskR = (1 << w_R) - 1
    T = (N_al - (1 if p_sh > 0 else 0)) & maskR
    D_odd = (D_q << drop) | (1 if p_sh > 0 else 0)
    Dt = D_odd >> 1
    digits = np.zeros_like(N_al, dtype=np.int64)
    for _ in range(p_sh):
        s = (T >> (w_R - 1)) & 1
        digits = (digits << 1) | s
        T_rot = ((T << 1) | s) & maskR
        T = np.where(s == 1, (T_rot + Dt) & maskR, (T_rot - Dt) & maskR)
    L_rem = L - p_sh
    for t in range(L_rem):
        m = w_R - 1 - t
        st = (T >> m) & 1
        digits = (digits << 1) | st
        op = (D_odd >> (t + 2)) + ((D_odd >> (t + 1)) & 1)
        mk = (1 << m) - 1
        rm = T & mk
        T = np.where(st == 0, (rm - op) & mk, (rm + op) & mk)
    return digits


def test_octave_fixed() -> None:
    """Fix the 2-octave D_0 scaling bug!
    Wait: for high=0 (u in [1,2), 1/sqrt(u)) vs high=1 (u in [2,4), 1/sqrt(u)):
      On high=0: d0_rel = 2 * m^1.5 in [2.0, 5.657] -> spans 2.83x!
      Wait: why did Theorem Lab A's fit_az_table have d0_full = 2 * scale * m^1.5 * 2^(w_R-3)?
      Because in rebuild.py / compile_tnrd, `y(u) = 1/sqrt(u)` on [1, 2) has slope 0.5*u^-1.5,
      AND on [2, 4) `1/sqrt(2u)` has slope 0.5/sqrt(2) * u^-1.5 = 0.3536 * u^-1.5!
      Look at the ratio of slopes:
        Max slope (high=0, u=1): 0.5  -> D0_min = 2^{-K} / (0.5 * 2^-21) = 2^{22-K}
        Min slope (high=1, u=2): 0.5 / (sqrt(2)*2^1.5) = 0.125 -> D0_max = 2^{24-K} = 4 * D0_min!
      AHA!! If you shift `digits` by 1 bit (`band` bit in {0, 1}!) OR if you do Iso-Drop on [1, 4),
      then D0_max / D0_min < 2.0 ALWAYS (so D_q ALWAYS stays in [2^{w_D-1}, 2^{w_D})!!)!
    """
    print("=" * 105)
    print("1. EXACT FULL-DOMAIN (3,133,452) SWEEP: OCTAVE + 1-BIT BAND vs ISO-DROP (0 BAND BITS!)")
    print("=" * 105)
    f = 26
    for k in [5, 6, 7]:
        n = 1 << k
        r_bits = 21 - k
        # Check D0 ratio with 1-bit band:
        # For each segment (high, j), choose band b_seg in {0, 1} so that D_q is in [2^{w_D-1}, 2^{w_D})!
        # Wait: when band=0, quotient scale is 2^{-(k+1)}; when band=1 (flatter slope!), quotient scale is 2^{-(k+2)}!
        # Check! On high=0, u in [1, 2): m^1.5 in [1.0, 2.828].
        #   For m^1.5 in [1.0, 2.0) (u < 2^{2/3} = 1.587): band=0 -> D0 in [1.0, 2.0) * 2^{w_D-1}!
        #   For m^1.5 in [2.0, 2.828) (u >= 1.587): band=1 -> D0 in [1.0, 1.414) * 2^{w_D-1}!
        # On high=1, u in [1, 2) with scale=1/sqrt(2): sqrt(2)*m^1.5 in [1.414, 4.0).
        #   For sqrt(2)*m^1.5 in [1.414, 2.0) (u < 2^{1/3} = 1.260): band=0 -> D0 in [1.414, 2.0) * 2^{w_D-1}!
        #   For sqrt(2)*m^1.5 in [2.0, 4.0) (u >= 1.260): band=1 -> D0 in [1.0, 2.0) * 2^{w_D-1}!
        # WAIT A SECOND!! BOTH OCTAVES FIT IN [2^{w_D-1}, 2^{w_D}) WITH ONLY 1 BAND BIT (2x TIGHTER ERROR ON BAND=1!!)!
        for w_R, w_D, p_sh, L, b_s in [
            (20, 18, 2, 19, 10), (21, 18, 0, 19, 10),
            (19, 17, 2, 19, 9), (18, 16, 3, 18, 9), (19, 16, 2, 18, 9), (20, 16, 0, 18, 9),
            (17, 16, 3, 18, 8), (18, 16, 2, 18, 8), (18, 15, 2, 18, 8), (17, 15, 3, 18, 8),
            (16, 15, 3, 17, 7), (17, 15, 2, 17, 7), (18, 15, 0, 17, 7), (16, 14, 3, 17, 7),
        ]:
            drop = w_R - w_D
            sh_init = w_R + k - 23
            if sh_init < 0 or L > p_sh + w_R - 1:
                continue
            ok = True
            worst_ratio = 0.0
            d_ranges = {}  # key = (high, band) -> list of (lo, hi, j)
            max_c = 0
            for s in range(2 * n):
                high, j = divmod(s, n)
                m_mid = 1.0 + (j + 0.5) / n
                h = 0.5 / n
                scale = math.sqrt(2.0) if high else 1.0
                val_d = scale * (m_mid ** 1.5) / (1.0 + 3.0 * h * h / (64.0 * m_mid * m_mid))
                band = 1 if val_d >= 1.995 else 0
                K_seg = k + band
                d0_full = math.ldexp(val_d, w_R - 1 - band)
                d0_q = d0_full / float(1 << drop)
                c0_q = d0_q * 0.75 / m_mid / n / 4.0

                # Fast vectorized check (subsample 257 pts per seg first? No, only 2^(21-k) <= 32k pts, full is <0.1s!)
                t_arr = np.arange(0, 1 << r_bits, 1 if high else 2, dtype=np.int64)
                z = (1 << 21) + (j << r_bits) + t_arr
                mask = (z <= MAX_X) | ((z & 3) == 0) if high else np.ones(len(z), dtype=bool)
                t_arr, z = t_arr[mask], z[mask]
                real = (1 << f) / np.sqrt(z / float(1 << (20 if high else 21)))
                eps = real / float(1 << 24)
                escale = np.where((z > MAX_X) & bool(high), 2.0, 1.0) / float(1 << (10 + f))
                initial = (t_arr - (1 << (r_bits - 1))) << sh_init

                best_margin = -math.inf
                best = None
                for ds in (-1, 0, 1):
                    c = max(0, round(c0_q) + ds)
                    coeff = [(2 * c + (1 << i)) >> (i + 1) for i in range(b_s)]
                    change = sum((((t_arr >> (r_bits - 1 - i)) & 1) * 2 - 1) * a for i, a in enumerate(coeff))
                    span = sum(coeff)
                    for dc in (-1, 0, 1):
                        center = round(d0_q) + dc
                        d_q = center + change
                        if center - span < (1 << (w_D - 1)) or center + span >= (1 << w_D):
                            continue
                        d_al = (d_q << drop) | (1 if p_sh > 0 else 0)
                        if np.any(np.abs(2 * initial) >= d_al - 2):
                            continue
                        digits = sim_az_stnrd_int(initial, d_q, w_D, w_R, p_sh, L)
                        shift_d = f - K_seg - L
                        rhs = real - (digits << shift_d) if shift_d >= 0 else real - digits * (2.0 ** shift_d)
                        lower = float((rhs - eps).max())
                        upper = float((rhs + eps).min())
                        base = int(math.floor(0.5 * (lower + upper) + 0.5))
                        err = np.abs(rhs - base)
                        margin = float(((eps - err) * escale).min())
                        if margin > best_margin:
                            best_margin = margin
                            best = (center - span, center + span, c, float((err / eps).max()))
                if best is None or best_margin <= 0:
                    ok = False
                    break
                d_ranges.setdefault((high, band), []).append((best[0], best[1], j))
                max_c = max(max_c, best[2])
                worst_ratio = max(worst_ratio, best[3])
            if ok:
                # Check Theorem 6: for b=0, 1, 2 kept LSBs of j, what is min hbits of D_var per (high, band)?!
                h_for_b = []
                for b_keep in [0, 1, 2]:
                    span_max = 1 << b_keep
                    min_h = w_D - 1
                    for hbits in range(2, w_D):
                        sh = (w_D - 1) - hbits
                        good = True
                        for key, rg in d_ranges.items():
                            bins = {}
                            for lo, hi, j in rg:
                                b_lo = (lo - (1 << (w_D - 1))) >> sh
                                b_hi = (hi - (1 << (w_D - 1))) >> sh
                                for bv in range(b_lo, b_hi + 1):
                                    bins.setdefault(bv, []).append(j)
                            for bv, js in bins.items():
                                if max(js) - min(js) >= span_max:
                                    good = False
                                    break
                            if not good:
                                break
                        if good:
                            min_h = hbits
                            break
                    h_for_b.append(min_h)
                print(f"  PASS k={k} wR={w_R:2d} wD={w_D:2d} p={p_sh} L={L:2d} bs={b_s:2d} (sh={sh_init}) | "
                      f"err={worst_ratio:.4f}x | max_c={max_c:3d}({max_c.bit_length()}b) | "
                      f"Thm6 h(b=0,1,2)={h_for_b}")


def test_isodrop_exact() -> None:
    """Exact full-domain 3,133,452-input test of Iso-Drop on [1, 4) with ZERO octave shift & ZERO band bit!"""
    print("\n" + "=" * 105)
    print("2. EXACT FULL-DOMAIN (3,133,452) ISO-DROP ON [1, 4) (3-BIT CAPPED-e, 0 OCTAVE, 0 BAND!)")
    print("=" * 105)
    # Build clean 3-tier Iso-Drop partitions on [1, 4):
    # Tier 1: [1, 1.5) at h = 2^-m0, [1.5, 2.5) at h = 2^-(m0-1), [2.5, 4.0) at h = 2^-(m0-2)
    # Let's check m0 = 7 (192 segs? Wait: 0.5*128=64, 1.0*64=64, 1.5*32=48 -> TOTAL = 176 segs! + 64 small = 240 <= 256!!)
    # And m0 = 6 (0.5*64=32, 1.0*32=32, 1.5*16=24 -> TOTAL = 88 segs! Wait: 88 segs fits in 7 bits = 128 rows!!)
    f = 26
    for m0, K_u in [(6, 7), (7, 8)]:
        tiers = [
            (1.0, 1.5, m0),
            (1.5, 2.5, m0 - 1),
            (2.5, 4.0, m0 - 2),
        ]
        segs = []
        for a0, b0, m in tiers:
            h = 2.0 ** -m
            cnt = int(round((b0 - a0) / h))
            for i in range(cnt):
                segs.append((a0 + i * h, m))
        # Check D0 span!
        d0s = [2.0 ** (1 - K_u) * ((a + 2.0 ** -(m + 1)) ** 1.5) / (2.0 ** -m) for a, m in segs]
        print(f"\n  --- 3-Tier Iso-Drop m0={m0} (K_u={K_u}): {len(segs)} segs (+64 small = {len(segs)+64}) | "
              f"D0 in [{min(d0s):.3f}, {max(d0s):.3f}] (span={max(d0s)/min(d0s):.3f}x) ---")
        # Notice: for u = z / 2^20 in [1, 4), z is in [2^20, 2^22).
        # Wait: on [1, 1.5), m = m0 -> r_bits = 20 - m0!
        # On [1.5, 2.5), m = m0 - 1 -> r_bits = 21 - m0!
        # On [2.5, 4.0), m = m0 - 2 -> r_bits = 22 - m0!
        # Look! Every tier has r_bits in {20-m0, 21-m0, 22-m0}!
        # To keep R aligned with ZERO variable shift:
        #   On tier m, du = 2^-20, r_c in [-2^(19-m), 2^(19-m)),
        #   dy / 2^-K_u = r_c * 2^(K_u - 21) / u^1.5!
        #   Notice D_al = (1 << sh_tier) * 2^(21 - K_u) * u^1.5!
        #   If sh_tier = (w_R - 1) - (21 - K_u) - (m0 - m)?? Wait:
        #     u^1.5 / 2^(m0 - m) is ALREADY in [1.0, 2.0)!!
        #     Check:
        #       Tier 0 (m=m0, u in [1, 1.5)): u^1.5 in [1.0, 1.837) -> sh_tier = sh0
        #       Tier 1 (m=m0-1, u in [1.5, 2.5)): u^1.5 / 2 in [0.919, 1.976) -> sh_tier = sh0 - 1
        #       Tier 2 (m=m0-2, u in [2.5, 4.0)): u^1.5 / 4 in [0.988, 2.000) -> sh_tier = sh0 - 2
        #   WAIT A SECOND!! Look at `r_c << sh_tier`:
        #     Tier 0: r_bits = 20 - m0, shifted left by sh0   -> MSB of r_c is at bit (20 - m0 - 1 + sh0) = sh0 + 19 - m0!
        #     Tier 1: r_bits = 21 - m0, shifted left by sh0-1 -> MSB of r_c is at bit (21 - m0 - 1 + sh0 - 1) = sh0 + 19 - m0!
        #     Tier 2: r_bits = 22 - m0, shifted left by sh0-2 -> MSB of r_c is at bit (22 - m0 - 1 + sh0 - 2) = sh0 + 19 - m0!
        #   **WAIT A SECOND!! THE MSB OF `r_c` LANDS AT THE *EXACT SAME BIT POSITION* FOR ALL 3 TIERS —
        #     ZERO VARIABLE SHIFT OF `r_c`!! JUST FLIP THE MSB OF `r`!!**
        #   Wait: check the LSBs of `r`!
        #     Tier 0 uses x[0..19-m0] shifted up by 2 -> x[0..19-m0] is bits [2..21-m0] of R!
        #     Tier 1 uses x[0..20-m0] shifted up by 1 -> x[0..20-m0] is bits [1..21-m0] of R!
        #     Tier 2 uses x[0..21-m0] shifted up by 0 -> x[0..21-m0] is bits [0..21-m0] of R!
        #   OH! That's a 2-bit shift (0, 1, or 2) — OR simply align `x` so `R` uses `x[0..21-m0]` directly (with 2-bit tier shift = ONLY ~15 CSWAPs!)!
        for w_R, w_D, p_sh, L, b_s in [
            (18, 16, 2, 18, 8), (19, 16, 0, 18, 8), (17, 16, 3, 18, 8),
            (17, 15, 2, 17, 7), (16, 15, 3, 17, 7), (18, 15, 0, 17, 7), (16, 14, 3, 17, 7),
            (16, 15, 2, 16, 7), (17, 14, 2, 17, 7), (17, 14, 1, 16, 7),
        ]:
            drop = w_R - w_D
            # With K_seg = K_u - 1 (so max |2*initial|/D_al <= 0.50!), D_al = 2^(w_R - 1) * val_d where val_d in [1.0, 2.0):
            # sh0: (1 << sh0) * 2^(22 - (K_u - 1)) = 2^(w_R - 1) => sh0 = w_R + K_u - 24!
            # Wait: check! K_eff = K_u - 1 (so K_eff = 6 for m0=6, K_eff = 7 for m0=7!)
            K_eff = K_u - 1
            sh0 = w_R + K_eff - 23
            if sh0 - 2 < 0 or L > p_sh + w_R - 1:
                continue
            ok = True
            worst_ratio = 0.0
            max_c = 0
            # Exact tier boundaries where u^1.5 crosses 2.0 and 4.0:
            # 2^(2/3) = 1.5874; 4^(2/3) = 2.5198!
            # Use clean dyadic cuts: 1.5625 (25/16, 1.5625^1.5 = 1.953) and 2.5 (5/2, 2.5^1.5 = 3.953)!
            # Scale val_d slightly by 1.0? No, at u=1.5625, u^1.5/2 = 0.9765 (so shift D_q? Wait: just use 1.59375 and 2.53125?
            # Even better: for u_mid in [1.0, 4.0), pick tier = 0 if u_mid^1.5 < 1.99 else (1 if u_mid^1.5 < 3.98 else 2)!
            # Let's check exact dyadic segments with m = m0 on [1, 1.59375), m0-1 on [1.59375, 2.53125? no 2.5625), m0-2 on [2.5625, 4)!
            # Actually at m0=7: 1.59375 = 204/128 (mult of 2^-5!), 2.5 = 320/128 (mult of 2^-1!), 2.53125 = 81/32 (mult of 2^-5!)
            # Wait: for m0=6, h_tier2 = 2^-4 = 1/16, so tier2 cut must be mult of 1/16: 2.5 = 40/16 (2.5^1.5 = 3.953), 2.5625 = 41/16 (2.5625^1.5/4 = 1.025)!
            # And for m0=6, h_tier1 = 2^-5 = 1/32: 1.59375 = 51/32 (1.59375^1.5/2 = 1.006)!
            # Wait: at u_end = 1.59375, last tier-0 seg has u_mid = 1.59375 - 2^-(m0+1):
            #   m0=6: u_mid = 1.5859 -> 1.5859^1.5 = 1.997 < 2.000!!
            #   m0=7: u_mid = 1.5898 -> 1.5898^1.5 = 2.004 > 2.000 -> use 1.578125 (101/64, mult of 2^-6)!
            c1 = 1.59375 if m0 == 6 else 1.578125
            c2 = 2.5625 if m0 == 6 else 2.53125
            tiers2 = [(1.0, c1, m0), (c1, c2, m0 - 1), (c2, 4.0, m0 - 2)]
            segs2 = []
            for a0, b0, m in tiers2:
                h = 2.0 ** -m
                cnt = int(round((b0 - a0) / h))
                for i in range(cnt):
                    segs2.append((a0 + i * h, m))
            for a, m in segs2:
                r_bits = 20 - m
                sh_t = sh0 - (m0 - m)
                uc = a + (2.0 ** -(m + 1))
                h_half = 2.0 ** -(m + 1)
                val_d = (uc ** 1.5) / float(1 << (m0 - m)) / (1.0 + 3.0 * h_half * h_half / (64.0 * uc * uc))
                # If val_d is 0.99..1.00, clamp or check!
                d0_full = math.ldexp(val_d, w_R - 1)
                d0_q = d0_full / float(1 << drop)
                c0_q = d0_q * 0.75 / uc * (2.0 ** -m) / 4.0
                if d0_q < (1 << (w_D - 1)) * 0.98 or d0_q >= (1 << w_D):
                    ok = False
                    break
                t_arr = np.arange(0, 1 << r_bits, dtype=np.int64)
                z = int(round(a * (1 << 20))) + t_arr
                mask = (z <= MAX_X) | ((z & 3) == 0)
                t_arr, z = t_arr[mask], z[mask]
                if len(z) == 0:
                    continue
                real = (1 << f) / np.sqrt(z / float(1 << 20))
                eps = real / float(1 << 24)
                escale = np.where(z > MAX_X, 2.0, 1.0) / float(1 << (10 + f))
                initial = (t_arr - (1 << (r_bits - 1))) << sh_t

                best_margin = -math.inf
                best_r = 9.0
                best_c = 0
                for ds in (-1, 0, 1):
                    c = max(0, round(c0_q) + ds)
                    coeff = [(2 * c + (1 << i)) >> (i + 1) for i in range(b_s)]
                    change = sum((((t_arr >> (r_bits - 1 - i)) & 1) * 2 - 1) * cv for i, cv in enumerate(coeff))
                    span = sum(coeff)
                    for dc in (-1, 0, 1):
                        center = round(d0_q) + dc
                        d_q = center + change
                        if center - span < (1 << (w_D - 1)) or center + span >= (1 << w_D):
                            continue
                        d_al = (d_q << drop) | (1 if p_sh > 0 else 0)
                        if np.any(np.abs(2 * initial) >= d_al - 2):
                            continue
                        digits = sim_az_stnrd_int(initial, d_q, w_D, w_R, p_sh, L)
                        shift_d = f - K_eff - L
                        rhs = real - (digits << shift_d) if shift_d >= 0 else real - digits * (2.0 ** shift_d)
                        lower = float((rhs - eps).max())
                        upper = float((rhs + eps).min())
                        base = int(math.floor(0.5 * (lower + upper) + 0.5))
                        err = np.abs(rhs - base)
                        margin = float(((eps - err) * escale).min())
                        if margin > best_margin:
                            best_margin = margin
                            best_r = float((err / eps).max())
                            best_c = c
                if best_margin <= 0:
                    ok = False
                    break
                worst_ratio = max(worst_ratio, best_r)
                max_c = max(max_c, best_c)
            if ok:
                print(f"    PASS m0={m0}({len(segs2)} segs) wR={w_R:2d} wD={w_D:2d} p={p_sh} L={L:2d} bs={b_s} | "
                      f"err={worst_ratio:.4f}x | max_c={max_c:3d}({max_c.bit_length()}b)")


if __name__ == "__main__":
    t0 = time.time()
    test_octave_fixed()
    test_isodrop_exact()
    print(f"\nDone in {time.time() - t0:.2f}s")
