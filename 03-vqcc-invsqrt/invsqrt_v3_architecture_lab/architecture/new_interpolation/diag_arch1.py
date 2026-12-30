"""Fast bit-exact diagnostic of Arch 1 (Eta-Cascade) and exact cost breakdown."""
import math
import sys
import numpy as np

sys.path.insert(0, r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f\architecture\chair\fusion36\vendor")
import invsqrt_fc_narrow as NW

MAX_X = 3133452
TOL_REL = 2.0 ** -24
TOL_MAX_X = TOL_REL / math.sqrt(MAX_X)


def rot_cost(n_rot: int, min_margin_turns: float, direct_t: int = 1) -> float:
    if min_margin_turns <= 0:
        return float("inf")
    eps = math.pi * min_margin_turns / n_rot
    return (direct_t + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def exact_adder_cost(width: int, C_clean: int, const_lsb: bool = False) -> tuple[float, float]:
    if width <= 1:
        return 0.0, 0.0
    if width == 2:
        return (0.0, 0.0) if const_lsb else (1.0, 1.0)
    free_pref = 1 if const_lsb else 0
    fwd = float(width - 1 - free_pref)
    L = max(0, width - 2 - free_pref)
    if L == 0:
        return fwd, fwd
    mv, cst = NW.plan(L, C_clean)
    if mv is not None:
        return fwd, float(cst)
    n_pos = width - 1 - free_pref
    n_clean = min(n_pos, max(0, C_clean - 1))
    return fwd, float(n_clean * 1.0 + (n_pos - n_clean) * 2.0)


def exact_nr_div(num: np.ndarray, d: np.ndarray, n_rows: int, init_shift: int,
                 taper_start: int | None = None, round_mode: str = "mux") -> tuple[np.ndarray, np.ndarray]:
    """Exact non-restoring division of `num` by odd `d` for `n_rows` steps.
    Step j (1..n_rows) shifts d by (init_shift - (j-1)) relative to `num`.
    For step j >= taper_start, truncates divisor below position keep_lo = init_shift - (taper_start - 2).
    """
    # Scale everything by 2^frac so lowest shift is >= 0
    frac = max(0, n_rows - 1 - init_shift)
    rem = num.astype(np.int64) << frac
    # keep_lo in shifted coordinates: last full step is taper_start - 1, at shift = frac + init_shift - (taper_start - 2)
    keep_lo = 0 if taper_start is None else max(0, frac + init_shift - (taper_start - 2))
    q_acc = np.zeros_like(rem)
    for j in range(1, n_rows + 1):
        s = (rem < 0).astype(np.int64)
        sgn = 1 - 2 * s  # +1 if rem>=0 (sub), -1 if rem<0 (add)
        sh = frac + init_shift - (j - 1)
        if sh >= keep_lo:
            term = d << sh
        else:
            drop = keep_lo - sh
            # Notice: exact rounded integer for d / 2^drop is (d >> drop) + bit(drop-1)
            # In DIV2 of fusion36 (sign-dependent rounding for ones-complement framing):
            #   when s==1 (adding d), uses bit(drop-1); when s==0 (subtracting d), uses bit(drop-2) or 1-bit!
            if round_mode == "nearest":
                rbit = (d >> (drop - 1)) & 1
            elif round_mode == "div2":
                # Same rule as imodel.div2: c_in = d[drop-1] if s==1 else d[drop-2] (if drop>=2 else s)
                if drop == 1:
                    rbit = s
                else:
                    rbit = np.where(s == 1, (d >> (drop - 1)) & 1, (d >> (drop - 2)) & 1)
            else:
                rbit = (d >> (drop - 1)) & 1
            term = ((d >> drop) + rbit) << keep_lo
        rem = rem - sgn * term
        q_acc = (q_acc << 1) + (1 - s)
    q_signed = 2 * q_acc - ((1 << n_rows) - 1)
    return q_signed, rem


def run():
    rng = np.random.default_rng(777)
    n = np.unique(np.concatenate([
        np.arange(1 << 20, (1 << 20) + 10000, dtype=np.int64),
        np.arange((1 << 22) - 10000, 1 << 22, dtype=np.int64),
        rng.integers(1 << 20, 1 << 22, size=80000, dtype=np.int64),
    ]))
    inv_sqrt_n = 1.0 / np.sqrt(n.astype(np.float64))

    for m in [6, 7, 8]:
        shift_c = 9 - m
        q = (np.floor(np.sqrt(n.astype(np.float64))).astype(np.int64)) >> (10 - m)
        d = 2 * q + 1
        c = d << shift_c
        delta = n - c * c
        # Check exact max |delta / d|
        max_Ad = float(np.max(np.abs(delta / d)))
        # ALSO test shifted boundary q' so |delta/d| < 2^(11-m) strictly!
        # Wait: exact boundary between q and q+1 is where n = c^2 + 2^(12-m)*d = (c + 2^(9-m)*2)^2 - 16*...
        # Let's check with exact standard q first (init_sh_A = 5 for m=7 -> Wait: 32.0579/64!)
        # Wait: if we bump q -> q+1 whenever delta >= (1 << (12 - m)) * d (i.e. only for 16 ints per q!),
        # check max|delta'/d|!
        lim_A = 1 << (12 - m)  # 32 for m=7, 128 for m=6? Wait: at m=7, 32*d; at m=6, 128*d; at m=8, 8*d!
        # Wait: c = d * 2^(9-m), half-step = 2^(9-m), so 2*c*half_step = 2 * d * 2^(18-2m) = d * 2^(19-2m)!
        # For m=7: 19 - 14 = 5 -> 32*d!
        # For m=6: 19 - 12 = 7 -> 128*d!
        # For m=8: 19 - 16 = 3 -> 8*d!
        lim_A = 1 << (19 - 2 * m)
        bump = (delta >= lim_A * d) & (q < (1 << (m + 1)) - 1)
        q_tight = q + bump.astype(np.int64)
        d_tight = 2 * q_tight + 1
        c_tight = d_tight << shift_c
        delta_tight = n - c_tight * c_tight
        print(f"\n=== m={m} (w_d={m+2}) ===")
        print(f"  std q:   max|delta/d|={max_Ad:.5f} (lim={lim_A}, exceed count={int(np.sum(np.abs(delta) >= lim_A*d))})")
        print(f"  tight q: max|delta/d|={float(np.max(np.abs(delta_tight/d_tight))):.5f}")

        # Test both init_sh_A = 19 - 2*m - 1 (with tight q, NO extra bit!) AND standard q
        init_sh_A = (19 - 2 * m) - 1  # 4 for m=7 (range [-32, +32]!), 6 for m=6, 2 for m=8!
        for n_rows_A, n_rows_B in [(16, 16), (17, 17), (18, 18), (19, 19)]:
            for ext_A in [2, 3, 4]:
                # Keep delta bits down to -ext_A (so taper_start = init_sh_A + ext_A + 2)
                taper_A = init_sh_A + ext_A + 2
                qA_s, remA = exact_nr_div(delta_tight, d_tight, n_rows_A, init_sh_A, taper_start=taper_A, round_mode="nearest")
                scale_A = 2.0 ** (n_rows_A - 1 - init_sh_A)
                err_A_val = np.max(np.abs(qA_s / scale_A - delta_tight / d_tight))
                # Max |qA_s / d_tight|:
                # |delta_tight / d_tight| < 2^(init_sh_A + 1), d_tight >= 2^(m+1)
                # So |qA_s / d_tight| < 2^(init_sh_A + 1) * 2^(n_rows_A - 1 - init_sh_A) / 2^(m+1) = 2^(n_rows_A - m - 1)
                # Therefore init_sh_B = n_rows_A - m - 2 (step 1 = 2^(n_rows_A - m - 2)*d, covers [-2^(n_rows_A - m - 1), +2^(n_rows_A - m - 1)])!
                max_B = float(np.max(np.abs(qA_s / d_tight)))
                init_sh_B = n_rows_A - m - 2
                assert max_B < (1 << (init_sh_B + 1)), f"overflow B: {max_B} vs {1<<(init_sh_B+1)}"
                # For DIV_B, keep 1 extra wire below bit 0 of qA_s -> taper_B = init_sh_B + 3
                for ext_B in [0, 1, 2]:
                    taper_B = init_sh_B + ext_B + 2
                    qB_s, remB = exact_nr_div(qA_s, d_tight, n_rows_B, init_sh_B, taper_start=taper_B, round_mode="nearest")
                    scale_B = 2.0 ** (n_rows_B - 1 - init_sh_B)
                    eta_hat = (qB_s / (scale_A * scale_B)) / (2.0 ** (2 * shift_c))
                    eta_true = delta_tight / (c_tight.astype(np.float64) ** 2)
                    err_eta = float(np.max(np.abs(eta_hat - eta_true)))

                    if m <= 7:
                        poly = 1.0 - 0.5 * eta_hat + 0.375 * (eta_hat ** 2) - 0.3125 * (eta_hat ** 3)
                    else:
                        poly = 1.0 - 0.5 * eta_hat + 0.375 * (eta_hat ** 2)
                    rel_err = float(np.max(np.abs(poly / c_tight - inv_sqrt_n) / inv_sqrt_n))

                    # Exact Toffoli count of DIV_A + DIV_B at Q=36
                    w_d = m + 2
                    def div_cost(nr, ish, tst, Cc):
                        ft, rt = 0.0, 0.0
                        klo = ish - (tst - 2)
                        for j in range(1, nr + 1):
                            sh = ish - (j - 1)
                            if sh >= klo:
                                f, r = exact_adder_cost(w_d + 1, Cc, const_lsb=True)
                            else:
                                drop = klo - sh
                                w_cur = max(2, w_d + 1 - drop)
                                f, r = exact_adder_cost(w_cur, Cc, const_lsb=False)
                            ft += f; rt += r
                        return ft, rt

                    C_A = 36 - (26 + ext_A)
                    C_B = 36 - (m + n_rows_A + ext_B + 3)
                    fA, rA = div_cost(n_rows_A, init_sh_A, taper_A, C_A)
                    fB, rB = div_cost(n_rows_B, init_sh_B, taper_B, C_B)
                    if ext_B == 1 or rel_err < 0.25 * TOL_REL:
                        print(f"  R=({n_rows_A},{n_rows_B}) ext=({ext_A},{ext_B}) C=({C_A},{C_B}): "
                              f"err_eta={err_eta:.2e} rel={rel_err/TOL_REL:.4f}*tol | "
                              f"DA={fA:.0f}+{rA:.0f}={fA+rA:.0f} DB={fB:.0f}+{rB:.0f}={fB+rB:.0f} "
                              f"SUM={fA+rA+fB+rB:.0f}")


if __name__ == "__main__":
    run()
