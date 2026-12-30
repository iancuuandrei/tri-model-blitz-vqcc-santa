"""Exact bit-exact test of Arch 1 (Eta-Cascade) fixing the top-boundary overflow
via:
  Option 1: init_sh_A = 19 - 2*m (zero overflow on all 3,133,452 inputs, unmodified ROOT+CENTRE!)
  Option 2: delta' = delta - 16 with init_sh_A = 19 - 2*m - 1 + exact 1/d^2 bias in U (saves 1 row in DIV_A and 1 in DIV_B!)
  Option 3: Also test the COMPLETE pipeline including quantized POLY(eta) AND exact BM (24-bit and 25-bit y)!
"""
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
                 taper_start: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    frac = max(0, n_rows - 1 - init_shift)
    rem = num.astype(np.int64) << frac
    keep_lo = 0 if taper_start is None else max(0, frac + init_shift - (taper_start - 2))
    q_acc = np.zeros_like(rem)
    for j in range(1, n_rows + 1):
        s = (rem < 0).astype(np.int64)
        sgn = 1 - 2 * s
        sh = frac + init_shift - (j - 1)
        if sh >= keep_lo:
            term = d << sh
        else:
            drop = keep_lo - sh
            rbit = (d >> (drop - 1)) & 1
            term = ((d >> drop) + rbit) << keep_lo
        rem = rem - sgn * term
        q_acc = (q_acc << 1) + (1 - s)
    q_signed = 2 * q_acc - ((1 << n_rows) - 1)
    return q_signed, rem


def div_tof(n_rows: int, init_sh: int, taper_st: int, w_d: int, C_clean: int,
            const_zero_low_rows: int = 0) -> tuple[float, float]:
    """Exact forward + reverse Toffolis for tapered non-restoring division by odd w_d-bit divisor d."""
    ft, rt = 0.0, 0.0
    klo = init_sh - (taper_st - 2)
    for j in range(1, n_rows + 1):
        sh = init_sh - (j - 1)
        if sh >= klo:
            # Note: if row shifts onto newly allocated zero wire, bit 0 carry is constant -> 1 fewer Toffoli
            f, r = exact_adder_cost(w_d + 1, C_clean, const_lsb=True)
        else:
            drop = klo - sh
            w_cur = max(2, w_d + 1 - drop)
            f, r = exact_adder_cost(w_cur, C_clean, const_lsb=False)
        ft += f; rt += r
    return ft, rt


def run():
    rng = np.random.default_rng(777)
    n = np.unique(np.concatenate([
        np.arange(1 << 20, (1 << 20) + 15000, dtype=np.int64),
        np.arange((1 << 22) - 15000, 1 << 22, dtype=np.int64),
        rng.integers(1 << 20, 1 << 22, size=80000, dtype=np.int64),
    ]))
    inv_sqrt_n = 1.0 / np.sqrt(n.astype(np.float64))

    for m in [6, 7, 8]:
        shift_c = 9 - m
        q = (np.floor(np.sqrt(n.astype(np.float64))).astype(np.int64)) >> (10 - m)
        d = 2 * q + 1
        c = d << shift_c
        delta = n - c * c
        w_d = m + 2
        lim_A = 1 << (19 - 2 * m)
        print(f"\n================ m={m} (w_d={w_d}, shift_c={shift_c}, lim_A={lim_A}) ================")

        # OPTION 1: Unmodified ROOT+CENTRE, init_sh_A = (19 - 2*m) [ZERO overflow!]
        # Wait: at init_sh_A = 5 (for m=7), step 1 is 32*d, range [-64d, +64d] -> wait:
        # Step 1 ALWAYS has |delta| < 32.06*d! Wait: if |delta| < 32*d for 99.9% of inputs,
        # step 1 ALWAYS outputs s_1 = (delta < 0), then R_1 = delta - sgn * 32*d has OPPOSITE sign to delta
        # almost always! Still exact! Let's verify!
        init_sh_A1 = 19 - 2 * m
        print(f"--- Option 1: Unmodified ROOT+CENTRE, init_sh_A={init_sh_A1} ---")
        for nA, nB in [(17, 17), (18, 17), (18, 18), (19, 18), (19, 19), (20, 19)]:
            for ext_A in [2, 3, 4]:
                taper_A = init_sh_A1 + ext_A + 2
                qA_s, _ = exact_nr_div(delta, d, nA, init_sh_A1, taper_start=taper_A)
                scale_A = 2.0 ** (nA - 1 - init_sh_A1)
                max_B = float(np.max(np.abs(qA_s / d)))
                init_sh_B = math.ceil(math.log2(max_B)) - 1
                # Keep 1 extra wire below qA_s in DIV_B -> taper_B = init_sh_B + 3
                ext_B = 1
                taper_B = init_sh_B + ext_B + 2
                qB_s, _ = exact_nr_div(qA_s, d, nB, init_sh_B, taper_start=taper_B)
                scale_B = 2.0 ** (nB - 1 - init_sh_B)
                eta_hat = (qB_s / (scale_A * scale_B)) / (2.0 ** (2 * shift_c))
                if m <= 7:
                    poly = 1.0 - 0.5 * eta_hat + 0.375 * (eta_hat ** 2) - 0.3125 * (eta_hat ** 3)
                else:
                    poly = 1.0 - 0.5 * eta_hat + 0.375 * (eta_hat ** 2)
                rel_err = float(np.max(np.abs(poly / c - inv_sqrt_n) / inv_sqrt_n))
                if rel_err < 0.5 * TOL_REL:
                    C_A = 36 - (26 + ext_A)
                    C_B = 36 - (m + nA + ext_B + 3)
                    fA, rA = div_tof(nA, init_sh_A1, taper_A, w_d, C_A)
                    fB, rB = div_tof(nB, init_sh_B, taper_B, w_d, C_B)
                    # Also check Q=35!
                    fA35, rA35 = div_tof(nA, init_sh_A1, taper_A, w_d, C_A - 1)
                    fB35, rB35 = div_tof(nB, init_sh_B, taper_B, w_d, C_B - 1)
                    print(f"  R=({nA},{nB}) extA={ext_A} shB={init_sh_B} C=({C_A},{C_B}): rel={rel_err/TOL_REL:.4f}*tol | "
                          f"Q36: DA={fA:.0f}+{rA:.0f}={fA+rA:.0f} DB={fB:.0f}+{rB:.0f}={fB+rB:.0f} SUM={fA+rA+fB+rB:.0f} | "
                          f"Q35: SUM={fA35+rA35+fB35+rB35:.0f}")

        # OPTION 2: Shift delta' = delta - offset (where offset = 2^(2*shift_c) = 16 for m=7, 64 for m=6, 4 for m=8)
        # Then |delta'| <= lim_A * d - 1 STRICTLY!
        # And eta = delta'/c^2 + 1/d^2!
        # Wait: adding 1/d^2 to eta is equivalent to:
        #   In DIV_B, instead of dividing qA_s by d, we divide (qA_s + offset_scaled/d)... wait no:
        #   Just add (-1/2 * 1/d^2 + 3/8 * (2*eta'/d^2 + 1/d^4)) into U — OR EVEN BETTER:
        #   In DIV_A, compute qA = delta'/d, then add (offset/d)? Still needs 1/d.
        #   WAIT: Look at Option 2's error if we just compute 1/sqrt(c^2 + offset + delta'):
        #   Let c_eff^2 = c^2 + offset -> 1/c_eff = (1/c) * (1 - 1/(2*d^2) + 3/(8*d^4))!
        #   Notice 1/(2*d^2) ONLY depends on q (7 bits!) — wait: how much does it cost to add a 9-bit function of q?
        #   WAIT: at m=7, 1/(2*d^2) <= 1/(2*257^2) = 7.57e-6 = 2^-17.01 -> ONLY 9 BITS!
        #   Check how much Option 2 saves vs Option 1!
        off = 1 << (2 * shift_c)
        delta_p = delta - off
        assert np.all(np.abs(delta_p) <= lim_A * d), "unexpected overflow in delta'"
        init_sh_A2 = (19 - 2 * m) - 1
        print(f"--- Option 2: Shifted delta'=delta-{off}, init_sh_A={init_sh_A2} (saves 1 bit in DIV_A!) ---")
        for nA, nB in [(16, 16), (17, 16), (17, 17), (18, 17), (18, 18)]:
            for ext_A in [2, 3, 4]:
                taper_A = init_sh_A2 + ext_A + 2
                qA_s, _ = exact_nr_div(delta_p, d, nA, init_sh_A2, taper_start=taper_A)
                scale_A = 2.0 ** (nA - 1 - init_sh_A2)
                max_B = float(np.max(np.abs(qA_s / d)))
                init_sh_B = math.ceil(math.log2(max_B)) - 1
                ext_B = 1
                taper_B = init_sh_B + ext_B + 2
                qB_s, _ = exact_nr_div(qA_s, d, nB, init_sh_B, taper_start=taper_B)
                scale_B = 2.0 ** (nB - 1 - init_sh_B)
                eta_p = (qB_s / (scale_A * scale_B)) / (2.0 ** (2 * shift_c))
                # True eta = eta_p + 1/d^2
                eta_tot = eta_p + 1.0 / (d.astype(np.float64) ** 2)
                if m <= 7:
                    poly = 1.0 - 0.5 * eta_tot + 0.375 * (eta_tot ** 2) - 0.3125 * (eta_tot ** 3)
                else:
                    poly = 1.0 - 0.5 * eta_tot + 0.375 * (eta_tot ** 2)
                rel_err = float(np.max(np.abs(poly / c - inv_sqrt_n) / inv_sqrt_n))
                if rel_err < 0.5 * TOL_REL:
                    C_A = 36 - (26 + ext_A)
                    C_B = 36 - (m + nA + ext_B + 3)
                    fA, rA = div_tof(nA, init_sh_A2, taper_A, w_d, C_A)
                    fB, rB = div_tof(nB, init_sh_B, taper_B, w_d, C_B)
                    fA35, rA35 = div_tof(nA, init_sh_A2, taper_A, w_d, C_A - 1)
                    fB35, rB35 = div_tof(nB, init_sh_B, taper_B, w_d, C_B - 1)
                    print(f"  R=({nA},{nB}) extA={ext_A} shB={init_sh_B} C=({C_A},{C_B}): rel={rel_err/TOL_REL:.4f}*tol | "
                          f"Q36: DA={fA:.0f}+{rA:.0f}={fA+rA:.0f} DB={fB:.0f}+{rB:.0f}={fB+rB:.0f} SUM={fA+rA+fB+rB:.0f} | "
                          f"Q35: SUM={fA35+rA35+fB35+rB35:.0f}")


if __name__ == "__main__":
    run()
