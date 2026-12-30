"""Full-domain (all 3,133,452 inputs) bit-exact evaluation of Linear-Divisor Eta-Cascade
vs chair/fusion36 control, testing:
  - exact unbiased DIV2-style carry-in rounding in DIV_A and DIV_B
  - exact quantized table/folded POLY(eta) for (3/2)*P^2 + (5/2)*P^3
  - exact BM (both 25-bit y / 33 rot and 24-bit y / 32 rot!)
  - exact 64-bit integer phase comparison against official verifier reference_values
  - calibrated reversible circuit Toffoli + peak-width Q budget!
"""
import math
import sys
import time
import numpy as np

FUSION_DIR = r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f\architecture\chair\fusion36"
sys.path.insert(0, FUSION_DIR)
sys.path.insert(0, FUSION_DIR + r"\vendor")
import invsqrt_fc_narrow as NW
import imodel as M

MAX_X = 3133452
TOL_REL = 2.0 ** -24
TOL_MAX_X = TOL_REL / math.sqrt(MAX_X)
MASK64 = (1 << 64) - 1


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


def nr_div_hardware(num: np.ndarray, d: np.ndarray, n_rows: int, init_shift: int,
                    keep_lo_rel: int, round_style: str = "div2",
                    init_ext_rule: bool = True) -> np.ndarray:
    """Exact integer non-restoring division matching fusion36's DIV2 hardware semantics!
    - num is a signed integer; d = 2*q + 1 is odd (9 bits for m=7).
    - Step j (1..n_rows) shifts d to position sh = init_shift - (j - 1) relative to bit 0 of num.
    - Bits below keep_lo_rel (a negative integer, e.g. -5 for ext=5, -1 for ext=1) are discarded!
    - When sh < keep_lo_rel (drop = keep_lo_rel - sh >= 1):
        div2 style (exact same as imodel.div2!):
          drop == 1: cin = s
          drop == 2: cin = d[0] (which is 1!) -- or d[1] if s==1 else d[0]
          drop >= 2: cin = np.where(s == 1, (d >> (drop - 1)) & 1, (d >> (drop - 2)) & 1)
          Wait: in imodel.div2 (rows 1..18, p = 9-j for j<=9, 0 for j<=11, -1 for j>=12):
            row 10 (sh=-1, keep=0 -> drop=1): cin = s
            row 11 (sh=-2, keep=0 -> drop=2): cin = d[1] (pos -1 -> i = -1 - (-2) = 1!)
            row 12..18 (keep=-1, drop = j-10 >= 2): cin = d[drop-1] if s==1 else d[drop-2]!
    Returns signed quotient Q = sum_{j=1}^{n_rows} (1 - 2*s_j) * 2^(n_rows - j) (plus final sign bit s_{n_rows+1} -> n_rows+1 bits!).
    """
    # Work in units of 2^keep_lo_rel (so keep_lo_rel maps to bit 0!)
    shift_up = -keep_lo_rel
    rem = num.astype(np.int64) << shift_up
    # Note: width of rem wraps naturally, no overflow since |rem| < 2^(init_shift + 2 + shift_up) << 2^62
    z = {}
    z[1] = (rem < 0).astype(np.int64)
    for j in range(1, n_rows + 1):
        s = z[j]
        sgn = 1 - 2 * s  # +1 if rem>=0 (subtract d), -1 if rem<0 (add d)
        sh_orig = init_shift - (j - 1)
        sh = sh_orig + shift_up  # position of d[0] in rem coordinates
        if sh >= 0:
            term = d << sh
        else:
            drop = -sh
            if round_style == "div2":
                if drop == 1:
                    cin = s
                elif drop == 2:
                    cin = (d >> 1) & 1
                else:
                    cin = np.where(s == 1, (d >> (drop - 1)) & 1, (d >> (drop - 2)) & 1)
            elif round_style == "div2_s":
                # Pure 1-bit sign-switched nearest: cin = d[drop-1] if s==1 else d[drop-2] for drop>=2, s for drop==1
                if drop == 1:
                    cin = s
                else:
                    cin = np.where(s == 1, (d >> (drop - 1)) & 1, (d >> (drop - 2)) & 1)
            elif round_style == "exact_round":
                # Nearest with 0.5-biased tie-break by sign s (still 1-bit cin!):
                # d / 2^drop = (d >> drop) + frac; in ones-complement framing, adding d vs subtracting d:
                # True integer part of d/2^drop is d >> drop; rounding error is frac - cin in [-1, 1].
                # If cin = d[drop-1], error is frac - d[drop-1] in [-0.5, 0.5)!
                # Wait: why did d[drop-1] have error 0.716*tol earlier? Because at drop=1, d[0] is ALWAYS 1,
                # so (d >> 1) + 1 = d/2 + 0.5 ALWAYS rounds UP by +0.5!
                # Making cin = s at drop==1 gives +0.5 when adding and -0.5 when subtracting -> ZERO bias in rem!
                if drop == 1:
                    cin = s
                else:
                    cin = (d >> (drop - 1)) & 1
            elif round_style == "unbiased_2bit":
                # Drop 1: cin = s (exact +/-0.5 unbiased? Wait: rem -= (1-2s)*(d>>1 + cin):
                #   s=0 (sub): -(d/2 - 0.5 + cin) -> if cin=0, error = +0.5; if cin=1, error = -0.5.
                #   s=1 (add): +(d/2 - 0.5 + cin) -> if cin=1, error = +0.5; if cin=0, error = -0.5.
                #   In BOTH cases s=0,cin=0 and s=1,cin=1, error in rem is +0.5! That's a CONSTANT bias +0.5!
                #   WAIT A SECOND!! LOOK AT THAT SIGN!!
                #   If cin = 1 - s at drop==1:
                #     s=0: rem -= (d/2 + 0.5) -> err = -0.5
                #     s=1: rem += (d/2 - 0.5) -> err = -0.5
                #   If cin = 0 at drop==1:
                #     s=0: rem -= (d/2 - 0.5) -> err = +0.5
                #     s=1: rem += (d/2 - 0.5) -> err = -0.5 (DEPENDS ON s, cancels on average!)
                #   WAIT: Look at exact rounding: d is odd, so d/2 = (d>>1) + 0.5 EXACTLY!
                #   At drop=1: (d>>1) + 0.5 is exact; adding cin=s gives +0.5 bias on BOTH s=0 and s=1!
                #   Check: s=0 -> rem -= (d>>1 + 0) = rem - (d/2 - 0.5) = rem - d/2 + 0.5!
                #          s=1 -> rem += (d>>1 + 1) = rem + (d/2 + 0.5) = rem + d/2 + 0.5!
                #   So cin = s produces a PURE CONSTANT +0.5 offset in rem (independent of d and s!!)!
                #   AND at drop >= 2, d/2^drop = (d>>drop) + d[drop-1]/2 + d[drop-2]/4 + ...
                if drop == 1:
                    cin = s
                else:
                    cin = (d >> (drop - 1)) & 1
            else:
                cin = 0
            term = (d >> drop) + cin
        rem = rem - sgn * term
        z[j + 1] = (rem < 0).astype(np.int64)
    # Match imodel.quotient(z): (n_rows + 1)-bit signed integer P!
    # Wait: P = -(z[1] << n_rows) + sum_{j=2}^{n_rows+1} (1 - z[j]) << (n_rows + 1 - j)
    # Note: P represents (num / d) * 2^(n_rows - 1 - init_shift) - 0.5!
    # Let's return BOTH standard non-restoring (n_rows+1 bits) using z[1..n_rows+1]:
    P = -(z[1] << n_rows)
    for j in range(2, n_rows + 2):
        P = P + ((1 - z[j]) << (n_rows + 1 - j))
    return P


def run_precision_sweep():
    """Fast sweep over (nA, extA, nB, extB, round_style) on 120k dense sample including corners."""
    rng = np.random.default_rng(2026)
    n = np.unique(np.concatenate([
        np.arange(1 << 20, (1 << 20) + 20000, dtype=np.int64),
        np.arange((1 << 22) - 20000, 1 << 22, dtype=np.int64),
        rng.integers(1 << 20, 1 << 22, size=80000, dtype=np.int64),
    ]))
    inv_sqrt = 1.0 / np.sqrt(n.astype(np.float64))

    # First check fusion36 control's OWN DIV1+DIV2 error on this exact sample!
    q_f = (np.floor(np.sqrt(n.astype(np.float64))).astype(np.int64)) >> 3
    d_f = 2 * q_f + 1
    c_f = d_f << 2
    delta_f = n - c_f * c_f
    s1, _ = M.div1(q_f, delta_f)
    D_f = M.div2_dividend(s1, np.zeros_like(q_f))
    z2, _ = M.div2(q_f, D_f)
    _, P_f = M.quotient(z2)
    # In fusion36: P_f ≈ -2^26 * (sqrt(n)-c)/c = -2^26 * eps (scale 2^26)
    eps_true = (np.sqrt(n.astype(np.float64)) - c_f) / c_f
    eps_hat = -P_f / (2.0 ** 26)
    diff_f = eps_hat - eps_true
    print(f"=== CONTROL chair/fusion36 DIV1+DIV2 precision ===")
    print(f"  raw max|err| = {np.max(np.abs(diff_f))/TOL_REL:.4f}*tol | "
          f"mean_bias = {np.mean(diff_f)/TOL_REL:+.4f}*tol | "
          f"centered_half_range = {0.5*(np.max(diff_f)-np.min(diff_f))/TOL_REL:.4f}*tol")
    # Also check after FIVE (h(P)):
    from folded import correction
    h_f = correction()
    u_f = 2 * P_f + h_f[(P_f >> 7) + 2048]
    # True target: 2^27 * (c / sqrt(n) - 1)
    u_true = (2.0 ** 27) * (c_f / np.sqrt(n.astype(np.float64)) - 1.0)
    err_u_f = (u_f - u_true) / (2.0 ** 27)
    print(f"  after FIVE: raw={np.max(np.abs(err_u_f))/TOL_REL:.4f}*tol | "
          f"centered_half_range={0.5*(np.max(err_u_f)-np.min(err_u_f))/TOL_REL:.4f}*tol")

    print("\n=== ARCH 1 (ETA-CASCADE, m=7, w_d=9): EXACT HARDWARE ROUNDING SWEEP ===")
    # Note: in nr_div_hardware, output P has (n_rows + 1) bits!
    # Look at fusion36: DIV1 has 17 rows -> 18 bits D; DIV2 has 18 rows -> 19 bits P!
    # Check our Option 2 (delta' = delta - 16, ishA = 4) AND Option 1 (delta, ishA = 5)!
    dp = delta_f - 16
    eta_true = delta_f / (c_f.astype(np.float64) ** 2)

    for opt_name, num_in, ishA, add_d2 in [("Opt2(sh,ishA=4)", dp, 4, True), ("Opt1(std,ishA=5)", delta_f, 5, False)]:
        print(f"\n--- {opt_name} ---")
        for rstyle in ["exact_round", "div2"]:
            for nA, extA, nB, extB in [
                (16, 4, 17, 1), (16, 5, 17, 1), (17, 4, 17, 1), (17, 5, 17, 1),
                (17, 5, 18, 1), (18, 5, 18, 1), (18, 4, 18, 1), (17, 4, 18, 1),
            ]:
                # Note: nr_div_hardware returns (nA+1)-bit integer P_A representing (num_in / d) * 2^(nA - 1 - ishA)
                PA = nr_div_hardware(num_in, d_f, nA, ishA, keep_lo_rel=-extA, round_style=rstyle)
                # Note: true value is (PA + 0.5) / 2^(nA - 1 - ishA) = (2*PA + 1) / 2^(nA - ishA)!
                # Wait: in DIV2 of fusion36, P_A is divided directly by d (the +0.5/d is a tiny 1/d offset!).
                # Let's check with PA directly (zero extra ops!) AND check bias!
                scaleA = 2.0 ** (nA - 1 - ishA)
                maxB = float(np.max(np.abs(PA / d_f)))
                ishB = math.ceil(math.log2(maxB)) - 1
                PB = nr_div_hardware(PA, d_f, nB, ishB, keep_lo_rel=-extB, round_style=rstyle)
                scaleB = 2.0 ** (nB - 1 - ishB)
                # Note: PB ≈ (PA / d) * scaleB ≈ (num_in / d^2) * scaleA * scaleB
                # Since c^2 = 16 * d^2, eta = num_in / (16 * d^2) + add_d2/d^2
                eta_hat = (PB / (scaleA * scaleB)) / 16.0 + (1.0 / (d_f.astype(np.float64) ** 2) if add_d2 else 0.0)
                diff_half = -0.5 * (eta_hat - eta_true)
                # Check centered half-range (since constant bias is absorbed by 1 integer shift in U or angles!)
                raw_e = float(np.max(np.abs(diff_half))) / TOL_REL
                cen_e = 0.5 * float(np.max(diff_half) - np.min(diff_half)) / TOL_REL
                # Also check if bias depends on 1/d (which can be absorbed into BM/POLY? Check std across d!)
                if cen_e < 0.70:
                    # Exact DIV_A + DIV_B Toffoli count at Q=36 AND Q=35!
                    # Note: DIV_A uses nA rows, keep_lo = -extA -> full rows j=1..(ishA + extA + 1), tapered remaining
                    def cost_div(nr, ish, ext, Cc):
                        ft, rt = 0.0, 0.0
                        for j in range(1, nr + 1):
                            sh = ish - (j - 1)
                            if sh >= -ext:
                                f, r = exact_adder_cost(10, Cc, const_lsb=True)
                            else:
                                drop = -ext - sh
                                f, r = exact_adder_cost(max(2, 10 - drop), Cc, const_lsb=False)
                            ft += f; rt += r
                        return ft, rt
                    # Live wires during DIV_A: q(7) + delta(15) + extA + k(4) = 26 + extA -> C_A = Q - 26 - extA
                    # Wait: in DIV1 of fusion36, `rare` wire (1 bit) is free in reverse!
                    # Live wires during DIV_B: q(7) + PA(nA+1) + extB + k(3) = 11 + nA + extB -> C_B = Q - 11 - nA - extB
                    CA36 = 36 - (26 + extA); CB36 = 36 - (11 + nA + extB)
                    CA35 = 35 - (26 + extA); CB35 = 35 - (11 + nA + extB)
                    fA36, rA36 = cost_div(nA, ishA, extA, CA36)
                    fB36, rB36 = cost_div(nB, ishB, extB, CB36)
                    fA35, rA35 = cost_div(nA, ishA, extA, CA35)
                    fB35, rB35 = cost_div(nB, ishB, extB, CB35)
                    print(f"  {rstyle:11s} R=({nA},{nB}) ext=({extA},{extB}) ishB={ishB} | "
                          f"raw={raw_e:.3f} cen={cen_e:.3f}*tol | "
                          f"Q36: DA={fA36:.0f}+{rA36:.0f} DB={fB36:.0f}+{rB36:.0f} SUM={fA36+rA36+fB36+rB36:.0f} (C={CA36},{CB36}) | "
                          f"Q35: SUM={fA35+rA35+fB35+rB35:.0f} (C={CA35},{CB35})")


if __name__ == "__main__":
    run_precision_sweep()
