"""Screen curved-grid / nonuniform signed-digit DIV2 architectures for InvSqrt.

Explores absorbing curvature directly in DIV2 (after linear DIV1 from new_linear,
259 T on 36 qubits) so MAIN consumes U directly with no FIVE/LIFT/RECOVER squarer.

Architectures screened:
  A: Curved-threshold DIV2 steps 1..k (top k digits are directly U's top k bits)
     + mid-DIV2 slope absorption (either r_k warp or sparse delta_d weight shift)
     + ordinary linear DIV2 tail with unmodified 9-bit d.
  B: Ordinary linear DIV2 steps 1..k
     + mid-DIV2 remainder warp r_k -> r_k + round(eta(z1..zk) * r_k) (no d!)
     + ordinary linear DIV2 tail
     + post-DIV2 5-bit-input bin offset Delta0(z1..zk) (only 6 products for b^2!).
  C: Same split k after ordinary linear DIV2 (no mid-DIV2 edit at all),
     comparing pure post-DIV2 piecewise-affine U = 2P + Delta0(z1..zk) + slope*tail.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
sys.path.insert(0, str(ARCH / "chair" / "fusion36"))
sys.path.insert(0, str(ARCH / "new_linear"))

from screen import inputx, tapered, second, wrap, N
from numeric import main, reference
from router import observable


def ideal_u_from_p(p):
    """Exact U_ideal(p) = 2^27 * ((1 - p / 2^25)^(-1/2) - 1)."""
    eps = -p.astype(np.float64) / float(1 << 25)
    return float(1 << 27) * (1.0 / np.sqrt(1.0 + eps) - 1.0)


def exact_p_of_u(u):
    """Exact inverse: p(u) = 2^25 * (1 - 1 / (1 + u / 2^26)^2) where u = U / 2."""
    xu = u.astype(np.float64) / float(1 << 26)
    return float(1 << 25) * (1.0 - 1.0 / ((1.0 + xu) ** 2))


def div1_linear(g, d, f=5):
    """Linear DIV1 from new_linear (259 T on Q36, 19-bit signed D)."""
    return ~tapered(g, d, 5, 12, f, "round")[0]


def div2_curved_A(D, d, k=5, r_shift=7, extra_lsb=1, mode="warp", frac_d=4, n_tail_extra=0):
    """Architecture A:
    Steps 1..k use curved thresholds so z_1..z_k are directly the top k bits of u = U/2.
    At step k, absorb slope p'(u^(k)) via:
      - mode='warp': r_k <- r_k + round(eta(u^(k)) * r_k_quant)
      - mode='delta_d': steps k+1..18 subtract (d - delta_d(u^(k), d)) * 2^(9-j)
      - mode='exact_warp': exact floating warp for upper bound check
    Then run ordinary linear DIV2 tail for steps k+1..18.
    """
    # Work in units of 2^S * D (so we can see exact integer bit widths)
    S = 1 + extra_lsb  # ordinary second() uses r = 2*D (S=1)
    r = D.astype(np.int64) << S
    u_head = np.zeros_like(D, dtype=np.int64)  # scaled in units of u = U/2 (19-bit signed)
    # Track exact p(u_head) scaled by d / 2^9 * 2^S
    prev_p = np.zeros_like(D, dtype=np.float64)
    sign_bits = []

    for step in range(1, k + 1):
        # Decision: s = (r < 0), a = 1 - 2*s in {+1, -1}
        s = (r < 0).astype(np.int64)
        a = 1 - 2 * s
        sign_bits.append(s)
        w = 1 << (18 - step)  # step 1 -> 2^17, ..., step 5 -> 2^13
        u_new = u_head + a * w
        p_new = exact_p_of_u(u_new)
        dp = p_new - prev_p  # change in p(u_head)
        # Subtract round(dp * d * 2^(S - 9)) from r
        delta_r = np.rint(dp * d.astype(np.float64) * (2.0 ** (S - 9))).astype(np.int64)
        r = r - delta_r
        u_head = u_new
        prev_p = p_new

    # Now r ~= (d / 2^(9-S)) * p'(u_head) * (u - u_head)
    # Note p'(u) = 1 / (1 + u/2^26)^3 = 1 - 3*u/2^26 + 6*u^2/2^52 - ...
    # So 1 / p'(u) = (1 + u/2^26)^3 = 1 + 3*u/2^26 + 3*u^2/2^52 + ...
    xu = u_head.astype(np.float64) / float(1 << 26)
    eta = ((1.0 + xu) ** 3) - 1.0  # exact (1/p'(u) - 1)
    # Also include midpoint curvature compensation c_mid for (delta_u)^2
    # p(u_head + du) - p(u_head) = p'(u_head)*du - (3/2^27)*du^2 (Wait: -3/4 * du^2 / 2^25)
    # du^2 in [0, 2^(36-2k)], midpoint is 0.5 * 2^(36-2k) = 2^(35-2k)
    # In p-units: -3/4 * 2^(35-2k) / 2^25 = -3 * 2^(8-2k)
    # So shifting r by +3 * 2^(8-2k) * d / 2^(9-S) centers the quadratic error!
    c_mid_p = 3.0 * (2.0 ** (8 - 2 * k))
    r = r + np.rint(c_mid_p * d.astype(np.float64) * (2.0 ** (S - 9))).astype(np.int64)

    max_rk = int(np.max(np.abs(r)))
    if mode == "exact_warp":
        r = np.rint(r.astype(np.float64) * (1.0 + eta)).astype(np.int64)
    elif mode == "warp":
        # Quantize r to top bits by shifting right by r_shift
        if r_shift > 0:
            r_q = ((r >> r_shift) << r_shift) + (1 << (r_shift - 1))
        else:
            r_q = r
        # Also quantize eta to simple integer multiplier? First test exact eta(u_head)
        # Note eta depends ONLY on the k=5 bits of u_head!
        dr = np.rint(eta * r_q.astype(np.float64)).astype(np.int64)
        r = r + dr
    elif mode == "warp_linear_eta":
        # Pure linear eta = 3 * u_head / 2^26 (only 4 controlled adds!)
        r_q = ((r >> r_shift) << r_shift) + (1 << (r_shift - 1)) if r_shift > 0 else r
        # u_head = a1 * (2b+1) * 2^(18-k), so 3 * u_head / 2^26
        dr = np.rint((3.0 * u_head.astype(np.float64) / float(1 << 26)) * r_q.astype(np.float64)).astype(np.int64)
        r = r + dr

    max_rk_after = int(np.max(np.abs(r)))

    # Now run linear non-restoring tail for steps k+1 .. 18 (using unmodified d, or delta_d)
    # Wait: check if |r| ever exceeds 2^(9-k+S) * d!
    limit = (d.astype(np.int64) << (9 - k + S))
    overflows = int(np.sum(np.abs(r) >= limit))

    # Tail steps i from (8 - k) down to -9
    u_tail = np.zeros_like(D, dtype=np.int64)
    if mode == "delta_d":
        # Effective divisor d_eff = round(2^frac_d * d * p'(u_head)) / 2^frac_d
        p_prime = 1.0 / ((1.0 + xu) ** 3)
        d_eff_scaled = np.rint(d.astype(np.float64) * p_prime * (1 << frac_d)).astype(np.int64)
        for i in range(8 - k + n_tail_extra, -10, -1):
            s = (r < 0).astype(np.int64)
            # v = round(d_eff * 2^(i + S)) = round(d_eff_scaled * 2^(i + S - frac_d))
            sh = i + S - frac_d
            if sh >= 0:
                v = d_eff_scaled << sh
            else:
                v = (d_eff_scaled + (1 << (-sh - 1))) >> (-sh)
            r = r + (2 * s - 1) * v
            u_tail = 2 * u_tail + (1 - 2 * s)
    else:
        for i in range(8 - k + n_tail_extra, -10, -1):
            s = (r < 0).astype(np.int64)
            sh = i + S
            if sh >= 0:
                v = d << sh
            else:
                v = (d + (1 << (-sh - 1))) >> (-sh)
            r = r + (2 * s - 1) * v
            u_tail = 2 * u_tail + (1 - 2 * s)

    # u_tail is sum_{i} a_i * 2^(i+9) -> actually range [-(2^(18-k)), +(2^(18-k))]
    # Wait: step i = 8-k corresponds to weight 2^(17-k) in u!
    # Check: u_tail after (18 - k + n_tail_extra) steps has step weights 2^(17-k+n_tail_extra) .. 1
    # Final rounding digit from final sign (r >= 0) -> u_total = u_head + (u_tail - 1)/2 + (r >= 0)?
    # Let's check: sum of a_j * 2^(18-j) for j=k+1..18 is u_tail (step weights 2^(17-k)..2^0),
    # and final residual sign adds +/- 0.5 -> in U = 2*u, 2*u_head + 2*u_tail + (1 - 2*(r<0))?
    # Wait: u_head has step weights 2^17 .. 2^(18-k).
    # u_tail has step weights 2^(17-k) .. 2^0. Wait: in the loop above,
    # loop runs (8-k+n_tail_extra) down to -9, which is (18 - k + n_tail_extra) steps!
    # For n_tail_extra=0: loop has 18-k steps, so first step weight in u_tail is 2^(17-k), last is 2^0.
    # Wait: at i = -9, v = d * 2^(S - 9). Since r = 2^S * D = 2^(S-9) * d * p,
    # subtracting a * d * 2^(S - 9) corresponds to changing p by a * 1!
    # So u_tail has LSB weight 1 (step i=-9 -> weight 1, step i=8-k -> weight 2^(17-k))!
    # And the final remainder r is in [-d*2^(S-9), +d*2^(S-9)], so u_total = u_head + u_tail + (0.5 if r>=0 else -0.5)!
    U = 2 * (u_head + u_tail) + np.where(r >= 0, 1, -1)
    return U, dict(max_rk=max_rk, max_rk_after=max_rk_after, overflows=overflows)


def div2_split_B(D, d, k=5, r_shift=7, extra_lsb=1, mode="warp", n_tail_extra=0, linear_eta=False):
    """Architecture B:
    Steps 1..k: 100% ORDINARY linear DIV2 (0 extra gates!) -> z_1..z_k and r_k.
    At step k: ONLY slope-warp r_k -> r_k + round(eta(z_1..z_k) * r_k_q) (NO d!).
    Steps k+1..18: 100% ORDINARY linear DIV2 with unmodified 9-bit d!
    Post-DIV2: add 5-bit-input bin-center offset Delta0(z_1..z_k) to 2*(p_head + q_tail)!
    """
    S = 1 + extra_lsb
    r = D.astype(np.int64) << S
    p_head = np.zeros_like(D, dtype=np.int64)
    for step in range(1, k + 1):
        s = (r < 0).astype(np.int64)
        a = 1 - 2 * s
        i = 9 - step  # step 1 -> 8, ..., step 5 -> 4
        v = d << (i + S)
        r = r + (2 * s - 1) * v
        p_head = p_head + a * (1 << (18 - step))

    # Ideal U(p_head + p_tail) = 2*p_head + Delta0(p_head) + 2*(1 + eta(p_head))*p_tail + err
    # where exact slope d(U/2)/dp at p_head:
    # U/2 = 2^26 * ((1 - p/2^25)^(-1/2) - 1)
    # d(U/2)/dp = (1 - p/2^25)^(-3/2) = 1 + (3/2)*(p/2^25) + (15/8)*(p/2^25)^2 + ...
    xp = p_head.astype(np.float64) / float(1 << 25)
    if linear_eta:
        eta = 1.5 * xp
    else:
        eta = ((1.0 - xp) ** (-1.5)) - 1.0

    # Offset Delta0(p_head) in U units (incl midpoint quadratic correction +3 * 2^(8-2k) * 2 = +3 * 2^(9-2k)? Wait:
    # U(p_h + dp) - U(p_h) - U'(p_h)*dp = 1/2 * U''(p_h) * dp^2 ~= (3/2) * dp^2 / 2^25
    # For |dp| <= 2^(18-k), max is (3/2) * 2^(36-2k) / 2^25 = 3 * 2^(10-2k). Midpoint = 3 * 2^(9-2k)!
    c_mid_U = 3.0 * (2.0 ** (9 - 2 * k))
    Delta0_U = np.rint(ideal_u_from_p(p_head) - 2.0 * p_head + c_mid_U).astype(np.int64)

    max_rk = int(np.max(np.abs(r)))
    if mode == "exact_warp":
        r = np.rint(r.astype(np.float64) * (1.0 + eta)).astype(np.int64)
    elif mode == "warp":
        r_q = ((r >> r_shift) << r_shift) + (1 << (r_shift - 1)) if r_shift > 0 else r
        r = r + np.rint(eta * r_q.astype(np.float64)).astype(np.int64)
    max_rk_after = int(np.max(np.abs(r)))

    limit = (d.astype(np.int64) << (9 - k + S))
    overflows = int(np.sum(np.abs(r) >= limit))

    q_tail = np.zeros_like(D, dtype=np.int64)
    for i in range(8 - k + n_tail_extra, -10, -1):
        s = (r < 0).astype(np.int64)
        sh = i + S
        if sh >= 0:
            v = d << sh
        else:
            v = (d + (1 << (-sh - 1))) >> (-sh)
        r = r + (2 * s - 1) * v
        q_tail = 2 * q_tail + (1 - 2 * s)

    U = 2 * (p_head + q_tail) + np.where(r >= 0, 1, -1) + Delta0_U
    return U, dict(max_rk=max_rk, max_rk_after=max_rk_after, overflows=overflows,
                   max_D0=int(Delta0_U.max()), min_D0=int(Delta0_U.min()))


def div2_post_C(D, d, k=5, tail_bits=6, linear_eta=False):
    """Architecture C:
    Ordinary linear DIV2 (unmodified second(D, d)), then piecewise-affine U(P)
    using top k signed bits of P and top `tail_bits` bits of tail!
    """
    P = second(D, d, more=False)
    # P is 19-bit signed integer; split at bit 19-k (so p_head has k bits, bin width 2^(19-k))
    sh = 19 - k
    idx = P >> sh  # signed k-bit index in [-2^(k-1), 2^(k-1)-1]
    p_head = (2 * idx + 1) << (sh - 1)  # bin center (odd multiple of 2^(sh-1))
    p_tail = P - p_head  # in [-2^(sh-1), 2^(sh-1)-1]
    # Quantize p_tail to top `tail_bits` bits
    t_sh = sh - tail_bits
    if t_sh > 0:
        t_q = ((p_tail >> t_sh) << t_sh) + (1 << (t_sh - 1))
    else:
        t_q = p_tail
    xp = p_head.astype(np.float64) / float(1 << 25)
    eta = (1.5 * xp) if linear_eta else (((1.0 - xp) ** (-1.5)) - 1.0)
    c_mid_U = 3.0 * (2.0 ** (9 - 2 * k))
    Delta0_U = np.rint(ideal_u_from_p(p_head) - 2.0 * p_head + c_mid_U).astype(np.int64)
    slope_U = np.rint(2.0 * eta * t_q.astype(np.float64)).astype(np.int64)
    # Note second() has estimate P + 0.5, so 2*(P+0.5) = 2P + 1
    U = 2 * P + 1 + Delta0_U + slope_U
    return U, dict(max_D0=int(Delta0_U.max()), max_slope=int(np.max(np.abs(slope_U))))


def eval_sample(sample_size=65536):
    rng = np.random.default_rng(12345)
    x = np.arange(1, sample_size + 1, dtype=np.int64)
    x[512:] = rng.integers(513, N + 1, sample_size - 512)
    k, n, q, d, g = inputx(x)
    D = div1_linear(g, d, f=5)
    h_ideal = float(1 << 27) * (4.0 * d / np.sqrt(n) - 1.0)
    tol = float(1 << 12) / np.sqrt(n)
    ref_y = float(1 << 36) / np.sqrt(n)
    m = x >= 4

    cases = [
        ("A_k4_exact",      lambda: div2_curved_A(D, d, k=4, extra_lsb=1, mode="exact_warp")),
        ("A_k4_warp_s7",    lambda: div2_curved_A(D, d, k=4, r_shift=7, extra_lsb=1, mode="warp")),
        ("A_k5_exact",      lambda: div2_curved_A(D, d, k=5, extra_lsb=1, mode="exact_warp")),
        ("A_k5_warp_s7",    lambda: div2_curved_A(D, d, k=5, r_shift=7, extra_lsb=1, mode="warp")),
        ("A_k5_warp_s8",    lambda: div2_curved_A(D, d, k=5, r_shift=8, extra_lsb=1, mode="warp")),
        ("A_k5_lineta_s7",  lambda: div2_curved_A(D, d, k=5, r_shift=7, extra_lsb=1, mode="warp_linear_eta")),
        ("A_k5_dd_f3",      lambda: div2_curved_A(D, d, k=5, extra_lsb=1, mode="delta_d", frac_d=3)),
        ("A_k5_dd_f4",      lambda: div2_curved_A(D, d, k=5, extra_lsb=1, mode="delta_d", frac_d=4)),
        ("B_k4_exact",      lambda: div2_split_B(D, d, k=4, extra_lsb=1, mode="exact_warp", n_tail_extra=1)),
        ("B_k5_exact_noex", lambda: div2_split_B(D, d, k=5, extra_lsb=1, mode="exact_warp", n_tail_extra=0)),
        ("B_k5_exact_ex1",  lambda: div2_split_B(D, d, k=5, extra_lsb=1, mode="exact_warp", n_tail_extra=1)),
        ("B_k5_warp_s7_ex1",lambda: div2_split_B(D, d, k=5, r_shift=7, extra_lsb=1, mode="warp", n_tail_extra=1)),
        ("B_k5_lin_s7_ex1", lambda: div2_split_B(D, d, k=5, r_shift=7, extra_lsb=1, mode="warp", n_tail_extra=1, linear_eta=True)),
        ("C_k4_t6",         lambda: div2_post_C(D, d, k=4, tail_bits=6)),
        ("C_k5_t5",         lambda: div2_post_C(D, d, k=5, tail_bits=5)),
        ("C_k5_t6",         lambda: div2_post_C(D, d, k=5, tail_bits=6)),
        ("C_k5_t6_lin",     lambda: div2_post_C(D, d, k=5, tail_bits=6, linear_eta=True)),
        ("C_k5_t7_lin",     lambda: div2_post_C(D, d, k=5, tail_bits=7, linear_eta=True)),
    ]

    results = []
    for name, fn in cases:
        U, info = fn()
        # Check U bounds
        oob = int(np.sum(((U < -(1 << 19)) | (U >= (1 << 19))) & m))
        U_clamped = np.clip(U, -(1 << 19), (1 << 19) - 1)
        y, _ = main(q, U_clamped)
        err = np.abs(y - ref_y)
        ratio = err / tol
        ue = np.abs(U - h_ideal)
        rec = dict(
            name=name,
            max_ue=round(float(ue[m].max()), 3),
            max_ratio=round(float(ratio[m].max()), 4),
            bad=int(np.sum((ratio > 1.0) & m)),
            oob=oob,
            **info,
        )
        results.append(rec)
        print(f"{name:18s} | max_ue={rec['max_ue']:6.2f} | max_ratio={rec['max_ratio']:6.4f} | bad={rec['bad']:5d} | oob={oob:3d} | {info}", flush=True)

    (HERE / "screen_sample.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    eval_sample()
