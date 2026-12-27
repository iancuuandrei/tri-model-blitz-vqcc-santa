"""Textbook Baseline Compiled `invsqrt` Circuit: `baseline_qrom_newton`.

Faithfully implements the Google Quantum AI VQCC Benchmark I reference architecture
(Khattar, Rubin, Gidney, Broughton, Low, Babbush — arXiv:2610.23832v2 Appendix B):
  1. Truncated-loop pair-of-zeros normalization (n_p unary flags, even/odd lane cyclic CSWAPs)
     mapping x -> x_norm = x * 2^(2s) in [1, 4).
  2. 4-interval QROM loading Rubin et al. (2024) piecewise cubic polynomial coefficients
     on [1, 1.5), [1.5, 2), [2, 3), [3, 4) + single AND for delta_x half-bit + in-place Horner.
  3. Single Newton-Raphson step: y0^2 -> z = x_norm * y0^2 -> 3 - z -> p = (1/2) y0 (3 - z)
     -> unary-controlled left shift y1 = p << s.
  4. Bit-wise diagonal PHASE/T kickback on y1 + exact measurement-based reverse uncomputation.
"""

from __future__ import annotations

import math
from typing import List, Tuple

from src.arithmetic import (
    add_const_inplace,
    add_truncated_product,
    apply_phase_kickback,
    controlled_left_rotate_1,
    controlled_shift_left_into_zeros,
    qrom_unary_lookup,
    square_truncated,
)
from src.circuit_ir import CircuitBuilder, CircuitIR, ProblemSpecInvSqrt

# Exact Rubin et al. (2024) / arXiv:2610.23832v2 Eqs. (17)-(24) cubic coefficients
REF_POLY_A: Tuple[float, float, float, float] = (
    0.99994132489119882162,
    0.49609891915903542303,
    0.33261112772430493331,
    0.14876762006038398086,
)
REF_POLY_B: Tuple[float, float, float, float] = (
    0.81648515205385221995,
    0.27136515484240234115,
    0.12756148214815175348,
    0.044753028579153842218,
)


def _quantize_frac(val: float, frac_bits: int) -> int:
    """Round val in [0, 1) to frac_bits fractional fixed-point integer."""
    q = int(round(val * (1 << frac_bits)))
    return max(0, min((1 << frac_bits) - 1, q))


def _build_cubic_qrom_tables(
    coef_bits: int,
    poly_a: Tuple[float, float, float, float] = REF_POLY_A,
    poly_b: Tuple[float, float, float, float] = REF_POLY_B,
) -> List[List[int]]:
    """Build 8-entry QROM table indexed by 3-bit (b_hi, b_one, b_half) -> packed (c0, c1, c2, c3).

    Address bits (LSB first): [b_half, b_one, b_hi], so addr = 4*b_hi + 2*b_one + b_half:
      - 0, 1: (b_hi=0, b_one=0) -> unreachable (x_norm >= 1) -> None (pruned!)
      - 2: (0, 1, 0) -> [1.0, 1.5): poly_a
      - 3: (0, 1, 1) -> [1.5, 2.0): poly_b
      - 4, 5: (1, 0, *) -> [2.0, 3.0): poly_a rescaled by 2^(-(2k+1)/2)
      - 6, 7: (1, 1, *) -> [3.0, 4.0): poly_b rescaled by 2^(-(2k+1)/2)
    """
    a_scaled = tuple(poly_a[k] / (2.0 ** ((2 * k + 1) / 2.0)) for k in range(4))
    b_scaled = tuple(poly_b[k] / (2.0 ** ((2 * k + 1) / 2.0)) for k in range(4))

    def pack(coeffs: Tuple[float, float, float, float]) -> int:
        packed = 0
        for k in range(4):
            packed |= _quantize_frac(coeffs[k], coef_bits) << (k * coef_bits)
        return packed

    pa = pack(poly_a)
    pb = pack(poly_b)
    pas = pack(a_scaled)
    pbs = pack(b_scaled)
    # Index by [b_half, b_one, b_hi] -> 4*b_hi + 2*b_one + b_half
    return [None, None, pa, pb, pas, pas, pbs, pbs]  # type: ignore[return-value]


def build_baseline_qrom_newton(
    spec: ProblemSpecInvSqrt,
    delta_bits: int = 14,
    coef_bits: int = 17,
    square_bits: int = 28,
    product_bits: int = 28,
    result_bits: int = 29,
) -> CircuitIR:
    """Build the textbook QROM + cubic Horner + 1-step Newton-Raphson baseline circuit.

    Parameters default to the official Google VQCC arXiv:2610.23832v2 Appendix B widths
    (delta=14, coef=17, square=28, product=28, result=29).
    """
    n_p = spec.n_p
    w_in = spec.input_bits  # 2*n_p + 2
    name = f"baseline_qrom_newton_np{n_p}"
    b = CircuitBuilder(name=name, algorithm="baseline_qrom_newton", spec=spec)
    x = b.x_reg

    b.metadata = {
        "architecture": "Google VQCC Reference (arXiv:2610.23832v2 Appendix B)",
        "delta_bits": delta_bits,
        "coef_bits": coef_bits,
        "square_bits": square_bits,
        "product_bits": product_bits,
        "result_bits": result_bits,
    }

    compute_start = b.checkpoint()

    # ------------------------------------------------------------------
    # Stage 1: Pair-of-zeros normalization (truncated even/odd lanes)
    # ------------------------------------------------------------------
    s_flags = b.alloc_reg(n_p)
    top_hi = x[w_in - 1]
    top_lo = x[w_in - 2]

    for k in range(n_p):
        # f[k] = (~x[w_in-1]) & (~x[w_in-2])
        b.x(top_hi)
        b.x(top_lo)
        b.and_gate(top_hi, top_lo, s_flags[k])
        b.x(top_hi)
        b.x(top_lo)
        # Rotate live even and odd lanes from bit 2*k upward left by 1
        even_lane = [x[idx] for idx in range(2 * k, w_in, 2)]
        odd_lane = [x[idx] for idx in range(2 * k + 1, w_in, 2)]
        controlled_left_rotate_1(b, s_flags[k], even_lane)
        controlled_left_rotate_1(b, s_flags[k], odd_lane)

    # Now x holds x_norm in [1, 4) with 2 integer bits and 2*n_p fractional bits (x_lsb = -2*n_p).

    # ------------------------------------------------------------------
    # Stage 2: 4-interval QROM + in-place cubic Horner evaluation
    # ------------------------------------------------------------------
    c0 = b.alloc_reg(coef_bits)
    c1 = b.alloc_reg(coef_bits)
    c2 = b.alloc_reg(coef_bits)
    c3 = b.alloc_reg(coef_bits)

    b_hi = x[w_in - 1]    # weight 2^1
    b_one = x[w_in - 2]   # weight 2^0
    b_half = x[w_in - 3]  # weight 2^-1

    table = _build_cubic_qrom_tables(coef_bits)
    qrom_unary_lookup(b, [b_half, b_one, b_hi], table, c0 + c1 + c2 + c3)

    # Construct delta_x = [lower bits of x_norm ..., dx_half = b_hi & b_half]
    dx_half = b.alloc()
    b.and_gate(b_hi, b_half, dx_half)

    eff_delta_bits = min(delta_bits, 2 * n_p)
    # Fractional bits of x_norm from 2^-eff_delta_bits up to 2^-2 are x[w_in - 2 - eff_delta_bits : w_in - 3]
    dx_lower = [x[w_in - 2 - eff_delta_bits + j] for j in range(eff_delta_bits - 1)]
    dx_reg = dx_lower + [dx_half]
    dx_lsb = -eff_delta_bits

    # In-place Horner: c2 -= T(c3*dx), c1 -= T(c2*dx), c0 -= T(c1*dx)
    add_truncated_product(b, dx_reg, c3, c2, dx_lsb, -coef_bits, -coef_bits, subtract=True, low_space=False)
    add_truncated_product(b, dx_reg, c2, c1, dx_lsb, -coef_bits, -coef_bits, subtract=True, low_space=False)
    add_truncated_product(b, dx_reg, c1, c0, dx_lsb, -coef_bits, -coef_bits, subtract=True, low_space=False)
    # y0 now sits in c0 with weight 2^-coef_bits .. 2^-1 (in (0.5, 1.0))
    y0 = c0

    # ------------------------------------------------------------------
    # Stage 3: Single Newton-Raphson step + unary denormalization
    # ------------------------------------------------------------------
    y0_sq = b.alloc_reg(square_bits)
    square_truncated(b, y0, y0_sq, y_lsb=-coef_bits, dst_lsb=-square_bits, dst_is_zero=True, low_space=False)

    # z = T(x_norm * y0_sq), 2 integer bits + product_bits fractional bits
    z = b.alloc_reg(product_bits + 2)
    add_truncated_product(
        b,
        x,
        y0_sq,
        z,
        x_lsb=-2 * n_p,
        y_lsb=-square_bits,
        dst_lsb=-product_bits,
        subtract=False,
        low_space=False,
    )

    # z <- 3 - z in two's complement mod 2^(product_bits + 2)
    b.x_reg_all(z)
    add_const_inplace(b, (3 << product_bits) + 1, z)

    # y1 has (result_bits + 1 + n_p) qubits: bottom (result_bits + 1) hold p = (1/2) y0 (3 - z)
    p_width = result_bits + 1
    y1 = b.alloc_reg(p_width + n_p)
    p_reg = y1[:p_width]

    # Multiply (y0 / 2) * (3 - z) into p_reg (weights 2^-result_bits .. 2^0)
    add_truncated_product(
        b,
        y0,
        z,
        p_reg,
        x_lsb=-coef_bits - 1,  # built-in factor of 1/2
        y_lsb=-product_bits,
        dst_lsb=-result_bits,
        subtract=False,
        low_space=False,
    )

    # Unary-controlled left shift y1 = p << s (30*n_p CSWAPs)
    for k in range(n_p):
        controlled_shift_left_into_zeros(b, s_flags[k], y1[k : k + p_width + 1], live_width=p_width, shift=1)

    compute_end = b.checkpoint()

    # ------------------------------------------------------------------
    # Stage 4: Bit-wise PHASE/T kickback + exact reverse uncomputation
    # ------------------------------------------------------------------
    # Bit j of y1 has weight 2^(j - result_bits - n_p) turns
    apply_phase_kickback(b, y1, lsb_weight_exp=-result_bits - n_p, scale=spec.beta)

    b.uncompute_range(compute_start, compute_end)
    return b.build()
