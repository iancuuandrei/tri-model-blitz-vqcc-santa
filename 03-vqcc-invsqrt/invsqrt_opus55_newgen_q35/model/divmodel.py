# SPDX-License-Identifier: Apache-2.0
"""Bit-exact model of the in-place non-restoring division used by every stage, as the circuit implements it.

Register layout (absolute positions, units 2^p): the register holds positions p_min .. top. Row t (frame control
s_t = sign before the row, held at position t+9 for an 8-bit divisor d in [129, 255]) adds -(1-2 s_t) * D_t on
positions p_min .. t+8 modulo 2^(t+9-p_min); D_t = d << (t - p_min) for t >= p_min (exact row), and for a tail row
t < p_min the truncated operand (d >> (p_min - t)) + c_t, c_t a carry rule. After the row, position t+8 is the new sign
s_{t-1}. Signs are 1 for negative.

All arithmetic is on integers in units of 2^p_min.
"""
import numpy as np


def nr_rows(R0, d, t_hi, t_lo, p_min, carry=None, return_R=False):
    """R0: dividend in units 2^p_min (int64 array). Rows t = t_hi .. t_lo.
    carry(t, ctx) -> c_t array for tail rows (t < p_min); ctx has 'd', 'S' (signs so far), 'R'.
    Returns signs list [s_{t_hi}, ..., s_{t_lo}, s_final]."""
    R = R0.astype(np.int64).copy()
    S = []
    ctx = {'d': d, 'S': S}
    for t in range(t_hi, t_lo - 1, -1):
        s = R < 0
        S.append(s)
        if t >= p_min:
            D = d << (t - p_min)
        else:
            sh = p_min - t
            ctx['R'] = R
            c = carry(t, sh, ctx) if carry is not None else ((d >> (sh - 1)) & 1)
            D = (d >> sh) + c
        R = np.where(s, R + D, R - D)
    S.append(R < 0)
    if return_R:
        return S, R
    return S


def signs_to_value(S):
    """Signs [s_hi .. s_lo, s_final] of rows t_hi..t_lo -> integer value of the quotient in units 2^(t_lo - 1):
    2*sum_t (1 - 2 s_t) 2^(t - t_lo) + (1 - 2 s_final)... we use the 'floor' convention:
    Qodd = sum (1-2 s_t) 2^(t-t_lo) (odd, units 2^t_lo); floor value in units 2^t_lo: (Qodd - s_final) ...
    Returns (Qodd, Qfl2) where Qfl2 = 2*Qodd - 1 + 2*(1-s_final) - 1 ... = value in units 2^(t_lo-1) of the
    midpoint-corrected quotient: Qodd*2 + (1 - 2 s_final)  (odd multiple of 2^(t_lo-1))."""
    q = np.zeros(len(S[0]), dtype=np.int64)
    for s in S[:-1]:
        q = 2 * q + (1 - 2 * s.astype(np.int64))
    qf = 2 * q + (1 - 2 * S[-1].astype(np.int64))
    return q, qf
