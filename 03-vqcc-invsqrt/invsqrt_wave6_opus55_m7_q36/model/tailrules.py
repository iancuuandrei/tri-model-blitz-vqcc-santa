# SPDX-License-Identifier: Apache-2.0
"""Tail-row carry rules for the truncated non-restoring divisions (own code).
A tail row with operand exponent e < 0 (shift j = -e) adds/subtracts D = (d >> j) + c in register LSB units.
rule(name) -> carry function for chain7.nr_div: carry(e, ctx) with ctx['S'] the signs so far (last = this row's
sign), ctx['d'], ctx['E'] (tracked exact fractional error, maintained here)."""
import numpy as np


def bit(d, i):
    if i < 0:
        return np.zeros_like(d)
    return (d >> i) & 1


def make(name):
    st = {'first': None}

    def carry(e, ctx):
        d = ctx['d']
        j = -e
        s = ctx['S'][-1].astype(np.int64)
        if st['first'] is None:
            st['first'] = j
        first = (j == st['first'])
        if name == 'round':
            return bit(d, j - 1)
        if name == 'neon':
            if first:
                return s
            return np.where(s == 1, bit(d, j - 1), bit(d, j - 2))
        if name == 'tracked':
            # exact fractional error E (units of the register LSB): E = R_reg - R_exact
            E = ctx.setdefault('E', np.zeros(len(d)))
            f = (d & ((1 << j) - 1)).astype(np.float64) / (1 << j)
            sig = 1 - 2 * s
            # R_reg -= sig*(floor + c), R_exact -= sig*(floor + f): E_new = E - sig*(c - f)
            e0 = E - sig * (0 - f)
            e1 = E - sig * (1 - f)
            c = (np.abs(e1) < np.abs(e0)).astype(np.int64)
            ctx['E'] = np.where(c == 1, e1, e0)
            return c
        raise ValueError(name)
    return carry


def make_lin(rules):
    """rules[j-1] = (cst, c1, c2, cs): c_j = cst ^ c1 d_{j-1} ^ c2 d_{j-2} ^ cs s_j (s_j = this row's sign).
    Rows beyond the list use the round carry d_{j-1}."""
    def carry(e, ctx):
        d = ctx['d']
        j = -e
        s = ctx['S'][-1].astype(np.int64)
        if j - 1 >= len(rules):
            return bit(d, j - 1)
        cst, c1, c2, cs = rules[j - 1]
        return (cst ^ (c1 * bit(d, j - 1)) ^ (c2 * bit(d, j - 2)) ^ (cs * s)).astype(np.int64)
    return carry


def make_family(name):
    """analytic tail-rule families (row index j = 1.. within the tail):
    lin12   : c1 = s, c2 = NOT s, then round
    mux     : c1 = s, c2 = NOT s, then c = d_{j-2} if s_j == s_{j-1} else d_{j-1}
    muxref  : as mux but the reference sign is row 2's (fixed)
    """
    st = {}

    def carry(e, ctx):
        d = ctx['d']
        j = -e
        s = ctx['S'][-1].astype(np.int64)
        st[j] = s
        if j == 1:
            return s
        if j == 2:
            return 1 - s
        if name == 'lin12':
            return bit(d, j - 1)
        ref = st[j - 1] if name == 'mux' else st[2]
        same = (s == ref)
        return np.where(same, bit(d, j - 2), bit(d, j - 1))
    return carry
