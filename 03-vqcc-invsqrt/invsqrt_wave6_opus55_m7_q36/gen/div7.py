# SPDX-License-Identifier: Apache-2.0
"""DIV1 (delta / d) and DIV2 (D1 / d) for m = 7: in-place non-restoring rows on one register (own code).

d = 2^8 + 2 A + 1, A = (Q0..Q6) on wires D[0..6]; d_i = bit i of d (d_0 = d_8 = 1, d_i = D[i-1]).
Register Rg: dict absolute position -> wire.  Row t (frame control f = Rg[t + 10], the sign before the row):
  exact row (t >= p_min): window Rg[t .. t+9], operand d (positions t .. t+8), carry-in 0
  tail row  (t <  p_min, j = p_min - t): window Rg[p_min .. t+9], operand d >> j, carry-in by a rule
Forward: complement the window iff f == 0, add with measured carries (debts), complement back (R <- R -/+ D).
Undo:    complement the window iff f == 1, clean add repaying the debts, complement back.
Tail carry rules (linear in the row's own sign, so the final remainder's low bit is a linear function of wires):
  rule j -> (const, coef of d_{j-1}, coef of d_{j-2}, coef of s_j)   c_j = const ^ c1 d_{j-1} ^ c2 d_{j-2} ^ cs s_j
A rule term in s_j is realised by framing the carry literal with the frame wire (no Toffoli).
"""
from __future__ import annotations

import rows as R

ROUND = (0, 1, 0, 0)


def d_lit(D, i):
    if i == 0 or i == 8:
        return 1
    if i < 0 or i > 8:
        return None
    return (D[i - 1], 0)


class RowSpec:
    __slots__ = ('t', 'f', 'T', 'A', 'rule', 'j')

    def __init__(self, t, f, T, A, rule, j):
        self.t, self.f, self.T, self.A, self.rule, self.j = t, f, T, A, rule, j


def row_specs(Rg, D, t_hi, t_lo, p_min, rules):
    out = []
    for t in range(t_hi, t_lo - 1, -1):
        f = Rg[t + 10]
        if t >= p_min:
            T = [Rg[p] for p in range(t, t + 10)]
            A = [d_lit(D, i) for i in range(0, 9)] + [None]
            out.append(RowSpec(t, f, T, A, None, 0))
        else:
            j = p_min - t
            T = [Rg[p] for p in range(p_min, t + 10)]
            A = [d_lit(D, i) for i in range(j, 9)] + [None]
            assert len(A) == len(T), (t, len(A), len(T))
            rule = rules[j - 1] if rules is not None and j - 1 < len(rules) else ROUND
            out.append(RowSpec(t, f, T, A, rule, j))
    return out


def _carry_setup(c, sp, D):
    """returns (cin literal, undo ops list) for the row's carry-in."""
    if sp.rule is None:
        return None, []
    cst, c1, c2, cs = sp.rule
    j = sp.j
    terms = []
    if c1:
        terms.append(d_lit(D, j - 1))
    if c2:
        terms.append(d_lit(D, j - 2))
    # reduce constants
    k = cst
    wires = []
    for tl in terms:
        if tl is None:
            continue
        if tl == 1:
            k ^= 1
        else:
            wires.append(tl[0])
    if cs:
        wires.append(('F', sp.f))
    ops = []
    if not wires:
        return (1 if k else None), ops
    # put the XOR of the wires on the first one (if it is a D wire, frame it; if it is f, use f directly)
    plain = [w for w in wires if not isinstance(w, tuple)]
    fw = [w for w in wires if isinstance(w, tuple)]
    if plain:
        base = plain[0]
        for w in plain[1:]:
            ops.append(('cx', w, base))
        for (_, fwire) in fw:
            ops.append(('cx', fwire, base))
    else:
        base = fw[0][1]
    for o in ops:
        c.cx(o[1], o[2])
    return (base, k), ops


def _carry_teardown(c, ops):
    for o in reversed(ops):
        c.cx(o[1], o[2])


def _frame(c, f, T, comp_if_zero):
    for w in T:
        c.cx(f, w)
        if comp_if_zero:
            c.x(w)


def rows_forward(c, specs, D):
    debts = []
    for sp in specs:
        cin, ops = _carry_setup(c, sp, D)
        _frame(c, sp.f, sp.T, True)
        dd = R.row_add_debt(c, sp.T, sp.A, cin)
        _frame(c, sp.f, sp.T, True)
        _carry_teardown(c, ops)
        debts.append(dd)
    return debts


def rows_undo(c, specs, debts, D, nscratch=None):
    for sp, dd in zip(reversed(specs), reversed(debts)):
        cin, ops = _carry_setup(c, sp, D)
        _frame(c, sp.f, sp.T, False)
        R.row_add_clean(c, sp.T, sp.A, cin, repay=dd, nscratch=nscratch)
        _frame(c, sp.f, sp.T, False)
        _carry_teardown(c, ops)


def leftover_lsb_terms(specs, D, init_lsb_wire=None, init_lsb_const=0):
    """the final remainder's LSB as XOR of wires and a constant: R0 = init ^ XOR_rows (D_t mod 2).
    exact row with operand LSB at the window bottom contributes d_0 = 1; tail row contributes d_j ^ c_j."""
    k = init_lsb_const
    wires = []
    if init_lsb_wire is not None:
        wires.append(init_lsb_wire)
    for sp in specs:
        if sp.rule is None:
            if sp.T[0] is not None and sp.A[0] == 1:
                # only the row whose window bottom is the register bottom matters for the LSB
                pass
            continue
    return k, wires


def lsb_parity(specs, D, p_min_wire):
    """XOR form of the register-bottom bit after the rows, for a dividend whose bottom bit is 0 before them:
    contributions: the exact row whose window starts at the bottom (D odd), and every tail row (d_j ^ c_j)."""
    k = 0
    lits = []
    for sp in specs:
        if sp.T[0] != p_min_wire:
            continue
        if sp.rule is None:
            k ^= 1                       # d_0 = 1
            continue
        j = sp.j
        dj = d_lit(D, j)
        if dj == 1:
            k ^= 1
        elif dj is not None:
            lits.append(dj[0])
        cst, c1, c2, cs = sp.rule
        k ^= cst
        for cc, i in ((c1, j - 1), (c2, j - 2)):
            if cc:
                l = d_lit(D, i)
                if l == 1:
                    k ^= 1
                elif l is not None:
                    lits.append(l[0])
        if cs:
            lits.append(sp.f)
    # cancel duplicates
    out = []
    for w in lits:
        if w in out:
            out.remove(w)
        else:
            out.append(w)
    return k, out
