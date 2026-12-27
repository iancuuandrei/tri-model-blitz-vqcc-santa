# SPDX-License-Identifier: Apache-2.0
"""DIV1 (delta / d) and DIV2 (q1 / d) for m = 6, non-restoring rows on one 22-wire register (own code).

Register Rg: dict absolute position -> wire. d = 2^7 + 2 A + 1, A = (a1..a6) on wires D[0..5].
Row t (frame control = sign wire Rg[t+9]):
  exact (t >= p_min): window Rg[t..t+8], operand [1, a1..a6, 1, 0], carry-in 0
  tail  (t <  p_min, j = p_min - t): window Rg[p_min..t+8], operand d >> j = [a_j..a6, 1, 0], carry-in d_{j-1}
Forward: complement window iff frame == 0, add with measured carries (debts), complement back.
Undo:   complement window iff frame == 1, clean add repaying the debts, complement back.
DIV1: positions -5..16, rows t = 7..-12 (p_min -5). The leftover at -5 is the constant 1 (telescoping round carries).
DIV2: the same wires read as two's complement of q1f (b = NOT sign), positions -13..8, rows t = -1..-20 (p_min -13);
      leftover at -13 is the constant 0 (freed); the final sign stays (information).
"""
from __future__ import annotations

import rows as R


def row_specs(Rg, D, t_hi, t_lo, p_min):
    out = []
    for t in range(t_hi, t_lo - 1, -1):
        f = Rg[t + 9]
        if t >= p_min:
            T = [Rg[p] for p in range(t, t + 9)]
            A = [1] + [(a, 0) for a in D] + [1, None]
            cin = None
        else:
            j = p_min - t
            T = [Rg[p] for p in range(p_min, t + 9)]
            A = [(D[i - 1], 0) for i in range(j, 7)] + [1, None]
            cin = 1 if j == 1 else (D[j - 2], 0)
        assert len(A) == len(T), (t, len(A), len(T))
        out.append((t, f, T, A, cin))
    return out


def _frame0(c, f, T):
    for w in T:
        c.cx(f, w)
        c.x(w)


def _frame1(c, f, T):
    for w in T:
        c.cx(f, w)


def rows_forward(c, specs):
    debts = []
    for (t, f, T, A, cin) in specs:
        _frame0(c, f, T)
        d = R.row_add_debt(c, T, A, cin)
        _frame0(c, f, T)
        debts.append(d)
    return debts


def rows_undo(c, specs, debts, nscratch=None):
    for (t, f, T, A, cin), d in zip(reversed(specs), reversed(debts)):
        _frame1(c, f, T)
        R.row_add_clean(c, T, A, cin, repay=d, nscratch=nscratch)
        _frame1(c, f, T)


class Div12:
    """Layout and stage operations for DIV1 + DIV2 given delta on X[0..15] and D = X[16..21]."""

    def __init__(self, c, X):
        self.c = c
        self.X = X
        self.D = X[16:22]

    def div1_forward(self):
        c, X = self.c, self.X
        new = c.alloc(6)
        Rg = {p: X[p] for p in range(16)}
        Rg[16] = new[0]
        for i, p in enumerate(range(-5, 0)):
            Rg[p] = new[1 + i]
        c.cx(X[15], Rg[16])                 # sign extension of delta
        self.Rg1 = Rg
        self.spec1 = row_specs(Rg, self.D, 7, -12, -5)
        self.debt1 = rows_forward(c, self.spec1)
        # digits s_t at t+9 (t = 7..-12), final sign at -4, leftover (const 1) at -5

    def div2_forward(self):
        c = self.c
        R1 = self.Rg1
        # DIV2 position p <-> DIV1 position p + 8 ; complement the b's (DIV1 positions -4..15)
        for p in range(-4, 16):
            c.x(R1[p])
        Rg = {p: R1[p + 8] for p in range(-13, 9)}
        self.Rg2 = Rg
        self.spec2 = row_specs(Rg, self.D, -1, -20, -13)
        self.debt2 = rows_forward(c, self.spec2)
        # digits s'_t at t+9 (positions 8..-11), final sign at -12, leftover (const 0) at -13
        self.P_digits = [Rg[i - 11] for i in range(20)]   # z_i (weight 2^i) = s'_{i-20} at position i-11
        self.sf2 = Rg[-12]
        self.zero2 = Rg[-13]

    def div2_undo(self, nscratch=None):
        c = self.c
        rows_undo(c, self.spec2, self.debt2, nscratch)
        for p in range(-4, 16):
            c.x(self.Rg1[p])

    def div1_undo(self, nscratch=None):
        c, X = self.c, self.X
        rows_undo(c, self.spec1, self.debt1, nscratch)
        Rg = self.Rg1
        c.cx(X[15], Rg[16])
        c.release([Rg[16]] + [Rg[p] for p in range(-5, 0)])
