# SPDX-License-Identifier: Apache-2.0
"""MAIN: Y = N / d with N = 2^27 + N_reg, in place on a 24-wire field (own code).

Field positions 0..23. Input: N_reg (21-bit two's complement) on positions 0..20; positions 21..23 are fresh wires
loaded with the sign extension. Everything is computed mod 2^24 (2^27 vanishes).
Rows (non-restoring, operand d 2^t):
  t = 18, 17 : always subtract (constant frames); windows 18..23 / 17..23 (operand truncated at the field top)
  t = 16, 15, 14 : frames y3, y4, y5 from logic on (d wires, field top bits) (XAGs: pre-row compute, post-row erase)
  t = 13 .. 0 : regular rows, frame = field[t + 10], window t .. t+9
  t = -1 .. -7 : tail rows, window 0 .. t+9, operand d >> j plus a linear tail carry rule
After: digits y6..y26 at positions 23..3, final sign y27 at 2, remainder bits at 0, 1.
"""
from __future__ import annotations

import rows as R
import div7 as DV
import xag_emit as XE


def d_lit(D, i):
    return DV.d_lit(D, i)


class MainStage:
    def __init__(self, c, reg21, D, frames, tail_rules=None):
        """frames: dict i -> {'pre': (names, circ), 'post': (names, circ)} for i = 3, 4, 5."""
        self.c = c
        self.D = D
        self.frames = frames
        self.tail_rules = tail_rules
        assert len(reg21) == 21
        self.reg21 = list(reg21)

    def _lits(self, names):
        out = []
        for nm in names:
            if nm[0] == 'r':
                out.append((self.F[int(nm[1:])], 0))
            elif nm[0] == 'A':
                out.append((self.D[int(nm[1:])], 0))
            else:
                raise ValueError(nm)
        return out

    def _specs(self):
        F, D = self.F, self.D
        specs = []
        # folded rows
        for t, frame in ((18, ('const', 0)), (17, ('const', 0)), (16, ('logic', 3)), (15, ('logic', 4)),
                         (14, ('logic', 5))):
            T = [F[p] for p in range(t, 24)]
            A = [d_lit(D, i) for i in range(0, 24 - t)]
            if 24 - t > 9:
                A = A[:9] + [None] * (24 - t - 9)
            specs.append(dict(t=t, frame=frame, T=T, A=A, cin=None, rule=None, j=0))
        for t in range(13, -1, -1):
            T = [F[p] for p in range(t, t + 10)]
            A = [d_lit(D, i) for i in range(0, 9)] + [None]
            specs.append(dict(t=t, frame=('wire', F[t + 10]), T=T, A=A, cin=None, rule=None, j=0))
        for t in range(-1, -8, -1):
            j = -t
            T = [F[p] for p in range(0, t + 10)]
            A = [d_lit(D, i) for i in range(j, 9)] + [None]
            assert len(A) == len(T)
            rule = (self.tail_rules[j - 1] if self.tail_rules and j - 1 < len(self.tail_rules) else DV.ROUND)
            specs.append(dict(t=t, frame=('wire', F[t + 10]), T=T, A=A, cin=None, rule=rule, j=j))
        return specs

    # ------------------------------------------------------------------ helpers
    def _cin(self, sp):
        if sp['rule'] is None:
            return None, []
        fake = DV.RowSpec(sp['t'], sp['frame'][1], sp['T'], sp['A'], sp['rule'], sp['j'])
        return DV._carry_setup(self.c, fake, self.D)

    def _frame_apply(self, sp, fw, comp_if_zero):
        c = self.c
        kind = sp['frame'][0]
        for w in sp['T']:
            if kind == 'const':
                # constant frame 0: complement iff comp_if_zero
                if comp_if_zero:
                    c.x(w)
            else:
                c.cx(fw, w)
                if comp_if_zero:
                    c.x(w)

    def _top_none(self, A):
        """the adders require A[-1] None; XOR a non-None top operand bit in directly (sum only)."""
        return A[-1] is not None

    # ------------------------------------------------------------------ forward / undo
    def forward(self):
        c = self.c
        new = c.alloc(3)
        self.new = new
        self.F = {p: self.reg21[p] for p in range(21)}
        for i, w in enumerate(new):
            self.F[21 + i] = w
            c.cx(self.reg21[20], w)
        self.specs = self._specs()
        self.debts = []
        for sp in self.specs:
            fw = None
            if sp['frame'][0] == 'logic':
                i = sp['frame'][1]
                fw = c.alloc1()
                names, circ = self.frames[i]['pre']
                temps = c.alloc(circ['k'])
                XE.compute(c, circ, self._lits(names), fw, temps)
                c.release(temps)
            elif sp['frame'][0] == 'wire':
                fw = sp['frame'][1]
            cin, ops = self._cin(sp)
            self._frame_apply(sp, fw, True)
            T, A = sp['T'], list(sp['A'])
            if A[-1] is not None:
                R._xor_into(c, A[-1], T[-1])
                A[-1] = None
            dd = R.row_add_debt(c, T, A, cin)
            self._frame_apply(sp, fw, True)
            DV._carry_teardown(c, ops)
            self.debts.append(dd)
            if sp['frame'][0] == 'logic':
                i = sp['frame'][1]
                names, circ = self.frames[i]['post']
                temps = c.alloc(circ['k'])
                XE.erase(c, circ, self._lits(names), fw, temps)
                c.release(temps)
                c.release([fw])
        # digits: y_(19-t) at F[t+10] for t = 13..-7, final sign at F[2]

    def undo(self, nscratch=None):
        c = self.c
        for sp, dd in zip(reversed(self.specs), reversed(self.debts)):
            fw = None
            if sp['frame'][0] == 'logic':
                i = sp['frame'][1]
                fw = c.alloc1()
                names, circ = self.frames[i]['post']
                temps = c.alloc(circ['k'])
                XE.compute(c, circ, self._lits(names), fw, temps)
                c.release(temps)
            elif sp['frame'][0] == 'wire':
                fw = sp['frame'][1]
            cin, ops = self._cin(sp)
            self._frame_apply(sp, fw, False) if sp['frame'][0] != 'const' else self._frame_const_undo(sp)
            T, A = sp['T'], list(sp['A'])
            topx = A[-1]
            if topx is not None:
                A[-1] = None
            R.row_add_clean(c, T, A, cin, repay=dd, nscratch=nscratch)
            if topx is not None:
                R._xor_into(c, topx, T[-1])
            self._frame_apply(sp, fw, False) if sp['frame'][0] != 'const' else self._frame_const_undo(sp)
            DV._carry_teardown(c, ops)
            if sp['frame'][0] == 'logic':
                i = sp['frame'][1]
                names, circ = self.frames[i]['pre']
                temps = c.alloc(circ['k'])
                XE.erase(c, circ, self._lits(names), fw, temps)
                c.release(temps)
                c.release([fw])
        for w in self.new:
            c.cx(self.reg21[20], w)
        c.release(self.new)

    def _frame_const_undo(self, sp):
        """undo of an always-subtract row: add back (no complement)."""
        return

    def digit_wires(self):
        return {19 - t: self.F[t + 10] for t in range(13, -8, -1)}
