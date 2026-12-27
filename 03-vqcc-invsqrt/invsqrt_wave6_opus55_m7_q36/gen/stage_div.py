# SPDX-License-Identifier: Apache-2.0
"""DIV1 + DIV2 stage for m = 7 (own code).

Input:  delta on X[0..14] (15-bit signed), D = X[15..21] = d's variable bits.
DIV1:   register positions -F1 .. 15 (15 = sign extension, -F1..-1 fresh), rows t = 5 .. -12.
        The final remainder's LSB (register bottom) is a linear function of wires (linear tail rules): erased by
        X-measurement and Z fix-ups, then set to 1 (the implicit midpoint LSB of DIV2's dividend).
DIV2:   dividend V'' = -D1_mid 2^13 on the same 20 wires (V'' bit b = DIV1 position b - F1), top bit complemented.
        Rows t' = 9 .. -8 (operand d 2^t', t' = t - 8), p_min = 0. Final remainder LSB erased the same way:
        it leaves position 0 at zero (a free slot for the HO).
After:  P digits z_t (t = 17..0) at V'' positions t + 2, final sign at 1, position 0 = 0.
"""
from __future__ import annotations

import div7 as DV


class DivStage:
    def __init__(self, c, X, F1=4, rules1=None, rules2=None):
        self.c = c
        self.X = X
        self.D = X[15:22]
        self.F1 = F1
        self.rules1 = rules1
        self.rules2 = rules2

    # ------------------------------------------------------------------ forward
    def div1_forward(self):
        c, X, F1 = self.c, self.X, self.F1
        new = c.alloc(1 + F1)
        Rg = {p: X[p] for p in range(15)}
        Rg[15] = new[0]
        for i, p in enumerate(range(-F1, 0)):
            Rg[p] = new[1 + i]
        self.new1 = new
        c.cx(X[14], Rg[15])
        self.Rg1 = Rg
        self.spec1 = DV.row_specs(Rg, self.D, 5, -12, -F1, self.rules1)
        self.debt1 = DV.rows_forward(c, self.spec1, self.D)
        # erase the leftover LSB (register bottom), then set it to 1
        k, lits = DV.lsb_parity(self.spec1, self.D, Rg[-F1])
        self.lsb1 = (k, lits)
        self._erase_linear(Rg[-F1], k, lits)
        c.x(Rg[-F1])

    def div2_forward(self):
        c, F1 = self.c, self.F1
        R1 = self.Rg1
        Rg = {b: R1[b - F1] for b in range(20)}
        self.Rg2 = Rg
        c.x(Rg[19])                                    # top bit of V'' = NOT s_5
        self.spec2 = DV.row_specs(Rg, self.D, 9, -8, 0, self.rules2)
        self.debt2 = DV.rows_forward(c, self.spec2, self.D)
        k, lits = DV.lsb_parity(self.spec2, self.D, Rg[0])
        k ^= 1                                         # the dividend's LSB was 1
        self.lsb2 = (k, lits)
        self._erase_linear(Rg[0], k, lits)
        # P digits z_t at Rg[t + 2] (t = 17..0), final sign at Rg[1], Rg[0] = 0
        self.zwires = [Rg[t + 2] for t in range(18)]
        self.fwire = Rg[1]
        self.slot = Rg[0]

    def _erase_linear(self, w, k, lits):
        c = self.c
        m = c.hmr(w)
        for l in lits:
            c.z(l, c=m)
        if k:
            c.neg(c=m)

    def _rebuild_linear(self, w, k, lits):
        c = self.c
        for l in lits:
            c.cx(l, w)
        if k:
            c.x(w)

    # ------------------------------------------------------------------ undo
    def div2_undo(self, nscratch=None):
        c = self.c
        Rg = self.Rg2
        k, lits = self.lsb2
        self._rebuild_linear(Rg[0], k, lits)
        DV.rows_undo(c, self.spec2, self.debt2, self.D, nscratch)
        c.x(Rg[19])

    def div1_undo(self, nscratch=None):
        c, X, F1 = self.c, self.X, self.F1
        Rg = self.Rg1
        c.x(Rg[-F1])
        k, lits = self.lsb1
        self._rebuild_linear(Rg[-F1], k, lits)
        DV.rows_undo(c, self.spec1, self.debt1, self.D, nscratch)
        c.cx(X[14], Rg[15])
        c.release(self.new1)
