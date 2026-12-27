# SPDX-License-Identifier: Apache-2.0
"""Minimal kickmix circuit kit for the invsqrt generator (own code).

Circ holds a flat op list (codes as in qhdl_bitsim), a pool of scratch wires and a classical-bit counter.
Wires are plain ints (q0..q{nq-1}); x lives on q0..q21. Gates:
  x cx ccx cswap swap z cz ccz neg zpow hmr push/pop
Every gate takes an optional classical condition `c` (bit index, emitted as `if bN`).
Helpers: and_(a, b, t) (t ^= a&b), and_erase(a, b, t) (HMR t + CZ a b if m), regions (tags kept for profiling).
"""
from __future__ import annotations

import os
import sys
from fractions import Fraction

QHDL = os.environ.get('QHDL_SCRIPTS', r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts')
sys.path.insert(0, QHDL)
import qhdl_bitsim as B  # noqa: E402

NAMES = {B.C_X: 'X', B.C_CX: 'CX', B.C_CCX: 'CCX', B.C_Z: 'Z', B.C_CZ: 'CZ', B.C_CCZ: 'CCZ', B.C_SWAP: 'SWAP',
         B.C_CSWAP: 'CSWAP', B.C_HMR: 'HMR', B.C_NEG: 'NEG', B.C_ZPOW: 'Z_POW', B.C_PUSH: 'PUSH_CONDITION',
         B.C_POP: 'POP_CONDITION', B.C_BINV: 'BIT_INVERT'}


class WireError(Exception):
    pass


class Circ:
    def __init__(self, nq=35, nx=22):
        self.nq = nq
        self.nx = nx
        self.ops = []          # tuples (code, qubits, bit, cond, angle_units)
        self.nbits = 0
        self.free = list(range(nx, nq))   # zero scratch wires (LIFO)
        self.tags = []         # (op index, name)
        self.cstack = []

    # ---------------------------------------------------------------- wires
    def alloc(self, n=1):
        if len(self.free) < n:
            raise WireError(f'need {n} free wires, have {len(self.free)}: {self.free}')
        out = [self.free.pop() for _ in range(n)]
        return out

    def alloc1(self):
        return self.alloc(1)[0]

    def release(self, ws):
        for w in ws:
            if w in self.free:
                raise WireError(f'double release of q{w}')
            self.free.append(w)

    def nfree(self):
        return len(self.free)

    def tag(self, name):
        self.tags.append((len(self.ops), name))

    # ---------------------------------------------------------------- gates
    def _op(self, code, qs=(), bit=-1, c=None, angle=0):
        for qq in qs:
            assert 0 <= qq < self.nq, (code, qs)
        assert len(set(qs)) == len(qs), (NAMES.get(code), qs)
        self.ops.append((code, tuple(qs), bit, -1 if c is None else c, angle))

    def x(self, a, c=None):
        self._op(B.C_X, (a,), c=c)

    def cx(self, a, b, c=None):
        self._op(B.C_CX, (a, b), c=c)

    def ccx(self, a, b, t, c=None):
        self._op(B.C_CCX, (a, b, t), c=c)

    def cswap(self, s, a, b, c=None):
        self._op(B.C_CSWAP, (s, a, b), c=c)

    def swap(self, a, b, c=None):
        self._op(B.C_SWAP, (a, b), c=c)

    def z(self, a, c=None):
        self._op(B.C_Z, (a,), c=c)

    def cz(self, a, b, c=None):
        self._op(B.C_CZ, (a, b), c=c)

    def ccz(self, a, b, t, c=None):
        self._op(B.C_CCZ, (a, b, t), c=c)

    def neg(self, c=None):
        self._op(B.C_NEG, (), c=c)

    def zpow(self, a, half_turns, c=None):
        fr = Fraction(half_turns)
        units = int(round(fr * (1 << 63))) % (1 << 64)
        self._op(B.C_ZPOW, (a,), c=c, angle=units)

    def zpow_units(self, a, units, c=None):
        self._op(B.C_ZPOW, (a,), c=c, angle=int(units) % (1 << 64))

    def hmr(self, a, c=None):
        b = self.nbits
        self.nbits += 1
        self._op(B.C_HMR, (a,), bit=b, c=c)
        return b

    def push(self, bit):
        self._op(B.C_PUSH, (), c=bit)
        self.cstack.append(bit)

    def pop(self):
        self._op(B.C_POP, ())
        self.cstack.pop()

    def binv(self, bit, c=None):
        self._op(B.C_BINV, (), bit=bit, c=c)

    # ---------------------------------------------------------------- helpers
    def and_(self, a, b, t, c=None):
        """t ^= a & b (t assumed 0 when used as a temporary AND)."""
        self.ccx(a, b, t, c)

    def and_erase(self, a, b, t):
        """erase t == a & b by X-measurement and the conditioned CZ (0 Toffolis)."""
        m = self.hmr(t)
        self.cz(a, b, c=m)
        return m

    def erase_known(self, t, phase_fn):
        """erase t by X-measurement; phase_fn(m) must apply (-1)^(m * value(t)) given the bit m."""
        m = self.hmr(t)
        phase_fn(m)
        return m

    # ---------------------------------------------------------------- output
    def to_qhdl(self):
        out = []
        for (code, qs, bit, cond, angle) in self.ops:
            out.append(B.Op(code, qs, bit, cond, angle, ''))
        return out

    def kmx_lines(self):
        lines = [f'APPEND_TO_REGISTER q{i} r0' for i in range(self.nx)]
        lines.append('REGISTER r0 "x"')
        for (code, qs, bit, cond, angle) in self.ops:
            nm = NAMES[code]
            if code == B.C_ZPOW:
                fr = Fraction(angle, 1 << 63)
                if fr > 1:
                    fr -= 2
                s = f'Z_POW q{qs[0]} {_frac_str(fr)}'
            elif code == B.C_HMR:
                s = f'HMR q{qs[0]} b{bit}'
            elif code == B.C_PUSH:
                s = f'PUSH_CONDITION if b{cond}'
                lines.append(s)
                continue
            elif code == B.C_POP:
                lines.append('POP_CONDITION')
                continue
            elif code == B.C_BINV:
                s = f'BIT_INVERT b{bit}'
            elif code == B.C_NEG:
                s = 'NEG'
            else:
                s = nm + ' ' + ' '.join(f'q{w}' for w in qs)
            if cond >= 0:
                s += f' if b{cond}'
            lines.append(s)
        return lines

    def write_kmx(self, path):
        with open(path, 'w', newline='\n') as f:
            f.write('\n'.join(self.kmx_lines()) + '\n')

    def stats(self):
        n_t = sum(1 for o in self.ops if o[0] in B.TOFFOLI_LIKE)
        return dict(ops=len(self.ops), toffoli_static=n_t, bits=self.nbits)


def _frac_str(fr):
    """exact decimal for a dyadic fraction (kickmix parses decimals exactly)."""
    fr = Fraction(fr)
    if fr.denominator == 1:
        return str(fr.numerator)
    num, den = fr.numerator, fr.denominator
    assert den & (den - 1) == 0
    sign = '-' if num < 0 else ''
    num = abs(num)
    ip, rem = divmod(num, den)
    digits = []
    while rem:
        rem *= 10
        dgt, rem = divmod(rem, den)
        digits.append(str(dgt))
    return f'{sign}{ip}.' + ''.join(digits)


# ==================================================================== simulation bridge
class Sim:
    """qhdl BitSim over all legal x (or given rows) for a Circ; snapshots of registers by name."""

    def __init__(self, circ: Circ, rows=None, outcome=1, count_toffoli=True):
        self.c = circ
        self.bs = B.BitSim(circ.to_qhdl(), rows=rows, num_qubits=circ.nq, x_qubits=list(range(circ.nx)),
                           outcome=outcome, count_toffoli=count_toffoli)

    def run(self, stop=None):
        self.bs.run(stop=stop)
        return self

    def wire(self, w):
        import numpy as np
        return B.unpack_bits(self.bs.q[w], self.bs.n).astype(np.int64)

    def reg(self, wires, signed=False):
        """integer value of a little-endian register (list of wires; None entries = 0)."""
        import numpy as np
        v = np.zeros(self.bs.n, np.int64)
        for i, w in enumerate(wires):
            if w is None:
                continue
            v |= self.wire(w) << i
        if signed:
            nb = len(wires)
            v = np.where(v >= (1 << (nb - 1)), v - (1 << nb), v)
        return v

    def sign_any(self):
        return bool(self.bs.sign.any())

    def zero_except(self, keep):
        keep = set(keep)
        bad = [w for w in range(self.c.nq) if w not in keep and self.bs.q[w].any()]
        return bad

    def mean_toffoli(self):
        return self.bs.toffoli_rows / self.bs.n


def set_wires(sim, assign):
    """sim: Sim; assign: {wire: int array (0/1) over rows} -> overwrite the BitSim wire bitsets."""
    for w, vals in assign.items():
        sim.bs.q[w] = B.pack_bits(vals.astype(bool))


def set_reg(sim, wires, values):
    import numpy as np
    for i, w in enumerate(wires):
        sim.bs.q[w] = B.pack_bits(((values >> i) & 1).astype(bool))
