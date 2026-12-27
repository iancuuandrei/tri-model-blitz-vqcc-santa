# SPDX-License-Identifier: Apache-2.0
"""A reversible, ordered Chien-root compactor and an isolated resource experiment."""
from itertools import combinations
from math import comb
from pathlib import Path
import json
from check import TestMachine, read_words
from synth import Circuit


class Compactor:
    """Store 1-based root addresses in order. A zero slot is empty.

    The one-hot cursor holds the count so far. XORing its prefix parities
    into the address bank both before and after a controlled rotation
    selects exactly one destination when the count advances.
    """
    def __init__(self, c, capacity=35, width=12):
        self.c = c
        self.cursor = c.alloc(capacity+1)
        self.slots = [c.alloc(width) for _ in range(capacity)]
        c.flip(self.cursor[:1])

    def record(self, addr):
        c, cur = self.c, self.cursor
        for k, word in enumerate(self.slots):
            if k:
                c.cx(cur[k-1], cur[k])
            for i, q in enumerate(word):
                if addr & (1 << i):
                    c.cx(cur[k], q)
        for k in reversed(range(1, len(self.slots))):
            c.cx(cur[k-1], cur[k])

    def step(self, address, root, reverse=False):
        assert 1 <= address < 1 << len(self.slots[0])
        self.record(address)
        order = range(len(self.slots))
        for k in (order if reverse else reversed(order)):
            self.c.swap_if(root, [self.cursor[k]], [self.cursor[k+1]])
        self.record(address)

    def finish(self):
        self.c.flip(self.cursor[:1])
        self.c.release(self.cursor, *self.slots)


def exhaustive_positions():
    # All position sets of size at most four. The simulator tests the real
    # CX and CSWAP stream, and checks its inverse including every cursor bit.
    m, t = 15, 4
    cases = [subset for n in range(t+1) for subset in combinations(range(1, m+1), n)]
    sim = TestMachine(len(cases))
    c = Circuit(sim)
    flags = c.alloc(m)
    for i, subset in enumerate(cases):
        for j in subset:
            sim.bits[f'q{flags[j-1]}'] |= 1 << i
    before = sim.bits.copy()
    bank = Compactor(c, t, 4)
    for j in range(1, m+1):
        bank.step(j, flags[j-1])
    for i, subset in enumerate(cases):
        assert read_words(sim, bank.slots, i) == [*subset]+[0]*(t-len(subset))
        assert read_words(sim, [bank.cursor], i) == [1 << len(subset)]
    for j in reversed(range(1, m+1)):
        bank.step(j, flags[j-1], True)
    bank.finish()
    assert all(v == before.get(q, 0) for q, v in sim.bits.items())
    assert sim.phase == 0 and sum(c.cost.values()) == 2*m*t
    assert len(cases) == sum(comb(m, k) for k in range(t+1))
    return len(cases)


def cost():
    # Same 71 words as at the phase stage of the actual decoder.
    # No position lists, Fourier transforms or Forney arithmetic charged here.
    c = Circuit(None)
    polynomials = c.alloc(71*12)
    bank = Compactor(c)
    for reverse in (False, True):
        for j in (reversed(range(1, 4096)) if reverse else range(1, 4096)):
            c.stage = 'zero_tests'
            with c.zero(polynomials[:12]) as root:
                c.stage = 'controlled_rotations'
                bank.step(j, root, reverse)
    bank.finish()
    return dict(width=c.peak, stages=dict(c.cost), toffoli=sum(c.cost.values()),
                scope='Ordered address capture and inverse, two scans, no Forney arithmetic',
                small_exhaustive_patterns=exhaustive_positions())


if __name__ == '__main__':
    result = cost()
    print(result)
    Path('slots.json').write_text(json.dumps(result, indent=2)+'\n')
