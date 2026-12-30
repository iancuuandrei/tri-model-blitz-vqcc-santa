# SPDX-License-Identifier: Apache-2.0
"""Boolean projection primitives."""
from core import *
from logic import *
from functools import lru_cache

def cols(x, n):
    return [x >> i & 1 for i in range(n)]


def cheby(c, bits, tgt, p, phase=None):
    extra, terms = p
    start = len(c.ops)
    xs = bits[:]
    for i, j in extra:
        xs.append(c.and_compute(xs[i], xs[j]))
    inv = c.mirror(c.ops[start:])
    plain(c, tgt, xs, terms, phase)
    c.ops.extend(inv)
    c.free_(xs[len(bits) :])
