# SPDX-License-Identifier: Apache-2.0
"""Store high scale classes in the low two quotient digits. Synthesize the two partial decoders."""

from front import *
from h1 import correction
from logic import *
from prefix import compact
from numeric import frontend, main
from itertools import permutations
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
