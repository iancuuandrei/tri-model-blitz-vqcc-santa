# SPDX-License-Identifier: Apache-2.0
"""Store high scale classes in the low two quotient digits. Synthesize the two partial decoders."""

from front import *

from logic import *
from prefix import compact

from itertools import permutations
from functools import lru_cache


def cols(x, n):
    return [x >> i & 1 for i in range(n)]


def synth(xx, y):
    # Precede the final degree-two system by a few deterministic extra product columns if necessary.
    r = compact(xx, y)
    if r is None:
        raise ArithmeticError("collision")
    w, z, one = r
    x = list(w)
    ps = []
    for f in range(5):
        sets = [()] + [(i,) for i in range(len(x))] + list(combinations(range(len(x)), 2))
        a = solve([one] + x + [x[i] & x[j] for i, j in sets[1 + len(x) :]], z)
        if a is not None:
            terms = [t for j, t in enumerate(sets) if a >> j & 1]
            return ps, terms
        i, j = (f * 2, f * 2 + 1)
        ps.append((i, j))
        x.append(x[i] & x[j])
    raise ArithmeticError("no quadratic")


def cost(p):
    return sum(len(extra) + len(factors(t)[1]) for extra, t in p)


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


