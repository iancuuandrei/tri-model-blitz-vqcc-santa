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


def vars_for(P, v):
    u = 2 * P + correction()[(P >> 7) + 2048]
    y, r = main(v + 128, u)
    return [cols(P, 19) + cols(v, 7), cols(y, 22) + cols(v, 7) + cols(r, 2)]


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


@lru_cache(None)
def plan(codes):
    x = np.arange(1, 256, dtype=np.int64)
    k, q, P = frontend(x)
    a = np.array(codes)[k - 7]
    P ^= a
    v = q - 128
    return [[synth(t, (a >> b) & 1) for b in range(2)] for t in vars_for(P, v)]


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


if __name__ == "__main__":
    x = np.arange(1, 256, dtype=np.int64)
    k, q, P = frontend(x)
    target = 2**36 / np.sqrt(x)
    for code in permutations(range(4)):
        p = P ^ np.array(code)[k - 7]
        u = 2 * p + correction()[(p >> 7) + 2048]
        y, r = main(q, u)
        e = y - (target / (1 << k))
        try:
            progs = plan(code)
            print(
                code,
                "min/max",
                e.min().round(2),
                e.max().round(2),
                np.max(abs(e) * 2**24 / (target / (1 << k))).round(2),
                "AND",
                [cost(s) for s in progs],
                [[len(x) for x, t in s] for s in progs],
            )
        except ArithmeticError as er:
            print(code, er)
