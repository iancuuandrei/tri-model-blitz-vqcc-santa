# SPDX-License-Identifier: Apache-2.0
"""Quadratic forms reduced to products of affine terms."""

from functools import lru_cache
from itertools import combinations
import numpy as np
from prefix import solve
from core import *


def factors(terms):
    linear = set()
    pairs = set()
    for t in terms:
        if len(t) == 2:
            pairs.add(tuple(sorted(t)))
        else:
            linear.add(t[0] if t else -1)
    products = []
    while pairs:
        i, j = min(pairs)
        a = sorted({x + y - j for x, y in pairs if j in (x, y)})
        b = sorted({x + y - i for x, y in pairs if i in (x, y)})
        for u in a:
            for v in b:
                if u == v:
                    linear.symmetric_difference_update([u])
                else:
                    pairs.symmetric_difference_update([(min(u, v), max(u, v))])
        products.append((a, b))
    return sorted(linear), products


def evaluate(c, inputs, a, b, fn):
    # Row reduction puts two independent forms on distinct borrowed inputs.
    a, b = set(a), set(b)
    if not (a - b):
        a, b = b, a
    assert a - b
    i = min(a - b)
    j = min(b)
    A, B = inputs[i], inputs[j]
    seq = [(inputs[k], A) for k in sorted(a - {i})] + [(inputs[k], B) for k in sorted(b - {j})]
    for x, y in seq:
        c.cx(x, y)
    fn(A, B)
    for x, y in reversed(seq):
        c.cx(x, y)


def plain(c, target, inputs, terms, phase=None):
    lin, prod = factors(terms)
    for j in lin:
        if phase is None:
            c.xor(target, ONE if j < 0 else inputs[j])
        elif j < 0:
            c.neg(phase)
        else:
            c.z(inputs[j], phase)
    for a, b in prod:
        evaluate(
            c,
            inputs,
            a,
            b,
            lambda x, y: c.ccx(x, y, target) if phase is None else c.cz(x, y, phase),
        )
