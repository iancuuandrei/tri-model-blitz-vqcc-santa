# SPDX-License-Identifier: Apache-2.0
"""Early MAIN digits as Boolean functions of the divisor and the next stored digit (exact on all legal x).

In the record-like division N = 2^27 + U by d = 257 + 2v, the field stores the complemented quotient bits
~y_j at reg[2 + j]. On every legal input, ~y21 is a function of (v, ~y20) and ~y20 of (v, ~y19). The two top stored
digits can therefore leave the field once the next digit exists, and be rebuilt when they are needed again.

The functions are tabulated from the exact arithmetic model on all 3,133,452 inputs (analysis/bm_word.npz) and
realised as exclusive sums of products. An exact minimum-AND program (vendor CEGAR solver) replaces the cover when
one has been found (analysis/early_cegar_<name>.json).
"""
import json
import os
import sys
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(ROOT, 'base_astra'))

from core import ONE  # noqa: E402
import covers  # noqa: E402
from logic import plain  # noqa: E402

DIGIT = {'y21': (21, 20), 'y20': (20, 19)}  # target digit, conditioning digit
VBITS = {'y21': (1, 2, 3, 4, 5, 6), 'y20': (0, 1, 2, 3, 4, 5, 6)}  # divisor bits each function reads


@lru_cache(None)
def table(name):
    j, l = DIGIT[name]
    D = np.load(os.path.join(ROOT, 'analysis', 'bm_word.npz'))
    y, v = D['y'], D['v'].astype(np.int64)
    X = [((v >> i) & 1).astype(np.int64) for i in VBITS[name]] + [1 - ((y >> l) & 1)]   # stored polarity ~y_l
    t = 1 - ((y >> j) & 1)                                                           # stored polarity ~y_j
    return X, t


@lru_cache(None)
def cover_spec(name):
    cache = os.path.join(ROOT, 'analysis', f'cover7_{name}.json')
    if os.path.exists(cache):
        return json.load(open(cache))
    X, t = table(name)
    spec = covers.cover(X, t, trial=6)
    spec = dict(price=int(spec['price']), polarity=int(spec['polarity']), terms=[list(map(int, a)) for a in spec['terms']])
    json.dump(spec, open(cache, 'w'))
    return spec


def check_spec(name, spec):
    X, t = table(name)
    p = spec['polarity']
    Xp = [x ^ ((p >> i) & 1) for i, x in enumerate(X)]
    out = np.zeros_like(t)
    for term in spec['terms']:
        m = np.ones_like(t)
        for i in term:
            m &= Xp[i]
        out ^= m
    return int(np.sum(out != t))


def mcx(c, controls, target, dirty):
    """XOR the AND of controls into target; clean temporaries when free, else borrowed dirty lines."""
    n = len(controls)
    if n == 1:
        c.cx(controls[0], target)
        return
    if n == 2:
        c.ccx(controls[0], controls[1], target)
        return
    if c.free:
        a, b, *rest = controls
        t = c.and_compute(a, b)
        mcx(c, [t] + rest, target, dirty)
        c.and_erase(a, b, t)
        return
    assert len(dirty) >= n - 2 and not set(dirty) & set(controls + [target])
    for _ in range(2):
        for i in range(n - 1, 1, -1):
            c.ccx(controls[i], dirty[i - 2], target if i == n - 1 else dirty[i - 1])
        c.ccx(controls[0], controls[1], dirty[0])
        for i in range(2, n - 1):
            c.ccx(controls[i], dirty[i - 2], dirty[i - 1])


def emit_digit(c, name, target, v, nxt, dirty=()):
    """target ^= ~y_j(v, ~y_l); signals: v0..v6, the stored next digit."""
    spec = cover_spec(name)
    signals = [v[i] for i in VBITS[name]] + [nxt]
    p = spec['polarity']
    neg = [x for i, x in enumerate(signals) if p >> i & 1]
    c.flip(neg)
    small = [item for item in spec['terms'] if len(item) <= 2]
    plain(c, target, signals, small)
    for m in spec['terms']:
        if len(m) > 2:
            mcx(c, [signals[i] for i in m], target, list(dirty))
    c.flip(neg)


if __name__ == '__main__':
    for nm in DIGIT:
        s = cover_spec(nm)
        print(nm, 'price', s['price'], 'terms', len(s['terms']), 'max degree', max(len(a) for a in s['terms']),
              'errors', check_spec(nm, s))
