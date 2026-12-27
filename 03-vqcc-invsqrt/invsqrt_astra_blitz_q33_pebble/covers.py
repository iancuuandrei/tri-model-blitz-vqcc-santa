# SPDX-License-Identifier: Apache-2.0
"""Small, partial Boolean functions represented by exclusive sums of cubes."""

import itertools
from functools import lru_cache
import numpy as np
from logic import factors
from prefix import solve


def weight(n):
    return 0 if n < 2 else 1 if n == 2 else 4 * (n - 2)


def price(terms):
    q = [tuple(i for i in t) for t in terms if len(t) == 2]
    return len(factors(q)[1]) + sum(weight(len(t)) for t in terms if len(t) > 2)


def packed(arr):
    return int.from_bytes(np.packbits(arr), "big")


def cover(X, y, trial=6):
    n = len(X)
    keys = sum(q << i for i, q in enumerate(X))
    a, idx, inv = np.unique(keys, return_index=True, return_inverse=True)
    assert np.all(y == y[idx][inv])
    x = [packed(a >> i & 1) for i in range(n)]
    z = packed(y[idx])
    one = packed(np.ones(len(a), int))
    best = 10**9
    tree = [set() for _ in range(n + 1)]
    for i in range(n + 1):
        tree[i] = list(itertools.combinations(range(n), i))
    rng = np.random.default_rng(20261225)
    for count in range(trial):
        items = sum(tree, [])
        for polarity in range(1 << n):
            q = [v ^ (one if polarity >> i & 1 else 0) for i, v in enumerate(x)]
            values = {(): one}
            for c in items[1:]:
                values[c] = values[c[:-1]] & q[c[-1]]
            picked = solve([values[t] for t in items], z)
            if picked is None:
                continue
            terms = [a for i, a in enumerate(items) if picked >> i & 1]
            score = price(terms)
            if score < best:
                best = score
                saved = dict(price=int(score), polarity=polarity, terms=terms)
        for group in tree:
            rng.shuffle(group)
        if best < 3:
            break
    return saved


def emit(c, target, signals, spec, dirty, mcx):
    from logic import plain

    p = spec["polarity"]
    neg = [x for i, x in enumerate(signals) if p >> i & 1]
    c.flip(neg)
    small = [item for item in spec["terms"] if len(item) <= 2]
    plain(c, target, signals, small)
    for m in spec["terms"]:
        if len(m) > 2:
            mcx(c, [signals[i] for i in m], target, dirty)
    c.flip(neg)


def search():
    import narrow35 as N
    import json
    from core import ROOT

    specs = {}

    def add(name, inputs, out):
        r = cover(inputs, out)
        specs[name] = r
        print(name, r["price"], flush=True)

    def learn(c, t, goal, inputs, dirty):
        key = ".".join(goal) + "_" + "_".join(inputs)
        if key in specs:
            return
        full = N.truth()
        y = full[goal[0]].copy()
        for g in goal[1:]:
            y ^= full[g]
        add(key, [full[k] for k in inputs], y)

    N.toggle = learn
    N.rotate35 = lambda *args: None  # Learn the ring functions independently below.
    N.make35(json.loads((ROOT / "analysis/oriented135.json").read_text()))
    k = np.repeat(np.arange(11), 4)
    a = np.tile(np.array([0, 1, 0, 1]), 11)
    b = np.tile(np.array([0, 0, 1, 1]), 11)
    for j in range(10):
        y = np.where(k == j + 1, 1, np.where(k > j + 1, b, 0))
        v = np.where(k <= j, a, 0)
        x = [k >> i & 1 for i in range(4)] + [a, b]
        for kind, bits in zip("hld", [y, y ^ v, v]):
            add(f"{j}_{kind}", x, bits)
    (ROOT / "analysis/cover35.json").write_text(json.dumps(specs, indent=2))


if __name__ == "__main__":
    search()
