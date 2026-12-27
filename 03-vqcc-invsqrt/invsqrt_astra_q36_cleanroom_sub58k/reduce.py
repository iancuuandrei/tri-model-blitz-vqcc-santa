# SPDX-License-Identifier: Apache-2.0
"""Group the carry ANF by products of shared controls, with quadratic terminal sums."""

from itertools import permutations, combinations
from h1 import tables
from logic import *
import json
from functools import lru_cache


@lru_cache(None)
def rank(terms):
    return len(factors(terms)[1])


def solve_groups():
    n = 7
    a = tables()[0]
    idx = np.flatnonzero(a != -99)
    data = [sum(int(((v & m) == m)) << int(k) for k, v in enumerate(idx)) for m in range(128)]
    z = sum(int(a[v] & 1) << int(k) for k, v in enumerate(idx))
    low = [m for m in range(128) if m.bit_count() < 3]
    rest = [m for m in range(128) if 3 <= m.bit_count() <= 5]
    rng = np.random.default_rng(128)
    best = 100
    for _ in range(650):
        perm = list(map(int, rng.permutation(n)))

        def tup(m):
            return tuple(j for j in perm if (m >> j) & 1)

        if _ % 3 == 0:
            gs = low + list(sorted(rest, key=lambda m: (m.bit_count(), tup(m))))
        else:
            rng.shuffle(rest)
            gs = low + list(sorted(rest, key=lambda m: m.bit_count()))
        pick = solve([data[i] for i in gs], z)
        if pick is None:
            continue
        used = [g for j, g in enumerate(gs) if (pick >> j) & 1]
        groups = {}
        zeros = [tup(m) for m in used if m.bit_count() <= 2]
        todo = {m for m in used if m.bit_count() > 2}
        paid = set()
        price = rank(tuple(zeros))
        while todo:
            cand = {}
            for m in todo:
                for p in combinations(tup(m), m.bit_count() - 2):
                    cand.setdefault(p, []).append(m)
            p = max(
                cand,
                key=lambda g: (
                    len(cand[g]) / (1 + sum(g[:i] not in paid for i in range(2, len(g) + 1))),
                    g,
                ),
            )
            rem = [tup(m - sum(1 << j for j in p)) for m in cand[p]]
            groups[p] = rem
            todo -= set(cand[p])
            price += 1 + rank(tuple(rem))
            paid.update([p[:i] for i in range(2, len(p) + 1)])
            if price + len(paid) >= best:
                break
        price += len(paid)
        if price < best:
            best = price
            print("C1", best, flush=True)
            out = [zeros, sorted(groups.items())]
            (ROOT / "analysis/grouped.json").write_text(json.dumps(out))


def grouped(c, inputs, target):
    q, terms = json.loads((ROOT / "analysis/grouped.json").read_text())
    plain(c, target, inputs, q)

    def visit(a, control, rows):
        ordered = {}
        for p, t in rows:
            if len(p) == len(a):
                aux = c.alloc()[0]
                plain(c, aux, inputs, t)
                c.ccx(control, aux, target)
                b = c.hmr(aux)
                c.free_([aux])
                plain(c, None, inputs, t, b)
            else:
                ordered.setdefault(p[len(a)], []).append((p, t))
        for i, k in ordered.items():
            w = c.and_compute(control, inputs[i]) if a else inputs[i]
            visit(a + [i], w, k)
            if a:
                c.and_erase(control, inputs[i], w)

    visit([], None, terms)


if __name__ == "__main__":
    solve_groups()
