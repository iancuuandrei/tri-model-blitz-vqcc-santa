# SPDX-License-Identifier: Apache-2.0
"""Deterministic seed windows, independent of the production selector and solvers."""
from pathlib import Path
from random import Random

R37 = Path(__file__).resolve().parents[2] / "meta_flip_37"
MASK = (1 << 64) - 1


def sources():
    for path in sorted((R37 / "seeds").glob("*.txt")):
        data = list(map(int, path.read_text().split()))
        assert len(data) == 4 + 3 * data[3]
        yield path.name.split("_")[0], list(zip(*[iter(data[4:])] * 3, strict=True))
    data = list(map(int, (R37 / "results/universal_bank.dat").read_text().split()))
    assert len(data) == 1 + 3 * 166 * data[0] and data[0] == 50
    for start in range(1, len(data), 3 * 166):
        yield "lift", list(zip(*[iter(data[start:start + 3 * 166])] * 3, strict=True))


def clustered(terms, k, seed):
    # R37's dependence and anchor score. Materialize spans as sets here.
    def draw():
        nonlocal seed
        seed ^= (seed << 13) & MASK
        seed ^= seed >> 7
        seed ^= (seed << 17) & MASK
        return seed

    light = draw() % 3
    anchor = draw() % len(terms)
    remaining = list(range(len(terms)))
    chosen = []
    spans = [{0} for _ in range(3)]
    for p in range(k):
        best, high = anchor, -1
        if p:
            for i in remaining:
                score = draw() & 15
                for a, v in enumerate(terms[i]):
                    if v in spans[a]:
                        score += 5 if a == light else 21
                    if v == terms[anchor][a]:
                        score += 4
                if score > high:
                    best, high = i, score
        remaining.remove(best)
        chosen.append(terms[best])
        for space, v in zip(spans, terms[best]):
            if v not in space:
                space.update([x ^ v for x in space])
    return chosen


def dimensions(window):
    def rank(col):
        pivots = {}
        for v in col:
            while v:
                p = v.bit_length()
                if p not in pivots:
                    pivots[p] = v
                    break
                v ^= pivots[p]
        return len(pivots)
    return tuple(sorted(map(rank, zip(*window))))


def windows():
    rng = Random(380019)
    for family, terms in sources():
        for k in range(10, 15):
            for method, window in [
                ("cluster", clustered(terms, k, rng.getrandbits(64) | 1)),
                ("random", rng.sample(terms, k)),
            ]:
                a, b, d = dimensions(window)
                yield family, method, k, (a, b, d), (a + b > 13 or a * b > 63), window


def pool(path):
    # Small, separate diagnostic on chair-supplied perturbed parents. This
    # never reads held-out results or calls a selector/solver implementation.
    rng = Random(38942)
    with path.open() as f:
        for i, line in enumerate(f):
            family, step, _, size, raw = line.split(maxsplit=4)
            if int(step) == 0 or i % 10:
                continue
            terms = list(zip(*[iter(map(int, raw.split()))] * 3, strict=True))
            assert len(terms) == int(size)
            k = rng.randrange(10, 15)
            w = clustered(terms, k, rng.getrandbits(64) | 1)
            a, b, d = dimensions(w)
            yield family, "pool", k, (a, b, d), (a + b > 13 or a * b > 63), w
