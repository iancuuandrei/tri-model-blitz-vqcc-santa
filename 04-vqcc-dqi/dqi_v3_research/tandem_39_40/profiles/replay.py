# SPDX-License-Identifier: Apache-2.0
"""Independent replay. Uses direct counts on subsets and explicit rank-one deletions."""
import hashlib
import itertools
import json
from pathlib import Path


def dimension(values):
    rows = list(values)
    d = 0
    while rows:
        pivot = rows.pop()
        if pivot:
            d += 1
            bit = pivot & -pivot
            rows = [v ^ pivot if v & bit else v for v in rows]
    return d


def sums(gens):
    values = [0]
    for v in gens:
        values += [v ^ x for x in values]
    return values


def input_tensor(record, source):
    terms = dict(enumerate(source["terms"]))
    assert record["rank"] == len(terms) == source["k"]
    assert record["parent"] == source["parent"] and record["mask"] == source["mask"]
    for i, j, k in record["cuts"]:
        assert 0 <= j < 3 and 0 <= k < 3 and j != k
        term = terms.pop(i)
        assert all(term)
        for z in (j, k):
            rest = [t[z] for t in terms.values()]
            assert dimension(rest + [term[z]]) == dimension(rest) + 1
    assert len(terms) == source["core_size"]
    maps = []
    for z, basis in enumerate(record["bases"]):
        V = [t[z] for t in terms.values()]
        assert dimension(V) == dimension(basis) == len(basis) == source["factor_dims"][z]
        maps.append({x: i for i, x in enumerate(sums(basis))})
    assert len(maps) == 3
    return [tuple(maps[j][t[j]] for j in range(3)) for t in terms.values()]


def slices(terms):
    # Matrix columns are masks in B. For each basis functional in C,
    # evaluate the appropriate terms, independently of the proof's row layout.
    d, _, e = map(dimension, zip(*terms))
    A = []
    for i in range(d):
        column = [0]*e
        for a, b, c in terms:
            if (a >> i) & 1:
                for j in range(e):
                    if (c >> j) & 1:
                        column[j] ^= b
        A.append(column)
    data = [[0]*e]
    for X in A:
        data += [[u ^ v for u, v in zip(X, Y)] for Y in data]
    return data


class Counts:
    def __init__(self, ranks):
        self.n = n = len(ranks)
        self.mask = (1 << n)-1
        self.active = [sum(1 << x for x in range(n) if (x & u).bit_count() % 2)
                       for u in range(n)]
        self.layers = [sum(1 << x for x, v in enumerate(ranks) if v >= k)
                       for k in range(1, max(ranks)+1)]
        self.odd = sum(1 << x for x, v in enumerate(ranks) if v % 2)
        self.total = sum(ranks)

    def cost(self, mask):
        return sum((mask & level).bit_count() for level in self.layers)

    def parity_floor(self, mask):
        # On a subspace, a linear parity is zero or balanced.
        odds = (self.odd & mask).bit_count()
        return self.cost(mask) + min(odds, abs(mask.bit_count()//2 - odds))

    def pools(self, r):
        # Each u has half the points in its kernel. A factor v outside
        # {0,u} is active exactly n/4 times in either coset.
        n = self.n
        counts = [self.cost(s) for s in self.active]
        quarter = n//4
        for p, supp in enumerate(self.active):
            errors = self.odd ^ supp
            required = self.total + errors.bit_count()
            if required > r*n//2:
                continue
            pool = {}
            minima = {}
            for u in range(1, n):
                on = counts[u] + (errors & self.active[u]).bit_count()
                off = required - on
                low = max(0, (on+quarter-1)//quarter-r)
                high = r - (off+quarter-1)//quarter
                if high < low:
                    break
                if low:
                    minima[u] = low
                if high:
                    pool[u] = high
            else:
                if sum(minima.values()) > r:
                    continue
                while sum(pool.values()) >= r and minima.keys() <= pool.keys():
                    for u in pool:
                        upper = pool[u]
                        for v in pool:
                            if v != u:
                                K = self.mask ^ (self.active[u] | self.active[v])
                                if self.cost(K)+(errors & K).bit_count() <= (r-2)*(n//8):
                                    upper += pool[v]
                        if upper < r:
                            del pool[u]
                            break
                    else:
                        yield p, pool, minima
                        break


def all_profiles(rho, r, receipt):
    pools = list(Counts(rho).pools(r))
    assert len(pools) == 1
    p, pool, minima = pools[0]
    assert p == receipt["p"] and sorted(pool) == receipt["pool"]
    assert sorted(minima) == receipt["required"] and max(pool.values()) == 1
    # Deliberately test all r-subsets, including ones missing mandatory factors.
    order = sorted(range(1, len(rho)), key=lambda x: -rho[x])
    masks = [sum(1 << i for i, u in enumerate(pool) if (x & u).bit_count() % 2)
             for x in range(len(rho))]
    labels = list(pool)
    actual = set()
    for S in itertools.combinations(range(len(labels)), r):
        total = 0
        for i in S:
            total ^= labels[i]
        if total != p:
            continue
        indices = sum(1 << i for i in S)
        if all((indices & masks[x]).bit_count() >= rho[x] for x in order):
            actual.add(tuple(sorted(labels[i] for i in S)))
    assert len(actual) == len(receipt["proofs"]) == 15
    assert actual == {tuple(rec["profile"]) for rec in receipt["proofs"]}


def brute_force(terms, receipt):
    mats = slices(terms)
    rho = list(map(dimension, mats))
    assert receipt["rank_sum"] == sum(rho)
    assert receipt["r"] == len(terms)-1
    all_profiles(rho, len(terms)-1, receipt)
    checked = 0
    for rec in receipt["proofs"]:
        a = rec["a"]
        assert a in rec["profile"]
        for x in rec["slices"]:
            assert 0 < x < len(mats) and (a & x).bit_count() % 2
            assert sum((u & x).bit_count()%2 for u in rec["profile"]) == rho[x]
        M = mats[rec["slices"][0]]
        B = set(sums(M)) - {0}
        C = set(sums(sum(1 << j for j, b in enumerate(M) if b & (1 << i))
                     for i in range(dimension(b for a, b, c in terms)))) - {0}
        pairs = list(itertools.product(B, C))
        assert len(pairs) == ((1 << dimension(M))-1)**2
        checked += len(pairs)
        for x in rec["slices"]:
            M = mats[x]
            pairs = [(b, c) for b, c in pairs if
                     dimension(y ^ b if (c >> j) & 1 else y for j, y in enumerate(M))
                     == rho[x]-1]
        assert not pairs
    return checked


def replay_split(terms, receipt):
    # Recount each possible pair of columns that a mixing formula needs.
    U, V = [], []
    for t in terms:
        if t[0] < 16:
            assert all(1 <= u <= 15 for u in t)
            U.append(t)
        else:
            assert all(16 <= v <= 255 and not (v & 15) for v in t)
            V.append(tuple(v//16 for v in t))
    assert len(U) == 8 and len(V) == 9
    A = Counts(list(map(dimension, slices(terms))))
    assert A.n == 256 and all(dimension(M) for M in slices(V)[1:])
    floor = A.total
    npairs = 0
    for u in range(16, 256):
        if not (u & 15):
            continue
        for v in range(16, 256):
            if (v >> 4) == (u >> 4):
                continue
            K = A.mask ^ (A.active[u] | A.active[v])
            assert K.bit_count() == 64
            floor = min(floor, A.parity_floor(K))
            npairs += 1
    assert npairs == 50400
    assert floor == receipt["mixed_min"] > (16-2)*32 == receipt["mixed_max"]
    B = Counts(list(map(dimension, slices(U))))
    assert B.n == 16 and B.parity_floor(B.mask) == receipt["U_min_weight"] > 7*8
    assert receipt["U_rank"] == 8 and receipt["V_rank"] == 9
    return brute_force(V, receipt["V_check"])


def main():
    raw = Path("../../dimension_38/results/open18.jsonl").read_bytes()
    receipt = json.loads(Path("proof.json").read_bytes())
    assert __debug__ and hashlib.sha256(raw).hexdigest() == receipt["source_sha256"]
    assert receipt["source_sha256"] == "d7618373af4a8790c3d2cc278523f9fa4d7c56627f95a8c6ae9735b63920034f"
    assert receipt["status"] == "VERIFIED isolated"
    windows = receipt["windows"]
    assert len(windows) == len(raw.splitlines()) == 10
    total = 0
    for i, (row, line) in enumerate(zip(windows, raw.splitlines()), 1):
        assert row["line"] == i
        tensor = input_tensor(row, json.loads(line))
        proof = row["certificate"]
        checked = replay_split(tensor, proof) if i == 3 else brute_force(tensor, proof)
        total += checked
        print("VERIFIED isolated", i, "rank", row["rank"], "BC pairs tested", checked)
    print("VERIFIED isolated 10 windows, 150 profile exclusions,", total, "BC pairs tested")


if __name__ == "__main__":
    main()

