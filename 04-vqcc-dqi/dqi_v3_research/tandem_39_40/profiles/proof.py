# SPDX-License-Identifier: Apache-2.0
"""Exact binary tensor-rank exclusions for the ten supplied windows.

Run at the tandem root with the stated guard and thread settings.
The optional --write flag emits proof.json. Without it this recomputes
and compares to that file. No other research software is imported.
"""
from functools import reduce
from hashlib import sha256
from itertools import combinations
import json
from operator import xor
from pathlib import Path
import sys

SOURCE = Path("../../dimension_38/results/open18.jsonl")
DIGEST = "d7618373af4a8790c3d2cc278523f9fa4d7c56627f95a8c6ae9735b63920034f"


def dot(a, x):
    return (a & x).bit_count() & 1


def rank(rows):
    pivots = {}
    for v in rows:
        while v:
            k = v.bit_length()
            if k not in pivots:
                pivots[k] = v
                break
            v ^= pivots[k]
    return len(pivots)


def span(rows):
    vectors = {0}
    for v in rows:
        vectors |= {x ^ v for x in vectors}
    return vectors


def core(terms):
    indexed = list(enumerate(terms))
    cuts = []
    while True:
        for i, t in indexed:
            axes = [j for j in range(3)
                    if t[j] not in span(s[j] for h, s in indexed if i != h)]
            if len(axes) >= 2:
                # A nonzero slice isolates the term. In any competing
                # expression kill an active column on one of these axes,
                # and the original term's factor on another.
                indexed.remove((i, t))
                cuts.append([i, *axes[:2]])
                break
        else:
            return [t for _, t in indexed], cuts


def basis_map(vectors):
    coords = {0: 0}
    basis = []
    for v in vectors:
        if v not in coords:
            basis.append(v)
            h = len(coords)
            coords.update({x ^ v: y + h for x, y in coords.items()})
    return basis, [coords[v] for v in vectors]


def matrices(terms):
    n = 1 << max(a.bit_length() for a, b, c in terms)
    m = max(b.bit_length() for a, b, c in terms)
    for x in range(n):
        mat = [0] * m
        for a, b, c in terms:
            if dot(a, x):
                while b:
                    mat[(b & -b).bit_length() - 1] ^= c
                    b &= b - 1
        yield mat


def walsh(values):
    q = list(values)
    h = 1
    while h < len(q):
        for i in range(0, len(q), 2*h):
            for j in range(i, i+h):
                q[j], q[j+h] = q[j]+q[j+h], q[j]-q[j+h]
        h *= 2
    return q


def pools(rho, r):
    # A shorter formula can be padded using nonzero A and zero BC.
    H = len(rho) // 2
    for p in range(len(rho)):
        L = [v + ((v ^ dot(p, x)) & 1) for x, v in enumerate(rho)]
        s = r*H - sum(L)
        if s < 0 or s & 1:
            continue
        q = walsh(L)
        # Nonzero Walsh coefficients of w-L are -H*m_u - q[u].
        if max(q[1:]) > s:
            continue
        cap = {u: (s-q[u])//H for u in range(1, len(q)) if s-q[u] >= H}
        need = {u: (H-1-s-q[u])//H for u in range(1, len(q)) if s+q[u] < 0}
        if sum(need.values()) > r:
            continue
        while sum(cap.values()) >= r and all(cap.get(u, 0) >= v for u, v in need.items()):
            # On the common kernel of two selected distinct factors
            # at most r-2 columns are available, each active at most half.
            reduced = {u: cap[u] for u in cap
                       if sum(cap[v] for v in cap
                              if u == v or 2*H+q[u]+q[v]+q[u ^ v] <= s) >= r}
            if reduced == cap:
                yield p, cap, need
                break
            cap = reduced


def profiles(rho, r, p, cap, need, stats):
    # All multiplicities, including repeats, have been allowed up to here.
    assert max(cap.values()) == 1
    pool = sorted(cap)
    target = reduce(xor, pool, p)
    bits = {u: 1 << i for i, u in enumerate(pool)}
    words = [sum(bits[u] for u in pool if dot(u, x)) for x in range(len(rho))]
    bounds = sorted((w.bit_count()-v, w) for w, v in zip(words, rho))
    for omitted in combinations(sorted(set(pool)-set(need)), len(pool)-r):
        stats["subsets"] += 1
        if reduce(xor, omitted, 0) != target:
            continue
        stats["parity_pass"] += 1
        mask = sum(bits[u] for u in omitted)
        if any((w & mask).bit_count() > limit for limit, w in bounds):
            continue
        selected = [u for u in pool if not bits[u] & mask]
        tight = [x for x, w in enumerate(words) if (w & ~mask).bit_count() == rho[x]]
        yield selected, tight


def left_preimages(M):
    # Store one y for each row combination c^T = y^T M.
    result = {0: 0}
    for i, row in enumerate(M):
        if row not in result:
            result.update({c ^ row: y | (1 << i) for c, y in result.items()})
    return result


def refute_column(a, tight, rho, mats, cache):
    # If M is a sum of exactly rank(M) products, both active factor
    # lists are independent. If (b,c) is one of them then c is in the
    # row space and EVERY y with y^T M = c^T must have y^T b = 1.
    xs = sorted((x for x in tight if dot(x, a)), key=rho.__getitem__)
    tests = None
    used = []
    for x in xs:
        if x not in cache:
            cache[x] = left_preimages(mats[x])
        inv = cache[x]
        if tests is None:
            tests = {c: [] for c in inv if c}
        used.append(x)
        for c, equations in list(tests.items()):
            if c in inv:
                equations.append(inv[c])
                if rank(equations) == rank((y << 1) | 1 for y in equations):
                    continue
            del tests[c]
        if not tests:
            return used
    return None


def refute(terms):
    mats = list(matrices(terms))
    rho = list(map(rank, mats))
    r = len(terms) - 1
    survivors = list(pools(rho, r))
    assert len(survivors) == 1
    p, cap, need = survivors[0]
    stats = dict(r=r, rank_sum=sum(rho), p=p, pool=sorted(cap), required=sorted(need),
                 subsets=0, parity_pass=0)
    candidates = list(profiles(rho, r, p, cap, need, stats))
    fixed = set.intersection(*(set(S) for S, _ in candidates))
    cache = {}
    proofs = []
    for S, tight in candidates:
        # The variable columns are often the cheapest ones to refute.
        for a in sorted(S, key=lambda u: (u in fixed, u)):
            used = refute_column(a, tight, rho, mats, cache)
            if used:
                proofs.append(dict(profile=S, a=a, slices=used))
                break
        else:
            raise AssertionError("A profile was not refuted")
    assert len(proofs) == len(candidates) == 15
    return dict(**stats, proofs=proofs)


def split_third(T):
    # The compressed reference tensor is U + V with disjoint low/high
    # nibbles in every mode. A competing expression need not share this.
    U = [t for t in T if all(0 < v < 16 for v in t)]
    V = [tuple(v >> 4 for v in t) for t in T if all(0 < v < 256 and v % 16 == 0 for v in t)]
    assert (len(T), len(U), len(V)) == (17, 8, 9)
    ru = list(map(rank, matrices(U)))
    rv = list(map(rank, matrices(V)))
    assert sorted(ru) == [0] + [3]*5 + [4]*10
    assert rv == [0] + [4]*15
    full = list(map(rank, matrices(T)))
    assert full == [ru[x & 15]+rv[x >> 4] for x in range(256)]

    # A mixed mask (u,v), u,v nonzero, requires another one (u',v')
    # with v' independent of v since the projection on V spans dimension 4.
    # Both vanish on K of dimension 6. For each x there are 4 solutions
    # y to the two high-half equations, at most 8 of the 64 pairs have y=0.
    # Rank parity is odd on 4*5 points. Weight parity is odd on 0 or 32.
    min_sum = 4*sum(ru) + (64-8)*4 + min(20, 32-20)
    max_sum = (16-2)*32
    assert min_sum == 456 > max_sum == 448

    # Thus each A factor is pure. Restricting to the two summands
    # gives disjoint sets of terms, even with arbitrary B,C factors.
    u_floor = sum(ru) + min(5, 8-5)
    assert u_floor == 58 > 7*8
    return dict(mixed_min=min_sum, mixed_max=max_sum, U_min_weight=u_floor,
                U_rank=8, V_rank=9, V_check=refute(V))


def main():
    raw = SOURCE.read_bytes()
    assert __debug__ and sha256(raw).hexdigest() == DIGEST
    records = []
    for line, text in enumerate(raw.splitlines(), 1):
        row = json.loads(text)
        terms = row["terms"]
        assert len(terms) == row["k"] == len(row["indices"])
        assert all(len(t) == 3 and all(0 < v < 4096 for v in t) for t in terms)
        assert [j for j in range(42) if (row["mask"] >> j) & 1] == row["indices"]
        rest, cuts = core(terms)
        assert len(rest) == row["core_size"]
        bases, factors = zip(*(basis_map(V) for V in zip(*rest)))
        assert list(map(len, bases)) == row["factor_dims"]
        T = list(zip(*factors))
        assert all(rank(v) == len(basis) for v, basis in zip(factors, bases))
        if line == 3:
            certificate = split_third(T)
            direct = certificate["V_check"]
        else:
            certificate = direct = refute(T)
        print(f"VERIFIED isolated  line {line:2}  rank {len(terms)}  core {len(T)}  "
              f"profiles {len(direct['proofs'])}  max tight slices "
              f"{max(len(t['slices']) for t in direct['proofs'])}")
        records.append(dict(line=line, parent=row["parent"], mask=row["mask"],
                            rank=len(terms), cuts=cuts, bases=bases, certificate=certificate))
    assert len(records) == 10
    result = dict(status="VERIFIED isolated", source_sha256=DIGEST, windows=records)
    data = (json.dumps(result, sort_keys=True, separators=(",", ":"))+"\n").encode()
    file = Path("proof.json")
    if sys.argv[1:] == ["--write"]:
        file.write_bytes(data)
    else:
        assert not sys.argv[1:] and data == file.read_bytes()
    print("proof.json SHA256", sha256(data).hexdigest())


if __name__ == "__main__":
    main()

