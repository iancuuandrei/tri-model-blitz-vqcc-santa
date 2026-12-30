# SPDX-License-Identifier: Apache-2.0
"""Exact count-residue matching for legal bank partitions, then Hamming refinement."""

from metrics import *
from functools import lru_cache


def fit(count, b, m):
    r = len(count) - 1
    # At a group boundary, only one bank can be split. For chosen incoming
    # and outgoing colors, all remaining cells must fill complete banks.
    counts = tuple(int(x) for x in count)

    @lru_cache(None)
    def step(rem, c):
        if not rem:
            return ()
        i = r - len(rem)
        start = 76 + b * i
        left = (-start) % m
        right = (start + b) % m
        for d in range(1 + bool(right)):
            residue = (left * c + right * d) % m
            for j in rem:
                if counts[j + 1] % m != residue:
                    continue
                n = counts[j + 1] - left * c - right * d
                if n < 0 or n > b - left - right:
                    continue
                out = step(tuple(z for z in rem if z != j), d)
                if out is not None:
                    return ((j, c, d, n // m),) + out
                # For these shapes the feasible interior depends only on the residue.
                if min(counts[1:]) >= 2 * (m - 1) and max(counts[1:]) <= b - 2 * (
                    m - 1
                ):
                    break
        return None

    for c in range(2):
        n = counts[0] - c * (76 % m)
        if n < 0 or n > 76 // m * m or n % m:
            continue
        z = step(tuple(range(r)), c)
        if z is not None:
            return ((-1, 0, c, n // m),) + z


def search(q, r, b, k, m, budget=180000):
    v = bits(delta(q)[:, k])[:, :, :6].reshape(len(q), 30)
    words = v.astype("uint32") @ (1 << np.arange(30, dtype="uint32"))
    rng = np.random.default_rng(122)
    begin = np.r_[0, 76 + b * np.arange(r)]
    for t in range(0, budget, 512):
        masks = rng.integers(1, 1 << 30, size=512, dtype="uint32")
        if t == 0:
            masks[:30] = 1 << np.arange(30)
        col = np.bitwise_count(words[None, :] & masks[:, None]) & 1
        counts = np.add.reduceat(col, begin, axis=1, dtype="int16")
        cand = np.where(
            np.isin(counts[:, 0] % m, [0, 76 % m])
            & np.isin(counts.sum(1) % m, [0, len(q) % m])
        )[0]
        for j in cand:
            match = fit(counts[j], b, m)
            if match:
                return (
                    col[j].copy(),
                    match,
                    dict(
                        mask=int(masks[j]),
                        trials=int(t + j + 1),
                        k=k,
                        m=m,
                        counts=counts[j],
                    ),
                )
    return None


def partition(q, b, m, col, match):
    # Refine each bin by the Hamming distance of signed, Gray-coded high bits.
    gray = (q ^ (q >> 1)) >> 3
    feat = np.concatenate([gray, (delta(q).reshape(len(q), 75) >> 4)], axis=1)
    order = []
    for j, c, d, n in match:
        src = 0 if j == -1 else 76 + b * j
        size = 76 if j == -1 else b
        left = (-len(order)) % m
        right = (len(order) + size) % m
        target = np.r_[
            np.full(left, c),
            np.ones(n * m),
            np.zeros(size - left - right - n * m),
            np.full(right, d),
        ]
        ix = np.arange(src, src + size)
        for val in (0, 1):
            t = ix[col[ix] == val]
            where = np.flatnonzero(target == val)
            assert len(t) == len(where)
            z = feat[t]
            distances = np.bitwise_count(z[:, None] ^ z[None, :]).sum(2)
            cum = distances.sum(0)
            remain = np.ones(len(t), bool)
            for ii, w in enumerate(where):
                if not ii or (len(order) + w) % m == 0:
                    dist = -cum.astype(float)
                a = int(np.argmin(np.where(remain, dist, 1e10)))
                remain[a] = False
                if not ii or (len(order) + w) % m == 0:
                    dist = distances[a].astype(float)
                else:
                    dist += distances[a]

                if ii == 0:
                    assigned = []
                assigned.append(t[a])
            if val == 0:
                out = np.zeros(size, dtype=int)
            if len(where):
                out[where] = assigned
        order.extend(out)
    order = np.array(order)
    assert np.array_equal(np.sort(order), np.arange(len(q)))
    assert np.array_equal(col[order], col[order][np.arange(len(q)) // m * m])
    return order


if __name__ == "__main__":
    for n in sys.argv[1:]:
        z = np.load(FILES[n])
        q = z["angle_words"]
        r, b, _ = z["W"].shape
        for m in (16, 8):
            a = search(q, r, b, 14, m, 51200)
            print(n, m, a[2] if a else None, peak(), flush=True)
            if a:
                order = partition(q, b, m, *a[:2])
                x = analyze(q[order])
                print(
                    x["M16"]["ranks"],
                    x["M8"]["ranks"],
                    x["M16"]["words"]["count"],
                    x["M8"]["words"]["count"],
                )
                break
