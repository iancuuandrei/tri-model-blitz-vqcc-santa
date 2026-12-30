# SPDX-License-Identifier: Apache-2.0
"""A separate direct objective for raw constant bank cells and low ANF weights."""

from metrics import *
import random, math
from functools import reduce
from operator import or_, and_, xor


def refine(seed=122, trials=90000):
    src = family("margin_cluster")
    with np.load(src / "submission.npz") as z:
        q = z["angle_words"]
    mask = json.loads((src / "plan.json").read_text())["parity"]["mask"]
    bit = bits(q[:, 65:70] ^ q[:, 70:])[:, :, :6].reshape(len(q), 30)
    color = (
        np.bitwise_count(
            (bit.astype("uint32") @ (1 << np.arange(30, dtype="uint32"))) & mask
        )
        & 1
    ).astype(int)
    N = len(q)
    I = np.arange(N)
    # Retain root gauge as a bank function, so do not score its sign bit here.
    t = q.copy()
    t[:, 0] &= 63
    values = [int.from_bytes(row, "little") for row in t]
    d = [int.from_bytes(row, "little") for row in delta(t).reshape(N, 75)]
    rng = random.Random(seed)
    bins = [
        np.flatnonzero((np.maximum(-1, (I - 76) // 95) == j) & (color == v)).tolist()
        for v in range(2)
        for j in range(-1, 15)
    ]
    bins = [z for z in bins if len(z) > 1]
    anf = {}
    inc = [set() for _ in I]
    for h in range(0, N, 16):
        for m in (9, 11, 13):
            if h + m >= N:
                continue
            block = [h + i for i in range(16) if i & m == i]
            anf[h + m] = reduce(xor, [d[j] for j in block])
            for i in block:
                inc[i].add(h + m)
    x = list(range(N))

    def varying(i, m):
        s = i // m * m
        buf = [values[j] for j in x[s : s + m]]
        return (reduce(or_, buf) ^ reduce(and_, buf)).bit_count()

    def cost(i, j):
        return sum(
            w * (varying(i, m) + varying(j, m))
            for m, w in ((8, 6), (16, 28))
            if i // m != j // m
        )

    score = best = 0
    bestx = x.copy()
    accepted = 0
    for it in range(trials):
        i, j = rng.sample(rng.choice(bins), 2)
        old = cost(i, j)
        flip = d[x[i]] ^ d[x[j]]
        affected = inc[i] ^ inc[j]
        change = sum((anf[h] ^ flip).bit_count() - anf[h].bit_count() for h in affected)
        x[i], x[j] = x[j], x[i]
        change += cost(i, j) - old
        if change <= 0 or rng.random() < math.exp(
            -change / max(1.0, 25 * (1 - it / trials))
        ):
            for h in affected:
                anf[h] ^= flip
            score += change
            accepted += 1
            if score < best:
                best = score
                bestx = x.copy()
        else:
            x[i], x[j] = x[j], x[i]
    plan = json.loads((src / "plan.json").read_text())
    ix = np.array(plan["row_new_to_old"])[bestx]
    flips = np.isin(I, plan["root_flip_rows"])
    from optimizer import save_variant

    save_variant(
        "margin",
        "margin_cells",
        ix,
        np.array(plan["edge_new_to_old"]),
        flips,
        dict(seed=seed, trials=trials, accepted=accepted, objective_delta=best),
    )


if __name__ == "__main__":
    refine()
