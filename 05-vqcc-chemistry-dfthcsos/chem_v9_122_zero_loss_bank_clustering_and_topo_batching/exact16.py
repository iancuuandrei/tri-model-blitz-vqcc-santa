# SPDX-License-Identifier: Apache-2.0
"""Search for exact parity clustering using packed populations and a residue index."""

from cluster import *


def lookup16(q, k, budget=2**21):
    r, b, m = 15, 95, 16
    assert len(q) == 1501
    v = bits(delta(q)[:, k])[:, :, :6].reshape(len(q), 30)
    rows = np.zeros((30, 16, 128), np.uint8)
    rows[:, 0, :76] = v[:76].T
    rows[:, 1:, :b] = v[76:].T.reshape(30, 15, b)
    packed = np.packbits(rows, axis=2).view("uint64")
    lut = []
    for group in range(3):
        t = np.zeros((1024, 16, 2), "uint64")
        for j in range(10):
            t[1 << j : 2 << j] = t[: 1 << j] ^ packed[10 * group + j]
        lut.append(t)
    off = (76 + b * np.arange(16)) % m
    state = np.arange(65536, dtype="uint32")
    color = ((state[:, None] >> np.arange(16)) & 1).astype("int16")
    remainder = (color * off).astype("int16")
    code = 1 << np.arange(0, 64, 4, dtype="uint64")

    def key(c):
        return np.sort(c.astype("uint64") & 15, axis=1) @ code

    possible = np.unique(
        key(np.column_stack((remainder[:, 0], np.diff(remainder, axis=1))))
    )
    # Include the 1-body position separately in the equality check.
    rng = np.random.default_rng(122)
    for t in range(0, budget, 8192):
        masks = rng.integers(1, 1 << 30, size=8192, dtype="uint32")
        vals = lut[0][masks & 1023] ^ lut[1][(masks >> 10) & 1023] ^ lut[2][masks >> 20]
        counts = np.bitwise_count(vals).sum(2, dtype="int16")
        cand = np.where(
            np.isin(counts[:, 0] % m, [0, 76 % m])
            & np.isin(counts.sum(1) % m, [0, len(q) % m])
        )[0]
        if not len(cand):
            continue
        keys = key(counts[cand])
        for j in cand[
            possible[np.searchsorted(possible, keys).clip(0, len(possible) - 1)] == keys
        ]:
            match = fit(counts[j], b, m)
            if match:
                c = (v @ ((int(masks[j]) >> np.arange(30)) & 1)) & 1
                return (
                    c,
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


if __name__ == "__main__":
    q = np.load(FILES["margin"])["angle_words"]
    x = lookup16(q, 14)
    print(None if x is None else x[2], peak())
