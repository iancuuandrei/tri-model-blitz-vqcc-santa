# SPDX-License-Identifier: Apache-2.0
"""Search reversible high-controlled low address changes for #100 sparse B10."""

from metrics import *

P = [1, 2, 4, 3, 5, 7]
Q = [8, 6, 10, 12, 14, 15]


def rank(v):
    b = {}
    for n in v:
        while n:
            j = n.bit_length()
            if j not in b:
                b[j] = n
                break
            n ^= b[j]
    return len(b)


def attempt(q, k=10):
    i = np.arange(len(q))
    x = bits(delta(q)[:, k])[:, :, :6].reshape(len(i), 30)
    mix = x ^ x[i % 16] ^ x[i // 16 * 16] ^ x[0]
    idx = []
    for j in range(30):
        if gf(mix[:, idx + [j]]) > len(idx):
            idx.append(j)
    assert len(idx) == 16
    block = x[:-1, idx].reshape(92, 16, 16)
    rng = np.random.default_rng(122)
    seen = 0
    for a0, a3 in (
        [(i, 0) for i in range(1, 128)]
        + [(0, i) for i in range(1, 128)]
        + rng.integers(0, 128, (4096, 2)).tolist()
    ):
        shift = np.array(
            [
                ((int(a0) & (h ^ 92)).bit_count() % 2)
                + 8 * ((int(a3) & (h ^ 92)).bit_count() % 2)
                for h in range(92)
            ]
        )
        y = block[np.arange(92)[:, None], np.arange(16)[None, :] ^ shift[:, None]]
        y ^= y[0].copy()
        for b in (1, 2, 4, 8):
            j = np.arange(16)
            j = j[j & b != 0]
            y[:, j] ^= y[:, j ^ b]
        assert not y[:, [9, 11, 13]].any()
        v = [
            [int.from_bytes(f, "little") for f in t]
            for t in np.packbits(y.transpose(1, 2, 0), axis=-1, bitorder="little")
        ]
        for flip in range(2):
            seen += 1
            if flip:
                v[6] = [a ^ b for a, b in zip(v[6], v[7])]
            if rank(sum((v[t] for t in Q), [])) > 90:
                continue
            base = sum((v[t] for t in [1, 3, 5, 7]), [])

            def options(b):
                vs = [v[b]]
                for t in Q:
                    vs += [[x ^ z for x, z in zip(col, v[t])] for col in vs]
                return vs

            va = options(2)
            vb = options(4)
            for s in range(4096):
                if rank(base + va[s >> 6] + vb[s & 63]) <= 90:
                    yield dict(
                        k=k,
                        axes_shift=[a0, a3],
                        flip7=bool(flip),
                        method="priority_66",
                        codim=[6, 6],
                        seeds=[79, 100],
                        shifts=[s >> 6, s & 63],
                        search_steps=seen,
                    )
                    break


if __name__ == "__main__":
    q = np.load(FILES["champ"])["angle_words"]
    rec = next(attempt(q))
    print(rec, peak())
    dump("shear.json", rec)
