# SPDX-License-Identifier: Apache-2.0
from guard import *


def delta(q):
    x = q.reshape(len(q), 15, 5).copy()
    x[:, 1:] ^= x[:, :-1].copy()
    return x


def bits(x):
    return np.unpackbits(x[..., None], axis=-1, bitorder="little")[..., :7]


def gf(x):
    b = {}
    for col in np.packbits(x.T, axis=1, bitorder="little"):
        n = int.from_bytes(col, "little")
        while n:
            j = n.bit_length()
            if j not in b:
                b[j] = n
                break
            n ^= b[j]
    return len(b)


def constants(x, m):
    totals = np.minimum.reduceat(
        x, np.arange(0, len(x), m), axis=0
    ) == np.maximum.reduceat(x, np.arange(0, len(x), m), axis=0)
    return dict(
        count=int(totals.sum()),
        full_count=int(totals[: len(x) // m].sum()),
        per_bank=totals.sum((1, 2)),
        pure_high=int(totals.all(0).sum()),
        by_batch=totals.sum((0, 2)),
    )


def analyze(q):
    i = np.arange(len(q))
    raw = bits(q).reshape(len(q), 15, 35)
    x = bits(delta(q)).reshape(len(q), 15, 35)
    res = {}
    for m in (8, 16):
        t = x ^ x[i % m] ^ x[i // m * m] ^ x[0]
        r = [gf(z) for z in t.transpose(1, 0, 2)]
        res["M" + str(m)] = dict(
            ranks=r,
            total=sum(r),
            le20=[j for j, v in enumerate(r) if v <= 20],
            le16=[j for j, v in enumerate(r) if v <= 16],
            words=constants(raw, m),
            delta=constants(x, m),
        )
    y = x.copy()
    for b in [1, 2, 4, 8]:
        j = i[i & b != 0]
        y[j] ^= y[j ^ b]
    anf = np.array([y[m::16].sum(0) for m in (9, 11, 13)])
    count = anf.sum((0, 2))
    p = x.mean(0)
    h = -p * np.log2(np.maximum(p, 1e-20)) - (1 - p) * np.log2(np.maximum(1 - p, 1e-20))
    res.update(
        anf_9_11_13=anf.sum((1, 2)),
        anf_by_batch=count,
        anf_total=int(count.sum()),
        L12=np.where(count == 0)[0],
        entropy_le_half=int((h <= 0.5).sum()),
        entropy_le_point9=int((h <= 0.9).sum()),
        constant_planes=int((h == 0).sum()),
        entropy_sum=float(h.sum()),
    )
    return res


if __name__ == "__main__":
    for n, p in FILES.items():
        q = np.load(p)["angle_words"]
        x = analyze(q)
        dump(family(n) / "metrics.json", x)
        print(
            n,
            *(x[t]["ranks"] for t in ["M16", "M8"]),
            x["L12"],
            x["anf_total"],
            x["M16"]["words"]["count"],
            x["M8"]["words"]["count"],
        )
        print(
            "population per plane",
            np.sort(
                np.minimum(
                    bits(delta(q)).sum(0).ravel(),
                    len(q) - bits(delta(q)).sum(0).ravel(),
                )
            )[:12],
        )
    print(peak())
