# SPDX-License-Identifier: Apache-2.0
"""Exact folded M16 columns for the dynamic 3|8 engine."""


def folded(delta):
    from engines import np, d, matrix, tensor, pack, w

    A = len(delta)
    X8, fan8, hi, lo = tensor(delta, 8)
    X16, fan16, _, _ = tensor(delta, 16)
    if len(fan16) >= len(fan8):
        return X8, fan8, []
    H = len(X8)
    mixed = X8.reshape(-1, len(fan8)) @ matrix(fan8, 35).T & 1
    # Basis columns are precisely the unit columns chosen in legal order.
    piv = [
        next(
            j
            for j in range(35)
            if (s >> j) & 1 and all((v >> j) & 1 == 0 for v in fan16 if v != s)
        )
        for s in fan16
    ]
    reduced = mixed[:, piv]
    err = mixed ^ (reduced @ matrix(fan16, 35).T & 1)
    assert np.array_equal(err[:A], err[np.arange(A) % 16])
    # Each dependent lane is a low function times selection bit 3.
    nontrivial = err[9:16]
    idx, fo = d._gf2_col_basis(nontrivial)
    extra = [(s, pack(nontrivial[:, j]), 0, w.mon(1, H), 0) for j, s in zip(idx, fo)]
    return reduced.reshape(H, 8, -1), fan16, extra


def extend38(delta, base, groups):
    """D-CHEM-0032 with a *multi-point* tail.
    Matching each legal mixed row constrains T linearly. After these
    equations, only the usual pure-high vector of quadratics remains.
    """
    from engines import np, d, pack

    A = len(delta)
    h = A // 8
    rem = A % 8
    mask = (1 << h) - 1
    assert rem
    b = np.unpackbits(delta[..., None], axis=-1, bitorder="little")[:, :, :7].reshape(
        A, 35
    )
    equations = list(base.values())
    for i in range(1, rem):
        row = b[i::8] ^ b[::8] ^ b[i] ^ b[0]
        equations.extend(pack(x) for x in row.T)
    stripped = [(s, a, b, x & mask, y & mask) for s, a, b, x, y in sum(groups, [])]
    T = d.solve_terminal_hyperplane([pack(r) for r in b.T], equations, stripped, h, 3)
    if T is None:
        raise ValueError("incompatible terminal functional")

    def lift(x):
        return (x & mask) | (((T & x).bit_count() % 2) << h)

    assert all(lift(x) == x for x in equations)
    return [[(s, a, b, lift(x), lift(y)) for s, a, b, x, y in g] for g in groups], T
