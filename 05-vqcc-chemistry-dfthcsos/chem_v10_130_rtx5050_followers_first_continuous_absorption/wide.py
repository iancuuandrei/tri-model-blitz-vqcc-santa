# SPDX-License-Identifier: Apache-2.0
"""Search a common plane basis across all selected low coordinates."""

from stream47 import *
from functools import lru_cache

lib = C.CDLL(str(ROOT / "global47.dll"))
lib.cover.argtypes = [C.c_int] * 4 + [C.c_void_p] * 4 + [C.c_int]
lib.cover.restype = C.c_int


@lru_cache(None)
def truth(L):
    vals = np.array([0], dtype="u2")
    for j in MASKS[L]:
        mon = pack((np.arange(16) & j) == j)
        vals = np.concatenate([vals, vals ^ mon])
    ok = np.zeros(65536, "u1")
    ok[vals] = 1
    return vals, ok


def wide_plan(model, seed=124):
    x, fan, hi, lo, L = model
    H = len(x)
    m = len(fan)
    if not 2 <= m <= 30:
        return
    g = MASKS[L]
    M = x[1:, g].reshape(H - 1, L * m)
    phi = d._gf2_nullspace(M)
    if not len(phi):
        return
    rng = np.random.default_rng(seed)
    P = (rng.integers(0, 2, (min(32, len(phi)), len(phi)), dtype="u1") @ phi) & 1
    independent, _ = d._gf2_col_basis(P.T)
    eq = np.ascontiguousarray(
        P[independent].reshape(-1, L, m).astype("u4") @ (np.uint32(1) << np.arange(m, dtype="u4"))
    )
    vals, ok = truth(L)
    out = np.zeros((240, 3), "u4")
    top = min(len(eq), L + min(m, 17) // 2 - 3, 20)
    for dt in range(top, max(1, top - 9) - 1, -1):
        if (m * L - dt) % 2:
            continue
        n = lib.cover(
            m, L, dt, seed, eq.ctypes.data, vals.ctypes.data, ok.ctypes.data, out.ctypes.data, 3
        )
        if n <= 0:
            continue
        s, a, b = out[:n].T
        F = d.matrix(np.repeat(s.astype(int), 2), m)
        Y = d.matrix(np.column_stack((a, b)).ravel().astype(int), L)
        B = (Y[:, None, :] * F[None, :, :]).reshape(L * m, 2 * n)
        G = d._gf2_solve_mat(B, M.T)
        assert G is not None and np.array_equal(B @ G & 1, M.T)
        basis = [1 << i for i in g]
        return [
            [
                (
                    dot(s, fan),
                    dot(a, basis),
                    dot(b, basis),
                    pack(G[2 * i]) << 1,
                    pack(G[2 * i + 1]) << 1,
                )
                for i, (s, a, b) in enumerate(out[:n].tolist())
            ]
        ]


def global_variant(z, mode, seed=124):
    if mode == "sign":
        assert signok(z)
    v = z ^ ((z & 32) << 1) if mode == "sign" else z
    m = contract(v)
    key = "global" + str(m[-1])
    GROUPS[key] = [MASKS[m[-1]]]
    stages = wide_plan(m, seed)
    if stages:
        return emit(v, m, key, stages, mode == "sign", seed)
