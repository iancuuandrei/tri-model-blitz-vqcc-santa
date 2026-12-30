# SPDX-License-Identifier: Apache-2.0
"""Adapted Apache utilities from #103 compile_table, #108 native, #112 engines."""

from guard import ROOT
import ctypes as C, random, sys
from itertools import combinations
import numpy as np

d = sys.modules[__name__]


def each(mask):
    while mask:
        lo = mask & -mask
        yield lo.bit_length() - 1
        mask ^= lo


def ix(x):
    return (x & -x).bit_length() - 1


def pack(a):
    return int.from_bytes(np.packbits(a, bitorder="little"), "little")


def vectors(words):
    return [pack((words[:, j] >> b) & 1) for j in range(words.shape[1]) for b in range(7)]


def dot(mask, vec):
    z = 0
    for i in each(mask):
        z ^= vec[i]
    return z


class Lin:
    def __init__(self, items=()):
        self.d = {}
        for x, t in items:
            self.add(x, t)

    def reduce(self, x, t=0):
        while x:
            row = self.d.get(x.bit_length())
            if row is None:
                break
            x ^= row[0]
            t ^= row[1]
        return x, t

    def add(self, x, t=0):
        x, t = self.reduce(x, t)
        if x:
            self.d[x.bit_length()] = (x, t)
        return bool(x)

    def solve(self, x):
        r, t = self.reduce(x)
        assert not r, ("outside span", x)
        return t

    def __len__(self):
        return len(self.d)


# Internal linear forms are masks of physical qubits. Qubit 128 denotes the scalar 1.
ONE = 1 << 128


def linear(U, t):
    assert not (U >> t) & 1
    return [("X", t) if q == 128 else ("CX", q, t) for q in each(U)]


def broadcast(U, out):
    return [op for t in each(out << 11) for op in linear(U, t)]


class Emit:
    def __init__(self):
        self.ops = []
        self.nb = 0
        self.free = set(range(46, 128))
        self.stats = {}

    def alloc(self):
        q = min(self.free)
        self.free.remove(q)
        return q

    def lin(self, U, out):
        self.ops.extend(broadcast(U, out))

    def gate(self, U, V, targets, category):
        # Conjugate a single product by invertible linear maps on controls and targets.
        assert not ((U | V) & targets) and targets
        u = U & (ONE - 1)
        v = V & (ONE - 1)
        if not u or not v or u == v:
            w = V if U == ONE else U if V == ONE or U == V else 0
            for t in each(targets):
                self.ops.extend(linear(w, t))
            return
        if not u & ~v:
            U, V, u, v = V, U, v, u
        a, b, t = ix(u & ~v), ix(v), ix(targets)
        pre = [("CX", t, i) for i in each(targets ^ (1 << t))]
        pre += linear(U ^ (1 << a), a) + linear(V ^ (1 << b), b)
        self.ops.extend(pre)
        self.ops.append(("CCX", a, b, t))
        self.ops.extend(reversed(pre))
        self.stats[category] = self.stats.get(category, 0) + 1

    def measure(self, q, terms):
        assert q >= self.public and q not in self.free
        self.free.add(q)
        self.ops.append(("HMR", q, self.nb))
        for t in terms:
            assert q not in t
            self.ops.append((("NEG", "Z", "CZ", "CCZ")[len(t)], *t, self.nb))
        self.nb += 1

    def undo(self, q, U, V):
        terms = set()
        for a in each(U):
            for b in each(V):
                t = tuple(sorted({a, b} - {128}))
                terms ^= {t}
        self.measure(q, sorted(terms))

    def scratch(self, U, V, category):
        t = self.alloc()
        self.gate(U, V, 1 << t, category)
        return t


def _bits(x: int):
    while x:
        lsb = x & -x
        yield lsb.bit_length() - 1
        x ^= lsb


def _add(S: dict[int, tuple[int, int]], x: int, tag: int = 0) -> int | None:
    t = tag
    while x:
        p = x.bit_length() - 1
        if p in S:
            vx, vt = S[p]
            x ^= vx
            t ^= vt
        else:
            S[p] = (x, t)
            return None
    return t


def _span(vecs) -> dict[int, tuple[int, int]]:
    S: dict[int, tuple[int, int]] = {}
    for x in vecs:
        _add(S, x, 0)
    return S


def _solve(S: dict[int, tuple[int, int]], x: int) -> int | None:
    t = 0
    while x:
        p = x.bit_length() - 1
        if p in S:
            vx, vt = S[p]
            x ^= vx
            t ^= vt
        else:
            return None
    return t


def _lookup(q_dict: dict[int, int], mask: int | None = None) -> dict[int, tuple[int, int]]:
    S: dict[int, tuple[int, int]] = {}
    for w, val in q_dict.items():
        v = (val & mask) if mask is not None else val
        res = _add(S, v, 1 << w)
        assert res is None, f"Linearly dependent live wire q{w}"
    return S


def _intersect_spans(A_vecs: list[int], B_vecs: list[int], H: int) -> list[int]:
    Sa = _span(A_vecs)
    Sb = _span(B_vecs)
    piv: dict[int, int] = {}
    for v, _ in Sa.values():
        x = (v << H) | v
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                break
    for v, _ in Sb.values():
        x = v << H
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                break
    return [val for p, val in piv.items() if p < H]


def _gf2_nullspace(M: np.ndarray) -> np.ndarray:
    R, C = M.shape
    piv: dict[int, int] = {}
    for r in range(R):
        v = 0
        for c in np.flatnonzero(M[r]):
            v |= 1 << int(c)
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                v ^= piv[b]
            else:
                piv[b] = v
                break
    pbits = sorted(piv.keys())
    for b in reversed(pbits):
        vb = piv[b]
        for b2 in pbits:
            if b2 < b and ((piv[b2] >> b) & 1):
                piv[b2] ^= vb
    free = [c for c in range(C) if c not in piv]
    ns = np.zeros((len(free), C), dtype=np.uint8)
    for idx, fb in enumerate(free):
        ns[idx, fb] = 1
        for pb, pv in piv.items():
            if (pv >> fb) & 1:
                ns[idx, pb] = 1
    return ns


def _gf2_solve_mat(A_mat: np.ndarray, B_mat: np.ndarray) -> np.ndarray | None:
    """Solve A_mat @ X = B_mat over GF(2). Returns None if inconsistent."""
    _, N = A_mat.shape
    _, K = B_mat.shape
    piv: dict[int, tuple[int, int]] = {}
    for ci in range(N):
        v = 0
        for r in np.flatnonzero(A_mat[:, ci]):
            v |= 1 << int(r)
        c = 1 << ci
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                pv, pc = piv[b]
                v ^= pv
                c ^= pc
            else:
                piv[b] = (v, c)
                break
    X = np.zeros((N, K), dtype=np.uint8)
    for k in range(K):
        v = 0
        for r in np.flatnonzero(B_mat[:, k]):
            v |= 1 << int(r)
        c = 0
        while v:
            b = (v & -v).bit_length() - 1
            if b not in piv:
                return None
            pv, pc = piv[b]
            v ^= pv
            c ^= pc
        for ci in _bits(c):
            X[ci, k] = 1
    return X


def _gf2_col_basis(M: np.ndarray) -> tuple[list[int], list[int]]:
    """Find column basis of binary matrix M (rows x cols).
    Returns (basis_cols, expand_masks) where expand_masks[i] is bitmask of all
    columns whose expansion uses basis_cols[i].
    """
    nrows, ncols = M.shape
    col_ints = []
    for c in range(ncols):
        v = 0
        for r in np.flatnonzero(M[:, c]):
            v |= 1 << int(r)
        col_ints.append(v)

    piv: dict[int, tuple[int, int]] = {}
    basis_cols: list[int] = []
    col_reps: list[int] = []
    for c in range(ncols):
        v = col_ints[c]
        tag = 0
        while v:
            p = v.bit_length() - 1
            if p in piv:
                pv, pt = piv[p]
                v ^= pv
                tag ^= pt
            else:
                bi = len(basis_cols)
                basis_cols.append(c)
                piv[p] = (v, tag ^ (1 << bi))
                col_reps.append(1 << bi)
                break
        else:
            col_reps.append(tag)

    expand = [0] * len(basis_cols)
    for c, rep in enumerate(col_reps):
        for bi in _bits(rep):
            expand[bi] |= 1 << c
    return basis_cols, expand


def _extend_quad_basis(
    S: dict[int, tuple[int, int]],
    terms: list[tuple],
    live: dict[int, int],
    new_w: int,
    max_rank: int,
):
    if _add(S, live[new_w], 1 << len(terms)) is None:
        terms.append((new_w,))
    if len(S) >= max_rank or new_w == 128:
        return
    vn = live[new_w]
    for w, vw in live.items():
        if w == 128 or w == new_w:
            continue
        if len(S) >= max_rank:
            break
        if _add(S, vn & vw, 1 << len(terms)) is None:
            terms.append((w, new_w))


def combo_hmr_schedule(
    base_state: dict[int, int],
    full_state: dict[int, int],
    max_rank: int,
) -> list[tuple] | None:
    """Clean-room exp-f229 GF(2) combo-HMR uncomputation schedule.

    Finds a basis change of scratch wires (`CX(j, pivot)`) so every scratch
    wire becomes a quadratic form of surviving wires when measured in reverse
    order (`HMR` + `Z`/`CZ`/`NEG`). Works for both pure-high (H <= 256) and
    encoded full-address (A <= 2048) states.
    """
    live = base_state.copy()
    q = full_state.copy()
    pending = [w for w in q if w not in base_state]
    if not pending:
        return []

    S: dict[int, tuple[int, int]] = {}
    terms: list[tuple] = []
    for w in live:
        _extend_quad_basis(S, terms, live, w, max_rank)

    # Shift must exceed max possible number of terms (<= max_rank + 1)
    shift = max(8192, max_rank + 64)
    cx_events: list[tuple] = []
    hmr_events: list[tuple] = []

    while pending:
        R = S.copy()
        hit_w = None
        hit_tag = None
        for w in pending:
            res = _add(R, q[w], 1 << (shift + w))
            if res is not None:
                hit_w = w
                hit_tag = res
                break
        if hit_w is None:
            return None
        cx_mask = (hit_tag >> shift) ^ (1 << hit_w)
        for j in _bits(cx_mask):
            q[hit_w] ^= q[j]
            cx_events.append(("C", j, hit_w))
        live[hit_w] = q[hit_w]
        pending.remove(hit_w)
        repair_mask = hit_tag & ((1 << shift) - 1)
        hmr_events.append(("M", hit_w, [terms[idx] for idx in _bits(repair_mask)]))
        _extend_quad_basis(S, terms, live, hit_w, max_rank)

    return cx_events + hmr_events[::-1]


def _measure_single_quad(q_live: dict[int, int], t_wire: int, max_rank: int) -> tuple | None:
    v = q_live.pop(t_wire)
    S: dict[int, tuple[int, int]] = {}
    terms: list[tuple] = []
    for w, x in q_live.items():
        if _add(S, x, 1 << len(terms)) is None:
            terms.append((w,))
    fix = _solve(S, v)
    if fix is None:
        keys = [w for w in reversed(list(q_live.keys())) if w != 128]
        for j, k in combinations(keys, 2):
            if _add(S, q_live[j] & q_live[k], 1 << len(terms)) is None:
                terms.append((j, k))
                fix = _solve(S, v)
                if fix is not None or len(S) >= max_rank:
                    if fix is None:
                        fix = _solve(S, v)
                    break
    if fix is None:
        q_live[t_wire] = v
        return None
    return ("M", t_wire, [terms[i] for i in _bits(fix)])


import hashlib

solver = ROOT.parent / "chem_v9_112_hybrid_compiler_a1501/planes112.dll"
assert (
    hashlib.sha256(solver.read_bytes()).hexdigest()
    == "84694b93863600d42a2b34d20016aae1de6750074947e84bf2a7b7311bc11252"
)
lib = C.CDLL(str(solver))
lib.plane84.argtypes = [C.c_int] * 7 + [C.c_void_p] * 3
lib.plane84.restype = C.c_int


def matrix(t, L):
    return np.array([[(v >> i) & 1 for v in t] for i in range(L)], "u1")


def planes(X, fan, seed, goal, tries=2, width=6):
    """Generalize follow100's solve84 to either bank count and an arbitrary low basis."""
    H, L, m = X.shape
    M = X[1:].reshape(H - 1, L * m)
    phi = d._gf2_nullspace(M)
    p = np.ascontiguousarray(
        phi[:63].reshape(-1, L, m).astype("u4") @ (np.uint32(1) << np.arange(m, dtype="u4")),
        dtype="u4",
    )
    buf = np.zeros((256, 3), "u4")
    log = np.zeros(64, "i4")
    for dt in (
        range(min(goal, len(p)), 0, -1) if L != 7 or m >= 30 or (m <= 20 and H <= 100) else ()
    ):
        if (L * m - dt) % 2:
            continue
        if dt < max(1, (m - 5) // 2):
            # Thin orthogonal complement. Sample admissible planes directly
            # instead of materializing a dense kernel for every pair.
            rng = random.Random(seed)
            selectors = p[:dt].tolist()
            col = [[dot(a, r) for r in selectors] for a in range(1 << L)]
            V = {}
            raw = []

            def product(x, s):
                return sum(s << (m * j) for j in each(x))

            for _ in range(5000):
                a, b = rng.sample(range(1, 1 << L), 2)
                B = d._span(col[a] + col[b])
                s = rng.getrandbits(m)
                for j, row in sorted(B.items()):
                    if (s & row[0]).bit_count() % 2:
                        s ^= 1 << j
                T = V.copy()
                if d._add(T, product(a, s)) is not None or d._add(T, product(b, s)) is not None:
                    continue
                V = T
                raw.append((s, a, b))
                if len(V) == L * m - dt:
                    break
            if len(V) != L * m - dt:
                continue
            n = len(raw)
            buf[:n] = raw
        else:
            n = lib.plane84(
                m,
                L,
                len(p),
                dt,
                width,
                seed + 100 * dt,
                tries,
                p.ctypes.data,
                buf.ctypes.data,
                log.ctypes.data,
            )
        if n > 0:
            s, a, b = buf[:n].T
            cols = matrix(np.repeat(s.astype(int), 2), m)
            coords = matrix(np.column_stack((a, b)).ravel().astype(int), L)
            B = (coords[:, None, :] * cols[None, :, :]).reshape(L * m, -1)
            G = d._gf2_solve_mat(B, M.T)
            assert G is not None and np.array_equal(B @ G & 1, M.T)
            return [
                (dot(s, fan), a, b, pack(G[2 * i]) << 1, pack(G[2 * i + 1]) << 1)
                for i, (s, a, b) in enumerate(buf[:n].tolist())
            ]
    return None
