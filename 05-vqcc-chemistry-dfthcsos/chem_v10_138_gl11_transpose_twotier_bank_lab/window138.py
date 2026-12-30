# Modified #138. Allow arbitrary live nonlinear starters when input quadratics are exhausted.
# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #131 Track 1A: 4|7 Streaming Compiler with Multi-CCZ_IF Low/High Eviction,
Quotient-Greedy Cut Packing, Phased Lazy Low-Monomial Allocation, Lifted Global47,
and 0-CCX GL(11,2) Shears!

Targets A=1,588, A=1,714, A=1,501, and A=1,473 across J=4/5 and all follower/dense ranks.
"""
from __future__ import annotations

import ctypes as ct
import itertools
import random
import time
from functools import lru_cache

import numpy as np

from guard131 import DIR_124, WORK_DIR, peak_rss_bytes, setup_apache_paths
setup_apache_paths()

import algebra as d
from algebra import Emit, Lin, broadcast, dot, each, pack
from gl11_shears import rotate_table, sample_bt_shear, sample_l12_bt_shear, synthesize_affine_ops
from stream38_cczif import combo_hmr_multi_cczif, emit_hmr_events
from verify131 import serialize_ops, signok

CUT47 = ct.CDLL(str(DIR_124 / "stream47.dll")).grow
CUT47.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_uint64, ct.c_int, ct.c_void_p]
CUT47.restype = ct.c_int

TLIB = ct.CDLL(str(WORK_DIR / "tensor_rank_gf2.dll"))
TLIB.cover_global_ext.argtypes = [
    ct.c_int, ct.c_int, ct.c_int, ct.c_uint32,
    ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ct.c_uint32, ct.c_int, ct.c_uint32, ct.c_int, ct.c_void_p,
]
TLIB.cover_global_ext.restype = ct.c_int

TLIB.search_best_W_cover.argtypes = [
    ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_uint32,
    ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ct.c_int, ct.c_int, ct.c_uint32, ct.c_void_p,
]
TLIB.search_best_W_cover.restype = ct.c_int

MASKS = {
    15: list(range(1, 16)),
    12: [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15],
    10: [1, 2, 3, 4, 5, 6, 7, 8, 10, 12],
    8: [1, 2, 3, 4, 5, 7, 8, 12],
}

GROUPS = {
    "555": [[1, 2, 3, 7, 11], [4, 8, 12, 13, 14], [5, 6, 9, 10, 15]],
    "78": [list(range(1, 8)), list(range(8, 16))],
    "66": [[1, 2, 3, 4, 5, 7], [6, 8, 10, 12, 14, 15]],
    "55": [[1, 2, 3, 5, 7], [4, 6, 8, 10, 12]],
    "64": [[1, 2, 3, 5, 6, 7], [4, 8, 10, 12]],
    "44": [[1, 2, 3, 7], [4, 5, 8, 12]],
    "8": [MASKS[8]],
    "cubic": [[1, 2, 4, 8, 3], [7, 9, 10, 11, 12], [5, 6, 13, 14, 15]],
    "cubic4": [[1, 2, 4, 8], [3, 5, 6, 9, 10, 12], [7, 11, 13, 14, 15]],
}


@lru_cache(None)
def spill_tables(L: int):
    if L == 15:
        return None, None
    vals = np.array([0], dtype=np.uint16)
    for j in MASKS[L]:
        mon = pack((np.arange(16) & j) == j)
        vals = np.concatenate([vals, vals ^ mon])
    ok = np.zeros(65536, dtype=np.uint8)
    ok[vals] = 1
    return np.ascontiguousarray(vals), np.ascontiguousarray(ok)


def contract(delta: np.ndarray):
    a, j = delta.shape
    h = (a + 15) // 16
    bits = np.unpackbits(delta[..., None], axis=-1, bitorder="little")[:, :, :7].reshape(a, 7 * j)
    high = [pack(c) for c in bits[::16].T]
    mixed = bits ^ bits[np.arange(a) % 16] ^ bits[np.arange(a) // 16 * 16] ^ bits[0]
    idx, fan = d._gf2_col_basis(mixed)
    x = np.zeros((h * 16, len(idx)), dtype="u1")
    x[:a] = mixed[:, idx]
    x = x.reshape(h, 16, len(fan))
    lo = [sum(int(b) << i for i, b in enumerate(row)) for row in bits[:16]]
    lo[0] = 0
    for i in range(1, 16):
        lo[i] ^= sum(int(b) << q for q, b in enumerate(bits[0]))
    for b in (1, 2, 4, 8):
        for i in range(16):
            if i & b:
                x[:, i] ^= x[:, i ^ b]
                lo[i] ^= lo[i ^ b]
    if a % 16:
        x[-1, a % 16 :] = 0
    active = [i for i in range(1, 16) if lo[i] or x[:, i].any()]
    L = min(k for k in (8, 10, 12, 15) if set(active) <= set(MASKS[k]))
    return x, fan, high, lo, L


def wide_plan_extended(model, seed: int = 131, staged_low: bool = True, n_subspaces: int = 24):
    """Lifted global paired-write cover via tensor_rank_gf2.dll!
    Supports:
      - Higher dt (up to L + m//2 + 4!)
      - Optional phased low-mask staging (front-loading masks <= 7 so Phase 1 needs only 3-4 low qubits!)
    """
    x, fan, hi, lo, L = model
    H = len(x)
    m = len(fan)
    if not 2 <= m <= 30:
        return None
    g = MASKS[L]
    M = x[1:, g].reshape(H - 1, L * m)
    phi = d._gf2_nullspace(M)
    d_phi = len(phi)
    if d_phi == 0:
        return None
    phi_u32 = np.ascontiguousarray(
        phi.reshape(-1, L, m).astype(np.uint32) @ (np.uint32(1) << np.arange(m, dtype=np.uint32)),
        dtype=np.uint32,
    )
    vals, ok = spill_tables(L)
    v_ptr = vals.ctypes.data if vals is not None else 0
    o_ptr = ok.ctypes.data if ok is not None else 0

    # Phase 1 mask: indices in g that lie in {1,2,3,4,5,6,7} (only needs 3-4 nonlinear low qubits!)
    p1_mask = sum((1 << idx) for idx, val in enumerate(g) if val <= 7)
    p1_goal = 0
    if staged_low and L >= 10:
        # Target roughly 40% of pairs inside {1..7}
        p1_goal = max(1, (m * min(7, sum(1 for v in g if v <= 7))) // 2 - 4)

    out = np.zeros((256, 3), dtype=np.uint32)
    top = min(d_phi, L + m // 2 + 2, 32)
    max_s = min(1 << m, 1 << 16)

    for dt in range(top, max(1, top - 10) - 1, -1):
        if (m * L - dt) % 2:
            continue
        n = 0
        if staged_low and p1_goal > 0:
            rng = np.random.default_rng(seed + 1009 * dt)
            for tr in range(2):
                if tr == 0:
                    eq_sub = np.ascontiguousarray(phi_u32[:dt])
                else:
                    idx_r = rng.choice(d_phi, size=dt, replace=False)
                    eq_sub = np.ascontiguousarray(phi_u32[idx_r])
                n = TLIB.cover_global_ext(
                    m, L, dt, seed + 131 * tr + 997 * dt,
                    eq_sub.ctypes.data, v_ptr, o_ptr,
                    p1_mask, p1_goal, max_s, 1, out.ctypes.data,
                )
                if n > 0:
                    break
        if n <= 0:
            n = TLIB.search_best_W_cover(
                m, L, d_phi, dt, seed + 1009 * dt,
                phi_u32.ctypes.data, v_ptr, o_ptr,
                min(n_subspaces, 12), 2048, max_s, out.ctypes.data,
            )
        if n > 0:
            s, a, b = out[:n].T
            F = d.matrix(np.repeat(s.astype(int), 2), m)
            Y = d.matrix(np.column_stack((a, b)).ravel().astype(int), L)
            B = (Y[:, None, :] * F[None, :, :]).reshape(L * m, 2 * n)
            G = d._gf2_solve_mat(B, M.T)
            if G is None or not np.array_equal((B @ G) & 1, M.T):
                continue
            basis = [1 << i for i in g]
            pairs = [
                (
                    dot(int(sv), fan),
                    dot(int(av), basis),
                    dot(int(bv), basis),
                    pack(G[2 * i]) << 1,
                    pack(G[2 * i + 1]) << 1,
                )
                for i, (sv, av, bv) in enumerate(out[:n].tolist())
            ]
            return pairs, dt
    return None


def low_dag(need):
    need = set(need) - {0, 1, 2, 4, 8}
    extra = set(range(1, 16)) - need - {1, 2, 4, 8}
    for size in range(len(extra) + 1):
        for more in itertools.combinations(sorted(extra), size):
            live = {1, 2, 4, 8}
            seq = []
            for j in sorted(need | set(more), key=lambda j: (j.bit_count(), j)):
                p = next(((i, j ^ i) for i in sorted(live) if (i & j) == i and (j ^ i) in live), None)
                if not p:
                    break
                seq.append((j, *p))
                live.add(j)
            else:
                return seq
    raise ValueError(need)


class SmartWindow47:
    """4|7 streaming high-basis window with:
      1) Zero locked starter wires (evictable immediately once steering takes over!)
      2) Quotient-greedy cut packing (minimizes dim(S_next \\ live) per cut!)
      3) Future-aware eviction (evicts wire least needed by remaining writes!)
      4) Multi-CCZ_IF fallback on both eviction AND terminal cleanup!
    """

    def __init__(self, e: Emit, h: int, borrow: int, seed: int):
        self.e = e
        self.h = h
        self.rand = random.Random(seed)
        self.live = {128: (1 << h) - 1, **{4 + i: pack((np.arange(h) >> i) & 1) for i in range(7)}}
        self.pure = Lin()
        self.birth = []
        self.events = []
        self.nrelease = 0
        self.tries = 0
        self.sign = []
        self.bridge = 0
        for t in self.live:
            self.record(t)
        for k, (a, b) in enumerate(
            itertools.islice(itertools.combinations(range(4, 11), 2), borrow)
        ):
            t = 17 + 7 * k
            self.sign.append((t, a, b))
            self.create(1 << a, 1 << b, self.live[a] & self.live[b], t)
        self.base = self.live.copy()

    def record(self, t: int):
        if self.pure.add(self.live[t], 1 << len(self.birth)):
            self.birth.append((len(self.e.ops), t))

    def create(self, u: int, v: int, x: int, t: int | None = None):
        if t is None:
            t = self.e.alloc()
        self.e.gate(u, v, 1 << t, "high")
        self.live[t] = x
        self.record(t)

    def advance(self, goals: list[int]) -> bool:
        n = len(self.live)
        buf = b"".join(x.to_bytes(16, "little") for x in [*self.live.values(), *goals])
        out = (ct.c_uint64 * 6)()
        k = CUT47(buf, n, n + len(goals), self.rand.getrandbits(63) | 1, 256 if n < 40 else 128, out)
        assert k >= 0
        if k:
            self.tries += k
            a, b, x = [int(out[i]) | (int(out[i + 1]) << 64) for i in (0, 2, 4)]
            wires = [1 << t for t in self.live]
            u, v = dot(a, wires), dot(b, wires)
            assert x == (dot(u, self.live) & dot(v, self.live))
            self.create(u, v, x)
            return True
        return False

    def release(self, keep_basis: dict[int, tuple[int, int]], protect_extra: list[int] | None = None):
        """Release 1 redundant wire not in keep_basis, preferring quadratic HMR (0 CCX)
        with multi-CCZ_IF cubic fallback (0.5 CCX) if live is very small!
        """
        S = keep_basis.copy()
        if protect_extra:
            for v in protect_extra:
                if len(S) >= len(self.live) - 1:
                    break
                d._add(S, v, 0)
        pivot = None
        for t, x in self.live.items():
            rep = d._add(S, x, 1 << t)
            if rep is None:
                if pivot is None and t not in self.base:
                    pivot = t
            elif pivot is not None and ((rep >> pivot) & 1):
                self.live[t] ^= self.live[pivot]
                self.e.ops.append(("CX", pivot, t))
        if pivot is None:
            # Fallback: protect only keep_basis
            S = keep_basis.copy()
            for t, x in self.live.items():
                rep = d._add(S, x, 1 << t)
                if rep is None:
                    if pivot is None and t not in self.base:
                        pivot = t
                elif pivot is not None and ((rep >> pivot) & 1):
                    self.live[t] ^= self.live[pivot]
                    self.e.ops.append(("CX", pivot, t))
        assert pivot is not None
        ev = d._measure_single_quad(self.live, pivot, self.h)
        assert ev is not None
        self.e.measure(pivot, [tuple(q for q in t if q != 128) for t in ev[2]])
        self.nrelease += 1

    def aim_smart(self, pending_pairs: list[tuple], future_wants: list[int], cap: int):
        """Quotient-greedy cut packing!
        Instead of taking pending_pairs in arbitrary order, greedily select pairs
        that minimize NEW dimensions outside current live (maximizing reuse of live!),
        and fill any remaining cap slots with future_wants that ALREADY lie in live first!
        """
        S_live = d._span(self.live.values())
        S_target = d._span(self.base.values())
        goals = []

        # Order pending_pairs by how many of their (r, s) are NOT in current live (0, 1, 2)
        def pair_cost(p):
            c = 0
            T = S_live.copy()
            if d._add(T, p[3]) is None:
                c += 1
            if d._add(T, p[4]) is None:
                c += 1
            return c

        # Also check if ALL pending_pairs fit in cap!
        S_all = S_target.copy()
        for p in pending_pairs:
            d._add(S_all, p[3])
            d._add(S_all, p[4])
        if len(S_all) <= cap:
            # All remaining pairs in this stage fit simultaneously!
            for p in pending_pairs:
                for v in (p[3], p[4]):
                    if d._add(S_target, v) is None:
                        goals.append(v)
            # Keep live wires that are useful for future_wants WITHOUT forcing extra new high CCX!
            # Only protect future_wants that are ALREADY inside current live!
            for v in future_wants:
                if len(S_target) >= cap:
                    break
                if d._solve(S_live, v) is not None and d._add(S_target, v) is None:
                    goals.append(v)
        else:
            # Stage doesn't fit in one cut: greedily pack pairs minimizing new dims outside S_live!
            remaining = list(pending_pairs)
            # First pass: sort by pair_cost ascending (prefers 0 or 1 missing dim!)
            remaining.sort(key=pair_cost)
            S_union = S_live.copy()
            for p in remaining:
                T = S_target.copy()
                a_new = d._add(T, p[3]) is None
                b_new = d._add(T, p[4]) is None
                if len(T) <= cap:
                    if a_new:
                        d._add(S_target, p[3])
                        goals.append(p[3])
                    if b_new:
                        d._add(S_target, p[4])
                        goals.append(p[4])
                    d._add(S_union, p[3])
                    d._add(S_union, p[4])
                if len(S_target) >= cap:
                    break
            # Ensure at least pending_pairs[0] is included
            if not goals:
                for v in (pending_pairs[0][3], pending_pairs[0][4]):
                    if len(S_target) < cap and d._add(S_target, v) is None:
                        goals.append(v)

        n0 = len(self.live)
        nr = self.nrelease
        while True:
            T = d._span(self.live.values())
            pending_g = [x for x in goals if d._add(T, x) is None]
            if not pending_g:
                break
            if len(self.live) >= cap:
                self.release(S_target, future_wants[:40])
            if not self.advance(pending_g):
                # Add ONE quadratic starter WITHOUT locking it in self.base!
                if len(self.live) >= cap:
                    self.release(S_target, future_wants[:40])
                B = d._span(self.live.values())
                u, v = next(
                    (a, b)
                    for a, b in itertools.chain(
                        itertools.combinations(range(4, 11), 2),
                        itertools.combinations([t for t in self.live if t != 128], 2),
                    )
                    if d._solve(B, self.live[a] & self.live[b]) is None
                )
                self.create(1 << u, 1 << v, self.live[u] & self.live[v])
        while len(self.live) > cap:
            self.release(S_target, future_wants[:40])
        self.events.append(
            dict(start=n0, end=len(self.live), cap=cap, evictions=self.nrelease - nr, goals=len(goals))
        )

    def finish(self, hi: list[int], max_ccz: int = 16):
        missing = [x for x in hi if self.pure.reduce(x)[0]]
        if missing:
            # Aim directly for missing pure high directions
            cap = min(self.h, len(self.live) + len(self.e.free))
            S_target = d._span(self.base.values())
            goals = []
            for x in missing:
                if len(S_target) < cap and d._add(S_target, x) is None:
                    goals.append(x)
            while True:
                T = d._span(self.live.values())
                pg = [x for x in goals if d._add(T, x) is None]
                if not pg:
                    break
                if len(self.live) >= cap:
                    self.release(S_target)
                if not self.advance(pg):
                    B = d._span(self.live.values())
                    u, v = next(
                        (a, b)
                        for a, b in itertools.chain(itertools.combinations(range(4, 11), 2), itertools.combinations([t for t in self.live if t != 128], 2))
                        if d._solve(B, self.live[a] & self.live[b]) is None
                    )
                    self.create(1 << u, 1 << v, self.live[u] & self.live[v])

        adds = {}
        for i, x in enumerate(hi):
            for j in each(self.pure.solve(x)):
                adds[j] = adds.get(j, 0) ^ (1 << i)

        # Multi-CCZ_IF terminal cleanup!
        end = None
        for bridge_it in range(22):
            for lim in ([0, 2, 4, max_ccz] if max_ccz > 0 else [0]):
                end = combo_hmr_multi_cczif(self.base, self.live, self.h, max_ccz=lim, try_conjugated=(lim > 0))
                if end is not None:
                    break
            if end is not None:
                break
            B = d._span(self.live.values())
            a, b = next(
                (a, b)
                for a, b in itertools.chain(itertools.combinations(range(4, 11), 2), itertools.combinations([t for t in self.live if t != 128], 2))
                if d._solve(B, self.live[a] & self.live[b]) is None
            )
            assert self.e.free
            self.create(1 << a, 1 << b, self.live[a] & self.live[b])
            self.bridge += 1
        assert end is not None
        emit_hmr_events(self.e, end)

        for t, a, b in self.sign:
            q = self.e.alloc()
            self.e.ops.extend([("CX", t, q), ("CX", q, t)])
            self.e.undo(q, 1 << a, 1 << b)
        for j in sorted(adds, reverse=True):
            i, q = self.birth[j]
            self.e.ops[i:i] = broadcast(1 << q, adds[j])
        assert len(self.e.free) == 128 - self.e.public


def emit_global_lazy_cczif(
    delta: np.ndarray,
    model,
    pairs: list[tuple],
    borrow: bool = False,
    seed: int = 131,
    use_ccz_low: bool = True,
    max_ccz_term: int = 16,
    gl11_M: np.ndarray | None = None,
    gl11_c: int = 0,
):
    """Emit a single-stage (global) paired-write plan with LAZY low-monomial allocation
    and EAGER multi-CCZ_IF low-monomial eviction!

    Divides `pairs` into Phase 1 (masks subset of {1..7}, <= 4 nonlinear low qubits)
    and Phase 2 (remaining pairs, lazily allocating {10,12,14,15} while eagerly freeing
    finished degree-2/3 low wires via 0-CCX CZ or 0.5-CCX CCZ_IF!).
    """
    x, fan, hi0, lo0, L = model
    a, j = delta.shape
    h = len(x)
    hi = hi0.copy()
    lo = lo0.copy()
    for o, ma, mb, u, v in pairs:
        for i in each(o):
            hi[i] ^= u & v
        for i in each(ma):
            for jj in each(mb):
                lo[i | jj] ^= o

    # Partition pairs into Phase 1 (only masks in {1..7}) and Phase 2 (the rest)
    p1 = [p for p in pairs if ((p[1] | p[2]) & ~0xFF) == 0]
    p2 = [p for p in pairs if ((p[1] | p[2]) & ~0xFF) != 0]

    e = Emit()
    e.public = 11 + 7 * j
    e.free = set(range(e.public, 128))
    flips = [("CX", 16 + 7 * k, 17 + 7 * k) for k in range(j)] if borrow else []
    e.ops += flips
    W = SmartWindow47(e, h, j if borrow else 0, seed)

    # Track live low monomials: wires[m] = bitmask (1<<q), origin[m] = (q, u_mask, v_mask, parent_a, parent_b)
    wires = {1: 1, 2: 2, 4: 4, 8: 8}
    low_live: dict[int, tuple] = {}  # m -> (q, u_m, v_m) where u_m, v_m are monomial indices!
    ccz_low_map: dict[int, tuple] = {}  # m -> tuple of 3 live qubit ids for CCZ_IF!

    def needed_low_masks(rem_pairs):
        s = {m for m in range(1, 16) if lo[m]}
        for p in rem_pairs:
            s.update(each(p[1] | p[2]))
        return s

    def ensure_low(m: int):
        if m in wires:
            return
        # Ensure parents exist
        if m.bit_count() == 2:
            b0 = m & -m
            b1 = m ^ b0
            q = e.scratch(wires[b0], wires[b1], "low")
            wires[m] = 1 << q
            low_live[m] = (q, b0, b1)
        elif m.bit_count() == 3:
            # Pick a degree-2 submask already live if possible, else lowest 2 bits
            bits_m = list(each(m))
            sub2 = next(((1 << x0) | (1 << x1) for x0, x1 in itertools.combinations(bits_m, 2) if ((1 << x0) | (1 << x1)) in wires), None)
            if sub2 is None:
                sub2 = (1 << bits_m[0]) | (1 << bits_m[1])
                ensure_low(sub2)
            rem1 = m ^ sub2
            q = e.scratch(wires[sub2], wires[rem1], "low")
            wires[m] = 1 << q
            low_live[m] = (q, sub2, rem1)
        elif m == 15:
            # Prefer (3, 12) or (5, 10) or (6, 9) or (14, 1) or (7, 8)
            for ua, ub in [(3, 12), (5, 10), (14, 1), (7, 8)]:
                if ua in wires and ub in wires:
                    q = e.scratch(wires[ua], wires[ub], "low")
                    wires[15] = 1 << q
                    low_live[15] = (q, ua, ub)
                    return
            ensure_low(3)
            ensure_low(12)
            q = e.scratch(wires[3], wires[12], "low")
            wires[15] = 1 << q
            low_live[15] = (q, 3, 12)
        else:
            raise ValueError(m)

    def flush_pure_low():
        for m in list(wires.keys()):
            if lo[m]:
                e.lin(wires[m], lo[m])
                lo[m] = 0

    def release_unused_low(still_needed: set[int]):
        """Eagerly uncompute any nonlinear low wire not in still_needed!
        - If no live wire depends on m: 0-CCX undo (or 0.5-CCX CCZ_IF if m itself lost its parent).
        - If use_ccz_low and m is degree-2 and ONLY depended on by a degree-3 child (or deg-4 15 whose
          other parent is degree-2 and still live!): release m NOW at 0 CCX and convert child to CCZ_IF!
        """
        changed = True
        while changed:
            changed = False
            for m in sorted(list(low_live.keys()), key=lambda z: -z.bit_count()):
                if m in still_needed or lo[m]:
                    continue
                q, u_m, v_m = low_live[m]
                # Check if any OTHER live low wire uses m as parent
                dependents = [c for c, (_, cu, cv) in low_live.items() if c != m and (cu == m or cv == m)]
                if not dependents:
                    if m in ccz_low_map:
                        e.measure(q, [ccz_low_map.pop(m)])
                    else:
                        e.undo(q, wires[u_m], wires[v_m])
                    del low_live[m]
                    del wires[m]
                    changed = True
                elif use_ccz_low and m.bit_count() == 2:
                    # Check if EVERY dependent can be converted to a valid 3-wire CCZ_IF using currently surviving wires!
                    conversions = {}
                    ok_all = True
                    for c in dependents:
                        if c in ccz_low_map:
                            ok_all = False
                            break
                        if c.bit_count() == 3:
                            # c = x_a & x_b & x_c (all 3 linear address qubits are ALWAYS alive!)
                            conversions[c] = tuple(each(c))
                        elif c == 15:
                            # 15 = m & other_m where other_m is degree-2! If other_m is live (q_other),
                            # then 15 = x_a & x_b & q_other (cubic in surviving wires!)
                            other = 15 ^ m
                            if other in low_live and other not in dependents:
                                q_other = low_live[other][0]
                                conversions[c] = (*each(m), q_other)
                            else:
                                ok_all = False
                                break
                        else:
                            ok_all = False
                            break
                    if ok_all:
                        # Convert dependents to CCZ_IF and release m at 0 CCX!
                        for c, triple in conversions.items():
                            ccz_low_map[c] = triple
                        e.undo(q, wires[u_m], wires[v_m])
                        del low_live[m]
                        del wires[m]
                        changed = True

    def run_phase(phase_pairs: list[tuple], after_pairs: list[tuple]):
        if not phase_pairs:
            return
        # Ensure all low masks needed by phase_pairs exist
        req = set()
        for p in phase_pairs:
            req.update(each(p[1] | p[2]))
        # Check how many new low qubits we need; make room in W if needed
        # First compute DAG of missing low masks
        need_alloc = [m for m in sorted(req, key=lambda z: (z.bit_count(), z)) if m not in wires]
        # Make sure we have free scratch before allocating low qubits
        # Count max extra low qubits (including any temporary parents)
        temp_live = set(wires.keys())
        est_add = 0
        for m in need_alloc:
            if m in temp_live:
                continue
            if m.bit_count() == 3:
                bits_m = list(each(m))
                if not any(((1 << x0) | (1 << x1)) in temp_live for x0, x1 in itertools.combinations(bits_m, 2)):
                    temp_live.add((1 << bits_m[0]) | (1 << bits_m[1]))
                    est_add += 1
            elif m == 15:
                if not any((ua in temp_live and ub in temp_live) for ua, ub in [(3, 12), (5, 10), (14, 1), (7, 8)]):
                    for sub in (3, 12):
                        if sub not in temp_live:
                            temp_live.add(sub)
                            est_add += 1
            temp_live.add(m)
            est_add += 1

        # Evict high wires if free < est_add
        future_all = [v for p in (phase_pairs + after_pairs) for v in p[3:]]
        while len(e.free) < est_add:
            W.release(d._span(W.base.values()), future_all[:40])

        for m in need_alloc:
            ensure_low(m)
        flush_pure_low()
        # Immediately release any temporary low parent not needed by phase_pairs + after_pairs!
        release_unused_low(needed_low_masks(phase_pairs + after_pairs))

        pending = list(phase_pairs)
        cap = len(W.live) + len(e.free)
        B = d._lookup(W.live)
        while pending:
            # Emit every pair currently satisfied by B
            emitted_any = False
            for p in list(pending):
                o, ma, mb, r, s = p
                a0, b0 = d._solve(B, r), d._solve(B, s)
                if a0 is None or b0 is None:
                    continue
                e.gate(a0 ^ dot(mb, wires), b0 ^ dot(ma, wires), o << 11, "writes")
                pending.remove(p)
                emitted_any = True
            if emitted_any:
                # Eagerly free any low wire no longer needed by pending + after_pairs!
                release_unused_low(needed_low_masks(pending + after_pairs))
                cap = len(W.live) + len(e.free)
            if pending:
                fut = [v for p in after_pairs for v in p[3:]] + [v for v in hi if W.pure.reduce(v)[0]]
                W.aim_smart(pending, fut, min(h, cap))
                B = d._lookup(W.live)

    run_phase(p1, p2)
    run_phase(p2, [])

    # Flush any remaining pure low terms (should be rare)
    for m in range(1, 16):
        if lo[m]:
            while len(e.free) < 2:
                W.release(d._span(W.base.values()))
            ensure_low(m)
            flush_pure_low()
    # Uncompute all remaining low wires!
    release_unused_low(set())
    # Force-close any remaining low_live (reverse order of degree, respecting dependencies)
    while low_live:
        for m in sorted(list(low_live.keys()), key=lambda z: -z.bit_count()):
            deps = [c for c, (_, cu, cv) in low_live.items() if c != m and (cu == m or cv == m)]
            if deps:
                continue
            q, u_m, v_m = low_live.pop(m)
            if m in ccz_low_map:
                e.measure(q, [ccz_low_map.pop(m)])
            else:
                e.undo(q, wires[u_m], wires[v_m])
            del wires[m]
    assert not any(lo)

    W.finish(hi, max_ccz=max_ccz_term)
    e.ops += flips
    cx_bracket = synthesize_affine_ops(gl11_M, gl11_c) if gl11_M is not None else []
    full_ops = cx_bracket + e.ops + list(reversed(cx_bracket))
    raw = serialize_ops(full_ops, j=j, ns=11)
    nx = sum(o[0] == "CCX" for o in full_ops)
    nz = sum(o[0] == "CCZ" for o in full_ops)
    return raw, dict(
        engine="stream47_lazy_cczif",
        A=a, J=j, H=h, rank=len(fan), L=L,
        mode="sign" if borrow else "strict",
        use_ccz_low=use_ccz_low,
        n_phase1=len(p1), n_phase2=len(p2),
        components=dict(e.stats),
        ccx=nx, ccz_if=nz, expected_one_way=nx + 0.5 * nz,
        evictions=W.nrelease, cuts=W.events,
        bracket_cx_x=len(cx_bracket),
    )


def compile_47_best(
    delta: np.ndarray,
    mode: str = "strict",
    seed: int = 131,
    try_gl11: int = 0,
    use_ccz_low: bool = True,
):
    """Compile a 4|7 transition trying lifted global + lazy multi-CCZ_IF + GL(11,2) shears."""
    t0 = time.monotonic()
    a, j = delta.shape
    borrow = (mode == "sign")
    if borrow:
        assert signok(delta)
    rng = np.random.default_rng(seed + 77)

    best = None
    # Candidate 0: Identity M=I; then optional GL(11,2) shears!
    maps = [(None, 0)]
    for tr in range(try_gl11):
        v_chk = delta ^ ((delta & 32) << 1) if borrow else delta
        L_chk = contract(v_chk)[-1]
        if L_chk == 12:
            M, c = sample_l12_bt_shear(a, rng)
        elif L_chk == 15:
            M, c = sample_bt_shear(a, low_bits=4, rng=rng, mix_low=True)
        else:
            # For L=10 or L=8, only identity (arbitrary shear breaks L10/L8 mask set)
            break
        maps.append((M, c))

    for m_idx, (M, c) in enumerate(maps):
        d_work = rotate_table(delta, M, c)[0] if M is not None else delta
        v = d_work ^ ((d_work & 32) << 1) if borrow else d_work
        model = contract(v)
        L = model[-1]
        r = len(model[1])

        # Try lifted global cover with staged low allocation (both staged=True and staged=False)
        for staged in (True, False):
            if L < 10 and staged:
                continue
            res = wide_plan_extended(model, seed=seed + 17 * m_idx, staged_low=staged, n_subspaces=24)
            if res is None:
                continue
            pairs, dt = res
            for ccz_l in ([True, False] if use_ccz_low else [False]):
                try:
                    raw, meta = emit_global_lazy_cczif(
                        v, model, pairs, borrow=borrow, seed=seed + 17 * m_idx,
                        use_ccz_low=ccz_l, max_ccz_term=16, gl11_M=M, gl11_c=c,
                    )
                    meta["dt"] = dt
                    meta["staged_low"] = staged
                    meta["gl11_idx"] = m_idx
                    meta["seconds"] = round(time.monotonic() - t0, 2)
                    if best is None or meta["expected_one_way"] < best[0]:
                        best = (meta["expected_one_way"], raw, meta)
                except Exception:
                    continue
    return best

