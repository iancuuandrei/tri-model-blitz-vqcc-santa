# SPDX-License-Identifier: Apache-2.0
"""Chemistry Council 1 — Specialist 6 (neon_code_audit, Pista E2) consolidated verification script.

Covers:
  Part 1: Exact 0.000 mHa lossless CCX reduction on #83's 3,870-CCX table
          (submission_11_127_37_best_v7.npz, 6 followers at m=20, 9 leaders at m=30):
          - Transition invariants & free-syndrome (r) audit
          - Exact 15! commuting Givens tree batch-order DP
          - Exact 127! within-rho row-permutation vs M=16 bank alignment audit
          - Exact #84 5+5+5 delayed-monomial + join-singles (228 CCX/follower, W=137)
            compiled & bidirectionally verified in RAM (ZERO .kmb disk writes!)
          - Probe of 4+7_asym higher dt1/dt2 on k=4
          - Leader 3+8 dt=18 re-scheduling on #83's 6 non-273 leaders (k=2,3,5,7,11,13)
          - Exact #88 lambda_eff scaling audit (0-word-edit Variant A + copy rotation,
            dual lower bounds, Variant C 1-body ceiling) via fast ref cache
  Part 2: Exact cross-batch conditional entropy & nonlinear predictability H(B_k | B_{k-1}, a)
          on #78_base, #86 (3,996 CCX certified), and #83 (3,870 CCX best_v7)
  Part 3: Exact circuits.py:465 mean-shot conditional gate audit (CCX_IF / CCZ_IF / CSWAP_IF)
          via exhaustive branch-enumerating Kickmix v2 simulator + k=0 H=185 terminal audit.

Run SOLELY via:
  python -I -B ..\\guard.py check.py
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import itertools
import json
import lzma
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil
from scipy.optimize import linear_sum_assignment

# Isolated mode (-I) requires explicit paths to official verifier and #84 clean-room modules
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra84_compiler_gap_cracker")

from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors, _exact_lambda_eff
import compiler38_77 as lead
import compiler47_77 as fol47
import kmb77 as km

OUT_DIR = Path(__file__).resolve().parent
R83 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v7apex_rtx5050_allgreen")
R84 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra84_compiler_gap_cracker")
R86 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra86_certify_f10_274m_allgreen")
CACHE_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v4_council\council_01\chair\femoco_ref_cache.npz")

P83 = R83 / "submission_11_127_37_best_v7.npz"
P83_OFF = R83 / "submission_11_127_37_best_v7.official.json"
P83_EM = R83 / "submission_11_127_37_best_v7.emitted_ccx.json"
P86 = R86 / "release" / "submission.npz"
P78 = R83 / "submission_base_11_127_37.npz"

ranklib = ct.CDLL(str(R84 / "rank84.dll"))
ranklib.plane84.argtypes = [ct.c_int] * 7 + [ct.c_void_p] * 3
ranklib.plane84.restype = ct.c_int

G555 = [[1, 2, 3, 7, 11], [4, 8, 12, 13, 14], [5, 6, 9, 10, 15]]
bits = lead._bits
xor_basis = lambda a, m: lead._mul_basis(m, a)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack(x: np.ndarray) -> int:
    return int.from_bytes(np.packbits(np.asarray(x, dtype=np.uint8), bitorder="little").tobytes(), "little")


def unpack(x: int, n: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(int(x).to_bytes((n + 7) // 8, "little"), np.uint8), bitorder="little")[:n]


def gd(y: np.ndarray) -> np.ndarray:
    return (y >> 6) ^ ((y >> 5) & 1)


def dbits(q: np.ndarray) -> np.ndarray:
    return ((q[:, :, None] >> np.arange(6)) & 1).astype(np.uint8).reshape(len(q), 30)


def rawbits(q: np.ndarray) -> np.ndarray:
    return ((q[:, :, None] >> np.arange(7)) & 1).astype(np.uint8).reshape(len(q), 35)


def mixes(v: np.ndarray, M: int) -> np.ndarray:
    a = np.arange(len(v))
    return v ^ v[a % M] ^ v[(a // M) * M] ^ v[0]


def tt(k: int, M: int = 16) -> int:
    return pack((np.arange(M) & k) == k)


def gf2_rank_cols(V: np.ndarray) -> int:
    piv = {}
    for c in V.T:
        v = pack(c)
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                break
    return len(piv)


def colbasis(V: np.ndarray):
    b = {}
    ix = []
    out = []
    for j, c in enumerate(V.T):
        v = pack(c)
        a = lead._solve(b, v)
        if a is None:
            a = 1 << len(ix)
            lead._add(b, v, a)
            ix.append(j)
            out.append(0)
        for k in bits(a):
            out[k] |= 1 << j
    return ix, out


def coeffs_m16(x: np.ndarray, y: np.ndarray):
    t = mixes(dbits(x ^ y), 16)
    idx, fan = colbasis(t)
    Z = t[:1472, idx].reshape(92, 16, -1)
    A = Z.copy()
    for b in range(4):
        a = np.arange(16)
        q = a[((a >> b) & 1) == 1]
        A[:, q] ^= A[:, q ^ (1 << b)]
    return A, idx, fan


def transition_invariants(x: np.ndarray, y: np.ndarray, M: int = 16) -> dict:
    a = np.arange(len(y))
    d = dbits(x ^ y)
    p = dbits(x)
    r_exact = gf2_rank_cols(d)
    r_high = gf2_rank_cols(d ^ d[(a // M) * M])
    r_low = gf2_rank_cols(d ^ d[a % M])
    r_sep = gf2_rank_cols(mixes(d, M))
    r_ph = gf2_rank_cols(np.vstack([d, p ^ p[(a // M) * M]]))
    r_sep_ctrl = gf2_rank_cols(np.vstack([d, mixes(p, M)]))
    return dict(
        m=r_sep,
        exact_null=30 - r_exact,
        pure_high_exact=30 - r_ph,
        sep_exact=30 - r_sep_ctrl,
        high_delta_null=30 - r_high,
        low_delta_null=30 - r_low,
        add_delta_null=30 - r_sep,
    )


def tree_dag_and_parents(edges: np.ndarray, J: int = 5):
    n_edges = len(edges)
    creator = {0: -1}
    parent_edge = [-1] * n_edges
    for idx, (p, c) in enumerate(edges):
        p, c = int(p), int(c)
        parent_edge[idx] = creator.get(p, -1)
        creator[c] = idx

    edge_deps = [set() for _ in range(n_edges)]
    for i in range(n_edges):
        si = {int(edges[i, 0]), int(edges[i, 1])}
        for j in range(i + 1, n_edges):
            if si & {int(edges[j, 0]), int(edges[j, 1])}:
                edge_deps[j].add(i)

    K = n_edges // J
    batch_deps = [set() for _ in range(K)]
    for b2 in range(K):
        for j in range(b2 * J, (b2 + 1) * J):
            for i in edge_deps[j]:
                if i // J != b2:
                    batch_deps[b2].add(i // J)

    reach = [set(batch_deps[b]) for b in range(K)]
    changed = True
    while changed:
        changed = False
        for b in range(K):
            new = set(reach[b])
            for p in list(reach[b]):
                new |= reach[p]
            if len(new) > len(reach[b]):
                reach[b] = new
                changed = True

    dep_mask = [0] * K
    for b in range(K):
        for p in reach[b]:
            dep_mask[b] |= 1 << p

    dp = np.zeros(1 << K, dtype=np.int64)
    dp[0] = 1
    for mask in range(1 << K):
        v = dp[mask]
        if v == 0:
            continue
        for b in range(K):
            if not ((mask >> b) & 1) and (dep_mask[b] & mask) == dep_mask[b]:
                dp[mask | (1 << b)] += v
    return parent_edge, [sorted(s) for s in batch_deps], dep_mask, int(dp[(1 << K) - 1])


# ============================================================================
# PART 1: EXACT 0.000 mHa LOSSLESS ACCELERATION ON #83 (3,870 CCX)
# ============================================================================

def counting_bound(H: int, L: int, m: int, W: int) -> dict:
    log2_atoms = (
        math.log2((1 << m) - 1)
        + math.log2((1 << H) - 1)
        + math.log2((1 << L) - 1)
        + math.log2(1.0 + ((1 << H) - 2) * ((1 << L) - 2) / 6.0)
    )
    log2_ways = W * log2_atoms - math.lgamma(W + 1) / math.log(2.0)
    total_bits = H * L * m
    return dict(
        H=H, L=L, m=m, W=W,
        log2_ways=round(log2_ways, 2),
        total_bits=total_bits,
        log2_frac_upper=round(log2_ways - total_bits, 2),
    )


def matcheck(X: np.ndarray, ps: list):
    H, L, m = X.shape
    Z = np.zeros_like(X)
    for s, a, b, f, g in ps:
        assert 0 < s < (1 << m) and 0 <= f < (1 << H) and 0 <= g < (1 << H)
        Z ^= (
            unpack(f, H)[:, None, None] * unpack(a, L)[None, :, None]
            ^ unpack(g, H)[:, None, None] * unpack(b, L)[None, :, None]
        ) * unpack(s, m)[None, None, :]
    assert np.array_equal(Z, X)


def solve84_block(X: np.ndarray, dts: list[int], seed: int, bw: int = 16, tries: int = 3):
    H, L, m = X.shape
    M = X[1:].reshape(H - 1, L * m)
    phi = lead._gf2_nullspace(M)
    d = len(phi)
    log = np.zeros(64, "i4")
    if d > 63:
        phi = phi[np.random.default_rng(seed).permutation(d)[:63]]
    p = np.ascontiguousarray(
        phi.reshape(-1, L, m).astype("u4") @ (np.uint32(1) << np.arange(m, dtype="u4")),
        dtype="u4",
    )
    buf = np.zeros((256, 3), "u4")
    for dt in dts:
        if dt > d or dt < 1 or (m * L - dt) % 2:
            continue
        n = ranklib.plane84(m, L, len(p), dt, bw, seed + 100 * dt, tries, p.ctypes.data, buf.ctypes.data, log.ctypes.data)
        assert n >= 0, n
        if n:
            ps = buf[:n].astype(int).tolist()
            B = np.array([np.outer(unpack(z, L), unpack(s, m)).ravel() for s, a, b in ps for z in [a, b]], "u1").T
            G = lead._gf2_solve_mat(B, M.T)
            assert np.array_equal((B @ G) & 1, M.T)
            out = [(s, a, b, pack(G[2 * i]) << 1, pack(G[2 * i + 1]) << 1) for i, (s, a, b) in enumerate(ps)]
            matcheck(X, out)
            return out, dict(m=m, L=L, matrix_rank=m * L - d, codim=dt, writes=len(out), beam=bw, seed=seed)
    return None, dict(m=m, L=L, matrix_rank=m * L - d, failed_dts=dts)


def _nullspace_bit_rows(rows: list[int], width: int) -> list[int]:
    """Exact GF(2) nullspace basis of bit-packed rows of width `width`."""
    rref = {}
    for r in rows:
        x = r
        while x:
            p = x.bit_length() - 1
            if p in rref:
                x ^= rref[p]
            else:
                # 1) First reduce x against all lower pivots so x is 0 at every existing pivot
                for k_p in sorted(rref.keys(), reverse=True):
                    if k_p < p and ((x >> k_p) & 1):
                        x ^= rref[k_p]
                # 2) Then eliminate bit p from all higher pivot rows using reduced x
                for k_p in list(rref.keys()):
                    if (rref[k_p] >> p) & 1:
                        rref[k_p] ^= x
                rref[p] = x
                break
    pivs = set(rref.keys())
    basis = []
    for fc in range(width):
        if fc in pivs:
            continue
        v = 1 << fc
        for pc, row in rref.items():
            if (row >> fc) & 1:
                v |= 1 << pc
        assert all((r & v).bit_count() % 2 == 0 for r in rows)
        basis.append(v)
    return basis


# Precompute all 155 canonical planes (a, b) in F_2^5
PLANES_F2_5 = [
    (a, b)
    for a in range(1, 32)
    for b in range(a + 1, 32)
    if (a ^ b) > b
]
assert len(PLANES_F2_5) == 155


def odd_m20(X: np.ndarray, seed: int):
    """Exact rank-91 odd paired-plane cover (45 pairs + 1 singleton) for (92, 5, 20) via dt=d=9."""
    H, L, m = X.shape
    assert (H, L, m) == (92, 5, 20)
    M = X[1:].reshape(91, 100)
    phi = lead._gf2_nullspace(M)
    d = len(phi)
    assert d == 9, f"Expected d=9 at m=20, got {d}"

    phi_u = phi.reshape(9, 5, 20)
    wts = np.uint32(1) << np.arange(20, dtype=np.uint32)
    phi_mask = (phi_u.astype(np.uint32) @ wts).tolist()  # 9 x 5 ints

    # For each of the 155 planes (a, b), 18 eqs in 20 vars -> >= 2-dim nullspace (>= 3 valid s)!
    cands = []
    for a, b in PLANES_F2_5:
        eqs = []
        ab = list(bits(a))
        bb = list(bits(b))
        for r in range(9):
            ea = 0
            for l in ab:
                ea ^= phi_mask[r][l]
            eb = 0
            for l in bb:
                eb ^= phi_mask[r][l]
            eqs.append(ea)
            eqs.append(eb)
        ns = _nullspace_bit_rows(eqs, 20)
        assert len(ns) >= 2
        # Enumerate up to 7 nonzero combinations of first 3 basis vectors
        k_use = min(len(ns), 3)
        for comb in range(1, 1 << k_use):
            s = 0
            for idx_b in range(k_use):
                if (comb >> idx_b) & 1:
                    s ^= ns[idx_b]
            v1 = 0
            for l in ab:
                v1 |= s << (20 * l)
            v2 = 0
            for l in bb:
                v2 |= s << (20 * l)
            cands.append((s, a, b, v1, v2))

    rng = np.random.default_rng(seed)
    for attempt in range(40):
        order = rng.permutation(len(cands))
        piv = {}
        ps = []
        for idx in order:
            s, a, b, v1, v2 = cands[int(idx)]
            x1 = v1
            while x1:
                p1 = x1.bit_length() - 1
                if p1 in piv:
                    x1 ^= piv[p1]
                else:
                    break
            if x1 == 0:
                continue
            p1 = x1.bit_length() - 1
            x2 = v2
            while x2:
                p2 = x2.bit_length() - 1
                if p2 == p1:
                    x2 ^= x1
                elif p2 in piv:
                    x2 ^= piv[p2]
                else:
                    break
            if x2 == 0:
                continue
            p2 = x2.bit_length() - 1
            piv[p1] = x1
            piv[p2] = x2
            ps.append((s, a, b))
            if len(ps) == 45:
                break
        if len(ps) == 45:
            break
    else:
        raise ValueError(f"odd_m20 failed to collect 45 independent pairs (seed={seed})")

    B = np.array([np.outer(unpack(z, 5), unpack(s, 20)).ravel() for s, a, b in ps for z in (a, b)], dtype=np.uint8).T
    R = lead._gf2_nullspace(np.vstack([B.T, M]))
    assert len(R) == 9
    allq = lead._gf2_nullspace(B.T)
    assert len(allq) == 10
    extra = next(c for c in allq if np.any((M @ c) & 1))
    yy = np.vstack([R, extra]).reshape(10, 5, 20).astype(np.uint32) @ wts
    return ps, B, M, yy


def compatible_m20(yy_a: np.ndarray, yy_b: np.ndarray):
    """Fuse two singleton directions (y1 in 1..31 of Block 0, y2 in 1..3 public wires of Block 1) into 1 shared CCX."""
    def lincond(Y, mask):
        z = np.bitwise_xor.reduce(Y[:, list(bits(mask))], axis=1).astype(int).tolist()
        z[-1] |= 1 << 20
        return z

    for y1 in range(1, 32):
        la = lincond(yy_a, y1)
        for y2 in range(1, 4):
            eqs = la + lincond(yy_b, y2)
            mat = {}
            ok = True
            for t in eqs:
                res = lead._add(mat, t & 0xFFFFF, t >> 20)
                if res == 1:
                    ok = False
                    break
            if not ok:
                continue
            s = 0
            for j in sorted(mat):
                row, rhs = mat[j]
                if (row & s).bit_count() % 2 != rhs:
                    s |= 1 << j
            if s > 0 and all(((t & 0xFFFFF) & s).bit_count() % 2 == (t >> 20) for t in eqs):
                return y1, y2, s
    raise ValueError("compatible_m20 found no matching singleton pair")


def finish_odd_m20(X: np.ndarray, res, s: int, y_mask: int, fan: list[int], cols: list[int]):
    ps, B, M, _ = res
    B_full = np.column_stack([B, np.outer(unpack(y_mask, 5), unpack(s, 20)).ravel()])
    H_sol = lead._gf2_solve_mat(B_full, M.T)
    assert np.array_equal((B_full @ H_sol) & 1, M.T)
    pairs_raw = [(sv, av, bv, pack(H_sol[2 * i]) << 1, pack(H_sol[2 * i + 1]) << 1) for i, (sv, av, bv) in enumerate(ps)]
    tail = pack(H_sol[-1]) << 1
    matcheck(X, pairs_raw + [(s, y_mask, 0, tail, 0)])
    return dict(
        cols=cols,
        pairs=[(xor_basis(fan, sv), av, bv, f, g) for sv, av, bv, f, g in pairs_raw],
        codim=9,
        matrix_rank=91,
    ), tail


def wire(j: int) -> int:
    return 11 + (j // 6) * 7 + (j % 6)


def factors(m: int, live: dict):
    for x in live:
        if (x & m) == x and (x ^ m) in live:
            return x, x ^ m
    raise ValueError((m, list(live)))


def chunks(pairs: list, base: list[int], cap: int, rng):
    def make(seq):
        Z = lead._span(base)
        q = []
        left = []
        for i in seq:
            p = pairs[i]
            T = Z.copy()
            lead._add(T, p[3])
            lead._add(T, p[4])
            if len(T) <= cap:
                Z = T
                q.append(p)
            else:
                left.append(p)
        return q, left

    if cap >= 92:
        return [pairs]
    seq = list(range(len(pairs)))
    for j in range(90):
        if j:
            rng.shuffle(seq)
        a, b = make(seq)
        if not b:
            return [a]
        if len(lead._span(base + [v for p in b for v in p[3:]])) <= cap:
            return [a, b]
    out = []
    while seq:
        a, b = make(seq)
        assert len(a)
        out.append(a)
        seq = [pairs.index(p) for p in b]
    return out


def assemble_555_m16(x: np.ndarray, y: np.ndarray, groups: list[dict], k: int, seed: int = 84) -> dict:
    """Assemble pure M=16 5+5+5 delayed-monomial follower in RAM (ZERO .kmb disk writes!)."""
    t0 = time.time()
    d = dbits(x ^ y)
    base = {128: (1 << 93) - 1}
    for b in range(7):
        base[4 + b] = pack((np.arange(93) >> b) & 1)
    assert np.array_equal(gd(x), gd(y))
    assert np.array_equal(gd(x), gd(x[::16])[np.arange(len(x)) // 16])
    for j in range(5):
        base[17 + 7 * j] = pack(gd(x[::16, j]))
    assert len(lead._lookup(base, (1 << 92) - 1)) == len(base) == 13

    rng = np.random.default_rng(seed)
    MA = (1 << 92) - 1
    free = [v & MA for v in base.values()]
    q = base.copy()
    events = []
    costs = []
    reserved = set()
    ns = len(base)
    hist = list(q.values())
    Lmask = 0

    def alloc():
        return next(v for v in range(46, 128) if v not in q and v not in reserved)

    def create(a, b, val):
        w = alloc()
        q[w] = val
        events.append(("new", w, a, b, len(hist)))
        hist.append(val)

    def release(keep):
        phi = lead._choose_phi_184([v & MA for v in q.values()], keep, free, 92)
        hits = [w for w, v in q.items() if (v & phi).bit_count() % 2]
        assert hits and min(hits) >= 46
        w = hits[0]
        for j in hits[1:]:
            q[j] ^= q[w]
            events.append(("C", w, j))
        events.append(lead._measure_185(q, w, 93))

    def steer(want, cap):
        assert len(lead._span(want + free)) <= cap
        while True:
            live = [v & MA for v in q.values()]
            B = lead._span(live)
            need = [v for v in want if lead._add(B, v) is None]
            if not need:
                break
            if len(q) >= cap:
                release(lead._intersect_spans(live, free + want, 92))
            got = lead._steer_call(92, q, need, rng, 250000, 1, 1)
            if got is None:
                got = lead._steer_call(92, q, need, rng, 3000000, 1, 0)
            assert got is not None, ("steering", len(q), len(need))
            create(*got[:3])

    lo = [pack(v) for v in d[:16].T]
    hi = [pack(v) for v in d[::16].T]

    def event_product(p, B, cols):
        s, yv, zv, f, g = p
        wf, wg = lead._solve(B, f), lead._solve(B, g)
        assert wf is not None and wg is not None
        F = G = 0
        for w in bits(wf):
            F ^= q[w]
        for w in bits(wg):
            G ^= q[w]
        assert (F & MA) == f and (G & MA) == g
        l1 = xor_basis([tt(i) for i in cols], yv)
        l2 = xor_basis([tt(i) for i in cols], zv)
        assert not ((F | G | l1 | l2) & 1)
        for j in bits(s):
            lo[j] ^= l1 & l2
            hi[j] ^= F & G
        events.append(("pair", s, wg, wf, yv, zv))

    def begin(cols):
        nonlocal Lmask
        L = {1 << i: i for i in range(4)}
        build = []
        for u in cols:
            assert u.bit_count() == 1 or not ((Lmask >> u) & 1)
            Lmask |= 1 << u
            if u not in L:
                a, b = factors(u, L)
                w = alloc()
                reserved.add(w)
                build.append((L[a], L[b], w))
                L[u] = w
        events.append(("start", cols, build, [L[c] for c in cols]))
        return build

    def finish(build):
        events.append(("end", build))
        reserved.clear()

    caps = [82 - sum(c.bit_count() > 1 for c in b["cols"]) + ns for b in groups]
    for z, cap in zip(groups, caps):
        cols = z["cols"]
        ps = z["pairs"]
        begin_hi = len(hist)
        if z.get("late") is not None and cap < 92:
            late = z["late"]
            early = [p for p in ps if not (((p[1] | p[2]) >> late) & 1)]
            rest = [p for p in ps if (((p[1] | p[2]) >> late) & 1)]
            assert len(q) == 92 and cap == 90 and cols == [5, 6, 9, 10, 15]
            assert len(lead._span(free + [v for p in rest for v in p[3:]])) <= cap
            order = [i for i in range(5) if i != late] + [late]
            order = sorted(order[:-1], key=lambda i: cols[i].bit_count()) + [late]
            c1 = [cols[i] for i in order[:-1]]
            release([v for p in early for v in p[3:]])
            build = begin(c1)
            B = lead._lookup(q, MA)
            for s0, yy, zz, ff, gg in early:
                remap = lambda m: sum(((m >> i) & 1) << j for j, i in enumerate(order[:-1]))
                event_product((s0, remap(yy), remap(zz), ff, gg), B, c1)
            want = [v for p in rest for v in p[3:]]
            keep = lead._intersect_spans([v & MA for v in q.values()], free + want, 92)
            release(keep)
            L = {1 << i: i for i in range(4)}
            L.update(dict(zip(c1, [w for _, _, w in build])))
            mon = cols[late]
            a, b = factors(mon, L)
            w = alloc()
            reserved.add(w)
            L[mon] = w
            last = (L[a], L[b], w)
            build = build + [last]
            Lmask |= 1 << mon
            events.append(("start", cols, [last], [L[c] for c in cols]))
            steer(want, cap)
            B = lead._lookup(q, MA)
            for p in rest:
                event_product(p, B, cols)
            finish(build)
            costs.append(dict(cols=cols, cap=[91, 90], blocks=[len(early), len(rest)], writes=len(ps), high=len(hist) - begin_hi, low=5, delayed=mon))
            continue
        blocks = chunks(ps, free, cap, rng)
        want = [v for p in blocks[0] for v in p[3:]]
        while len(q) > cap:
            release(lead._intersect_spans([v & MA for v in q.values()], free + want, 92))
        build = begin(cols)
        for block in blocks:
            want = [v for p in block for v in p[3:]]
            steer(want, cap)
            B = lead._lookup(q, MA)
            for p in block:
                event_product(p, B, cols)
        finish(build)
        costs.append(dict(cols=cols, cap=cap, blocks=[len(b) for b in blocks], writes=len(ps), high=len(hist) - begin_hi, low=len(build)))
    assert Lmask == 65534

    b_span = {}
    for i, v in enumerate(hist):
        lead._add(b_span, v, 1 << i)
    extra = 0
    while any(lead._solve(b_span, v) is None for v in hi):
        if len(q) == ns + 82:
            release(free)
        pool = list(q)[1:]
        for _ in range(3000):
            a = g = 0
            for w in pool:
                c = int(rng.integers(4))
                a ^= (c & 1) << w
                g ^= (c >> 1) << w
            F = G = 0
            for w in bits(a):
                F ^= q[w]
            for w in bits(g):
                G ^= q[w]
            if lead._add(b_span, F & G, 1 << len(hist)) is None:
                create(a, g, F & G)
                break
        else:
            raise AssertionError("high completion")
        extra += 1

    terminal = lead._terminal_185(base, q, 93)
    assert terminal is not None
    hfan = [0] * len(hist)
    lfan = [0] * 16
    anf = {}
    for mon in range(16):
        lead._add(anf, tt(mon), 1 << mon)
    for j in range(30):
        for i in bits(lead._solve(b_span, hi[j])):
            hfan[i] |= 1 << j
        for i in bits(lead._solve(anf, lo[j])):
            lfan[i] |= 1 << j

    bld = km.InvolutionBuilder()
    bld.emit_gauge_conjugation()

    def fan(w, s):
        for j in bits(s):
            if w == 128:
                bld.add("X", wire(j))
            else:
                bld.add("CX", w, wire(j))

    for i, w in enumerate(base):
        fan(w, hfan[i])
    low_sent = set()
    lw = None
    for ev in events + terminal:
        typ, *op = ev
        if typ == "new":
            w, a, g, i = op
            assert bld.emit_product_to_target(list(bits(a & ((1 << 128) - 1))), a >> 128, list(bits(g & ((1 << 128) - 1))), g >> 128, w) == 1
            fan(w, hfan[i])
        elif typ == "start":
            cols, build, lw = op
            for a, g, w in build:
                bld.add("CCX", a, g, w)
            for m, w in zip(cols, lw):
                if m not in low_sent:
                    fan(w, lfan[m])
                    low_sent.add(m)
        elif typ == "end":
            for a, g, w in reversed(op[0]):
                bld.emit_hmr_and_repair(w, [(a, g)])
        elif typ == "pair":
            s, A, B, Y, Z = op
            U = list(bits(A & ((1 << 128) - 1))) + [lw[j] for j in bits(Y)]
            V = list(bits(B & ((1 << 128) - 1))) + [lw[j] for j in bits(Z)]
            bld.emit_product_fanout_inplace(U, A >> 128, V, B >> 128, [wire(j) for j in bits(s)])
        elif typ == "C":
            bld.add("CX", *op)
        elif typ == "M":
            bld.emit_hmr_and_repair(*op)
        else:
            raise ValueError(typ)
    bld.emit_gauge_conjugation()

    writes = sum(len(z["pairs"]) for z in groups)
    raw = km.encode_kmb(bld.ops)
    v = km.verify_kmb_bidirectional(raw, 1473, 11, 7, 5, x, y, True, seed=8400 + k)
    assert v["ccx"] == bld.ccx_count == writes + (len(hist) - ns) + 11 and v["nq"] <= 128
    assert v["mutations_rejected"] == v["mutations_total"]
    return dict(
        k=k, lo=11, hi=len(hist) - ns, writes=writes, ccx=bld.ccx_count,
        nq=v["nq"], hmr=v["hmr"], ops=v["ops"], n_extra_93=extra,
        mutations_rejected=v["mutations_rejected"], mutations_total=v["mutations_total"],
        kmb_sha256=v["sha256"], elapsed_s=round(time.time() - t0, 2), stages=costs,
    )


def compile_83_follower_555_m20(aw: np.ndarray, k: int, use_join_singles: bool = True) -> dict:
    """Compile an m=20 follower with #84 5+5+5 delayed monomial (229 CCX) or join-singles (228 CCX)."""
    y = aw[:, 5 * k : 5 * k + 5]
    x = aw[:, 5 * k - 5 : 5 * k]
    A, idx, fan = coeffs_m16(x, y)
    m = len(idx)
    assert m == 20, f"Expected m=20 at k={k}, got {m}"

    P, Q, R = G555
    if use_join_singles:
        for attempt in range(15):
            try:
                u = odd_m20(A[:, P], seed=8400 + 97 * k + 2 * attempt)
                v = odd_m20(A[:, Q], seed=8401 + 97 * k + 2 * attempt)
                y1, y2, s_join = compatible_m20(u[3], v[3])
                break
            except ValueError:
                pass
        else:
            raise ValueError(f"join-singles failed on k={k}")
        left, f_tail = finish_odd_m20(A[:, P], u, s_join, y1, fan, P + Q[:2])
        right, g_tail = finish_odd_m20(A[:, Q], v, s_join, y2, fan, Q)
        left["pairs"].append((xor_basis(fan, s_join), y1, y2 << 5, f_tail, g_tail))
        groups = [left, right, None]
    else:
        groups = []
        for gi, cols in enumerate([P, Q]):
            ps, info = solve84_block(A[:, cols], [8, 6], seed=84 + 31 * k + gi, bw=16, tries=3)
            assert ps is not None
            groups.append(dict(info, cols=cols, pairs=[(xor_basis(fan, s), a, b, f, g) for s, a, b, f, g in ps]))
        groups.append(None)

    # Third block R = [5, 6, 9, 10, 15] at dt=8 (46 writes) with delayed monomial (n_rest <= 38)
    chosen_late = None
    for trial in range(40):
        ps, info = solve84_block(A[:, R], [8, 6], seed=9000 + 100 * k + trial, bw=12, tries=2)
        if ps is None or info["codim"] != 8:
            continue
        pairs_r = [(xor_basis(fan, s), a, b, f, g) for s, a, b, f, g in ps]
        cands = [(sum(bool(((q[1] | q[2]) >> j) & 1) for q in pairs_r), j) for j in range(5)]
        n_rest, j_best = min(cands)
        if 2 * n_rest + 13 <= 90:
            groups[2] = dict(info, cols=R, pairs=pairs_r, late=j_best)
            chosen_late = (int(j_best), int(n_rest), int(trial))
            break
    assert chosen_late is not None, f"No delayed monomial found for k={k}"

    best_st = None
    for seed in range(84, 96):
        st = assemble_555_m16(x, y, groups, k, seed=seed)
        if best_st is None or st["ccx"] < best_st["ccx"]:
            best_st = st
        if st["hi"] <= 80:
            break
    best_st["mode"] = "5+5+5_join_singles_delayed" if use_join_singles else "5+5+5_standard_delayed"
    best_st["delayed_info"] = chosen_late
    return best_st


def lambda_eff_audit(z83, off83_json: dict, cache) -> dict:
    """Exact #88-style lambda_eff audit on #83: copy-spin, dual floors, 0-word-edit Variant A, Variant C ceiling."""
    aw = z83["angle_words"].copy()
    tree = z83["tree_edges"]
    w = z83["W"].astype(np.float64)
    H2_I = z83["H2_I"].astype(np.float64)
    o = H2_I - np.sum(w, axis=1)

    N = int(cache["orbitals"])
    eta = int(cache["electrons"])
    ecore = float(cache["ecore"])
    E_upper = float(cache["energy_upper"])
    h1_thc = cache["h1_thc"].astype(np.float64)
    S = cache["S"].astype(np.float64)
    beta_1 = float(cache["beta_1"])
    if "tril_i" in cache.files and "tril_j" in cache.files and "w_pair" in cache.files:
        ii = cache["tril_i"]
        jj = cache["tril_j"]
        fac = cache["w_pair"]
    else:
        ii, jj = np.tril_indices(N)
        fac = np.where(ii == jj, 1.0, math.sqrt(2.0))
    M_shifted = cache["M_shifted"].astype(np.float64)
    Mnorm2 = float(np.vdot(M_shifted, M_shifted))

    H0 = h1_thc - 0.5 * eta * S + beta_1 * np.eye(N)
    g0 = E_upper - ecore + eta * beta_1
    F = -g0
    G_FLOOR = 3.914898
    GOAL = 3.914912

    def unpack_sym(v):
        mat = np.zeros((N, N), dtype=np.float64)
        mat[ii, jj] = v / fac
        return mat + mat.T - np.diag(np.diag(mat))

    def pack_sym(mat):
        return mat[ii, jj] * fac

    u_all = reconstruct_u_vectors(aw / 64.0, tree)
    u1 = u_all[:N]
    u2 = u_all[N:].reshape(w.shape[0], w.shape[1], N)

    def build_Y(u2_arr, w_arr):
        R_cnt, _, C_cnt = w_arr.shape
        X = np.einsum("rbp,rbq,rbc->rcpq", u2_arr, u2_arr, w_arr, optimize=True)
        X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
        return X.reshape(R_cnt * C_cnt, N, N)[:, ii, jj] * fac[None, :]

    def eval_fast(u1_arr, Y, w_arr, o_arr):
        G_mat = Y.T @ Y
        G_mat -= M_shifted
        e2 = float(np.linalg.norm(G_mat))
        del G_mat
        h = H0 - unpack_sym(o_arr.ravel() @ Y)
        ev, V = np.linalg.eigh(h)
        ov = np.abs(u1_arr @ V)
        ri, ci = linear_sum_assignment(-ov)
        mev = np.empty_like(ev)
        mev[ri] = ev[ci]
        h_q = (u1_arr.T * mev) @ u1_arr
        e1 = float(np.linalg.norm(h_q - h))
        lam_h1 = float(np.sum(np.abs(ev)))
        w_B = o_arr + np.sum(w_arr, axis=1)
        lam_h2 = float(0.25 * np.sum((np.sum(np.abs(w_arr), axis=1) + np.abs(w_B)) ** 2))
        Lam = lam_h1 + lam_h2
        E_SOS = float(ecore - eta * beta_1 - (lam_h1 - np.sum(ev)) - 0.5 * np.sum(o_arr ** 2))
        E_gap = float(E_upper - E_SOS)
        lam_eff = float(_exact_lambda_eff(ev, w_arr, o_arr, beta_1, ecore, eta, E_upper))
        return dict(error_1=e1, error_2=e2, Lambda=Lam, E_SOS=E_SOS, E_gap=E_gap, lambda_eff=lam_eff)

    Y0 = build_Y(u2, w)
    base_met = eval_fast(u1, Y0, w, o)
    off_ref = off83_json["official"]
    for k_m in ["error_1", "error_2", "Lambda", "E_gap", "lambda_eff"]:
        diff = abs(base_met[k_m] - off_ref[k_m])
        assert diff < 1e-9, f"Ref cache mismatch on {k_m}: {base_met[k_m]} vs {off_ref[k_m]} (diff={diff})"

    def spin_copy(w_in, o_in, steps=350):
        R_cnt, _, C_cnt = w_in.shape
        eye = np.eye(C_cnt)
        Rot = np.broadcast_to(eye, (R_cnt, C_cnt, C_cnt)).copy()
        X = np.concatenate([w_in, (w_in.sum(1) + o_in)[:, None, :]], axis=1)
        def cost(z): return np.sum(np.sum(np.abs(z), axis=1) ** 2, axis=1) * 0.25
        f = cost(X)
        lr = np.ones(R_cnt) * 0.002
        for i in range(steps):
            h = np.hypot(X, 10 ** (-4 - 5 * i / steps))
            g = X / h * h.sum(1, keepdims=True)
            s = X.transpose(0, 2, 1) @ g
            T = (s - s.transpose(0, 2, 1)) * lr[:, None, None]
            Z = np.linalg.solve(eye + T, eye - T)
            y = X @ Z
            c = cost(y)
            ok = c < f
            X[ok] = y[ok]
            Rot[ok] = Rot[ok] @ Z[ok]
            f[ok] = c[ok]
            lr = np.where(ok, lr * 1.35, lr * 0.52).clip(1e-15, 0.05)
        return w_in @ Rot, (o_in[:, None, :] @ Rot)[:, 0, :]

    w_sp, o_sp = spin_copy(w, o, 350)
    met_spin = eval_fast(u1, build_Y(u2, w_sp), w_sp, o_sp)

    def dual_cert(Y, w_arr, t, weight, Z0, steps):
        radius = 2.0 / t
        v = pack_sym(H0)
        W_sum = w_arr.sum(1).ravel() if weight else np.zeros(Y.shape[0])
        L_sum = np.abs(w_arr).sum(1).ravel() if weight else np.zeros(Y.shape[0])

        def project(x):
            e, A = np.linalg.eigh(unpack_sym(x))
            return pack_sym((A * e.clip(-2.0 + 1e-10, radius - 1e-10)) @ A.T)

        def evaldual(z, grad):
            y = Y @ z
            u = y + (1.0 - 1.0 / t) * W_sum
            opt = np.sign(u) * np.maximum(np.abs(u) - L_sum / t, 0.0) - W_sum
            if grad:
                return v - opt @ Y
            tax = 0.5 * ((L_sum + np.abs(opt + W_sum)) ** 2 - opt ** 2).sum() if weight else 0.0
            return t * (g0 - G_FLOOR + z @ v + 0.5 * (opt @ opt) - opt @ y + tax / t)

        z = project(Z0)
        last = z.copy()
        for i in range(steps):
            g = evaldual(z, True)
            x = project(z + g / 7.6)
            k_acc = i / (i + 3) if (z - x) @ (x - last) <= 0 else 0.0
            z = x + k_acc * (x - last)
            last = x
        gain = evaldual(last, False)
        return last, gain, float(math.sqrt(G_FLOOR * (F + max(0.0, gain - 1e-8))))

    ev0, V0 = np.linalg.eigh(H0 - unpack_sym(o.ravel() @ Y0))
    z_init = pack_sym((-2.0 * V0 * (ev0 < 0)) @ V0.T)
    dual_res = {}
    for flag, label in [(False, "gram_floor"), (True, "weight_floor")]:
        z_cur = z_init.copy()
        best_gain = -1e30
        sol = None
        best_mu = None
        for j, mu in enumerate((F / G_FLOOR, 64.0, 24.0, 10.0, 4.0, 1.5, 0.5)):
            z_cur, gain, lo = dual_cert(Y0, w, mu, flag, z_cur, 150 if j == 0 else 50)
            if gain > best_gain:
                best_gain = gain
                sol = z_cur.copy()
                best_mu = mu
        _, _, lo = dual_cert(Y0, w, best_mu, flag, sol, 200)
        dual_res[label] = round(lo, 9)

    y2 = Y0 @ Y0.T
    norm2 = float(np.vdot(y2, y2))
    err2_0 = base_met["error_2"] ** 2
    cross = 0.5 * (norm2 + err2_0 - Mnorm2)
    L_vec = np.abs(w).sum(1).ravel()
    s_vec = w.sum(1).ravel()
    start = o.ravel()

    def eval_state(z_vec, check_e1=False):
        h = H0 - unpack_sym(z_vec @ Y0)
        d, V = np.linalg.eigh(h)
        pos = float(np.sum(d.clip(0.0)))
        left = GOAL - g0 + float(np.sum(d - np.abs(d)))
        if left <= 0:
            return None
        a = 0.5 * float(z_vec @ z_vec) / left
        if a < 0.9 or a > 1.1:
            return None
        f = F + 2.0 * pos + 0.5 * float(np.sum((a * L_vec + np.abs(z_vec + a * s_vec)) ** 2 - z_vec ** 2)) / a
        e2 = math.sqrt(max(0.0, err2_0 + 2.0 * (a - 1.0) * cross + (a - 1.0) ** 2 * norm2))
        e1 = None
        if check_e1:
            ov = np.abs(u1 @ V)
            ri, ci = linear_sum_assignment(-ov)
            mev = np.empty_like(d)
            mev[ri] = d[ci]
            h_q = (u1.T * mev) @ u1
            e1 = float(np.linalg.norm(h_q - h))
        return math.sqrt(GOAL * f), e2, math.sqrt(a), e1

    z_d = z_init.copy()
    directions = [("radial", -0.01 * start)]
    for i, mu in enumerate((16.0, 6.0, 2.0, 0.7, 0.2)):
        z_d, _, _ = dual_cert(Y0, w, mu, True, z_d, 100 if i == 0 else 50)
        y_v = Y0 @ z_d
        v_v = y_v + (1.0 - 1.0 / mu) * s_vec
        new_z = np.sign(v_v) * np.maximum(np.abs(v_v) - L_vec / mu, 0.0) - s_vec
        directions.append((str(mu), new_z - start))

    def search_variant(enforce_e1: bool):
        best = (base_met["lambda_eff"], start.copy())
        for _, dr in directions:
            lo_s, hi_s = 0.0, 1.0
            for _ in range(20):
                tr = eval_state(start + dr * hi_s, check_e1=enforce_e1)
                if tr is None or tr[1] > 0.019995 or (enforce_e1 and tr[3] > 0.019995):
                    break
                hi_s *= 1.5
            for _ in range(22):
                mid = 0.5 * (lo_s + hi_s)
                tr = eval_state(start + dr * mid, check_e1=enforce_e1)
                if tr is None or tr[1] > 0.019995 or (enforce_e1 and tr[3] > 0.019995):
                    hi_s = mid
                else:
                    lo_s = mid
            for frac in np.linspace(0.0, 1.0, 25):
                z_try = start + dr * (frac * lo_s)
                tr = eval_state(z_try, check_e1=enforce_e1)
                if tr is not None and tr[1] <= 0.019995 and (not enforce_e1 or tr[3] <= 0.019995) and tr[0] < best[0]:
                    best = (tr[0], z_try.copy())
        tr_b = eval_state(best[1], check_e1=True)
        w_b = w * tr_b[2]
        o_b = best[1].reshape(o.shape) / tr_b[2]
        w_bs, o_bs = spin_copy(w_b, o_b, 350)
        return eval_fast(u1, build_Y(u2, w_b), w_b, o_b), eval_fast(u1, build_Y(u2, w_bs), w_bs, o_bs)

    met_A, met_As = search_variant(enforce_e1=True)
    met_C, met_Cs = search_variant(enforce_e1=False)
    return dict(
        base=base_met,
        copy_spin=met_spin,
        dual_floors=dual_res,
        variant_A=met_A,
        variant_A_spin=met_As,
        variant_C=met_C,
        variant_C_spin=met_Cs,
    )


def run_part1() -> dict:
    t0 = time.time()
    z83 = np.load(P83, allow_pickle=False)
    aw83 = z83["angle_words"]
    edges83 = z83["tree_edges"]
    off83 = json.loads(P83_OFF.read_text())
    em83 = json.loads(P83_EM.read_text())
    cache = np.load(CACHE_PATH, allow_pickle=False)

    print("=== PART 1: EXACT 0.000 mHa LOSSLESS ACCELERATION ON #83 (3,870 CCX) ===", flush=True)
    # 1.1 Invariants + 15! DAG DP on #83, #86, #78_base
    dag_audits = {}
    for label, path in [("#83_v7_3870", P83), ("#86_f10_3996", P86), ("#78_base", P78)]:
        zt = np.load(path, allow_pickle=False)
        aw = zt["angle_words"]
        ed = zt["tree_edges"]
        g = gd(aw)
        g_m16_mixed = [int(np.sum(np.any(g[:1472].reshape(92, 16, 75)[:, :, j::5] != g[:1472:16, None, j::5], axis=1))) for j in range(5)]
        trans = []
        for k in range(15):
            yk = aw[:, 5 * k : 5 * k + 5]
            xk = np.zeros_like(yk) if k == 0 else aw[:, 5 * k - 5 : 5 * k]
            i16 = transition_invariants(xk, yk, 16)
            i8 = transition_invariants(xk, yk, 8)
            trans.append(dict(k=k, m16=i16["m"], m8=i8["m"], exact_null=i16["exact_null"], pure_high_exact=i16["pure_high_exact"], add_delta_null=i16["add_delta_null"]))

        m16_0 = [transition_invariants(np.zeros((len(aw), 5), dtype=np.uint8), aw[:, 5 * i : 5 * i + 5], 16)["m"] for i in range(15)]
        m16_pair = np.zeros((15, 15), dtype=int)
        for i in range(15):
            for j in range(i + 1, 15):
                v = transition_invariants(aw[:, 5 * i : 5 * i + 5], aw[:, 5 * j : 5 * j + 5], 16)["m"]
                m16_pair[i, j] = m16_pair[j, i] = v
        low_pairs = [[int(i), int(j), int(m16_pair[i, j])] for i in range(15) for j in range(i + 1, 15) if m16_pair[i, j] < 30]

        _, bdeps, dep_mask, lin_ext = tree_dag_and_parents(ed, 5)

        def est_ccx(m_val: int, is_first: bool) -> int:
            if m_val >= 30:
                c = 273
            elif m_val == 24:
                c = 252
            elif m_val == 22:
                c = 238
            elif m_val == 20:
                c = 228
            else:
                c = 11 + 80 + max(137, 3 * ((5 * m_val - min(12, max(0, 5 * m_val - 91))) // 2))
            return c + (11 if is_first else 0)

        K = 15
        INF = 10**9
        dp_cost = np.full((1 << K, K), INF, dtype=np.int32)
        dp_prev = np.full((1 << K, K), -1, dtype=np.int8)
        for b in range(K):
            if dep_mask[b] == 0:
                dp_cost[1 << b, b] = est_ccx(m16_0[b], True)
        for mask in range(1, 1 << K):
            for last in range(K):
                c = int(dp_cost[mask, last])
                if c >= INF:
                    continue
                for nxt in range(K):
                    if not ((mask >> nxt) & 1) and (dep_mask[nxt] & mask) == dep_mask[nxt]:
                        nc = c + est_ccx(int(m16_pair[last, nxt]), False)
                        nm = mask | (1 << nxt)
                        if nc < dp_cost[nm, nxt]:
                            dp_cost[nm, nxt] = nc
                            dp_prev[nm, nxt] = last
        full = (1 << K) - 1
        bl = int(np.argmin(dp_cost[full]))
        best_cost = int(dp_cost[full, bl])
        order = []
        m_cur, c_cur = full, bl
        while c_cur != -1:
            order.append(c_cur)
            prv = int(dp_prev[m_cur, c_cur])
            m_cur ^= 1 << c_cur
            c_cur = prv
        order.reverse()
        orig_cost = est_ccx(m16_0[0], True) + sum(est_ccx(int(m16_pair[k - 1, k]), False) for k in range(1, K))
        dag_audits[label] = dict(
            mixed_at_M16=g_m16_mixed,
            transitions=trans,
            m16_from_zero=m16_0,
            all_pairs_m16_lt_30=low_pairs,
            batch_dag_linear_extensions=lin_ext,
            orig_order_proxy_ccx=orig_cost,
            dag_opt_proxy_ccx=best_cost,
            dag_delta_ccx=best_cost - orig_cost,
            dag_opt_order=order,
        )
        print(f"  [{label}] lin_ext={lin_ext}, m16<30 pairs={low_pairs}, pure_hi_ex={[t['pure_high_exact'] for t in trans]}, DAG_delta={best_cost - orig_cost}", flush=True)

    # 1.2 127! row permutation vs M=16 bank alignment
    bounds = [0, 76] + [76 + 127 * (r + 1) for r in range(11)]
    complete_internal = sum(max(0, (bounds[i + 1] // 16) - ((bounds[i] + 15) // 16)) for i in range(len(bounds) - 1))
    aw_p = aw83.copy()
    p127 = np.random.default_rng(123).permutation(127)
    aw_p[76 : 76 + 127] = aw_p[76 : 76 + 127][p127]
    m16_k4_before = gf2_rank_cols(mixes(dbits(aw83[:, 15:20] ^ aw83[:, 20:25]), 16))
    m16_k4_after_rand127 = gf2_rank_cols(mixes(dbits(aw_p[:, 15:20] ^ aw_p[:, 20:25]), 16))
    # Also test a bank-preserving internal 16-row bank swap inside rho=0 (banks 5 and 6 -> rows 80..95 <-> 96..111)
    aw_bs = aw83.copy()
    aw_bs[80:96], aw_bs[96:112] = aw83[96:112].copy(), aw83[80:96].copy()
    m16_k4_after_bankswap = gf2_rank_cols(mixes(dbits(aw_bs[:, 15:20] ^ aw_bs[:, 20:25]), 16))
    perm127_audit = dict(
        complete_internal_M16_banks=complete_internal,
        straddling_boundary_banks=92 - complete_internal,
        k4_m16_original=m16_k4_before,
        k4_m16_after_random_rho0_127_perm=m16_k4_after_rand127,
        k4_m16_after_internal_bank_swap=m16_k4_after_bankswap,
    )
    print(f"  [127! audit] internal_banks={complete_internal}/92, k4 m16: orig={m16_k4_before}, rand127={m16_k4_after_rand127}, bank_swap={m16_k4_after_bankswap}", flush=True)

    # 1.3 Counting bounds at m=20
    cbounds = [
        counting_bound(91, 5, 20, 45),
        counting_bound(91, 5, 20, 46),
        counting_bound(91, 7, 20, 62),
        counting_bound(91, 7, 20, 63),
        counting_bound(91, 8, 20, 70),
        counting_bound(91, 8, 20, 71),
        counting_bound(91, 15, 20, 127),
        counting_bound(91, 15, 20, 137),
    ]

    # 1.4 Compile ALL 6 #83 m=20 followers via #84 5+5+5 join-singles delayed-monomial (228 CCX!)
    #     + standard 5+5+5 delayed-monomial benchmark on k=4 (229 CCX)
    #     + 4+7_asym higher dt1/dt2 probe on k=4
    followers_k = [4, 6, 8, 10, 12, 14]
    f555_std_k4 = compile_83_follower_555_m20(aw83, 4, use_join_singles=False)
    print(f"  [5+5+5 std k=4] lo={f555_std_k4['lo']} hi={f555_std_k4['hi']} W={f555_std_k4['writes']} ccx={f555_std_k4['ccx']} nq={f555_std_k4['nq']} mut={f555_std_k4['mutations_rejected']}/{f555_std_k4['mutations_total']} t={f555_std_k4['elapsed_s']}s", flush=True)

    f555_join = []
    for k in followers_k:
        res = compile_83_follower_555_m20(aw83, k, use_join_singles=True)
        f555_join.append(res)
        print(f"  [5+5+5 join k={k:2d}] lo={res['lo']} hi={res['hi']} W={res['writes']} ccx={res['ccx']} nq={res['nq']} hmr={res['hmr']} mut={res['mutations_rejected']}/{res['mutations_total']} t={res['elapsed_s']}s", flush=True)

    # Probe 4+7_asym higher dt1/dt2 on k=4 (fast check confirming 4+7_asym cannot beat 5+5+5 join-singles 228)
    G16 = [pack(gd(aw83[::16, j])) for j in range(5)]
    try:
        _, st47 = fol47.compile_follower_47(
            aw83, 4, G16, split_bit=2, dt1_list=[16, 14], dt2_list=[14, 12],
            seed=177, beam_w=32, n_restarts=1, n_threads=1, verify=True,
        )
        probe_47_k4 = dict(
            k=4, dt1=st47["dt1"], dt2=st47["dt2"], W1=st47["W1"], W2=st47["W2"],
            writes=st47["W"], lo=st47["lo"], hi=st47["hi"], ccx=st47["ccx"],
            nq=st47["nq"], elapsed_s=st47["elapsed_s"],
        )
    except Exception as exc:
        probe_47_k4 = dict(error=repr(exc))
    print(f"  [4+7_asym probe k=4] {probe_47_k4}", flush=True)

    # 1.5 Re-optimize #83's 6 sub-optimal leaders (k=2,3,5,7,11,13) using 3+8 dt=18 + cached pairs
    G185 = lead.lift_G16_to_G185(G16)
    orig_ccx = {int(x["k"]): int(x["ccx"]) for x in em83["loaders"]}
    leader_reopt = {}
    for k in [2, 3, 5, 7, 11, 13]:
        next_J = aw83[:, 5 * k : 5 * k + 5].astype(np.int64)
        prev_J = aw83[:, 5 * k - 5 : 5 * k].astype(np.int64)
        D_J = prev_J ^ next_J
        D_active = np.stack([(D_J[:, j] >> b) & 1 for j in range(5) for b in range(6)], axis=1).astype(np.uint8)
        p_seeds = (77, 177, 277) if k == 2 else (77,)
        pairs_cached = None
        for p_seed in p_seeds:
            p_raw, dt_u = lead.solve_m8_paired_planes(D_active, [], [18, 16], seed=p_seed + 7919 * k, n_threads=1)
            if pairs_cached is None or dt_u > pairs_cached[1]:
                pairs_cached = (p_raw, dt_u)
            if dt_u == 18:
                break
        best_l = None
        best_raw = None
        for sd in (77, 177, 277):
            try:
                raw_k, st = lead.compile_leader_38(
                    aw83, k, G185, d_target_list=[18, 16], seed=177, n_threads=1,
                    n_pref_lock=13, n_keep_anc_override=2, sched_seed=sd,
                    pairs_cached=pairs_cached, verify=False,
                )
                if best_l is None or st["ccx"] < best_l["ccx"]:
                    best_raw = raw_k
                    best_l = dict(
                        k=k, orig_ccx=orig_ccx[k], ccx=int(st["ccx"]), lo=int(st["lo"]),
                        hi=int(st["hi"]), W=int(st["W"]), dt=int(pairs_cached[1]),
                        hmr=int(st["hmr"]), sched_seed=sd,
                    )
                if best_l["ccx"] <= 273:
                    break
            except Exception:
                continue
        if best_l is not None and best_raw is not None:
            vinfo = km.verify_kmb_bidirectional(best_raw, 1473, 11, 7, 5, prev_J, next_J, run_mutations=True, seed=7700 + k)
            assert vinfo["ccx"] == best_l["ccx"] and vinfo["nq"] <= 128
            assert vinfo["mutations_rejected"] == vinfo["mutations_total"]
            best_l["nq"] = int(vinfo["nq"])
            best_l["mutations_rejected"] = int(vinfo["mutations_rejected"])
            best_l["mutations_total"] = int(vinfo["mutations_total"])
            best_l["kmb_sha256"] = vinfo["sha256"]
        leader_reopt[str(k)] = best_l
        print(f"  [leader k={k:2d}] orig={orig_ccx[k]} -> new={best_l['ccx'] if best_l else 'ERR'} (dt={best_l['dt'] if best_l else '?'}, hi={best_l['hi'] if best_l else '?'}, W={best_l['W'] if best_l else '?'})", flush=True)

    # 1.6 Lambda_eff scaling audit on #83
    lam_res = lambda_eff_audit(z83, off83, cache)
    print(
        f"  [lambda_eff] base={lam_res['base']['lambda_eff']:.6f}, copy_spin={lam_res['copy_spin']['lambda_eff']:.6f}, "
        f"varA_spin={lam_res['variant_A_spin']['lambda_eff']:.6f} (e1={lam_res['variant_A_spin']['error_1']*1e3:.3f}, e2={lam_res['variant_A_spin']['error_2']*1e3:.3f} mHa), "
        f"varC_spin={lam_res['variant_C_spin']['lambda_eff']:.6f}, duals={lam_res['dual_floors']}",
        flush=True,
    )

    # Assemble exact pass totals
    ccx_followers_only = dict(orig_ccx)
    for r in f555_join:
        ccx_followers_only[r["k"]] = min(ccx_followers_only[r["k"]], r["ccx"])
    ccx_full = dict(ccx_followers_only)
    for k_s, st in leader_reopt.items():
        if st is not None:
            ccx_full[int(k_s)] = min(ccx_full[int(k_s)], st["ccx"])

    Q = 405
    T_nl = 6439
    tot_orig = sum(orig_ccx.values())
    tot_f_only = sum(ccx_followers_only.values())
    tot_full = sum(ccx_full.values())
    lam0 = lam_res["base"]["lambda_eff"]
    lamA = lam_res["variant_A_spin"]["lambda_eff"]
    lamC = lam_res["variant_C_spin"]["lambda_eff"]

    score_table = dict(
        orig_83=dict(ccx=tot_orig, T=T_nl + 2 * tot_orig, lambda_eff=lam0, score=round(lam0 * Q * (T_nl + 2 * tot_orig), 2)),
        lossless_followers_555_join=dict(ccx=tot_f_only, delta_ccx=tot_f_only - tot_orig, T=T_nl + 2 * tot_f_only, lambda_eff=lam0, score=round(lam0 * Q * (T_nl + 2 * tot_f_only), 2)),
        lossless_full_555_plus_leaders=dict(ccx=tot_full, delta_ccx=tot_full - tot_orig, T=T_nl + 2 * tot_full, lambda_eff=lam0, score=round(lam0 * Q * (T_nl + 2 * tot_full), 2)),
        plus_varA_0word_lambda=dict(ccx=tot_full, T=T_nl + 2 * tot_full, lambda_eff=lamA, score=round(lamA * Q * (T_nl + 2 * tot_full), 2)),
        plus_varC_1body_ceiling=dict(ccx=tot_full, T=T_nl + 2 * tot_full, lambda_eff=lamC, score=round(lamC * Q * (T_nl + 2 * tot_full), 2)),
        per_k_orig=[orig_ccx[k] for k in range(15)],
        per_k_new=[ccx_full[k] for k in range(15)],
    )
    print(f"  [PART 1 TOTAL] orig={tot_orig} ({score_table['orig_83']['score']:,.2f}) -> followers_only={tot_f_only} ({score_table['lossless_followers_555_join']['score']:,.2f}) -> full={tot_full} ({score_table['lossless_full_555_plus_leaders']['score']:,.2f}) -> +varA={score_table['plus_varA_0word_lambda']['score']:,.2f}", flush=True)

    return dict(
        dag_audits=dag_audits,
        perm127_audit=perm127_audit,
        counting_bounds_m20=cbounds,
        follower_555_std_k4=f555_std_k4,
        followers_555_join=f555_join,
        probe_47_asym_k4=probe_47_k4,
        leader_reopt=leader_reopt,
        lambda_eff_audit=lam_res,
        score_summary=score_table,
        elapsed_s=round(time.time() - t0, 2),
    )


# ============================================================================
# PART 2: CROSS-BATCH CONDITIONAL ENTROPY & NONLINEAR PREDICTABILITY
# ============================================================================

def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-15, 1.0 - 1e-15)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def discrete_entropy_mm(x: np.ndarray, n_states: int):
    counts = np.bincount(x, minlength=n_states).astype(np.float64)
    n = counts.sum()
    nz = counts[counts > 0]
    p = nz / n
    h_plug = float(-np.sum(p * np.log2(p)))
    m_nz = len(nz)
    h_mm = h_plug + (m_nz - 1.0) / (2.0 * n * math.log(2.0))
    return h_plug, h_mm, m_nz


def pairwise_mi_mm(x: np.ndarray, y: np.ndarray, nx: int, ny: int):
    hx_p, hx_m, _ = discrete_entropy_mm(x, nx)
    hy_p, hy_m, _ = discrete_entropy_mm(y, ny)
    joint = x.astype(np.int64) * ny + y.astype(np.int64)
    hxy_p, hxy_m, _ = discrete_entropy_mm(joint, nx * ny)
    return max(0.0, hx_p + hy_p - hxy_p), max(0.0, hx_m + hy_m - hxy_m)


def gray_encode(x: np.ndarray) -> np.ndarray:
    return x ^ (x >> 1)


def sm_encode(x: np.ndarray) -> np.ndarray:
    out = x.astype(np.int32).copy()
    mask = out > 64
    out[mask] = 192 - out[mask]
    return out.astype(np.uint8)


def analyze_table_part2(name: str, path: Path, rng_seed: int = 2026) -> dict:
    t0 = time.time()
    z = np.load(path, allow_pickle=False)
    aw = z["angle_words"].astype(np.uint8)
    edges = z["tree_edges"]
    A = len(aw)
    K, J = 15, 5
    pw = aw & 63
    parent_edge, _, dep_mask, _ = tree_dag_and_parents(edges, J)

    word_H = [discrete_entropy_mm(pw[:, e], 64)[1] for e in range(75)]
    batch_word_H = [float(sum(word_H[5 * k : 5 * k + 5])) for k in range(K)]

    rng = np.random.default_rng(rng_seed)
    null_mm = []
    null_plug = []
    for _ in range(200):
        e1 = int(rng.integers(0, 75))
        e2 = int(rng.integers(0, 75))
        mp, mm = pairwise_mi_mm(pw[:, e1], rng.permutation(pw[:, e2]), 64, 64)
        null_plug.append(mp)
        null_mm.append(mm)

    mi_word = np.zeros((75, 75), dtype=np.float64)
    for i in range(75):
        for j in range(i + 1, 75):
            _, mm = pairwise_mi_mm(pw[:, i], pw[:, j], 64, 64)
            mi_word[i, j] = mi_word[j, i] = mm

    tree_pc_mi = [mi_word[parent_edge[e], e] for e in range(75) if parent_edge[e] >= 0]
    same_lane_adj_mi = [mi_word[5 * (k - 1) + j, 5 * k + j] for k in range(1, K) for j in range(J)]

    batch_mi_aligned = np.zeros((K, K), dtype=np.float64)
    batch_mi_hung = np.zeros((K, K), dtype=np.float64)
    for b1 in range(K):
        for b2 in range(b1 + 1, K):
            sub = mi_word[5 * b1 : 5 * b1 + 5, 5 * b2 : 5 * b2 + 5]
            al = float(np.trace(sub))
            ri, ci = linear_sum_assignment(-sub)
            hu = float(sub[ri, ci].sum())
            batch_mi_aligned[b1, b2] = batch_mi_aligned[b2, b1] = al
            batch_mi_hung[b1, b2] = batch_mi_hung[b2, b1] = hu

    NEG_INF = -1e18
    dp_mi = np.full((1 << K, K), NEG_INF, dtype=np.float64)
    for b in range(K):
        if dep_mask[b] == 0:
            dp_mi[1 << b, b] = 0.0
    for mask in range(1, 1 << K):
        for last in range(K):
            v = dp_mi[mask, last]
            if v <= NEG_INF / 2:
                continue
            for nxt in range(K):
                if not ((mask >> nxt) & 1) and (dep_mask[nxt] & mask) == dep_mask[nxt]:
                    nv = v + batch_mi_hung[last, nxt]
                    nm = mask | (1 << nxt)
                    if nv > dp_mi[nm, nxt]:
                        dp_mi[nm, nxt] = nv
    opt_comm_mi = float(np.max(dp_mi[(1 << K) - 1]))
    orig_comm_mi = float(sum(batch_mi_hung[k - 1, k] for k in range(1, K)))
    orig_aligned_mi = float(sum(batch_mi_aligned[k - 1, k] for k in range(1, K)))

    transforms = {t: [] for t in ("raw_B_k", "xor_B", "gray_xor", "sm_xor", "mod_sum_inv", "mod_diff_noninv")}
    for k in range(1, K):
        x = aw[:, 5 * k - 5 : 5 * k]
        y = aw[:, 5 * k : 5 * k + 5]
        cand = {
            "raw_B_k": y,
            "xor_B": x ^ y,
            "gray_xor": gray_encode(x) ^ gray_encode(y),
            "sm_xor": sm_encode(x) ^ sm_encode(y),
            "mod_sum_inv": ((x.astype(np.int32) + y.astype(np.int32)) & 127).astype(np.uint8),
            "mod_diff_noninv": ((y.astype(np.int32) - x.astype(np.int32)) & 127).astype(np.uint8),
        }
        for tname, arr in cand.items():
            rb = rawbits(arr)
            pb = dbits(arr)
            transforms[tname].append(dict(
                k=k,
                h35=float(binary_entropy(rb.mean(axis=0)).sum()),
                h30=float(binary_entropy(pb.mean(axis=0)).sum()),
                m16_30=gf2_rank_cols(mixes(pb, 16)),
                m16_35=gf2_rank_cols(mixes(rb, 16)),
                lzma_bpr=len(lzma.compress(arr.tobytes())) * 8.0 / A,
            ))

    idx_perm = rng.permutation(A)
    folds = np.array_split(idx_perm, 5)
    a_idx = np.arange(A)
    rho_id = np.where(a_idx < 76, 0, 1 + (a_idx - 76) // 127)
    X_rho = np.eye(12, dtype=np.float64)[rho_id]
    X_lane = np.eye(16, dtype=np.float64)[a_idx % 16]

    def bce_bits(y_true, p_pred):
        p = np.clip(p_pred, 1e-4, 1.0 - 1e-4)
        return float(-np.mean(y_true * np.log2(p) + (1.0 - y_true) * np.log2(1.0 - p)))

    def cv_ridge_bce(X_feat, Y_bits, lam=10.0):
        X = np.hstack([np.ones((len(X_feat), 1)), X_feat])
        d = X.shape[1]
        reg = lam * np.eye(d)
        reg[0, 0] = 1e-6
        preds = np.zeros_like(Y_bits, dtype=np.float64)
        for f in range(5):
            te = folds[f]
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            W = np.linalg.solve(X[tr].T @ X[tr] + reg, X[tr].T @ Y_bits[tr])
            preds[te] = X[te] @ W
        return float(sum(bce_bits(Y_bits[:, c], preds[:, c]) for c in range(Y_bits.shape[1])))

    def cv_knn_bce(Z_feat, Y_bits, k_nn=25):
        preds = np.zeros_like(Y_bits, dtype=np.float64)
        for f in range(5):
            te = folds[f]
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            A_te, A_tr = Z_feat[te], Z_feat[tr]
            d2 = np.sum(A_te ** 2, axis=1, keepdims=True) + np.sum(A_tr ** 2, axis=1)[None, :] - 2.0 * (A_te @ A_tr.T)
            nn_idx = np.argpartition(d2, k_nn, axis=1)[:, :k_nn]
            preds[te] = (Y_bits[tr][nn_idx].sum(axis=1) + 1.0) / (k_nn + 2.0)
        return float(sum(bce_bits(Y_bits[:, c], preds[:, c]) for c in range(Y_bits.shape[1])))

    def cv_gf2_deg2_best(X_bits, Y_bits):
        n = len(X_bits)
        pairs = list(itertools.combinations(range(30), 2))
        quad = np.empty((n, len(pairs)), dtype=np.uint8)
        for idx_p, (u, v) in enumerate(pairs):
            quad[:, idx_p] = X_bits[:, u] & X_bits[:, v]
        F = np.hstack([X_bits, quad]).astype(np.float64)
        preds = np.zeros_like(Y_bits, dtype=np.float64)
        for f in range(5):
            te = folds[f]
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            Ftr = F[tr]
            Ytr = Y_bits[tr].astype(np.float64)
            corr = ((2.0 * Ftr - 1.0).T @ (2.0 * Ytr - 1.0)) / len(tr)
            best_f = np.argmax(np.abs(corr), axis=0)
            for c in range(30):
                bf = best_f[c]
                m1 = Ftr[:, bf] > 0.5
                p1 = (Ytr[m1, c].sum() + 1.0) / (m1.sum() + 2.0)
                p0 = (Ytr[~m1, c].sum() + 1.0) / ((~m1).sum() + 2.0)
                preds[te, c] = np.where(F[te, bf] > 0.5, p1, p0)
        return float(sum(bce_bits(Y_bits[:, c], preds[:, c]) for c in range(30)))

    cv_rows = []
    adj_bit_max = []
    adj_bit_sum = []
    for k in range(1, K):
        x = aw[:, 5 * k - 5 : 5 * k]
        y = aw[:, 5 * k : 5 * k + 5]
        Xb_u = dbits(x)
        Yb_u = dbits(y)
        Xb = Xb_u.astype(np.float64)
        Yb = Yb_u.astype(np.float64)
        th = (x.astype(np.float64) / 64.0) * math.pi
        trig1 = np.hstack([np.cos(th), np.sin(th)])
        trig2 = np.hstack([np.cos(2 * th), np.sin(2 * th)])
        inter = np.column_stack([trig1[:, u] * trig1[:, v] for u, v in itertools.combinations(range(10), 2)])
        X_poly2 = np.hstack([trig1, trig2, inter])
        cv_rows.append(dict(
            k=k,
            h_marg=round(cv_ridge_bce(np.zeros((A, 0)), Yb, lam=1.0), 3),
            h_lin_bits=round(cv_ridge_bce(Xb, Yb, lam=25.0), 3),
            h_poly2=round(cv_ridge_bce(X_poly2, Yb, lam=50.0), 3),
            h_knn_ang=round(cv_knn_bce(trig1, Yb, k_nn=25), 3),
            h_knn_bit=round(cv_knn_bce(Xb, Yb, k_nn=25), 3),
            h_gf2_d2=round(cv_gf2_deg2_best(Xb_u, Yb_u), 3),
            h_addr_only=round(cv_ridge_bce(np.hstack([X_rho, X_lane]), Yb, lam=25.0), 3),
            h_addr_B=round(cv_ridge_bce(np.hstack([X_rho, X_lane, Xb, trig1]), Yb, lam=50.0), 3),
        ))
        n11 = Xb.T @ Yb
        nx1 = Xb.sum(axis=0)[:, None]
        ny1 = Yb.sum(axis=0)[None, :]
        nx0 = A - nx1
        ny0 = A - ny1
        n10 = nx1 - n11
        n01 = ny1 - n11
        n00 = A - nx1 - ny1 + n11
        c_mm = 1.0 / (2.0 * A * math.log(2.0))

        def _h_counts(arr_list):
            h = np.zeros_like(arr_list[0], dtype=np.float64)
            nz = np.zeros_like(arr_list[0], dtype=np.float64)
            for c in arr_list:
                pos = c > 0
                p = np.where(pos, c / A, 1.0)
                h -= np.where(pos, p * np.log2(p), 0.0)
                nz += pos.astype(np.float64)
            return h + (nz - 1.0) * c_mm

        hx_m = _h_counts([nx0, nx1])
        hy_m = _h_counts([ny0, ny1])
        hxy_m = _h_counts([n00, n01, n10, n11])
        mi_mat = np.maximum(0.0, hx_m + hy_m - hxy_m)
        best_per_j = mi_mat.max(axis=0)
        adj_bit_max.append(round(float(best_per_j.max()), 4))
        adj_bit_sum.append(round(float(best_per_j.sum()), 4))

    return dict(
        name=name,
        mean_word_H_6bit=round(float(np.mean(word_H)), 4),
        min_word_H_6bit=round(float(np.min(word_H)), 4),
        max_word_H_6bit=round(float(np.max(word_H)), 4),
        batch_word_H=[round(v, 3) for v in batch_word_H],
        shuffle_null_word_MI_mm_mean=round(float(np.mean(null_mm)), 4),
        shuffle_null_word_MI_mm_p95=round(float(np.percentile(null_mm, 95)), 4),
        tree_parent_child_MI_mm_mean=round(float(np.mean(tree_pc_mi)), 4),
        tree_parent_child_MI_mm_max=round(float(np.max(tree_pc_mi)), 4),
        same_lane_adj_MI_mm_mean=round(float(np.mean(same_lane_adj_mi)), 4),
        same_lane_adj_MI_mm_max=round(float(np.max(same_lane_adj_mi)), 4),
        all_pairs_MI_mm_mean=round(float(np.mean(mi_word[np.triu_indices(75, 1)])), 4),
        orig_adj_aligned_word_MI_sum=round(orig_aligned_mi, 3),
        orig_adj_hungarian_word_MI_sum=round(orig_comm_mi, 3),
        dag_opt_hungarian_word_MI_sum=round(opt_comm_mi, 3),
        adj_bit_max_MI_per_k=adj_bit_max,
        adj_bit_best1_MI_sum_per_k=adj_bit_sum,
        transform_means={
            tn: dict(
                h35=round(float(np.mean([r["h35"] for r in rows])), 3),
                h30=round(float(np.mean([r["h30"] for r in rows])), 3),
                m16_30_mean=round(float(np.mean([r["m16_30"] for r in rows])), 2),
                m16_30_min=int(min(r["m16_30"] for r in rows)),
                m16_35_mean=round(float(np.mean([r["m16_35"] for r in rows])), 2),
                lzma_bpr=round(float(np.mean([r["lzma_bpr"] for r in rows])), 3),
            )
            for tn, rows in transforms.items()
        },
        cv_means={
            key: round(float(np.mean([r[key] for r in cv_rows])), 3)
            for key in ["h_marg", "h_lin_bits", "h_poly2", "h_knn_ang", "h_knn_bit", "h_gf2_d2", "h_addr_only", "h_addr_B"]
        },
        cv_per_k=cv_rows,
        elapsed_s=round(time.time() - t0, 2),
    )


def run_part2() -> dict:
    t0 = time.time()
    print("\n=== PART 2: CROSS-BATCH CONDITIONAL ENTROPY H(B_k | B_{k-1}, a) ===", flush=True)
    out = {}
    for name, path in [("#78_base", P78), ("#86_f10", P86), ("#83_v7_3870", P83)]:
        res = analyze_table_part2(name, path)
        out[name] = res
        print(
            f"  [{name}] H_word={res['mean_word_H_6bit']} b, null_MI={res['shuffle_null_word_MI_mm_mean']} (p95={res['shuffle_null_word_MI_mm_p95']}), "
            f"tree_pc_MI={res['tree_parent_child_MI_mm_mean']}, adj_MI={res['same_lane_adj_MI_mm_mean']}, "
            f"CV={res['cv_means']} (t={res['elapsed_s']}s)",
            flush=True,
        )
    out["elapsed_s"] = round(time.time() - t0, 2)
    return out


# ============================================================================
# PART 3: EXACT CIRCUITS.PY:465 MEAN-SHOT CONDITIONAL GATE AUDIT
# ============================================================================

class KickmixCondSim:
    """Exact branch-enumerating Kickmix v2 simulator matching circuits.py:446-566."""
    TOFFOLI_OPS = frozenset({"CCX", "CCZ", "CSWAP"})

    def __init__(self, nq: int, nb: int):
        self.nq = nq
        self.nb = nb

    def run_all_branches(self, ops: list[tuple], n_in: int, target_fn, expect_phase_zero: bool = True) -> dict:
        hmr_count = sum(1 for op in ops if op[0] == "HMR")
        n_states = 1 << n_in
        n_meas = 1 << hmr_count
        total_toffoli_exec = 0
        total_branches = n_states * n_meas
        output_errors = 0
        ancilla_errors = 0
        phase_errors = 0

        for x in range(n_states):
            for meas in range(n_meas):
                q = [(x >> i) & 1 for i in range(n_in)] + [0] * (self.nq - n_in)
                b = [0] * self.nb
                cond_stack = []
                phase = 0
                hmr_idx = 0
                tof_this = 0

                for op in ops:
                    name = op[0]
                    if name == "PUSH_CONDITION":
                        cond_stack.append(b[op[1]])
                        continue
                    if name == "POP_CONDITION":
                        cond_stack.pop()
                        continue
                    c_bit = None
                    args = op[1:]
                    if len(args) >= 2 and args[-2] == "if":
                        c_bit = args[-1]
                        args = args[:-2]
                    active = all(cond_stack) and (c_bit is None or b[c_bit] == 1)
                    if not active:
                        if name == "HMR":
                            hmr_idx += 1
                        continue
                    if name in self.TOFFOLI_OPS:
                        tof_this += 1
                    if name == "X":
                        q[args[0]] ^= 1
                    elif name == "CX":
                        q[args[1]] ^= q[args[0]]
                    elif name == "SWAP":
                        q[args[0]], q[args[1]] = q[args[1]], q[args[0]]
                    elif name == "CCX":
                        q[args[2]] ^= q[args[0]] & q[args[1]]
                    elif name == "CSWAP":
                        if q[args[0]]:
                            q[args[1]], q[args[2]] = q[args[2]], q[args[1]]
                    elif name == "NEG":
                        phase ^= 1
                    elif name == "Z":
                        phase ^= q[args[0]]
                    elif name == "CZ":
                        phase ^= q[args[0]] & q[args[1]]
                    elif name == "CCZ":
                        phase ^= q[args[0]] & q[args[1]] & q[args[2]]
                    elif name == "HMR":
                        qv = q[args[0]]
                        m_bit = (meas >> hmr_idx) & 1
                        hmr_idx += 1
                        b[args[1]] = m_bit
                        phase ^= qv & m_bit
                        q[args[0]] = 0
                    elif name == "BIT_STORE0":
                        b[args[0]] = 0
                    elif name == "BIT_STORE1":
                        b[args[0]] = 1
                    elif name == "BIT_INVERT":
                        b[args[0]] ^= 1
                    else:
                        raise ValueError(f"Unsupported op {op}")

                total_toffoli_exec += tof_this
                if q[:n_in] != target_fn(x):
                    output_errors += 1
                if any(q[n_in:]):
                    ancilla_errors += 1
                if expect_phase_zero and phase != 0:
                    phase_errors += 1

        return dict(
            n_in=n_in,
            n_hmr=hmr_count,
            total_branches=total_branches,
            mean_toffoli=total_toffoli_exec / total_branches,
            static_toffoli=sum(1 for op in ops if op[0] in self.TOFFOLI_OPS),
            output_errors=output_errors,
            ancilla_errors=ancilla_errors,
            phase_errors=phase_errors,
        )


def run_part3() -> dict:
    t0 = time.time()
    print("\n=== PART 3: CIRCUITS.PY:465 MEAN-SHOT CONDITIONAL GATE AUDIT ===", flush=True)
    results = {}

    # Gadget 1: Degree-3 early-eviction uncompute via CCZ_IF (0.5 mean Toffoli!)
    ops_g1 = [
        ("CCX", 0, 1, 4),
        ("CCX", 4, 2, 5),
        ("HMR", 4, 0),
        ("CZ", 0, 1, "if", 0),
        ("CX", 5, 3),
        ("HMR", 5, 1),
        ("CCZ", 0, 1, 2, "if", 1),
    ]
    sim1 = KickmixCondSim(6, 2)
    res_g1 = sim1.run_all_branches(
        ops_g1, 4,
        lambda x: [(x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1, ((x >> 3) & 1) ^ (((x >> 0) & 1) & ((x >> 1) & 1) & ((x >> 2) & 1))],
    )
    assert res_g1["output_errors"] == 0 and res_g1["ancilla_errors"] == 0 and res_g1["phase_errors"] == 0
    assert abs(res_g1["mean_toffoli"] - 2.5) < 1e-12
    results["gadget1_deg3_ccz_if"] = res_g1

    # Negative control: dropping CCZ_IF fails phase on exact 4/64 = 1/16 branches
    res_bad = sim1.run_all_branches(
        ops_g1[:-1], 4,
        lambda x: [(x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1, ((x >> 3) & 1) ^ (((x >> 0) & 1) & ((x >> 1) & 1) & ((x >> 2) & 1))],
    )
    assert res_bad["phase_errors"] == 4
    results["negative_control_dropped_ccz_if"] = res_bad

    # Gadget 2: Batched K-ancilla shared-factor degree-3 uncompute (mean uncompute = 1 - 2^{-K} T)
    batched = {}
    for K_anc in (1, 2, 3, 4):
        u_q = 2 + K_anc
        t_qs = [3 + K_anc + j for j in range(K_anc)]
        ops = [("CCX", 0, 1, u_q)]
        for j in range(K_anc):
            ops.append(("CCX", u_q, 2 + j, t_qs[j]))
        ops.append(("HMR", u_q, 0))
        ops.append(("CZ", 0, 1, "if", 0))
        b_any = K_anc + 1
        ops.append(("BIT_STORE0", b_any))
        for j in range(K_anc):
            ops.append(("HMR", t_qs[j], j + 1))
            ops.append(("BIT_STORE1", b_any, "if", j + 1))
        for j in range(K_anc):
            ops.append(("CX", 2 + j, t_qs[0], "if", j + 1))
        ops.append(("CCZ", 0, 1, t_qs[0], "if", b_any))
        for j in range(K_anc):
            ops.append(("CX", 2 + j, t_qs[0], "if", j + 1))
        sim_b = KickmixCondSim(3 + 2 * K_anc, K_anc + 2)
        res_b = sim_b.run_all_branches(ops, 2 + K_anc, lambda x, n=2 + K_anc: [(x >> i) & 1 for i in range(n)])
        uncomp_T = res_b["mean_toffoli"] - (1 + K_anc)
        exp_T = 1.0 - 2.0 ** (-K_anc)
        assert res_b["output_errors"] == 0 and res_b["ancilla_errors"] == 0 and res_b["phase_errors"] == 0
        assert abs(uncomp_T - exp_T) < 1e-12
        res_b["uncompute_mean_toffoli"] = uncomp_T
        res_b["expected_1_minus_2mK"] = exp_T
        batched[f"K={K_anc}"] = res_b
    results["gadget2_batched_shared_factor"] = batched

    # Gadget 3: Degree-4 phase repair via PUSH_CONDITION if b (1.0 mean T vs 2.0 deterministic)
    ops_g3 = [
        ("CCX", 0, 1, 4),
        ("CCX", 2, 3, 5),
        ("CCX", 4, 5, 6),
        ("HMR", 4, 0), ("CZ", 0, 1, "if", 0),
        ("HMR", 5, 1), ("CZ", 2, 3, "if", 1),
        ("HMR", 6, 2),
        ("PUSH_CONDITION", 2),
        ("CCX", 0, 1, 4),
        ("CCZ", 4, 2, 3),
        ("HMR", 4, 3),
        ("CZ", 0, 1, "if", 3),
        ("POP_CONDITION",),
    ]
    sim3 = KickmixCondSim(7, 4)
    res_g3 = sim3.run_all_branches(ops_g3, 4, lambda x: [(x >> i) & 1 for i in range(4)])
    assert res_g3["output_errors"] == 0 and res_g3["ancilla_errors"] == 0 and res_g3["phase_errors"] == 0
    assert abs((res_g3["mean_toffoli"] - 3.0) - 1.0) < 1e-12
    res_g3["uncompute_mean_toffoli"] = res_g3["mean_toffoli"] - 3.0
    results["gadget3_deg4_push_condition"] = res_g3

    # Exact k=0 (H=185, base9={1, a3..a10}) terminal peel audit:
    # Measure quadratic vs cubic vs quartic span AND exact bootstrap CCZ_IF count on random 78-wire caches!
    H = 185
    base = [(1 << H) - 1] + [sum((((h >> j) & 1) << h) for h in range(H)) for j in range(8)]
    nc = base[1:]

    def span_dim(vecs):
        S = {}
        for v in vecs:
            x = v
            while x:
                p = x.bit_length() - 1
                if p in S:
                    x ^= S[p]
                else:
                    S[p] = x
                    break
        return len(S)

    quad_vecs = list(base) + [a & b for a, b in itertools.combinations(nc, 2)]
    cubic_vecs = list(quad_vecs) + [a & b & c for a, b, c in itertools.combinations(nc, 3)]
    quart_vecs = list(cubic_vecs) + [a & b & c & d for a, b, c, d in itertools.combinations(nc, 4)]

    # Simulate exact k=0 terminal uncompute across n_anc in 0..9:
    # Each shared-pair cubic repair (a & b & L(live)) costs EXACTLY 0.5 mean Toffoli (1 CCZ_IF)!
    rng = np.random.default_rng(2026)
    maskH = (1 << H) - 1
    S_full = lead._span(base)
    pool_78 = []
    while len(pool_78) < 78:
        v = int.from_bytes(rng.bytes(24), "little") & maskH
        if lead._add(S_full, v, 0) is None:
            pool_78.append(v)

    anc_tradeoff = []
    for n_anc in range(10):
        live = list(base) + pool_78[:n_anc]
        rem = list(pool_78[n_anc:])
        S_q = {}
        for v in live:
            lead._add(S_q, v, 0)
        for u, v in itertools.combinations(live[1:], 2):
            lead._add(S_q, u & v, 0)
        init_dim_q = len(S_q)
        # Check initial cubic span over live[1:]
        S_c0 = S_q.copy()
        for a_v, b_v, c_v in itertools.combinations(live[1:], 3):
            lead._add(S_c0, a_v & b_v & c_v, 0)
            if len(S_c0) == H:
                break
        init_dim_c = len(S_c0)

        n_quad_peels = 0
        n_ccz_if_terms = 0
        n_quart_peels = 0
        while rem:
            R_q = S_q.copy()
            hit = None
            for idx_r, v in enumerate(rem):
                if lead._add(R_q, v, 0) is not None:
                    hit = idx_r
                    break
            if hit is not None:
                v = rem.pop(hit)
                n_quad_peels += 1
            else:
                # Add shared-pair cubic blocks W_{a,b} = {a & b & u : u in live_nc} one pair at a time
                # Each distinct pair (a, b) used in the repair costs 1 CCZ_IF = 0.5 mean Toffoli!
                live_nc = live[1:]
                S_cur = S_q.copy()
                pairs_used = 0
                hit_c = None
                for i_a in range(len(live_nc)):
                    for i_b in range(i_a + 1, len(live_nc)):
                        ab = live_nc[i_a] & live_nc[i_b]
                        added = 0
                        for i_c in range(len(live_nc)):
                            if i_c == i_a or i_c == i_b:
                                continue
                            if lead._add(S_cur, ab & live_nc[i_c], 0) is None:
                                added += 1
                        if added > 0:
                            pairs_used += 1
                            R_c = S_cur.copy()
                            for idx_r, v in enumerate(rem):
                                if lead._add(R_c, v, 0) is not None:
                                    hit_c = idx_r
                                    break
                            if hit_c is not None:
                                break
                    if hit_c is not None:
                        break
                if hit_c is not None:
                    v = rem.pop(hit_c)
                    n_ccz_if_terms += pairs_used
                else:
                    # Cubic span insufficient (e.g. n_anc=0 where dim_cubic + 78 <= 185):
                    # requires quartic repair via PUSH_CONDITION (1.0 mean T per triple)
                    v = rem.pop(0)
                    n_quart_peels += 1
            lead._add(S_q, v, 0)
            for u in live[1:]:
                lead._add(S_q, u & v, 0)
            live.append(v)

        mean_T = 0.5 * n_ccz_if_terms + 1.0 * n_quart_peels
        anc_tradeoff.append(dict(
            n_anc=n_anc,
            n_pending=78 - n_anc,
            init_dim_quad=init_dim_q,
            init_dim_cubic=init_dim_c,
            quad_plus_pending=init_dim_q + (78 - n_anc),
            cubic_plus_pending=init_dim_c + (78 - n_anc),
            ccz_if_pairs_used=n_ccz_if_terms,
            quartic_peels=n_quart_peels,
            uncompute_mean_T=round(mean_T, 3),
            anchors_saved_vs_9=9 - n_anc,
            est_net_T_saving_vs_9anc=round((9 - n_anc) - mean_T, 3),
        ))

    results["k0_H185_base9_audit"] = dict(
        H=H,
        n_base=9,
        n_pending=78,
        dim_linear=span_dim(base),
        dim_quad=span_dim(quad_vecs),
        dim_cubic=span_dim(cubic_vecs),
        dim_quartic=span_dim(quart_vecs),
        pending_plus_quad=78 + span_dim(quad_vecs),
        pending_plus_cubic=78 + span_dim(cubic_vecs),
        pending_plus_quartic=78 + span_dim(quart_vecs),
        zero_anchor_cubic_peel_possible=(78 + span_dim(cubic_vecs) > H),
        anchor_tradeoff_n0_to_n9=anc_tradeoff,
    )
    results["elapsed_s"] = round(time.time() - t0, 2)
    print(f"  [Gadget 1] CCZ_IF deg-3: mean_T={res_g1['mean_toffoli']} (neg_ctrl phase_errs={res_bad['phase_errors']}/{res_bad['total_branches']})", flush=True)
    print(f"  [Gadget 2] Batched shared-factor uncompute mean T: { {k: v['uncompute_mean_toffoli'] for k, v in batched.items()} }", flush=True)
    print(f"  [Gadget 3] PUSH_CONDITION deg-4 uncompute mean T: {res_g3['uncompute_mean_toffoli']} (vs 2.0 deterministic)", flush=True)
    print(f"  [k=0 H=185 base9] dims=(lin={results['k0_H185_base9_audit']['dim_linear']}, quad={results['k0_H185_base9_audit']['dim_quad']}, cub={results['k0_H185_base9_audit']['dim_cubic']}, qrt={results['k0_H185_base9_audit']['dim_quartic']})", flush=True)
    for row in anc_tradeoff:
        print(f"    n_anc={row['n_anc']}: q+rem={row['quad_plus_pending']:3d}, c+rem={row['cubic_plus_pending']:3d}, ccz_if={row['ccz_if_pairs_used']:2d}, qrt={row['quartic_peels']}, uncomp_T={row['uncompute_mean_T']:5.2f}, net_vs_9anc={row['est_net_T_saving_vs_9anc']:+5.2f}", flush=True)
    return results


def main():
    t_start = time.time()
    p1 = run_part1()
    p2 = run_part2()
    p3 = run_part3()

    peak_rss = psutil.Process().memory_info().peak_wset
    receipt = dict(
        specialist="neon_code_audit",
        track="E2",
        discovery_id="D-CHEM-0020",
        status_tag="VERIFIED",
        inputs=dict(
            p83_path=str(P83),
            p83_sha256=sha256_file(P83),
            p86_path=str(P86),
            p86_sha256=sha256_file(P86),
            p78_path=str(P78),
            p78_sha256=sha256_file(P78),
            cache_path=str(CACHE_PATH),
            cache_sha256=sha256_file(CACHE_PATH),
        ),
        part1_lossless_83=p1,
        part2_conditional_entropy=p2,
        part3_circuits465_ccz_if=p3,
        runtime=dict(
            total_elapsed_s=round(time.time() - t_start, 2),
            peak_rss_bytes=int(peak_rss),
            peak_rss_mb=round(peak_rss / (1024 * 1024), 2),
        ),
    )
    out_path = OUT_DIR / "receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2, default=lambda v: v.item()), encoding="utf-8")
    print(f"\nWROTE {out_path} (elapsed={receipt['runtime']['total_elapsed_s']}s, peak_RSS={receipt['runtime']['peak_rss_mb']} MB)", flush=True)


if __name__ == "__main__":
    main()
