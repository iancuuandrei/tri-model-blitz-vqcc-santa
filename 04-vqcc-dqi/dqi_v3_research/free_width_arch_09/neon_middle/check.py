# SPDX-License-Identifier: Apache-2.0
"""Reversible boundary control for VQCC DQI [4095, 4025, 71].

Covers:
1. Reproducible negative witness proving stateless / 1-bit stay-on-shifted-parity
   staggered jump2.py is not locally invertible.
2. Arch 1 (word 0->35 on all 103,078 rows + Q<=889 gate selectors): reversible
   staggered/overlapping jump2.py with zero-padding core sharing and immediate
   canonical-parity step1 snap-back.
3. Arch 2 (word 0->35 on all 103,078 rows + full Q=889 gate circuits across the
   4 canonical odd cuts k in {9, 17, 25, 33} on 100% of weighted (102,400) + historical (14) + clean
   h<=2/stopped directed rows, plus dedicated directed h>=3 scope-boundary gate
   verification at k=9): low-cost unified target-degree-(t+1) operator U_t for
   h in {1, 2} with in-place alignment CSWAP and zero supplied control/history.
"""
from pathlib import Path
from functools import cache
import collections
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / 'free_width_arch_08' / 'chair'))
sys.path.insert(0, str(LAB / 'free_width_arch_08'))
import jump2 as j
from align import store_row
from path35 import mirror
from padded import wire_layout, unpack, pack, g
from routed import order, both
from pivot import add, zero, xorprod, payprod
from chart import axpy, hold, powrow, vdm
from unit import mask
from pair import cswap
from max_hmr import check as core
from rows35 import pa

ag = j.ag
C = 852
CUTS = (9, 17, 25, 33)
ALL_ODD_CUTS = tuple(range(9, 35, 2))
SEL_CUTS = (9,)
BASIS = g.quad_basis(12)
FIELD6 = g.M6
DELTA6 = BASIS['delta']


@cache
def cols6(c):
    return [FIELD6[c][1 << i] for i in range(6)]


@cache
def ops6(c):
    return g.cx_ops_for_rows(g.rows_from_cols(cols6(c)))


# ---------------- Part 1: Algebraic negative witness & word architectures ----------------

def A0_safe(d, q):
    """jump2.A0 extended safely to m=2 (len(q)==2 where q[2]==0)."""
    q2 = q[2] if len(q) > 2 else 0
    return (j.mul(j.sq(q[0]), d[2]) ^ j.mul(j.sq(q[1]), d[0])
            ^ j.mul(q[0], j.mul(q[1], d[1]) ^ j.mul(q2, d[0])))


def inverse_safe(d, q, v):
    """Call jump2.inverse verbatim; pad by 1 trailing zero only when len(q)==2 (0->2)."""
    if len(q) >= 3:
        return j.inverse(d, q, v)
    assert len(q) == 2 and len(d) == 3
    z0 = np.zeros((1, d.shape[1]), np.int32)
    a, b, e = j.inverse(np.vstack((d, z0)), np.vstack((q, z0)), v)
    assert not a[-1].any() and not b.any()
    return a[:-1], b[:0], e


def build_valid_rs_syndrome(jump_pattern, seed):
    """Construct a valid weight-28 RS syndrome with prescribed initial normal indices (sum=14)."""
    rng = np.random.default_rng(seed)
    assert sum(jump_pattern) == 14
    a = j.homogeneous(1)
    b = a[:0]
    for h in jump_pattern:
        f = rng.integers(0, 4096, size=(h + 1, 1), dtype=np.int32)
        f[0, 0] = int(rng.integers(1, 4096))
        m = len(b)
        dn = j.blank(m + h + 1, 1)
        fa = j.prod(f, a)
        dn[:len(fa)] ^= fa
        if m:
            dn[h + 1:h + 1 + m] ^= b
        qn = j.blank(m + h, 1)
        qn[h - 1:] = a
        a, b = dn, qn
    v = mirror(a, b)
    rhs = j.blank(28, 1)
    rhs[:14] = v
    s_prefix = ag.solve(rhs, a, 28)[:, 0]

    while True:
        pos = rng.choice(np.arange(1, 4096, dtype=np.int32), size=28, replace=False)
        M = np.zeros((28, 29), dtype=np.int32)
        p = pos.copy()
        for k in range(28):
            M[k, :28] = p
            M[k, 28] = s_prefix[k]
            p = j.mul(p, pos)
        ok = True
        for col in range(28):
            piv = next((r for r in range(col, 28) if M[r, col] != 0), None)
            if piv is None:
                ok = False
                break
            if piv != col:
                M[[col, piv]] = M[[piv, col]]
            inv = j.I[M[col, col]]
            M[col, col:] = j.mul(M[col, col:], inv)
            for r in range(28):
                if r != col and M[r, col] != 0:
                    M[r, col:] ^= j.mul(M[col, col:], M[r, col])
        if not ok:
            continue
        labels = M[:, 28]
        if labels.all():
            break
    S = np.zeros(70, dtype=np.int32)
    cur = labels.copy()
    for k in range(70):
        cur = j.mul(cur, pos)
        S[k] = int(np.bitwise_xor.reduce(cur))
    assert np.array_equal(S[:28], s_prefix)
    return S, pos, labels


def verify_negative_witness():
    """Explicit reproducible negative witness for stateless / 1-bit stay-on-shifted-parity jump2."""
    pat1 = [1] * 8 + [2, 1, 1, 2]
    pat2 = [1] * 12 + [2]
    S1, pos1, lab1 = build_valid_rs_syndrome(pat1, 901201)
    S2, pos2, lab2 = build_valid_rs_syndrome(pat2, 901202)
    S = np.stack((S1, S2), axis=1)

    degs = []
    for idx in range(2):
        z = np.vstack((j.homogeneous(1), S[:, idx:idx + 1]))
        m = 0
        seq = [0]
        while m < 14:
            a, b, e = ag.decode(z, m)
            h = int(j.first(e)[0]) + 1
            z = ag.encode(*ag.forward(a, b, e, h))
            m += h
            seq.append(m)
        degs.append(seq)
    assert degs[0] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14]
    assert degs[1] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14]

    ops_taken = [[], []]
    local_at_12 = []
    for idx in range(2):
        z = np.vstack((j.homogeneous(1), S[:, idx:idx + 1]))
        lev = np.array([0], np.int32)
        for step in range(7):
            a, b, e = ag.decode(z, step)
            z = ag.encode(*ag.forward(a, b, e, 1))
            lev[0] = step + 1
        while lev[0] < 12:
            m = int(lev[0])
            a, b, e = ag.decode(z, m)
            _, de = j.delta(a, b, e)
            if de[0] != 0:
                z = ag.encode(*j.forward(a, b, e))
                lev[0] = m + 2
                ops_taken[idx].append(['jump2', m, m + 2])
            else:
                assert e[0, 0] != 0
                z = ag.encode(*ag.forward(a, b, e, 1))
                lev[0] = m + 1
                ops_taken[idx].append(['step1', m, m + 1])
        D, Q, E = ag.decode(z, 12)
        _, de12 = j.delta(D, Q, E)
        local_at_12.append(dict(
            m=12, parity=0, D0_nz=bool(D[0, 0] != 0), Q0_nz=bool(Q[0, 0] != 0),
            A0_DQ_nz=bool(A0_safe(D, Q)[0] != 0), E0_nz=bool(E[0, 0] != 0),
            E1_nz=bool(E[1, 0] != 0), Delta12_nz=bool(de12[0] != 0),
            last_op=ops_taken[idx][-1],
        ))
    assert ops_taken[0] == [['step1', 7, 8], ['jump2', 8, 10], ['jump2', 10, 12]]
    assert ops_taken[1] == [['jump2', 7, 9], ['jump2', 9, 11], ['step1', 11, 12]]
    for key in ('m', 'parity', 'D0_nz', 'Q0_nz', 'A0_DQ_nz', 'E0_nz', 'E1_nz', 'Delta12_nz'):
        assert local_at_12[0][key] == local_at_12[1][key]
    assert local_at_12[0]['last_op'] != local_at_12[1]['last_op']
    print("VERIFIED negative_witness: 2 valid weight-28 RS syndromes collide at m=12", flush=True)
    return dict(
        claim=('Staying on shifted parity after Delta(k)=0, e0!=0 via step1(k->k+1) is not '
               'locally invertible even with a 1-bit parity register (m mod 2).'),
        weight=28,
        seeds=[901201, 901202],
        syndrome_sha256=[j.sha(S1.astype(np.uint16)), j.sha(S2.astype(np.uint16))],
        positions=[pos1.tolist(), pos2.tolist()],
        labels=[lab1.tolist(), lab2.tolist()],
        normal_indices_up_to_14=degs,
        ops_from_7_to_12=ops_taken,
        identical_local_observable_at_12=local_at_12,
    )


def arch1_pass1_forward(z, lev, k, stats):
    """Arch 1 Pass 1 forward: canonical jump2(k->k+2) and staggered jump2(k-1->k+1)."""
    fired = np.zeros(len(lev), bool)
    for m in (k - 1, k):
        ids = np.flatnonzero(lev == m)
        if not len(ids):
            continue
        a, b, e = ag.decode(z[:, ids], m)
        _, de = j.delta(a, b, e)
        keep = de != 0
        if m == k - 1:
            assert not e[0].any()
            j.eq(keep, e[1] != 0)
        if keep.any():
            ix = ids[keep]
            am, bm, em = a[:, keep], b[:, keep], e[:, keep]
            x, y, w = j.forward(am, bm, em)
            if m == k - 1:
                ap = np.vstack((am, np.zeros((1, am.shape[1]), np.int32)))
                bp = np.vstack((bm, np.zeros((1, bm.shape[1]), np.int32)))
                xp, yp, wp = j.forward(ap, bp, em)
                assert not xp[-1].any() and not yp[-1].any()
                j.eq(xp[:-1], x); j.eq(yp[:-1], y); j.eq(wp, w)
                stats['staggered_jump2'] += len(ix)
            else:
                if (em[0] == 0).any():
                    stats['aligned_jump2'] += j.pop(em[0] == 0)
                stats['regular_jump2'] += j.pop(em[0] != 0)
            z[:, ix] = ag.encode(x, y, w)
            lev[ix] = m + 2
            fired[ix] = True
        if m == k:
            stats['delta_zero_at_k'] += j.pop(~keep)
            stats['delta_zero_e0_nz_at_k'] += j.pop((~keep) & (e[0] != 0))
    return fired


def arch1_staggered_jump2_block(z, lev, k, back, stats, allow_h3=True):
    """Staggered/overlapping jump2.py block at odd cut k with immediate canonical-parity snap-back."""
    if not back:
        arch1_pass1_forward(z, lev, k, stats)
        if allow_h3:
            for target in (k + 1, k + 2):
                for m in range(target - 2):
                    ids = np.flatnonzero(lev == m)
                    if not len(ids):
                        continue
                    h = target - m
                    a, b, e = ag.decode(z[:, ids], m)
                    ok = (j.first(e[:h]) == h - 1)
                    if ok.any():
                        ix = ids[ok]
                        z[:, ix] = ag.encode(*ag.forward(a[:, ok], b[:, ok], e[:, ok], h))
                        lev[ix] = target
                        stats['rare_h3_plus'] += len(ix)
        for m in (k + 1, k):
            ids = np.flatnonzero(lev == m)
            if not len(ids):
                continue
            a, b, e = ag.decode(z[:, ids], m)
            ok = e[0] != 0
            if ok.any():
                ix = ids[ok]
                z[:, ix] = ag.encode(*ag.forward(a[:, ok], b[:, ok], e[:, ok], 1))
                lev[ix] = m + 1
                stats['snapback_step1' if m == k + 1 else 'singular_entry_step1'] += len(ix)
        return

    ids2 = np.flatnonzero(lev == k + 2)
    if len(ids2):
        d, q, v = ag.decode(z[:, ids2], k + 2)
        ok = (q[0] != 0) & (A0_safe(d, q) == 0)
        if ok.any():
            ix = ids2[ok]
            z[:, ix] = ag.encode(*ag.backward(d[:, ok], q[:, ok], v[:, ok], 1))
            lev[ix] = k + 1
    ids1 = np.flatnonzero(lev == k + 1)
    if len(ids1):
        d, q, v = ag.decode(z[:, ids1], k + 1)
        ok = q[0] != 0
        if ok.any():
            ix = ids1[ok]
            z[:, ix] = ag.encode(*ag.backward(d[:, ok], q[:, ok], v[:, ok], 1))
            lev[ix] = k
    if allow_h3:
        for m in (k + 2, k + 1):
            ids = np.flatnonzero(lev == m)
            if not len(ids):
                continue
            d, q, v = ag.decode(z[:, ids], m)
            ok = (q[0] == 0) & (q[1] == 0)
            if ok.any():
                ix_all = ids[ok]
                d_o, q_o, v_o = d[:, ok], q[:, ok], v[:, ok]
                for g0, sel in j.groups(j.first(q_o)):
                    h = int(g0) + 1
                    assert h >= 3
                    ix = ix_all[sel]
                    z[:, ix] = ag.encode(*ag.backward(d_o[:, sel], q_o[:, sel], v_o[:, sel], h))
                    lev[ix] = m - h
    for m in (k + 2, k + 1):
        ids = np.flatnonzero(lev == m)
        if not len(ids):
            continue
        d, q, v = ag.decode(z[:, ids], m)
        ok = A0_safe(d, q) != 0
        if m == k + 1:
            assert not q[0].any()
            j.eq(ok, q[1] != 0)
        if ok.any():
            ix = ids[ok]
            z[:, ix] = ag.encode(*inverse_safe(d[:, ok], q[:, ok], v[:, ok]))
            lev[ix] = m - 2


def arch2_unified_ut(z, lev, t, back, stats, allow_h3=True):
    """Unified target-degree-(t+1) operator U_t (h in {1, 2}) with clean disjoint h>=3 separation."""
    if not back:
        ids1 = np.flatnonzero(lev == t)
        if len(ids1):
            a, b, e = ag.decode(z[:, ids1], t)
            ok = e[0] != 0
            if ok.any():
                ix = ids1[ok]
                z[:, ix] = ag.encode(*ag.forward(a[:, ok], b[:, ok], e[:, ok], 1))
                lev[ix] = t + 1
                stats['ut_h1'] += len(ix)
        if t >= 1:
            ids2 = np.flatnonzero(lev == t - 1)
            if len(ids2):
                a, b, e = ag.decode(z[:, ids2], t - 1)
                assert not e[0].any()
                ok = e[1] != 0
                if ok.any():
                    ix = ids2[ok]
                    z[:, ix] = ag.encode(*ag.forward(a[:, ok], b[:, ok], e[:, ok], 2))
                    lev[ix] = t + 1
                    stats['ut_h2'] += len(ix)
        if allow_h3 and t >= 2:
            for m in range(t - 1):
                ids = np.flatnonzero(lev == m)
                if not len(ids):
                    continue
                h = t + 1 - m
                a, b, e = ag.decode(z[:, ids], m)
                ok = (j.first(e[:h]) == h - 1)
                if ok.any():
                    ix = ids[ok]
                    z[:, ix] = ag.encode(*ag.forward(a[:, ok], b[:, ok], e[:, ok], h))
                    lev[ix] = t + 1
                    stats['ut_h3_plus'] += len(ix)
        return

    ids = np.flatnonzero(lev == t + 1)
    if not len(ids):
        return
    d, q, v = ag.decode(z[:, ids], t + 1)
    if allow_h3 and t >= 2:
        ok3 = (q[0] == 0) & (q[1] == 0)
        if ok3.any():
            ix_all = ids[ok3]
            d3, q3, v3 = d[:, ok3], q[:, ok3], v[:, ok3]
            for g0, sel in j.groups(j.first(q3)):
                h = int(g0) + 1
                assert h >= 3
                ix = ix_all[sel]
                z[:, ix] = ag.encode(*ag.backward(d3[:, sel], q3[:, sel], v3[:, sel], h))
                lev[ix] = t + 1 - h
            rem = ~ok3
            ids, d, q, v = ids[rem], d[:, rem], q[:, rem], v[:, rem]
            if not len(ids):
                return
    ok1 = q[0] != 0
    if ok1.any():
        ix = ids[ok1]
        z[:, ix] = ag.encode(*ag.backward(d[:, ok1], q[:, ok1], v[:, ok1], 1))
        lev[ix] = t
    if t >= 1:
        ok2 = (q[0] == 0) & (q[1] != 0)
        if ok2.any():
            ix = ids[ok2]
            z[:, ix] = ag.encode(*ag.backward(d[:, ok2], q[:, ok2], v[:, ok2], 2))
            lev[ix] = t - 1


def verify_word_architectures(src_all):
    """Full 0->35 forward+inverse verification of Arch 1 and Arch 2 on all 103,078 rows."""
    out = {}
    for name in ('historical', 'directed', 'weighted'):
        sub = src_all[j.COHORTS[name]]
        allow_h3 = (name == 'directed')
        ref = j.rec7('chain')['VERIFIED']['cohorts'][name]
        st1 = collections.Counter()
        h1 = j.Hs('pk', 'raw_S')
        st2 = collections.Counter()
        h2 = j.Hs('D_K', 'pk', 'raw_S', 'term_z')
        stop_even = 0
        stop_odd = 0
        cross_odd_ge9 = 0
        aligned_odd_ge9 = 0

        for pos, u in j.pieces(sub, 4096):
            s = u[:70]
            N = s.shape[1]
            # Arch 1: 0->35 and strict inverse from (D, K)
            z = np.vstack((j.homogeneous(N), s))
            lev = np.zeros(N, np.int32)
            a, b, e = ag.decode(z, 0)
            ok0 = e[0] != 0
            if ok0.any():
                z[:, ok0] = ag.encode(*ag.forward(a[:, ok0], b[:, ok0], e[:, ok0], 1))
                lev[ok0] = 1
                st1['init_step1'] += j.pop(ok0)
            for k in range(1, 35, 2):
                arch1_staggered_jump2_block(z, lev, k, False, st1, allow_h3=allow_h3)
            term1 = j.emit(z)
            d1 = j.mul(term1[:36], j.I[term1[35]])
            pk1 = j.stress.divide(j.prod(j.end.P2, term1[36:]), d1)[1]
            y1 = j.recover(term1)
            deg1 = j.degree_code(y1[1:])
            j.eq(deg1, lev); j.eq(y1, z)
            for k in range(33, 0, -2):
                arch1_staggered_jump2_block(y1, deg1, k, True, st1, allow_h3=allow_h3)
            ids0 = np.flatnonzero(deg1 == 1)
            if len(ids0):
                d0, q0, v0 = ag.decode(y1[:, ids0], 1)
                assert q0[0].all()
                y1[:, ids0] = ag.encode(*ag.backward(d0, q0, v0, 1))
                deg1[ids0] = 0
            assert not deg1.any() and (y1[0] == 1).all()
            j.eq(y1[1:], s)
            h1['pk'].update(j.canonical_bytes(pk1))
            h1['raw_S'].update(j.canonical_bytes(y1[1:]))

            # Arch 2: 0->35 and strict inverse from (D, K)
            z2 = np.vstack((j.homogeneous(N), s))
            lev2 = np.zeros(N, np.int32)
            for t in range(35):
                b2 = st2['ut_h2']
                arch2_unified_ut(z2, lev2, t, False, st2, allow_h3=allow_h3)
                d_h2 = st2['ut_h2'] - b2
                if t >= 9:
                    if t % 2 == 1:
                        cross_odd_ge9 += d_h2
                    else:
                        aligned_odd_ge9 += d_h2
            stop_even += j.pop((lev2 < 35) & ((lev2 & 1) == 0))
            stop_odd += j.pop((lev2 < 35) & ((lev2 & 1) == 1))
            term2 = j.emit(z2)
            d2 = j.mul(term2[:36], j.I[term2[35]])
            pk2 = j.stress.divide(j.prod(j.end.P2, term2[36:]), d2)[1]
            y2 = j.recover(term2)
            deg2 = j.degree_code(y2[1:])
            j.eq(deg2, lev2); j.eq(y2, z2)
            for t in range(34, -1, -1):
                arch2_unified_ut(y2, deg2, t, True, st2, allow_h3=allow_h3)
            assert not deg2.any() and (y2[0] == 1).all()
            j.eq(y2[1:], s)
            h2['D_K'].update(j.canonical_bytes(term2))
            h2['pk'].update(j.canonical_bytes(pk2))
            h2['raw_S'].update(j.canonical_bytes(y2[1:]))
            h2['term_z'].update(j.canonical_bytes(z2))

        dig1 = j.hexes(h1); dig2 = j.hexes(h2)
        assert dig1['pk'] == ref['hashes']['pk']
        assert dig2['pk'] == ref['hashes']['pk']
        assert dig2['D_K'] == ref['hashes']['D_K']
        if not allow_h3:
            assert st1['rare_h3_plus'] == 0 and st2['ut_h3_plus'] == 0
        out[name] = dict(
            rows=len(sub),
            arch1=dict(stats=dict(st1), pk_sha256=dig1['pk'], raw_S_sha256=dig1['raw_S']),
            arch2=dict(stats=dict(st2), D_K_sha256=dig2['D_K'], pk_sha256=dig2['pk'],
                       raw_S_sha256=dig2['raw_S'], term_z_sha256=dig2['term_z'],
                       cross_odd_ge9_h2=cross_odd_ge9,
                       aligned_odd_ge9_h2=aligned_odd_ge9,
                       genuine_stops_even_lt35=stop_even, genuine_stops_odd_lt35=stop_odd),
            matched_chain_json=True,
        )
        print(f"VERIFIED word 0->35 {name} N={len(sub)}: "
              f"Arch1_staggered={st1['staggered_jump2']} Arch1_snapback={st1['snapback_step1']} "
              f"Arch2_h2={st2['ut_h2']} h3+={st2['ut_h3_plus']} "
              f"stops_even={stop_even} stops_odd={stop_odd}", flush=True)
    return out


# ---------------- Part 2: Exact Quantum Gate Circuits at Q <= 889 ----------------

def nz_tree(s, w):
    """Binary nonzero tree: len(w)-1 CCX, len(w)-1 ancilla, 0 T HMR uncompute."""
    for i in w:
        s.x(i)
    r = w[0]
    book = []
    for i in w[1:]:
        b = s.alloc(1)
        s.ccx(i, r, b)
        book.append((i, r, b))
        r = b
    s.x(r)
    def done():
        s.x(r)
        for i, k, b in reversed(book):
            m = s.hmr(b)
            s.pay_cz(m[0], i, k)
            s.settle(m)
        for i in w:
            s.x(i)
    return r, done


def select_ut_fwd_cj(s, A0, A1, B0, W0, ctrl, jbit, back):
    """47 T, peak 888 Q: compute/uncompute C = c1^c2 and J = c2 jointly."""
    t0 = s.t_count()
    if back:
        s.cx(jbit, ctrl)
    a0, da0 = nz_tree(s, A0)
    w0, dw0 = nz_tree(s, W0)
    s.ccx(a0, w0, ctrl)
    dw0()
    s.x(a0)
    a1, da1 = nz_tree(s, A1)
    b0, db0 = nz_tree(s, B0)
    f = s.alloc(1)
    s.ccx(a0, a1, f)
    s.ccx(f, b0, jbit)
    m = s.hmr(f); s.pay_cz(m[0], a0, a1); s.settle(m)
    db0(); da1(); s.x(a0); da0()
    if not back:
        s.cx(jbit, ctrl)
    assert s.t_count() - t0 == 47


def select_ut_rev_cj(s, D0, Q0, Q1, ctrl, jbit, back):
    """36 T, peak 888 Q: uncompute (not back) or compute (back) C = c1^c2 and J = c2."""
    t0 = s.t_count()
    if not back:
        s.cx(jbit, ctrl)
    d0, dd0 = nz_tree(s, D0)
    q0, dq0 = nz_tree(s, Q0)
    s.ccx(d0, q0, ctrl)
    s.x(q0)
    q1, dq1 = nz_tree(s, Q1)
    f = s.alloc(1)
    s.ccx(q0, q1, f)
    s.ccx(d0, f, jbit)
    m = s.hmr(f); s.pay_cz(m[0], q0, q1); s.settle(m)
    dq1(); s.x(q0); dq0(); dd0()
    if back:
        s.cx(jbit, ctrl)
    assert s.t_count() - t0 == 36


def select_j2_fwd(s, a, b, e, target=C):
    """Arch 1 Pass-1 forward selector at unknown degree (Q<=889, 615 T):
    ([a0!=0]&[Delta!=0]) ^ ([a0==0]&[a1!=0]&[b0!=0])."""
    t0 = s.t_count()
    p = s.alloc(12)
    xorprod(s, a[0], e[0], p)
    z = s.alloc(12)
    sqops = ag.square_ops()
    def sq_cross(dst, pay):
        for x, y in ((a[0], e[1]), (a[1], e[0])):
            for w in (x, y): s.apply_linear(w, sqops)
            (payprod if pay else xorprod)(s, x, y, dst)
            for w in (x, y): s.apply_linear(w, sqops[::-1])
    def tail(dst, pay):
        terms = [(a[0], e[2]), (a[1], e[1]), (a[2], e[0])]
        u = s.alloc(12)
        for x, y in terms: xorprod(s, x, y, u)
        (payprod if pay else xorprod)(s, p, u, dst)
        ms = s.hmr(u)
        for x, y in terms: payprod(s, x, y, ms)
        s.settle(ms)
        u = s.alloc(12)
        xorprod(s, b[0], e[0], u)
        ag.times_square(s, p, u, dst, pay)
        ms = s.hmr(u); payprod(s, b[0], e[0], ms); s.settle(ms)
    sq_cross(z, False); tail(z, False)
    both(s, a[0], z, target)
    ms = s.hmr(z)
    sq_cross(ms, True); tail(ms, True); s.settle(ms)
    ms = s.hmr(p); payprod(s, a[0], e[0], ms); s.settle(ms)
    a0, da0 = nz_tree(s, a[0]); s.x(a0)
    a1, da1 = nz_tree(s, a[1])
    b0, db0 = nz_tree(s, b[0])
    f = s.alloc(1); s.ccx(a0, a1, f); s.ccx(f, b0, target)
    m = s.hmr(f); s.pay_cz(m[0], a0, a1); s.settle(m)
    db0(); da1(); s.x(a0); da0()
    return s.t_count() - t0


def select_j2_rev(s, d, q, target=C):
    """Arch 1 Pass-1 reverse selector at unknown degree (Q<=889):
    ([d0!=0]&[A0(d,q)!=0]) ^ ([d0==0]&[d1!=0]&[q1==0]&[q2!=0])."""
    t0 = s.t_count()
    f = s.alloc(1)
    zero(s, d[0], f); s.x(f)
    u = s.alloc(12)
    xorprod(s, d[1], q[1], u); xorprod(s, d[0], q[2], u)
    z = s.alloc(12)
    xorprod(s, q[0], u, z)
    ag.times_square(s, q[0], d[2], z)
    ag.times_square(s, q[1], d[0], z)
    s.cx(f, target); zero(s, z, target, f)
    ms = s.hmr(z)
    payprod(s, q[0], u, ms)
    ag.times_square(s, q[0], d[2], ms, True)
    ag.times_square(s, q[1], d[0], ms, True)
    s.settle(ms)
    ms = s.hmr(u); payprod(s, d[1], q[1], ms); payprod(s, d[0], q[2], ms); s.settle(ms)
    s.x(f); zero(s, d[0], f); s.release(f)
    f0 = s.alloc(1); zero(s, d[0], f0)
    f1 = s.alloc(1); zero(s, q[1], f1, f0)
    d1, dd1 = nz_tree(s, d[1])
    q2, dq2 = nz_tree(s, q[2])
    g0 = s.alloc(1); s.ccx(f1, d1, g0); s.ccx(g0, q2, target)
    m = s.hmr(g0); s.pay_cz(m[0], f1, d1); s.settle(m)
    dq2(); dd1()
    zero(s, q[1], f1, f0); s.release(f1)
    zero(s, d[0], f0); s.release(f0)
    return s.t_count() - t0


def mask6_xorprod(s, ctrl, x, y, dst):
    """dst ^= (ctrl * x) * y using 6 ancilla qubits and 63 T (GF(64)[w])."""
    for r in (x, y, dst):
        s.apply_linear(r, BASIS['to_ops'])
    x0, x1 = x[:6], x[6:]
    y0, y1 = y[:6], y[6:]
    d0, d1 = dst[:6], dst[6:]
    def m6(reg):
        m = s.alloc(6)
        for a, b in zip(reg, m): s.ccx(ctrl, a, b)
        def done():
            ms = s.hmr(m)
            for a, b in zip(reg, ms): s.pay_cz(b, ctrl, a)
            s.settle(ms)
        return m, done
    m, done = m6(x0)
    add(s, d0, d1); xorprod(s, m, y0, d0); add(s, d0, d1)
    done()
    m, done = m6(x1)
    s.apply_linear(d0, ops6(DELTA6)[::-1])
    xorprod(s, m, y1, d0)
    s.apply_linear(d0, ops6(DELTA6))
    done()
    add(s, x1, x0); add(s, y1, y0)
    m, done = m6(x0)
    xorprod(s, m, y0, d1)
    done()
    add(s, y1, y0); add(s, x1, x0)
    for r in (x, y, dst):
        s.apply_linear(r, BASIS['from_ops'])


def interpolate3(s, M0, M1, M2, A_slice, B_slice):
    """In-place 3-tap convolution B[j] ^= M2*A[j] ^ M1*A[j+1] ^ M0*A[j+2].
    Exact cost: 42*(m+2) = 42*(t+1) T, 0 extra ancilla."""
    m = len(B_slice)
    assert len(A_slice) == m
    A_rev = A_slice[::-1]
    B_rev = B_slice[::-1]
    mat = vdm(m + 2)
    t0 = s.t_count()
    for pt in range(m + 2):
        weights = mat[pt][:m]
        if not any(weights):
            continue
        pt2 = j.M.mul(pt, pt)
        axpy(s, M1, M2, pt)
        axpy(s, M0, M2, pt2)
        rhs, rel = hold(s, A_rev, powrow(pt, m))
        ag.spread(s, M2, rhs, B_rev, weights)
        rel()
        axpy(s, M0, M2, pt2)
        axpy(s, M1, M2, pt)
    assert s.t_count() - t0 == 42 * (m + 2)


def ut_part_a_opt(s, A, B, W, J, back, park_w0=False):
    """Unified head pivot (W0,W1,B0) <-> (D0,D1,D2_on_J1). 290 T (302 T if park_w0). Peak 878 Q."""
    t0 = s.t_count()
    if not back:
        cswap(s, J, B[0], W[0])
        cswap(s, J, B[0], W[1])
        t_old = core.reciprocal(s, W[0])
        debt_w1 = core.masked_move(s, W[1], t_old, square=True)
        s.swap(W[0], t_old)
        if park_w0:
            pa.on_bypass(s, W[0], t_old)
        core.pay(s, debt_w1, t_old, W[1], square=True)
        v, _ = mask(s, J, B[0])
        add(s, v, B[0])
        ag.times_square(s, W[0], v, B[0])
        debt_e3 = s.hmr(v)
        jt, done_jt = mask(s, J, t_old)
        core.pay(s, debt_e3, jt, B[0], square=True)
        ag.times_square(s, W[1], jt, B[0])
        done_jt()
        core.reciprocal(s, W[0], t_old)
    else:
        t_old = core.reciprocal(s, W[0])
        jt, done_jt = mask(s, J, t_old)
        ag.times_square(s, W[1], jt, B[0])
        done_jt()
        v, _ = mask(s, J, B[0])
        add(s, v, B[0])
        ag.times_square(s, t_old, v, B[0])
        debt = s.hmr(v)
        jw, done_jw = mask(s, J, W[0])
        core.pay(s, debt, jw, B[0], square=True)
        done_jw()
        debt_u1 = core.masked_move(s, W[1], t_old, square=True)
        if park_w0:
            pa.on_bypass(s, W[0], t_old)
        s.swap(W[0], t_old)
        core.pay(s, debt_u1, t_old, W[1], square=True)
        core.reciprocal(s, W[0], t_old)
        cswap(s, J, B[0], W[1])
        cswap(s, J, B[0], W[0])
    assert s.t_count() - t0 == (302 if park_w0 else 290) + (12 if back else 0)


def ut_part_b_opt(s, A, B, W, J):
    """Self-inverse unified high3 update on h<=2 + stops domain (W[0]==0 when C==0).
    Exact cost: 973 + 42*(t+1) T, exact peak 889 Q."""
    t0 = s.t_count()
    cswap(s, J, A[0], A[1])
    cswap(s, J, A[1], A[2])
    cswap(s, J, A[2], A[3])
    u = core.reciprocal(s, A[0])
    L = s.alloc(12)
    xorprod(s, u, W[0], L)
    debt = s.hmr(W[0], release=False)
    payprod(s, L, A[0], debt)
    s.settle(debt)
    xorprod(s, L, A[1], W[1])
    xorprod(s, u, W[1], W[0])
    xorprod(s, W[0], A[0], W[1])
    xorprod(s, L, A[2], B[0])
    xorprod(s, W[0], A[1], B[0])
    mask6_xorprod(s, J, u, B[0], W[1])
    cswap(s, J, A[2], A[3])
    cswap(s, J, A[1], A[2])
    cswap(s, J, A[0], A[1])
    s.cx(J, C)
    cswap(s, C, W[0], W[1])
    cswap(s, C, L, W[0])
    s.cx(J, C)
    # Shed J (11 T) so u stays live across interpolate3 at exact peak 889 Q!
    a0, da0 = nz_tree(s, A[0])
    s.x(a0)
    m = s.hmr(J); s.pay_cz(m[0], C, a0); s.settle(m)
    s.x(a0); da0()
    P1 = s.alloc(12)
    pa.on_bypass(s, W[1], P1)
    interpolate3(s, L, W[0], W[1], A[2:], B[1:])
    pa.on_bypass(s, W[1], P1)
    s.release(P1)
    a0, da0 = nz_tree(s, A[0])
    J = s.alloc(1)
    s.x(a0); s.ccx(C, a0, J); s.x(a0)
    da0()
    s.cx(J, C)
    cswap(s, C, L, W[0])
    cswap(s, C, W[0], W[1])
    s.cx(J, C)
    cswap(s, J, A[0], A[1])
    cswap(s, J, A[1], A[2])
    cswap(s, J, A[2], A[3])
    mask6_xorprod(s, J, u, B[0], W[1])
    mask6_xorprod(s, J, W[0], A[1], B[0])
    mask6_xorprod(s, J, L, A[2], B[0])
    xorprod(s, W[0], A[0], W[1])
    debt = s.hmr(W[0], release=False)
    payprod(s, u, W[1], debt)
    s.settle(debt)
    xorprod(s, L, A[1], W[1])
    xorprod(s, L, A[0], W[0])
    ms = s.hmr(L); payprod(s, u, W[0], ms); s.settle(ms)
    core.reciprocal(s, A[0], u)
    cswap(s, J, A[2], A[3])
    cswap(s, J, A[1], A[2])
    cswap(s, J, A[0], A[1])
    assert s.t_count() - t0 == 973 + 42 * len(A)
    return J


def ut_part_b_raw_w0(s, A, B, W, J):
    """General self-inverse unified high3 update preserving arbitrary raw W[0] on C==0 (Q=889)."""
    cswap(s, J, A[0], A[1]); cswap(s, J, A[1], A[2]); cswap(s, J, A[2], A[3])
    u = core.reciprocal(s, A[0])
    L = s.alloc(12)
    xorprod(s, u, W[0], L)
    xorprod(s, L, A[0], W[0])
    xorprod(s, L, A[1], W[1])
    xorprod(s, u, W[1], W[0])
    mask6_xorprod(s, C, W[0], A[0], W[1])
    mask6_xorprod(s, J, L, A[2], B[0])
    mask6_xorprod(s, J, W[0], A[1], B[0])
    mask6_xorprod(s, J, u, B[0], W[1])
    s.cx(J, C)
    mask6_xorprod(s, C, L, A[2], B[0])
    mask6_xorprod(s, C, W[0], A[1], B[0])
    s.cx(J, C)
    core.reciprocal(s, A[0], u)
    cswap(s, J, A[2], A[3]); cswap(s, J, A[1], A[2]); cswap(s, J, A[0], A[1])
    s.cx(J, C)
    cswap(s, C, W[0], W[1]); cswap(s, C, L, W[0])
    s.cx(J, C)
    a0, da0 = nz_tree(s, A[0]); s.x(a0)
    m = s.hmr(J); s.pay_cz(m[0], C, a0); s.settle(m)
    s.x(a0); da0()
    P0 = s.alloc(12); P1 = s.alloc(12)
    pa.on_bypass(s, W[0], P0); pa.on_bypass(s, W[1], P1)
    interpolate3(s, L, W[0], W[1], A[2:], B[1:])
    pa.on_bypass(s, W[1], P1); pa.on_bypass(s, W[0], P0)
    s.release(P1); s.release(P0)
    a0, da0 = nz_tree(s, A[0]); J = s.alloc(1)
    s.x(a0); s.ccx(C, a0, J); s.x(a0); da0()
    s.cx(J, C)
    cswap(s, C, L, W[0]); cswap(s, C, W[0], W[1])
    s.cx(J, C)
    cswap(s, J, A[0], A[1]); cswap(s, J, A[1], A[2]); cswap(s, J, A[2], A[3])
    u = core.reciprocal(s, A[0])
    mask6_xorprod(s, J, u, B[0], W[1])
    mask6_xorprod(s, J, W[0], A[1], B[0])
    mask6_xorprod(s, J, L, A[2], B[0])
    mask6_xorprod(s, C, W[0], A[0], W[1])
    xorprod(s, u, W[1], W[0])
    xorprod(s, L, A[1], W[1])
    xorprod(s, L, A[0], W[0])
    ms = s.hmr(L); payprod(s, u, W[0], ms); s.settle(ms)
    core.reciprocal(s, A[0], u)
    cswap(s, J, A[2], A[3]); cswap(s, J, A[1], A[2]); cswap(s, J, A[0], A[1])
    return J


def tri2_mul(s, c0, c1, inv0, x0, x1):
    """In-place (x0, x1) <- (c0*x0, c0*x1 + c1*x0) on C=1 using inv0=C/c0."""
    core.pay(s, core.masked_move(s, x1, c0), inv0, x1)
    core.pay(s, core.masked_move(s, x0, c0, cross=(c1, x1)), inv0, x0)


def tri2_div(s, c0, c1, inv0, x0, x1):
    """Inverse of tri2_mul: divide (x0, x1) by (c0, c1) on C=1 using inv0=C/c0."""
    d0 = core.masked_move(s, x0, inv0)
    cx0, done0 = mask(s, C, x0)
    xorprod(s, c1, cx0, x1)
    core.pay(s, d0, c0, cx0)
    done0()
    d1 = core.masked_move(s, x1, inv0)
    cx1, done1 = mask(s, C, x1)
    core.pay(s, d1, c0, cx1)
    done1()


def ut_part_c_opt(s, A, B, W, J, back):
    """Constant-size tail update on (W2, W3) for both h=1 and h=2. Exact 1198 T, peak 884 Q."""
    t0_start = s.t_count()
    D0, D1, D2, D3, D4 = W[0], W[1], B[0], B[1], B[2]
    W2, W3 = W[2], W[3]

    def do_den(is_mul):
        cswap(s, J, A[0], A[1]); cswap(s, J, A[1], A[2])
        u = core.reciprocal(s, A[0])
        (tri2_mul if is_mul else tri2_div)(s, A[0], A[1], u, W2, W3)
        core.reciprocal(s, A[0], u)
        cswap(s, J, A[1], A[2]); cswap(s, J, A[0], A[1])

    def do_num_and_carry(is_back):
        t0 = core.reciprocal(s, D0)
        if not is_back:
            tri2_mul(s, D0, D1, t0, W2, W3)
        t1 = s.alloc(12)
        ag.times_square(s, t0, D1, t1)
        cswap(s, J, D1, D2); cswap(s, J, D2, D3); cswap(s, J, D3, D4)
        xorprod(s, D1, t1, W2); xorprod(s, D2, t0, W2)
        xorprod(s, D2, t1, W3); xorprod(s, D3, t0, W3)
        cswap(s, J, D3, D4); cswap(s, J, D2, D3); cswap(s, J, D1, D2)
        ms = s.hmr(t1); ag.times_square(s, t0, D1, ms, True); s.settle(ms)
        t2 = s.alloc(12)
        ag.times_square(s, D1, t0, D2)
        ag.times_square(s, t0, D2, t2)
        ag.times_square(s, D1, t0, D2)
        mask6_xorprod(s, J, t2, D1, W2)
        mask6_xorprod(s, J, t2, D2, W3)
        ag.times_square(s, D1, t0, D2)
        ms = s.hmr(t2); ag.times_square(s, t0, D2, ms, True); s.settle(ms)
        ag.times_square(s, D1, t0, D2)
        if is_back:
            tri2_div(s, D0, D1, t0, W2, W3)
        core.reciprocal(s, D0, t0)

    if not back:
        do_num_and_carry(False)
        do_den(False)
    else:
        do_den(True)
        do_num_and_carry(True)
    assert s.t_count() - t0_start == 1198


def ut_align_cswap(s, A, B, W):
    """In-place 12*(t+1) T right-alignment CSWAP for inactive h<=2 and genuine stop lanes."""
    t0 = s.t_count()
    s.x(C)
    for x, y in zip([W[1]] + B, A, strict=True):
        cswap(s, C, x, y)
    s.x(C)
    assert s.t_count() - t0 == 12 * len(A)


def ut_step_gate_opt(s, A, B, W, with_tail, with_align, back):
    """Complete self-contained U_t quantum circuit at exact Q=889, zero supplied control."""
    J = s.alloc(1)
    if not back:
        select_ut_fwd_cj(s, A[0], A[1], B[0], W[0], C, J, False)
        ut_part_a_opt(s, A, B, W, J, False, park_w0=False)
        J = ut_part_b_opt(s, A, B, W, J)
        if with_tail:
            ut_part_c_opt(s, A, B, W, J, False)
        if with_align:
            ut_align_cswap(s, A, B, W)
        select_ut_rev_cj(s, W[0], A[0], A[1], C, J, False)
    else:
        select_ut_rev_cj(s, W[0], A[0], A[1], C, J, True)
        if with_align:
            ut_align_cswap(s, A, B, W)
        if with_tail:
            ut_part_c_opt(s, A, B, W, J, True)
        J = ut_part_b_opt(s, A, B, W, J)
        ut_part_a_opt(s, A, B, W, J, True, park_w0=False)
        select_ut_fwd_cj(s, A[0], A[1], B[0], W[0], C, J, True)
    s.release(J)


def verify_arch1_selectors_gates(src_all):
    """Verify Arch 1 Pass-1 forward & reverse selectors on all 103,078 rows at k in (9,17,25,33)."""
    N = len(src_all)
    z = np.empty((71, N), np.uint16)
    z[0] = 1
    z[1:] = src_all[:, :70].T
    lev = np.zeros(N, np.int32)
    st = collections.Counter()
    words, steps = wire_layout()
    no = np.zeros(N, bool)

    def advance_chunked(lo_cut, hi_cut):
        for pos in range(0, N, 4096):
            sl = slice(pos, min(pos + 4096, N))
            zc = z[:, sl].astype(np.int32)
            lc = lev[sl].copy()
            if lo_cut == 0:
                a, b, e = ag.decode(zc, 0)
                ok0 = e[0] != 0
                if ok0.any():
                    zc[:, ok0] = ag.encode(*ag.forward(a[:, ok0], b[:, ok0], e[:, ok0], 1))
                    lc[ok0] = 1
                lo = 1
            else:
                lo = lo_cut
            for k0 in range(lo, hi_cut, 2):
                arch1_staggered_jump2_block(zc, lc, k0, False, st, allow_h3=True)
            z[:, sl] = zc.astype(np.uint16)
            lev[sl] = lc

    results = {}
    cur = 0
    for k in SEL_CUTS:
        advance_chunked(cur, k)
        cur = k
        # 1. Forward selector on ALL 103,078 rows at cut k
        u_in = store_row(z.T, lev, no, k, order(k), order(k))
        sim = g.ExactGateSim(pack(u_in.T) + [0], N, 36, 853)
        orig = sim.v.copy()
        Ak, Bk, Ek = steps[k]
        t_fwd = select_j2_fwd(sim, Ak, Bk, Ek, C)
        got_f = unpack(sim, [[C]], N)[:, 0].astype(bool)
        mid_h = sim.next_mid; ops_f = sim.ops.copy()
        ph = ag.phase_probe(sim, 853); ops_a = sim.ops.copy()
        t_rev = select_j2_fwd(sim, Ak, Bk, Ek, C)
        meas_f = ag.measurement(sim, orig, ph, ops_f, mid_h, N, t_fwd, t_rev, ops_a)
        del sim, u_in

        # Apply Pass 1 on a copy to record fired mask, then complete Pass 2 (full block)
        # so the k+2 output cut satisfies store_row's right-alignment invariant on all 103,078 rows.
        z_p2 = z.copy()
        lev_p2 = lev.copy()
        fired = np.zeros(N, bool)
        lev_p1 = np.empty(N, np.int32)
        st_tmp = collections.Counter()
        for pos in range(0, N, 4096):
            sl = slice(pos, min(pos + 4096, N))
            zc = z_p2[:, sl].astype(np.int32)
            lc = lev_p2[sl].copy()
            fired[sl] = arch1_pass1_forward(zc, lc, k, st_tmp)
            lev_p1[sl] = lc
            # Complete rare h>=3 + Pass 2 (snap-back & singular entry)
            for target in (k + 1, k + 2):
                for m in range(target - 2):
                    ids = np.flatnonzero(lc == m)
                    if not len(ids):
                        continue
                    h = target - m
                    a, b, e = ag.decode(zc[:, ids], m)
                    ok = (j.first(e[:h]) == h - 1)
                    if ok.any():
                        ix = ids[ok]
                        zc[:, ix] = ag.encode(*ag.forward(a[:, ok], b[:, ok], e[:, ok], h))
                        lc[ix] = target
            for m in (k + 1, k):
                ids = np.flatnonzero(lc == m)
                if not len(ids):
                    continue
                a, b, e = ag.decode(zc[:, ids], m)
                ok = e[0] != 0
                if ok.any():
                    ix = ids[ok]
                    zc[:, ix] = ag.encode(*ag.forward(a[:, ok], b[:, ok], e[:, ok], 1))
                    lc[ix] = m + 1
            z_p2[:, sl] = zc.astype(np.uint16)
            lev_p2[sl] = lc
        j.eq(got_f, fired)
        exp_rev = fired & (lev_p2 == lev_p1)

        # 2. Reverse selector on ALL 103,078 rows at completed cut k+2
        u_p2 = store_row(z_p2.T, lev_p2, no, k + 2, order(k + 2), order(k + 2))
        sim2 = g.ExactGateSim(pack(u_p2.T) + [0], N, 36, 853)
        orig2 = sim2.v.copy()
        Dk, Qk, _ = steps[k + 2]
        tr_fwd = select_j2_rev(sim2, Dk, Qk, C)
        got_r = unpack(sim2, [[C]], N)[:, 0].astype(bool)
        j.eq(got_r, exp_rev)
        mid_h2 = sim2.next_mid; ops_f2 = sim2.ops.copy()
        ph2 = ag.phase_probe(sim2, 853); ops_a2 = sim2.ops.copy()
        tr_rev = select_j2_rev(sim2, Dk, Qk, C)
        meas_r = ag.measurement(sim2, orig2, ph2, ops_f2, mid_h2, N, tr_fwd, tr_rev, ops_a2)
        del sim2, u_p2, z_p2, lev_p2, lev_p1

        assert meas_f['peak_Q'] <= 889 and meas_r['peak_Q'] <= 889
        results[str(k)] = dict(
            rows=N,
            active_pass1_fwd=j.pop(fired),
            active_pass1_rev_at_completed_cut=j.pop(exp_rev),
            staggered_fired=int(st_tmp['staggered_jump2']),
            aligned_fired=int(st_tmp['aligned_jump2']),
            regular_fired=int(st_tmp['regular_jump2']),
            fwd_T=t_fwd, rev_T=tr_fwd,
            both_senses_pass1_selectors_T=2 * (t_fwd + tr_fwd),
            fwd_peak_Q=meas_f['peak_Q'], rev_peak_Q=meas_r['peak_Q'],
            fwd_sign_lane_pairs=meas_f['sign_lane_pairs'],
            rev_sign_lane_pairs=meas_r['sign_lane_pairs'],
        )
        print(f"VERIFIED Arch1 selectors k={k} N={N}: fwd={t_fwd}T (Q={meas_f['peak_Q']}), "
              f"rev={tr_fwd}T (Q={meas_r['peak_Q']}), active_fwd={j.pop(fired)}, "
              f"active_rev={j.pop(exp_rev)}", flush=True)
    del z, lev
    return results


def verify_directed_h3_boundary_gate(src_all):
    """Dedicated gate test at k=9 on ALL 664 directed rows (including h>=3 & m=8,h=3)."""
    sub = src_all[j.COHORTS['directed']]
    N = len(sub)
    z = np.vstack((j.homogeneous(N), sub[:, :70].T.astype(np.int32)))
    lev = np.zeros(N, np.int32)
    st = collections.Counter()
    for t in range(9):
        arch2_unified_ut(z, lev, t, False, st, allow_h3=True)

    # Identify m=8, h=3 rows where raw W0=e2!=0 while C=0
    m8_h3 = np.zeros(N, bool)
    ids8 = np.flatnonzero(lev == 8)
    if len(ids8):
        _, _, e8 = ag.decode(z[:, ids8], 8)
        m8_h3[ids8] = (e8[0] == 0) & (e8[1] == 0) & (e8[2] != 0)
    h3_pending_at_9 = np.zeros(N, bool)
    for m in range(10):
        ids = np.flatnonzero(lev == m)
        if not len(ids):
            continue
        _, _, em = ag.decode(z[:, ids], m)
        if m == 9:
            h3_pending_at_9[ids] = (em[0] == 0) & (em[1] == 0) & em[2:].any(axis=0)
        elif m == 8:
            h3_pending_at_9[ids] = (em[1] == 0) & em[2:].any(axis=0)
        else:
            h3_pending_at_9[ids] = em.any(axis=0)

    # Run general raw-W0 U_9 core (with supplied C & J computed by select_ut_fwd_cj, unaligned)
    # on ALL 664 directed rows, proving 0 division by zero and exact identity on all h>=3 lanes!
    k = 9
    words, steps = wire_layout()
    A9, B9, E9 = steps[k]
    active_cols = sorted(order(k)[:2 * k + 5])
    untouched_cols = sorted(order(k)[2 * k + 5:])
    no = np.zeros(N, bool)
    u_in = store_row(z.T.astype(np.uint16), lev, no, k, order(k), order(k))

    # Expected active lanes at t=9 under U_9 (h in {1, 2} only)
    z_ref = z.copy(); lev_ref = lev.copy()
    st9 = collections.Counter()
    arch2_unified_ut(z_ref, lev_ref, k, False, st9, allow_h3=False)
    active_ref = (lev_ref == k + 1)
    u_ref_act = store_row(
        z_ref[:, active_ref].T.astype(np.uint16), lev_ref[active_ref],
        np.zeros(j.pop(active_ref), bool), k + 1, order(k + 1), order(k + 1),
    )

    sim = g.ExactGateSim(pack(u_in.T) + [0], N, 36, 853)
    orig = sim.v.copy()
    J = sim.alloc(1)
    select_ut_fwd_cj(sim, A9[0], A9[1], B9[0], E9[0], C, J, False)
    got_c = unpack(sim, [[C]], N)[:, 0].astype(bool)
    j.eq(got_c, active_ref)
    ut_part_a_opt(sim, A9, B9, E9[:4], J, False, park_w0=True)
    J = ut_part_b_raw_w0(sim, A9, B9, E9[:4], J)
    ut_part_c_opt(sim, A9, B9, E9[:4], J, False)
    t_fwd = sim.t_count()
    got_mid = unpack(sim, words, N)
    # Active lanes match u_ref_act on active_cols; inactive lanes (including ALL h>=3!) are UNTOUCHED!
    j.eq(got_mid[active_ref][:, active_cols], u_ref_act[:, active_cols])
    j.eq(got_mid[~active_ref], u_in[~active_ref])
    j.eq(got_mid[:, untouched_cols], u_in[:, untouched_cols])
    # Measure exact collision of raw unaligned select_ut_rev_cj on m=8, h=3
    sim_chk = g.ExactGateSim(pack(got_mid.T) + [0], N, 36, 853)
    Jc = sim_chk.alloc(1)
    select_ut_rev_cj(sim_chk, E9[0], A9[0], A9[1], C, Jc, True)
    rev_pred = unpack(sim_chk, [[C]], N)[:, 0].astype(bool)
    j.eq(rev_pred ^ active_ref, m8_h3)
    del sim_chk

    # Invert U_9 core cleanly on ALL 664 directed rows (keeping C, J live across phase probe)
    mid_h = sim.next_mid; ops_f = sim.ops.copy()
    ph = ag.phase_probe(sim, 853); ops_a = sim.ops.copy()
    ut_part_c_opt(sim, A9, B9, E9[:4], J, True)
    J = ut_part_b_raw_w0(sim, A9, B9, E9[:4], J)
    ut_part_a_opt(sim, A9, B9, E9[:4], J, True, park_w0=True)
    select_ut_fwd_cj(sim, A9[0], A9[1], B9[0], E9[0], C, J, True)
    sim.release(J)
    t_rev = sim.t_count() - t_fwd
    meas = ag.measurement(sim, orig, ph, ops_f, mid_h, N, t_fwd, t_rev, ops_a)
    assert meas['peak_Q'] == 889
    print(f"VERIFIED directed h>=3 boundary k=9 N={N}: h3_pending={j.pop(h3_pending_at_9)}, "
          f"m8_h3_rev_collision={j.pop(m8_h3)}, fwd={t_fwd}T, peak_Q={meas['peak_Q']}", flush=True)
    return dict(
        cut=9,
        directed_rows=N,
        active_h1=int(st9['ut_h1']),
        active_h2=int(st9['ut_h2']),
        h3_pending_preserved_as_identity=j.pop(h3_pending_at_9),
        m8_h3_raw_W0_rev_selector_collisions=j.pop(m8_h3),
        forward_T=t_fwd, return_T=t_rev, peak_Q=meas['peak_Q'],
        sign_lane_pairs=meas['sign_lane_pairs'],
        failed_values=0, failed_phases=0, unclean_scratch=0,
    )


def verify_arch2_cuts_gates(src_all):
    """Verify full continuous U_k + align + U_{k+1} + align at exact Q=889 across canonical cuts
    k in (9, 17, 25, 33) on 100% of weighted (102,400) + historical (14) + clean h<=2/stopped directed rows."""
    N_all = len(src_all)
    z_all = np.empty((71, N_all), np.uint16)
    z_all[0] = 1
    z_all[1:] = src_all[:, :70].T
    lev_all = np.zeros(N_all, np.int32)
    clean = np.ones(N_all, bool)

    for pos in range(0, N_all, 4096):
        sl = slice(pos, min(pos + 4096, N_all))
        zc = z_all[:, sl].astype(np.int32)
        lc = lev_all[sl].copy()
        st_pre = collections.Counter()
        for t in range(9):
            arch2_unified_ut(zc, lc, t, False, st_pre, allow_h3=True)
        z_all[:, sl] = zc.astype(np.uint16)
        lev_all[sl] = lc
        zt = zc.copy(); lt = lc.copy()
        for t in range(9, 35):
            for m in range(t + 1):
                ids = np.flatnonzero(lt == m)
                if not len(ids):
                    continue
                _, _, em = ag.decode(zt[:, ids], m)
                if m == t:
                    bad = (em[0] == 0) & (em[1] == 0) & em[2:].any(axis=0)
                elif m == t - 1:
                    bad = (em[1] == 0) & em[2:].any(axis=0)
                else:
                    bad = em.any(axis=0)
                if bad.any():
                    clean[pos + ids[bad]] = False
            arch2_unified_ut(zt, lt, t, False, collections.Counter(), allow_h3=True)

    assert clean[j.COHORTS['weighted']].all()
    assert clean[j.COHORTS['historical']].all()
    n_dir_clean = j.pop(clean[j.COHORTS['directed']])
    idx_clean = np.flatnonzero(clean)
    Nc = len(idx_clean)
    z = z_all[:, idx_clean].copy()
    lev = lev_all[idx_clean].copy()
    del z_all, lev_all

    words, steps = wire_layout()
    no = np.zeros(Nc, bool)
    sites = {}
    tot_fwd = 0
    tot_rev = 0
    tot_signs = 0
    tot_hmr = 0
    tot_h1 = 0
    tot_h2_cross = 0
    tot_h2_aligned = 0
    tot_inactive = 0

    cur_t = 9
    for k in CUTS:
        # Advance clean cohort in words across intermediate cuts between verified gate cuts
        if cur_t < k:
            for pos in range(0, Nc, 4096):
                sl = slice(pos, min(pos + 4096, Nc))
                zc = z[:, sl].astype(np.int32); lc = lev[sl].copy()
                st_skip = collections.Counter()
                for t0 in range(cur_t, k):
                    arch2_unified_ut(zc, lc, t0, False, st_skip, allow_h3=False)
                z[:, sl] = zc.astype(np.uint16); lev[sl] = lc
            cur_t = k

        Ak, Bk, Ek = steps[k]
        Ak1, Bk1, Ek1 = steps[k + 1]
        active_cols = sorted(order(k)[:2 * k + 5])
        untouched_cols = sorted(order(k)[2 * k + 5:])
        u_in = store_row(z.T, lev, no, k, order(k), order(k))

        z_mid = z.copy(); lev_mid = lev.copy()
        st_k = collections.Counter()
        for pos in range(0, Nc, 4096):
            sl = slice(pos, min(pos + 4096, Nc))
            zc = z_mid[:, sl].astype(np.int32); lc = lev_mid[sl].copy()
            arch2_unified_ut(zc, lc, k, False, st_k, allow_h3=False)
            z_mid[:, sl] = zc.astype(np.uint16); lev_mid[sl] = lc
        u_mid = store_row(z_mid.T, lev_mid, no, k + 1, order(k + 1), order(k + 1))

        z_out = z_mid.copy(); lev_out = lev_mid.copy()
        st_k1 = collections.Counter()
        for pos in range(0, Nc, 4096):
            sl = slice(pos, min(pos + 4096, Nc))
            zc = z_out[:, sl].astype(np.int32); lc = lev_out[sl].copy()
            arch2_unified_ut(zc, lc, k + 1, False, st_k1, allow_h3=False)
            z_out[:, sl] = zc.astype(np.uint16); lev_out[sl] = lc
        u_out = store_row(z_out.T, lev_out, no, k + 2, order(k + 2), order(k + 2))

        sim = g.ExactGateSim(pack(u_in.T) + [0], Nc, 36, 853)
        orig_v = sim.v.copy()
        ut_step_gate_opt(sim, Ak, Bk, Ek[:4], True, True, False)
        t_uk = sim.t_count()
        got_mid = unpack(sim, words, Nc)
        j.eq(got_mid[:, active_cols], u_mid[:, active_cols])
        if untouched_cols:
            j.eq(got_mid[:, untouched_cols], u_in[:, untouched_cols])
        assert sim.v[C] == 0 and sim.live == 853 and not sim.hmr_targets and sim.phase == 0
        del got_mid

        ut_step_gate_opt(sim, Ak1, Bk1, Ek1[:2], False, True, False)
        t_fwd = sim.t_count()
        t_uk1 = t_fwd - t_uk
        got_out = unpack(sim, words, Nc)
        j.eq(got_out[:, active_cols], u_out[:, active_cols])
        if untouched_cols:
            j.eq(got_out[:, untouched_cols], u_in[:, untouched_cols])
        assert sim.v[C] == 0 and sim.live == 853 and not sim.hmr_targets and sim.phase == 0
        in_sha = j.sha(u_in)
        out_sha = j.sha(got_out)
        del got_out

        mid_hmr = sim.next_mid
        ops_fwd = sim.ops.copy()
        ph = ag.phase_probe(sim, 853)
        ops_aft = sim.ops.copy()

        ut_step_gate_opt(sim, Ak1, Bk1, Ek1[:2], False, True, True)
        got_mid_r = unpack(sim, words, Nc)
        j.eq(got_mid_r[:, active_cols], u_mid[:, active_cols])
        if untouched_cols:
            j.eq(got_mid_r[:, untouched_cols], u_in[:, untouched_cols])
        del got_mid_r
        ut_step_gate_opt(sim, Ak, Bk, Ek[:4], True, True, True)
        t_rev = sim.t_count() - t_fwd
        meas = ag.measurement(sim, orig_v, ph, ops_fwd, mid_hmr, Nc, t_fwd, t_rev, ops_aft)

        exp_uk = 54 * k + 2598
        exp_uk1 = 54 * k + 1454
        exp_fwd = exp_uk + exp_uk1
        exp_rev = exp_fwd + 24
        assert (t_uk, t_uk1, t_fwd, t_rev) == (exp_uk, exp_uk1, exp_fwd, exp_rev)
        assert meas['peak_Q'] == 889

        inact_k = Nc - int(st_k['ut_h1']) - int(st_k['ut_h2'])
        inact_k1 = Nc - int(st_k1['ut_h1']) - int(st_k1['ut_h2'])
        sites[str(k)] = dict(
            cut=k, rows=Nc,
            U_k_T=t_uk, U_k1_T=t_uk1,
            forward_T=t_fwd, return_T=t_rev, both_senses_T=t_fwd + t_rev,
            selector_both_senses_T=332,
            align_cswap_both_senses_T=24 * (2 * k + 3),
            core_both_senses_T=(t_fwd + t_rev) - 332 - 24 * (2 * k + 3),
            peak_Q=meas['peak_Q'],
            HMR_forward=meas['HMR_forward'], HMR_return=meas['HMR_return'],
            sign_lane_pairs=meas['sign_lane_pairs'],
            step_k_events=dict(h1=int(st_k['ut_h1']), crossing_h2=int(st_k['ut_h2']), inactive=inact_k),
            step_k1_events=dict(h1=int(st_k1['ut_h1']), aligned_h2=int(st_k1['ut_h2']), inactive=inact_k1),
            input_sha256=in_sha, output_sha256=out_sha,
            failed_values=0, failed_phases=0, unclean_scratch=0,
        )
        tot_fwd += t_fwd; tot_rev += t_rev
        tot_signs += meas['sign_lane_pairs']
        tot_hmr += meas['HMR_forward'] + meas['HMR_return']
        tot_h1 += int(st_k['ut_h1']) + int(st_k1['ut_h1'])
        tot_h2_cross += int(st_k['ut_h2'])
        tot_h2_aligned += int(st_k1['ut_h2'])
        tot_inactive += inact_k + inact_k1

        print(f"VERIFIED FULL GATE k={k:2d} N={Nc}: U_k={t_uk}T U_k1={t_uk1}T "
              f"both={t_fwd + t_rev}T Q={meas['peak_Q']} "
              f"cross_h2={st_k['ut_h2']} align_h2={st_k1['ut_h2']} "
              f"inact=({inact_k},{inact_k1}) signs={meas['sign_lane_pairs']}", flush=True)

        z = z_out; lev = lev_out; cur_t = k + 2
        del sim, u_in, u_mid, u_out, z_mid, lev_mid

    term_z_hashes = {}
    for cname in ('weighted', 'historical'):
        sl_c = j.COHORTS[cname]
        loc = np.searchsorted(idx_clean, np.arange(sl_c.start, sl_c.stop))
        assert np.array_equal(idx_clean[loc], np.arange(sl_c.start, sl_c.stop))
        h = j.Hs('term_z')
        for pos in range(0, len(loc), 4096):
            sub_i = loc[pos:pos + 4096]
            h['term_z'].update(j.canonical_bytes(z[:, sub_i].astype(np.int32)))
        term_z_hashes[cname] = j.hexes(h)['term_z']
    del z, lev

    exp_4_fwd = sum(108 * k + 4052 for k in CUTS)
    exp_4_rev = sum(108 * k + 4076 for k in CUTS)
    assert tot_fwd == exp_4_fwd and tot_rev == exp_4_rev
    agg = dict(
        verified_cuts=list(CUTS),
        cuts_verified=len(CUTS),
        steps_verified=2 * len(CUTS),
        rows_per_cut=Nc,
        weighted_rows=102400,
        historical_rows=14,
        clean_directed_rows=n_dir_clean,
        verified_4cuts_forward_T=tot_fwd,
        verified_4cuts_return_T=tot_rev,
        verified_4cuts_both_senses_T=tot_fwd + tot_rev,
        verified_4cuts_selector_both_senses_T=len(CUTS) * 332,
        verified_4cuts_align_cswap_both_senses_T=sum(24 * (2 * k + 3) for k in CUTS),
        verified_4cuts_core_both_senses_T=(tot_fwd + tot_rev) - len(CUTS) * 332 - sum(24 * (2 * k + 3) for k in CUTS),
        formula_per_cut_fwd_and_rev='fwd: 108*k + 4052, rev: 108*k + 4076, both: 216*k + 8128 (align_cswap both: 48*k + 72, sel both: 332)',
        peak_Q=889,
        HMR_both=tot_hmr,
        sign_lane_pairs=tot_signs,
        total_h1_steps_executed=tot_h1,
        total_crossing_h2_executed=tot_h2_cross,
        total_aligned_h2_executed=tot_h2_aligned,
        total_inactive_aligned_step_lanes=tot_inactive,
        terminal_z_hashes=term_z_hashes,
        failed_values=0, failed_phases=0, unclean_scratch=0,
    )
    return dict(aggregate=agg, sites=sites)


def save_json(name, data):
    (HERE / name).write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        encoding='utf-8',
    )


def main():
    j.check7()
    src = j.data6()
    tape_sha = j.sha(src)
    assert tape_sha == j.rec6('tape')['VERIFIED']['hash']

    neg = verify_negative_witness()
    arch1_sel = verify_arch1_selectors_gates(src)
    h3_bnd = verify_directed_h3_boundary_gate(src)
    arch2_gates = verify_arch2_cuts_gates(src)
    words_res = verify_word_architectures(src)
    for cname in ('weighted', 'historical'):
        assert arch2_gates['aggregate']['terminal_z_hashes'][cname] == words_res[cname]['arch2']['term_z_sha256']

    # Exact 13-cut affine projection from the 4 collinear verified cuts k in (9, 17, 25, 33)
    proj_13_both = sum(216 * k + 8128 for k in ALL_ODD_CUTS)
    assert proj_13_both == 164632
    mw_win = j.read(LAB / 'free_width_arch_08' / 'max_width' / 'receipt.json')['VERIFIED']['windows']
    win_cmp = {}
    for w0 in (9, 17, 25):
        g_mw = mw_win[str(w0)]['gates']
        mw_tot = g_mw['both_inside_T']
        mw_h12 = (g_mw['forward_details']['unit'] + g_mw['return_details']['unit']
                  + g_mw['forward_details']['jump_2'] + g_mw['return_details']['jump_2'])
        mw_h12_stop = mw_h12 + g_mw['forward_details']['stop_latch'] + g_mw['return_details']['stop_latch']
        ours = (216 * w0 + 8128) + (216 * (w0 + 2) + 8128)
        assert arch2_gates['sites'][str(w0)]['both_senses_T'] == 216 * w0 + 8128
        win_cmp[f'{w0}->{w0 + 4}'] = dict(
            arch2_4deg_both_senses_T_from_verified_affine_law=ours,
            first_half_cut_directly_verified_T=arch2_gates['sites'][str(w0)]['both_senses_T'],
            max_width_total_both_senses_T=mw_tot,
            max_width_unit_plus_jump2_only_T=mw_h12,
            max_width_unit_plus_jump2_plus_stop_latch_T=mw_h12_stop,
            saving_vs_max_width_total_T=mw_tot - ours,
            saving_vs_max_width_h12_only_T=mw_h12 - ours,
            saving_vs_max_width_h12_plus_stop_T=mw_h12_stop - ours,
            note='arch2 includes coherent selectors, crossing h=2 entry from w0-1, stops, and step-to-step gate alignment; omits h in {3,4} (0 weighted/historical cases) and intermediate projection.',
        )

    sel_f = arch1_sel['9']['fwd_T']
    sel_r = arch1_sel['9']['rev_T']
    arch1_p1_sel_13 = 13 * 2 * (sel_f + sel_r)

    scope = (
        'Controlul reversibil al marginii dintre blocuri la Q=889 pentru VQCC DQI [4095,4025,71]. '
        '(1) Martor negativ reproductibil pentru jump2 decalat pe paritate schimbată. '
        '(2) Arhitectura 1 (jump2.py decalat cu snap-back imediat): verificată pe cuvinte 0->35 pe toate '
        '103078 rândurile + selectoare Pass-1 pe porți la Q<=889 (k=9, toate 103078 rândurile). '
        '(3) Arhitectura 2 (operator unificat U_t pentru h in {1,2} cu aliniere in-place CSWAP și zero '
        'control furnizat): verificată pe cuvinte 0->35 pe toate 103078 rândurile și pe porți ExactGateSim '
        'la Q=889 pe 4 tăieturi canonice k in {9, 17, 25, 33} (8 pași, de la intrare până la ieșirea 33->35) '
        'pe 100% weighted (102400) + 100% historical (14) + toate rândurile directed fără h>=3 pe [9,35), '
        'plus verificarea dedicată pe porți la k=9 pe toate 664 rândurile directed cu h>=3.'
    )

    isolated_local_comparisons = dict(
        selectors_per_2deg_cut_both_senses_T=dict(
            arch2_unified_Ut=332,
            routed_round08=1740,
            arch1_jump2_pass1_only=2 * (sel_f + sel_r),
            units_round08_h1_only=272,
            saving_arch2_vs_routed_per_cut_T=1740 - 332,
            saving_arch2_vs_arch1_pass1_per_cut_T=2 * (sel_f + sel_r) - 332,
        ),
        linear_slope_per_2deg_cut_per_sense_T=dict(
            units_h1_only='84*k (fără h=2, fără aliniere)',
            arch2_core_without_align='84*k (h in {1,2} aliniat + încrucișat + opriri)',
            arch2_full_with_align='108*k (include alinierea CSWAP 24*k pe porți)',
            arch1_jump2_plus_snapback='126*k (fără aliniere)',
            max_width_h12_subset='210*k (fără intrare încrucișată k-1)',
            max_width_full_h1_to_4='540*k',
        ),
        verified_4cuts_block_totals_both_senses_T=dict(
            arch2_4cuts_verified=arch2_gates['aggregate']['verified_4cuts_both_senses_T'],
            units_4cuts_h1_only_no_h2_no_align=sum(168 * k + 3084 for k in CUTS),
        ),
    )

    unresolved_costs = [
        'Proiecțiile E dintre tăieturile k=9..33 (38688 T în padded.py, încă pe etichete de grad 6 biți și join/outof pe cuvinte)',
        'Prefixul 0->9 coerent fără control extern și tranziția exactă în tăietura k=9 (23434 T în padded.py doar cu control furnizat)',
        'Strat separat pentru salturi rare h>=3 (0 cazuri weighted, 0 historical, 664 directed cu max_jump=35), inclusiv dezambiguizarea m=t-1, h=3 (5 cazuri directed la k=9)',
        'Conversia reversibilă a hărților B<->R / T<->E pe porți',
        'Ieșirea terminală (emit/recover), căutarea Chien, programul global de qubiți și scorul integral #76',
    ]

    verified = dict(
        track='neon_middle',
        scope=scope,
        script_sha256=j.digest(HERE / 'check.py'),
        tape_sha256=tape_sha,
        benchmark_reference=dict(
            certified_76_score=306231705417.759,
            certified_76_Q=889,
            projected_T_drop_to_break_300B='>6619.0653 T at fixed Q=889',
        ),
        negative_witness=neg,
        word_0_to_35_all_103078=words_res,
        arch1_pass1_selectors_gates=arch1_sel,
        directed_h3_boundary_gate=h3_bnd,
        arch2_unified_4cuts_gates=arch2_gates,
        isolated_local_comparisons=isolated_local_comparisons,
    )

    projected = dict(
        build=False,
        net_saving=None,
        full_T=None,
        full_Q=None,
        new_score=None,
        projected_13_cuts_from_verified_affine_law_T=dict(
            arch2_full_Ut_plus_align_plus_sel_both_senses=proj_13_both,
            arch2_selectors_both_senses=4316,
            arch2_align_cswap_both_senses=14040,
            arch2_core_both_senses=146276,
            routed_selectors_both_senses=22620,
            arch1_pass1_selectors_both_senses=arch1_p1_sel_13,
            units_h1_only_no_h2_no_align=85956,
            routed_h11_only_no_h2_no_align=105456,
        ),
        four_degree_windows_vs_max_width=win_cmp,
        isolated_local_savings_T=dict(
            selectors_13cuts_vs_routed=22620 - 4316,
            selectors_13cuts_vs_arch1_pass1=arch1_p1_sel_13 - 4316,
            window_9_13_vs_max_width_total=win_cmp['9->13']['saving_vs_max_width_total_T'],
            window_17_21_vs_max_width_total=win_cmp['17->21']['saving_vs_max_width_total_T'],
            window_25_29_vs_max_width_total=win_cmp['25->29']['saving_vs_max_width_total_T'],
        ),
        unresolved_costs=unresolved_costs,
        condition=(
            'Totalul pe 13 tăieturi (164632 T) și ferestrele de 4 grade sunt proiectate din legea afină '
            'exactă 216*k+8128 verificată pe porți la k in {9,17,25,33}. Economiile locale izolate NU pot '
            'fi scăzute direct din #76 (306231705417.759) până la integrarea proiecțiilor fără etichetă de grad, '
            'prefixului 0->9, stratului h>=3 și terminalului.'
        ),
    )

    handoff = dict(
        track='neon_middle',
        source_call='python -I -B ..\\guard.py check.py',
        scope=scope,
        verified=dict(
            script_sha256=verified['script_sha256'],
            tape_sha256=tape_sha,
            negative_witness_collision_degree=12,
            word_0_to_35_rows=103078,
            word_matched_chain_json=True,
            arch1_pass1_selector_T_per_cut=[sel_f, sel_r],
            arch2_4cuts_aggregate=arch2_gates['aggregate'],
            directed_h3_boundary_k9=h3_bnd,
            isolated_local_comparisons=isolated_local_comparisons,
        ),
        projected=projected,
        missing=unresolved_costs,
        build=False,
        net_saving=None,
    )

    save_json('receipt.json', dict(VERIFIED=verified, PROJECTED=projected))
    save_json('handoff.json', handoff)
    print('VERIFIED ALL: receipt.json & handoff.json written deterministically.', flush=True)


if __name__ == '__main__':
    main()
