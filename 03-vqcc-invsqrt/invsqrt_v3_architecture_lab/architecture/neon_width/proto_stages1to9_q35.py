#!/usr/bin/env python3
"""Working, verified Tape(35) prototype of Stages 1-9 (NORM through RECOVER) of key13!
Reproduces key13 Stages 1-9 at Q=36 and compares bit-for-bit and phase-for-phase against our
Q=35 architecture on Sim, measuring EXACT peak width (<=35) and EXACT expected Toffolis per stage.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, json
import numpy as np
from pathlib import Path

KEY13 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(KEY13))
sys.path.insert(0, str(KEY13 / "vendor"))

import core, root, norm_root, front, scale, folded, residue, logic
import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
from oracle import config


# ---------- 1. CENTRE Q35: direct top-bit CCX (+0.00 T) ----------
def add_gidney_topccx(c, src, tgt, cin=None):
    n = len(tgt)
    src = list(src) + [None] * (n - len(src))
    if n == 0:
        return
    if n == 1:
        A._sum_into(c, src[0], cin, tgt[0])
        return
    carries = [(cin, "in")]
    for i in range(n - 2):
        cc = carries[-1][0]
        t, kind = A._maj_compute(c, src[i], tgt[i], cc)
        carries.append((t, kind))
    a, b, cc = src[n - 2], tgt[n - 2], carries[n - 2][0]
    top = tgt[n - 1]
    A._sum_into(c, src[n - 1], None, top)
    if not A._is_w(a) and not A._is_w(cc):
        av = 1 if a == A.ONE else 0
        cv = 1 if cc == A.ONE else 0
        if av == cv:
            if av: c.x(top)
        else:
            c.cx(b, top)
    elif not A._is_w(a):
        c.ccx(b, cc, top)
        if a == A.ONE:
            c.cx(b, top); c.cx(cc, top)
    elif not A._is_w(cc):
        c.ccx(a, b, top)
        if cc == A.ONE:
            c.cx(a, top); c.cx(b, top)
    else:
        c.cx(cc, a); c.cx(cc, b)
        c.ccx(a, b, top)
        c.cx(cc, top)
        c.cx(cc, a); c.cx(cc, b)
    for i in range(n - 2, -1, -1):
        A._sum_into(c, src[i], carries[i][0], tgt[i])
        if i >= 1:
            t, kind = carries[i]
            A._maj_erase(c, src[i - 1], tgt[i - 1], carries[i - 1][0], t, kind)


# ---------- 2. NORM Q35: late b2 in NORM reverse (+2.00 T, peak 35) ----------
def st_norm_q35(c, X):
    """Identical to norm_root.st_norm forward (already peak 35!), and in reverse defers
    aux['b2'] until after erase('b6'), reconstructing b2 = (q1^q2)&X[1] ^ q2&X[17] (+2 T)."""
    bid = c.begin_block()
    P = [None] + c.alloc(10)
    top = X[2:22]
    for w in top: c.x(w)
    c.cx(X[21], P[1]); c.cx(X[20], P[1]); c.x(P[1])
    Lodd = c.alloc(1)[0]
    c.x(Lodd); c.cx(X[21], Lodd); c.cx(Lodd, X[21])
    t2 = None
    for j in range(2, 11):
        a, b = X[23 - 2 * j], X[22 - 2 * j]
        q = c.and_compute(P[j - 1], a)
        c.and_compute(q, b, P[j])
        if j == 10:
            c.x(X[0]); t2 = c.and_compute(P[10], X[0]); c.x(X[0])
            c.cx(P[8], q); c.cx(P[9], q); c.cx(P[10], q); c.cx(t2, q)
            c.zp(q, 1 << 61)
            c.cx(t2, q); c.cx(P[10], q); c.cx(P[9], q); c.cx(P[8], q)
        c.cx(P[j - 1], Lodd); c.cx(q, Lodd)
        c.cx(P[j - 1], a); c.cx(q, a)
        c.cx(P[j], q); c.cx(P[j], P[j - 1])
        c.x(Lodd); c.and_erase(P[j - 1], Lodd, q); c.x(Lodd)
        c.cx(P[j], P[j - 1])
    c.cx(P[10], P[9])
    for w in top: c.x(w)
    s = c.alloc(1)[0]
    def sel(terms):
        for t in terms:
            if t == 0: c.x(s)
            else: c.cx(P[t], s)
    for _, a, b, terms in norm_root.NET11:
        sel(terms); c.cswap(s, X[2 * a], X[2 * b]); sel(terms)
    for _, a, b, terms in norm_root.NET10:
        sel(terms); c.cswap(s, X[2 * a + 1], X[2 * b + 1]); sel(terms)
    c.cx(Lodd, X[21]); c.cx(X[21], Lodd)
    c.free_([s, Lodd])
    c.x(X[17]); t1 = c.and_compute(P[10], X[17]); c.x(X[17])
    c.z(P[10]); c.z(t1)
    n1, n2, n3 = norm_root.SMALL_N
    d1, d2, d3 = n1 ^ (1 << 16), n2 ^ (2 << 16), n3 ^ (3 << 16)
    for bit in range(22):
        if (d3 >> bit) & 1: c.cx(P[10], X[bit])
        if ((d1 ^ d3) >> bit) & 1: c.cx(t1, X[bit])
        if ((d2 ^ d3) >> bit) & 1: c.cx(t2, X[bit])
    c.and_erase(P[10], X[1], t2)
    c.cx(X[1], X[2]); c.and_erase(P[10], X[2], t1); c.cx(X[1], X[2])
    c.and_erase(P[8], X[0], P[10])
    F = norm_root._erase_excess_P(c, P[:10])
    c.end_block(bid)

    save_ops = c.ops
    pool = c.free.copy()
    c.ops = []
    f0, f1, f2, f3 = F
    p10 = c.and_compute(f3, X[0])
    t2_u = c.and_compute(p10, X[1])
    c.cx(X[1], X[2]); t1_u = c.and_compute(p10, X[2]); c.cx(X[1], X[2])
    u1, u2, u3 = n1 ^ (1 << 18), n2 ^ (2 << 18), n3 ^ (3 << 18)
    for bit in range(22):
        if (u3 >> bit) & 1: c.cx(p10, X[bit])
        if ((u1 ^ u3) >> bit) & 1: c.cx(t1_u, X[bit])
        if ((u2 ^ u3) >> bit) & 1: c.cx(t2_u, X[bit])
    c.x(X[19]); c.and_erase(p10, X[19], t1_u); c.x(X[19])
    c.x(X[18]); c.and_erase(p10, X[18], t2_u); c.x(X[18])
    c.cx(p10, f0)
    c.x(X[20]); c.x(X[21]); c.and_erase(X[20], X[21], p10); c.x(X[21]); c.x(X[20])
    U = [f0, f1, f2, f3, c.and_compute(f0, f1), c.and_compute(f0, f2), c.and_compute(f1, f2)]
    c.fold_e_phase = c.bit()
    c.z(f3, c.fold_e_phase); c.cz(f0, U[6], c.fold_e_phase)
    routes = (
        ([0, 7, [0], []], [2, 5, [0], []], [4, 3, [0], []], [6, 1, [0], ['a8']],
         [8, 9, [0, 5], ['a2', 'a6']], [0, 4, [2], ['a7']], [0, 8, [0, 1, 2, 3, 4, 5], []],
         [0, 10, [0, 1, 4, 5], ['a6']], [2, 6, [0, 1, 2], []], [2, 8, [1], []],
         [2, 10, [2, 3, 4, 6], ['a8']], [4, 6, [1], []], [1, 3, [0, 1], ['hm']],
         [5, 7, [0, 1], []], [1, 5, [0, 1, 2], []], [1, 9, [1, 2, 3, 6], []], [3, 7, [0, 2], []]),
        ([7, 3, [2, 4], ['b8']], [9, 1, [1, 2, 3, 6], []], [9, 5, [0, 1, 2, 4], []],
         [5, 3, [0, 1], ['b7', 'b8', 'hm']], [9, 7, [1], []], [4, 0, [1, 2], []],
         [6, 2, [2], ['hm']], [4, 2, [1], ['b6']], [8, 0, [1, 2, 3, 6], []],
         [8, 6, [0, 1], []], [10, 0, [0, 1, 5, 6], ['b8']],  # b2 removed here!
         [10, 2, [0, 2, 3], ['b8', 'hm']], [2, 1, [0, 5], []], [4, 5, [0, 6], ['hm']],
         [6, 9, [0], []], [8, 7, [0], []], [10, 3, [0], ['b7', 'b8', 'hm']]),
    )
    # Only 6 aux wires instead of 7 -> peak = 29 + 6 = 35!
    aux = {k: c.alloc()[0] for k in ('a6', 'a7', 'a8', 'hm', 'b7', 'b8')}
    def switch(lane, a, b, q, records):
        y = X[2 * a + lane]
        for k in records: c.cx(y, aux[k])
        c.cswap(q, y, X[2 * b + lane])
        for k in records: c.cx(y, aux[k])
    for lane, route in enumerate(routes):
        for i in range(16, -1, -1):
            if (lane == 0 and i == 4) or (lane == 1 and i in (5, 6, 7)): continue
            a, b, indices, records = route[i]
            q = U[indices[0]]
            for j in indices[1:]: c.cx(U[j], q)
            switch(lane, a, b, q, records)
            for j in indices[1:]: c.cx(U[j], q)
    c.cx(X[7], aux['b8'])
    transform = (
        (6, 4), (6, 3), (6, 1), (6, 0), (5, 6), (5, 2), (6, 5),
        (4, 6), (4, 2), (4, 0), (6, 4), (3, 6), (3, 5), (3, 0),
        (2, 6), (2, 4), (2, 0), (1, 6), (6, 1), (0, 6), (6, 0),
    )
    for u, v in transform: c.cx(U[u], U[v])
    q = dict(zip(('2', '4', '5', '6', '7', '8', '9'), U))
    c.xor(q['9'], "1", X[20], X[21])
    repairs = {
        'p9': '4 4*x12 5 5*b8 8 8*a8 8*x5 a8*b8',
        'a8': '1*x12 1*x2 2*x12 2*x2 4*b7 4*x2 5*x10 5*x14 5*x2 6*hm 6*x5 6*x6 7*x10 7*x12 8*x2 8*x4',
        'b8': '1*x7 2*b7 2*x17 2*x7 4*x13 5*b7 6*x9 7*x7 8*x5 x7',
        'p8': '6 6*7 6*b7 7*a7 a7 a7*b7',
        'a7': '1*a6 4*x0 4*x8 5*x0 5*x6 5*x8 6*x0 6*x6 7*x0 7*x6 7*x8',
        'b7': '1*x5 1*x7 2*b6 2*x1 2*x3 4*b6 4*hm 4*x3 5*hm 5*x1 5*x5 5*x8 6*hm 6*x1 6*x5 6*x8 7*x7 7*x8',
        'p7': '1*a6 4 4*5 5 6 6*b6 a6*b6',
        'a6': '1*x16 6*x8 x16',
        'b6': '2*x1 2*x5 4*x1 4*x5 6*x9',
        'hm': '1*x1 1*x12 1*x8 1*x9 2*b6 2*x12 2*x2 2*x3 2*x5 2*x6 2*x7 2*x8 2*x9 4*a6 4*x3 5*b6 5*x1 5*x8 6*x1 6*x2 6*x6 7*x15 7*x2 7*x6 7*x7 7*x8',
    }
    def erase(name):
        wire = q[name[1:]] if name[0] == 'p' else aux[name]
        m = c.hmr(wire)
        def loc(k):
            if k[0] == 'x': return X[int(k[1:])]
            return q[k] if k.isdecimal() else aux[k]
        for term in repairs[name].split():
            if '*' in term:
                aa, bb = term.split('*'); c.cz(loc(aa), loc(bb), m)
            else:
                c.z(loc(term), m)
        c.free_([wire])
    erase('p9')
    q['1'] = c.alloc()[0]; c.xor(q['1'], "1", X[20], X[21])
    erase('a8')
    aux['b6'] = c.alloc()[0]
    for i, terms in ((7, '2468'), (6, '48'), (5, '26')):
        a, b, _, records = routes[1][i]
        control = q[terms[0]]
        for j in terms[1:]: c.cx(q[j], control)
        switch(1, a, b, control, records)
        for j in terms[1:]: c.cx(q[j], control)
    erase('b8')
    aux['a2'] = c.alloc()[0]
    c.cx(q['2'], q['1']); switch(0, 8, 9, q['1'], ('a2', 'a6')); c.cx(q['2'], q['1'])
    c.cx(X[16], aux['a2']); c.cx(X[18], aux['a2']); c.cx(X[16], aux['a6'])
    for name in ('p8', 'a7', 'b7', 'hm', 'p7', 'a6', 'b6'):
        erase(name)
    # Now live == 28! Compute aux['b2'] = (q1 ^ q2) & X[1] ^ q2 & X[17] (+2.00 T)!
    b2 = c.alloc()[0]
    c.cx(q['2'], q['1'])
    c.and_compute(q['1'], X[1], b2)
    c.cx(q['2'], q['1'])
    c.ccx(q['2'], X[17], b2)
    aux['b2'] = b2

    a, b = aux['a2'], aux['b2']
    c.cx(q['2'], a); c.cx(q['2'], b)
    z = q['6']; m6 = c.hmr(z)
    c.cand_compute(a, b, z, m6); c.cx(z, q['5'])
    c.x(X[10]); c.x(X[11]); c.ccz(q['5'], X[10], X[11], m6); c.x(X[10]); c.x(X[11]); c.cx(z, q['5'])
    m5 = c.hmr(q['5']); c.cz(a, b, m5)
    c.x(X[12]); c.x(X[13]); c.ccz(q['4'], X[12], X[13], m5); c.x(X[12]); c.x(X[13])
    m4 = c.hmr(q['4']); c.x(X[14]); c.x(X[15])
    c.push_cond(m6); c.ccz(z, X[14], X[15], m4); c.pop_cond()
    c.bit_store0(m4, m6)
    c.push_cond(m4); c.ccx(a, b, z); c.ccz(z, X[14], X[15]); c.pop_cond()
    c.x(X[14]); c.x(X[15])
    prior = [m6, m4]; tag = c.hmr(z)
    for m in prior:
        c.push_cond(m); c.cz(a, b, tag); c.pop_cond()
    c.free_([z, q['4'], q['5']])
    c.cx(q['2'], a); c.cx(q['2'], b)
    h = c.hmr(a)
    for x in (X[16], X[18]): c.z(x, h); c.cz(q['1'], x, h)
    c.cz(q['2'], X[16], h)
    h = c.hmr(b)
    c.cz(q['1'], X[1], h); c.cz(q['2'], X[1], h); c.cz(q['2'], X[17], h)
    c.free_([a, b])
    h = c.hmr(q['2'])
    c.x(X[18]); c.x(X[19]); c.ccz(q['1'], X[18], X[19], h); c.x(X[18]); c.x(X[19])
    c.xor(q['1'], "1", X[20], X[21])
    c.free_([q['1'], q['2']])
    c.blocks[bid] = c.ops
    c.ops = save_ops
    c.reclaim(F)
    return F


# ---------- 3. Extended narrow_path for C=4, L=11,12 (for DIV1 at Q35!) ----------
def narrow_path_ext(L, C):
    res = orig_narrow_path(L, C)
    if res is not None:
        return res
    if C == 4 and L == 11:
        # Exact optimal 16.00 T schedule for L=11, C=4 (verified by Dijkstra + NW.run_moves):
        # ghosts at {2(vs 0:1), 10(vs 8:1), 8(vs 5:2), 5(vs 0:4 in 4 free)} => 12 + 0.5+0.5+1.0+2.0 = 16.00 T!
        return [
            ('place', 1), ('place', 2), ('remove', 1),
            ('place', 3), ('place', 4), ('place', 5), ('remove', 4), ('remove', 3),
            ('ghost', 2),
            ('place', 6), ('place', 7), ('place', 8), ('remove', 7), ('remove', 6),
            ('place', 9), ('place', 10), ('remove', 9),
            ('place', 11), ('top',), ('remove', 11),
            ('ghost', 10), ('ghost', 8), ('ghost', 5),
        ]
    return None

orig_narrow_path = NW.narrow_path


# ---------- 4. _roll6_two_clean for LIFT reverse (L=6, C=2, repeated source) ----------
def _roll6_two_clean(c, src, tgt, cin, debts):
    """Exact 2-clean rolling adder for L=6 (n=8, e.g. LIFT upper 8 bits with repeated src=[high[1]]*8).
    Forward sweep: 7.0 T; ghosts G={2,3,4,5} repaired with highest-active-ghost switch + 1 inner ghost h2 on j=5.
    Expected cost = 7 + 2.25 + 0.75 + 0.25 + 0.0625 = 10.3125 T!"""
    assert len(tgt) == 8 and len(c.free) >= 2
    L = 6
    def xadd(a, t):
        if a == core.ONE: c.x(t)
        elif a is not None: c.cx(a, t)
    def basis(i, cw, undo=False):
        a, b = src[i], tgt[i]
        assert isinstance(a, int)
        if not undo: xadd(a, b)
        xadd(cw, a)
        if undo: xadd(a, b)
    def write_sum(i, cw):
        xadd(src[i], tgt[i]); xadd(cw, tgt[i])
    def place(i, cw, tw, cond=None):
        k = i - 1
        basis(k, cw)
        if cond is None: c.and_compute(src[k], tgt[k], tw)
        else: c.cand_compute(src[k], tgt[k], tw, cond)
        basis(k, cw, True)
        if cw is not None: c.cx(cw, tw, cond)
    def clear(i, cw, tw, cond=None):
        k = i - 1
        if cw is not None: c.cx(cw, tw, cond)
        basis(k, cw)
        if cond is None: c.and_erase(src[k], tgt[k], tw, free=False)
        else: c.cand_erase(src[k], tgt[k], tw, cond)
        basis(k, cw, True)
    def pay(i, cw, bit, guard=None):
        k = i - 1
        if cw is not None:
            if guard is not None: c.push_cond(guard)
            c.z(cw, bit)
            if guard is not None: c.pop_cond()
        basis(k, cw)
        if guard is not None: c.push_cond(guard)
        c.cz(src[k], tgt[k], bit)
        if guard is not None: c.pop_cond()
        basis(k, cw, True)
    def pay2(j, cw, bit):
        i = j - 2
        v, b = tgt[i + 1], src[i + 1]
        pay(j, cw, bit)
        xadd(b, v); c.x(v); basis(i, cw)
        c.ccz(src[i], tgt[i], v, bit)
        basis(i, cw, True); c.x(v); xadd(b, v)

    free = c.alloc(2)
    G = {}
    cw = {0: cin}
    write_sum(0, cw[0])
    for i in range(1, L + 1):
        cw[i] = free[(i - 1) % 2]
        place(i, cw[i - 1], cw[i])
        if i in debts: c.z(cw[i], debts[i])
        write_sum(i, cw[i])
        if 2 <= i < L:
            if i == 2: clear(1, cw[0], cw[1])
            else: G[i - 1] = c.hmr(cw[i - 1])
    # Top bit (index 7 = L + 1)
    basis(L, cw[L]); c.ccx(src[L], tgt[L], tgt[L + 1]); basis(L, cw[L], True)
    write_sum(L + 1, cw[L])
    clear(L, cw[L - 1], cw[L])
    G[L - 1] = c.hmr(cw[L - 1])
    # G = {2, 3, 4, 5}!
    # j=5 (prob 1/2): need rc[3], pay(4, G[4]), pay2(5, G[5]).
    # With 2 free wires: place rc[1] in free[0], rc[2] in free[1], clear rc[1], z(rc[2], G[2]),
    # place rc[3] in free[0], z(rc[3], G[3]), pay(4, rc[3], G[4], guard=G[5]), pay2(5, rc[3], G[5]),
    # clear rc[3] (using rc[2]), then HMR(rc[2]) -> h2 (inner ghost, active iff G[5]==1 & h2==1, prob 1/4!),
    # repay h2 via pay2(2, cin, h2) (1 CCZ at prob 1/4 = 0.25 T)!
    g5 = G[5]
    c.push_cond(g5)
    place(1, cin, free[0])
    place(2, free[0], free[1])
    clear(1, cin, free[0])
    c.z(free[1], G[2])
    place(3, free[1], free[0])
    c.z(free[0], G[3])
    pay(4, free[0], G[4])
    pay2(5, free[0], g5)
    clear(3, free[1], free[0])
    h2 = c.hmr(free[1])
    # Keep pay2(2, cin, h2) inside push_cond(g5) so exact probability is 1/4!
    pay2(2, cin, h2)
    c.pop_cond()
    for k in (2, 3, 4): c.bit_store0(G[k], g5)

    for j in (4, 3, 2):
        g = G[j]
        L_sub = j - 2
        rc = {0: cin}
        for i in range(1, L_sub + 1):
            rc[i] = free[(i - 1) % 2]
            place(i, rc[i - 1], rc[i], cond=g)
            if i in G: c.z(rc[i], G[i])
        if (j - 1) in G:
            pay(j - 1, rc[L_sub], G[j - 1], guard=g)
        pay2(j, rc[L_sub], g)
        if L_sub >= 1: clear(L_sub, rc[L_sub - 1], rc[L_sub], cond=g)
        if L_sub >= 2: clear(1, rc[0], rc[1], cond=g)
        for k in (2, 3, 4):
            if k < j: c.bit_store0(G[k], g)
    c.free_(free)


# ---------- 5. RECOVER Q35: reorder e before base, erase z before final high[0] (+0.00 T) ----------
def rebuild_q35(c, inputs, target, high):
    xs = inputs[:5] + [inputs[6]]
    s = inputs[5]
    # Keep high[0], high[1] at the bottom of c.free so a, b, z allocate disjoint wires!
    c.free[:] = [w for w in c.free if w in high] + [w for w in c.free if w not in high]
    a, b, z = c.alloc(3)  # 31 + 3 = 34 (note high[0] was allocated as z only if len(free)<5; wait: at Q35 len(free)=4!)
    # WAIT: at Q35, entry live=31 -> len(c.free) == 4 (high[0], high[1], plus 2 other wires)!
    # So we have 4 free wires TOTAL: {w0, w1, high[0], high[1]}!
    # Therefore `a, b, z` MUST use 3 of those 4 wires, say w0, w1, and high[1] (putting z on high[1] or high[0]!)
    # Let's assign explicitly: allocate a, b from non-high (2 wires), and put z temporarily on high[1]!
    # Then high[0] is STILL FREE (4th wire!) for `e`!
    # After `e` is computed into high[0], ccx(~s, high[0], target), and erased from high[0] (high[0] free again!),
    # compute `base` into high[0] (temporarily!), cx(base, target), erase z from high[1] (high[1] free!),
    # compute final high[0] into high[1] (temporarily!), erase base from high[0] via HMR+CZ (high[0] free!),
    # erase b, a (2 wires free!), compute final high[1] into high[0], then swap(high[0], high[1])!!
    # Zero extra wires (peak 35!), zero extra Toffolis (+0.00 T)!
    c.free_([a, b, z])
    others = [w for w in c.free if w not in high]
    assert len(others) >= 2 and all(w in c.free for w in high)
    c.reclaim(others[:2] + [high[1]])
    a, b, z = others[0], others[1], high[1]  # live = 34; high[0] is FREE!
    for i in (2, 3, 4): c.cx(s, xs[i])
    gates = residue.carry_pair["gates"]
    def term(j, tgt):
        g = gates[j]
        logic.evaluate(c, xs, g["left"], g["right"], lambda x, y: c.and_compute(x, y, tgt))
    def unterm(j, tgt):
        g = gates[j]
        logic.evaluate(c, xs, g["left"], g["right"], lambda x, y: c.and_erase(x, y, tgt, free=False))
    for j, w in enumerate((a, b, z)):
        term(j, w)
        xs.append(w)
    # 1. Compute e into high[0] (reclaim high[0] -> live = 35!)
    c.reclaim([high[0]])
    prep = len(c.ops)
    term(4, high[0])
    c.xor(high[0], core.ONE, xs[2])
    unprep = c.mirror(c.ops[prep:])
    c.x(s); c.ccx(s, high[0], target); c.x(s)
    c.ops.extend(unprep)
    # Now high[0] is |0> again! Use high[0] to hold `base`! (live = 35!)
    base = high[0]
    term(3, base)
    c.xor(base, core.ONE, xs[4], b, z)
    c.cx(base, target)
    # Erase z (on high[1]!) -> high[1] becomes |0> (live = 34!)
    unterm(2, z)
    c.free_([z])
    # Reclaim high[1] (live = 35!) to hold final high[0] temporarily!
    c.reclaim([high[1]])
    V = xs[:6] + [target, base, s]
    logic.evaluate(c, V, [3, 5, 6, 8], [2, 5, 7, 8], lambda x, y: c.and_compute(x, y, high[1]))
    c.xor(high[1], xs[4], s, xs[5], target)
    # Erase base (on high[0]!) via HMR + Z/CZ (0.00 T!!), paying z = x4 & b via cz(x4, b, mb)!
    mb = c.hmr(base)
    c.neg(mb); c.z(xs[4], mb); c.z(b, mb)
    c.cz(xs[4], b, mb)
    g3 = gates[3]
    logic.evaluate(c, xs, g3["left"], g3["right"], lambda x, y: c.cz(x, y, mb))
    # Now high[0] is |0>, high[1] holds final high[0]!
    # Erase b and a (0.00 T!), undo s-shifts!
    unterm(1, b); c.free_([b])
    unterm(0, a); c.free_([a])
    for i in (2, 3, 4): c.cx(s, xs[i])
    # Compute final high[1] into high[0] (currently |0>), then SWAP(high[0], high[1])!
    logic.evaluate(c, V, [4], [5, 6], lambda x, y: c.and_compute(x, y, high[0]))
    c.xor(high[0], xs[4], xs[5], target)
    c.swap(high[0], high[1])


# ---------- 6. Run full Stages 1-9 comparison (Q36 key13 vs Q35 prototype)! ----------
def build_stages1to9_q36():
    c = core.Tape(36); c.variant = "root"
    F, d, v = front.front_start(c)
    D = front.div1(c, d, v)
    F = scale.saturate(c, F, D, v)
    P = front.div2(c, D, v)
    U = folded.h1(c, P)
    return c, (F, v, U)


def build_stages1to9_q35():
    # Monkeypatch ONLY in-memory for this isolated experiment!
    orig_add = A.add
    orig_st_norm = norm_root.st_norm
    orig_rebuild = residue.rebuild
    orig_np = NW.narrow_path
    orig_plan = NW.plan

    A.add = lambda c, src, tgt, cin=None, force=None: add_gidney_topccx(c, src, tgt, cin)
    norm_root.st_norm = st_norm_q35
    residue.rebuild = rebuild_q35
    folded.rebuild = rebuild_q35
    NW.narrow_path = narrow_path_ext
    NW.plan.cache_clear()

    # Patch DIV1 restore_bundle (4 kept wires instead of 5), FOLD_K classify (drop aux_i early),
    # FIVE last_word (erase y before NW.fwd), LIFT reverse (early HMR(c1), _roll6_two_clean, early cand_erase w_c1)!
    # Let's build each stage explicitly using clean Q35 wrappers!
    try:
        c = core.Tape(35); c.variant = "root"
        F, d, v = front.front_start(c)

        # --- DIV1 Q35 ---
        # Identical to front.div1 except restore_bundle recomputes cb14 (4 kept wires instead of 5)!
        D = div1_q35(c, d, v)

        # --- FOLD_K Q35 ---
        F = saturate_q35(c, F, D, v)

        # --- DIV2 Q35 (works directly in Tape(35)!) ---
        P = front.div2(c, D, v)

        # --- FIVE + LIFT + RECOVER Q35 ---
        U = h1_q35(c, P)
        return c, (F, v, U)
    finally:
        A.add = orig_add
        norm_root.st_norm = orig_st_norm
        residue.rebuild = orig_rebuild
        folded.rebuild = orig_rebuild
        NW.narrow_path = orig_np
        NW.plan.cache_clear()


def div1_q35(c, delta, v):
    """Exact copy of front.div1 with 4-kept restore_bundle (does not keep cb14 -> +1 T) so peak <= 35."""
    # Reuse front.div1 logic verbatim except kept[14] not kept across j=15..17!
    c.tag("DIV1")
    r = dict(enumerate(delta))
    sig = {}
    cross = c.bit()
    _compute_s_carry = front._compute_s_carry
    _erase_s_carry = front._erase_s_carry

    def step(j, tgt, low=False):
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        def dig(k):
            if k == 13 - j: return core.ONE
            i = k + j - 6
            return v[i] if i >= 0 else sig.get(-i)
        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        if j <= 2:
            bits[:2] = [core.ONE, -1]; assert bits[2] == a; bits[2] = -2
        cin = None; clear = []; neg = []
        if j <= 2:
            neg = bits[2 : 2 + j]
        else:
            neg = [dig(k) for k in range(p, 6 - j)]
            if j <= 5: cin = dig(p - 1); neg.append(cin)
            elif j == 6: cin = a
            elif j <= 15:
                x, y = dig(-7), dig(-6)
                flip = [dig(k) for k in (-7, -6) if k + j < 6]
                for w in tgt: c.xor(w, core.ONE, a)
                c.flip(neg); c.flip(flip)
                c.xor(a, x, sig[6], core.ONE if sig[6] in flip else None)
                if low: NW.game_add(c, [x] + bits, [y] + tgt, a, {}, len(c.free))
                elif j == 7:
                    src_f = [x] + bits; tgt_f = [y] + tgt; pos7 = len(c.ops)
                    d7 = NW.fwd(c, src_f, tgt_f, a)
                    def undo_div1_j7(src_f=src_f, tgt_f=tgt_f, a=a, d7=d7, y=y, s6=sig[6], s4=sig[4], rm5=tgt[0], rm4=tgt[1]):
                        c.flip(tgt_f)
                        NW._xor_src(c, src_f[0], tgt_f[0]); NW._xor_lit(c, NW._lit(a), tgt_f[0])
                        c1 = _compute_s_carry(c, NW, src_f[0], tgt_f[0], NW._lit(a), d7.get(1))
                        NW._xor_src(c, src_f[1], tgt_f[1]); c.cx(c1, tgt_f[1])
                        c2 = _compute_s_carry(c, NW, src_f[1], tgt_f[1], ("w", c1, 0), d7.get(2))
                        _erase_s_carry(c, NW, src_f[0], tgt_f[0], NW._lit(a), c1)
                        c.xor(rm5, s6, y, a); c.free_([rm5])
                        NW._xor_src(c, src_f[2], tgt_f[2]); c.cx(c2, tgt_f[2])
                        c3 = _compute_s_carry(c, NW, src_f[2], tgt_f[2], ("w", c2, 0), d7.get(3))
                        c.xor(rm4, core.ONE, s6, s4, a); c.free_([rm4])
                        NW.game_add(c, src_f[3:], tgt_f[3:], c3, {k-3:m for k,m in d7.items() if k>3}, len(c.free))
                        c.reclaim([rm4]); c.xor(rm4, core.ONE, s6, s4, a)
                        _erase_s_carry(c, NW, src_f[2], tgt_f[2], ("w", c2, 0), c3)
                        c.ops.append(("HMR", c2, cross)); c.free_([c2])
                        c.reclaim([rm5]); c.xor(rm5, s6, y, a)
                        c.flip(tgt_f)
                    c.install(pos7, undo_div1_j7)
                else:
                    core.plus(c, [x] + bits, [y] + tgt, a)
                c.xor(a, x, sig[6], core.ONE if sig[6] in flip else None)
                c.xor(y, a, sig[6], core.ONE if sig[6] in flip else None)
                c.flip(flip); c.flip(neg)
                for w in tgt: c.xor(w, core.ONE, a)
                return
            else: cin = dig(-6)
        def frame():
            for t in tgt: c.xor(t, core.ONE, a)
        frame()
        neg = [z for z in neg if z != -2]; c.flip(neg)
        start = len(c.ops); blk = len(c.blocks)
        if j == 5:
            pos5 = len(c.ops); d5 = NW.fwd(c, bits, tgt, cin)
            def undo_div1_j5(bits=bits, tgt=tgt, cin=cin, d5=d5, a=a, s4=sig[4], s3=sig[3]):
                c.flip(tgt)
                NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                c1 = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d5.get(1))
                c.xor(tgt[0], core.ONE, a); c.free_([tgt[0]])
                NW._xor_src(c, bits[1], tgt[1]); c.cx(c1, tgt[1])
                c2 = _compute_s_carry(c, NW, bits[1], tgt[1], ("w", c1, 0), d5.get(2))
                c.xor(tgt[1], core.ONE, s4, s3, a); c.free_([tgt[1]])
                NW.game_add(c, bits[2:], tgt[2:], c2, {k-2:m for k,m in d5.items() if k>2}, len(c.free))
                c.reclaim([tgt[1]]); c.xor(tgt[1], core.ONE, s4, s3, a)
                _erase_s_carry(c, NW, bits[1], tgt[1], ("w", c1, 0), c2)
                c.reclaim([tgt[0]]); c.xor(tgt[0], core.ONE, a)
                _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1)
                c.flip(tgt)
            c.install(pos5, undo_div1_j5)
        elif j == 6:
            pos6 = len(c.ops); d6 = NW.fwd(c, bits, tgt, cin)
            def undo_div1_j6(bits=bits, tgt=tgt, cin=cin, d6=d6, a=a, s5=sig[5], s4=sig[4]):
                c.flip(tgt)
                NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                c1 = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d6.get(1))
                c.xor(tgt[0], core.ONE, s5, s4, a); c.free_([tgt[0]])
                NW.game_add(c, bits[1:], tgt[1:], c1, {k-1:m for k,m in d6.items() if k>1}, len(c.free),
                            settle_inner=(cross, cin, s5, s4))
                c.reclaim([tgt[0]]); c.xor(tgt[0], core.ONE, s5, s4, a)
                _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1)
                c.flip(tgt)
            c.install(pos6, undo_div1_j6)
        else:
            core.plus(c, bits, tgt, cin)
        if j <= 2:
            from stream import splice
            def emit(slot, w):
                if slot == -2: c.x(w)
            c.ops[start+1:-1] = splice(c, c.ops[start+1:-1], {-1, -2}, a, emit)
            c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, a, emit)
        c.flip(neg); frame()

    def _step_params(j):
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        def dig(k):
            if k == 13 - j: return core.ONE
            i = k + j - 6
            return v[i] if i >= 0 else sig.get(-i)
        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        neg = [dig(k) for k in range(p, 6 - j)]
        return a, p, dig, bits, neg

    for j in range(1, 14):
        sig[j] = r[15 - j]
        if j == 5:
            r[-1], r[-2] = c.alloc(2)
            c.xor(r[-1], core.ONE, sig[4], sig[3]); c.x(r[-2])
        if j == 6:
            r[-3] = c.alloc()[0]; c.xor(r[-3], core.ONE, sig[5], sig[4])
        if j == 7:
            r[-4], r[-5] = c.alloc(2)
            c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        step(j, [r[k] for k in range(p, 15 - j)])

    bundle_start = len(c.ops); debts_tail = {}
    for j in range(14, 18):
        sig[j] = r[15 - j]
        a, p, dig, bits, neg = _step_params(j)
        tgt = [r[k] for k in range(p, 15 - j)]
        if j <= 15:
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            for w in tgt: c.xor(w, core.ONE, a)
            c.flip(neg); c.flip(flip)
            c.xor(a, x, sig[6], core.ONE if sig[6] in flip else None)
            debts_tail[j] = NW.fwd(c, [x] + bits, [y] + tgt, a)
            c.xor(a, x, sig[6], core.ONE if sig[6] in flip else None)
            c.xor(y, a, sig[6], core.ONE if sig[6] in flip else None)
            c.flip(flip); c.flip(neg)
            for w in tgt: c.xor(w, core.ONE, a)
        else:
            cin = dig(-6)
            for w in tgt: c.xor(w, core.ONE, a)
            c.flip(neg)
            debts_tail[j] = NW.fwd(c, bits, tgt, cin)
            c.flip(neg)
            for w in tgt: c.xor(w, core.ONE, a)
    sig[18] = r[-3]
    b0, b1 = c.hmr(r[-5]), c.hmr(r[-4])
    c.free_([r[-5], r[-4]])

    def restore_bundle():
        c.reclaim([r[-5], r[-4]])
        c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
        for j in range(7, 14): step(j, [r[-5], r[-4]], True)
        # Q35: Only 4 free wires available -> do NOT keep cb for j=14!
        kept = {}
        for j in (14, 15, 16, 17):
            a, p, dig, bits, neg = _step_params(j)
            low = [r[-5], r[-4]]
            for w in low: c.xor(w, core.ONE, a)
            c.flip(neg)
            if j < 16:
                x, y = dig(-7), dig(-6)
                c.cx(x, y); c.cx(sig[6], a)
                cb = c.and_compute(a, y)
                c.cx(sig[6], a); c.cx(x, y); c.cx(x, cb)
            else:
                cb = dig(-6)
            c.cx(cb, bits[0]); c.cx(cb, low[0])
            if j > 14:
                carry = c.and_compute(bits[0], low[0])
                c.cx(cb, carry); c.xor(low[1], bits[1], carry)
            else:
                carry = None
                c.ccx(bits[0], low[0], low[1])
                c.xor(low[1], bits[1], cb)
            c.cx(cb, low[0]); c.cx(cb, bits[0]); c.xor(low[0], bits[0], cb)
            if j == 14:
                # Erase cb14 right now (0 T!) so only 4 wires (cb15, carry15, carry16, carry17) are kept!
                x, y = dig(-7), dig(-6)
                c.cx(x, cb); c.cx(x, y); c.cx(sig[6], a)
                c.and_erase(a, y, cb)
                c.cx(sig[6], a); c.cx(x, y)
                cb = None
            c.flip(neg)
            for w in low: c.xor(w, core.ONE, a)
            kept[j] = (cb, carry)
        c.z(r[-5], b0); c.z(r[-4], b1)
        for j in (17, 16, 15, 14):
            a, p, dig, bits, neg = _step_params(j)
            cb, carry = kept[j]
            tgt = [r[k] for k in range(p, 15 - j)]
            debts = debts_tail[j]
            virtual = int(j < 16)
            for w in tgt: c.xor(w, core.ONE, a)
            c.flip(neg); c.flip(tgt)
            if j == 14:
                # Recompute cb14 (+1.00 T!) now that 4 wires are free!
                x, y = dig(-7), dig(-6)
                c.cx(x, y); c.cx(sig[6], a)
                cb = c.and_compute(a, y)
                c.cx(sig[6], a); c.cx(x, y); c.cx(x, cb)
            if virtual: c.z(cb, debts[1])
            n = virtual + int(carry is not None)
            remaining = {s - n: m for s, m in debts.items() if s > n}
            if carry is not None:
                c.z(carry, debts[n])
                NW.game_add(c, bits[1:], tgt[1:], carry, remaining, len(c.free))
                c.xor(tgt[0], bits[0], cb)
            else:
                NW.game_add(c, bits, tgt, cb, remaining, len(c.free))
            c.flip(tgt)
            if carry is not None:
                c.cx(cb, carry); c.cx(cb, bits[0]); c.cx(cb, tgt[0])
                c.and_erase(bits[0], tgt[0], carry)
                c.cx(cb, tgt[0]); c.cx(cb, bits[0])
            if virtual:
                x, y = dig(-7), dig(-6)
                c.cx(x, cb); c.cx(x, y); c.cx(sig[6], a)
                c.and_erase(a, y, cb)
                c.cx(sig[6], a); c.cx(x, y)
            c.flip(neg)
            for w in tgt: c.xor(w, core.ONE, a)

    c.install(bundle_start, restore_bundle)
    c.tag("DIV1_LOW")
    c.x(sig[1])
    return [sig[i] for i in range(18, 0, -1)]


def saturate_q35(c, F, D, v):
    """Exact Q35 FOLD_K: drop aux_i early after computing e1, re-project aux_i once to erase e1 (+1.00 T, peak 35!)."""
    c.tag("FOLD_K")
    a, b, d, g = F
    start = len(c.ops)
    c.low_debt = c.bit(); c.scale_debt = c.bit()
    c.x(a); i = c.and_compute(a, g); c.x(a)
    c.cx(i, a); c.cx(g, b); c.cx(g, d)
    c.cx(i, D[0]); c.xor(D[1], g, i)
    c.cx(g, i); c.zp(i, 1 << 62); c.cx(g, i)
    mg = c.hmr(g); mi = c.hmr(i)
    c.free_([g, i])
    c.scale_holds = c.free[:3]
    assert g not in c.scale_holds

    def rebuild():
        c.reclaim([g] + c.scale_holds)
        tree, fi = scale.specs(c.variant)[0]
        joint = D + v
        aux_i = scale.project(c, joint + c.scale_holds[:1], fi)
        first = c.and_compute(a, b)
        e = c.and_compute(first, d)
        c.and_erase(a, b, first)
        # Compute e1 = e & aux_i, THEN drop aux_i early (0 T!) so peak stays 35!
        low = c.scale_holds
        e1 = c.and_compute(e, aux_i)
        c.cx(e1, e)
        scale.drop(c, joint + low[:1], fi, aux_i)  # frees aux_i -> live = 34!
        # PRE_NINE (peak = 35!)
        st1 = len(c.ops)
        t = c.alloc()[0]
        scale._and_affine_pair(c, joint + low, *scale.PRE_NINE, t)
        undo1 = c.mirror(c.ops[st1:])
        c.ccx(e, t, g)
        c.ops.extend(undo1); c.free_([t])
        scale.retire(c, joint, low, 2)
        scale.retire(c, joint, low, 1)
        # PRE_EIGHT (live = 32 -> +i +t +u = 35!)
        inputs = joint + low[:1]
        i_r = c.alloc()[0]
        l, w, vv, A_m, B_m = scale.PRE_EIGHT
        st2 = len(c.ops)
        t, u = c.alloc(2)
        scale._and_affine_pair(c, inputs, A_m, B_m, t)
        scale._xor_mask(c, inputs, vv, t)
        scale._and_wire_affine(c, inputs, t, w, u)
        scale._xor_mask(c, inputs, l, u)
        undo2 = c.mirror(c.ops[st2:])
        c.ccx(e1, u, i_r)
        c.ops.extend(undo2); c.free_([t, u])
        c.cx(i_r, g); c.cx(e1, e)
        # Re-project aux_i once (+1.00 T) to erase e1 cleanly!
        aux_i2 = scale.project(c, inputs, fi)
        c.and_erase(e, aux_i2, e1)
        c.ops.append(("HMR", e, c.fold_e_phase)); c.free_([e])
        scale.drop(c, inputs, fi, aux_i2)
        scale.retire(c, joint, low, 0)
        c.z(i_r, mi); c.z(g, mg); c.z(g, c.scale_debt)
        c.cx(i_r, D[0]); c.xor(D[1], g, i_r)
        c.cx(i_r, a); c.cx(g, b); c.cx(g, d)
        c.z(a, c.low_debt)
        c.x(a); c.and_erase(a, g, i_r); c.x(a)

    c.install(start, rebuild)
    return F[:3]


def last_word_q35(c, T, low, m5, m6, m7a, m7b, m8):
    """Erase y before NW.fwd and recompute y after to erase v (peak 35 in fwd AND keeps C=3 in undo!)."""
    s = T[-1]
    D, B, A_w = folded.fold(c, T, 3)
    a, b = T[-7], T[-6]
    for q in (a, b): c.cx(T[-5], q); c.x(q)
    x = c.and_compute(A_w, D); c.cx(s, x)
    y = c.and_compute(A_w, B); c.cx(s, y)
    v = c.and_compute(b, y)
    c.x(s); r = c.and_compute(v, s)
    c.cx(y, b); c.cx(s, v)
    # Q35: Erase y NOW so live drops from 34 -> 33 before NW.fwd (gives 2 free wires fwd AND 3 free wires undo!)
    # Wait: undo() runs AFTER r, v, x are still live, and y was erased before install, so undo ALSO sees y free (C=3)!
    # Note: s is currently inverted (c.x(s) ran before r = v & s), so y = (A&B) ^ ~s = (A&B) ^ s ^ 1!
    c.x(y); c.cx(s, y); c.and_erase(A_w, B, y)
    from stream import splice
    start = len(c.ops); blk = len(c.blocks)
    src = [a, b, v, -1, -2, None, None, None]
    debts = NW.fwd(c, src, low[:5] + [low[-1]], x)
    debts.update({5: m5, 6: m6})
    def undo():
        top = low[-1]
        c.free_([top])
        c.flip(low[:-1])
        folded._game_add_m7(c, src, low, x, debts, len(c.free), m8, m7a, m7b)
        c.flip(low[:-1])
        c.reclaim([top])
    c.install(start, undo)
    def orient(q, t):
        if q == -1: c.x(t)
    c.ops[start+1:-1] = splice(c, c.ops[start+1:-1], {-1, -2}, r, orient)
    c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, r, orient)
    # Recompute y = (A&B) ^ ~s (+1 T fwd, +1 T rev) to undo b and erase v!
    y = c.and_compute(A_w, B); c.cx(s, y); c.x(y)
    c.cx(s, v); c.cx(y, b)
    c.and_erase(v, s, r); c.x(s)
    c.and_erase(b, y, v)
    c.cx(s, y); c.and_erase(A_w, B, y)
    c.cx(s, x); c.and_erase(A_w, D, x)
    for q in (a, b): c.x(q); c.cx(T[-5], q)
    folded.fold(c, T, 3)


def h1_q35(c, P):
    """Exact Q35 FIVE + LIFT + RECOVER."""
    c.tag("FIVE")
    orig_lw = folded.last_word
    folded.last_word = last_word_q35
    try:
        T, L, carry = folded.low_words(c, P)
    finally:
        folded.last_word = orig_lw

    c.tag("LIFT")
    high = c.alloc(2)
    def populate():
        from program import CP
        from formulae import lift_neg
        CP.emit_acc(c, lift_neg, carry + folded.fold(c, T, 3), high, len(c.free))
        folded.fold(c, T, 3)
    init = len(c.ops)
    populate()
    target = T[:-1]
    c.cx(carry[0], carry[1]); c.flip(target)
    src = carry + high + [high[1]] * (len(target) - 4)
    debts = NW.fwd(c, src, target, None)
    c.flip(target); c.cx(carry[0], carry[1])

    def reverse_lift_q35():
        from formulae import lift_neg as p
        c.cx(carry[0], carry[1])
        c.cx(carry[0], target[0])
        c1 = c.alloc()[0]  # live 34
        c.cx(carry[0], target[0]); c.and_compute(carry[0], target[0], c1); c.cx(carry[0], target[0])
        c.cx(carry[1], target[1]); c.cx(c1, target[1])
        if 1 in debts: c.z(c1, debts[1])
        c2 = c.alloc()[0]  # live 35
        c.cx(carry[1], target[1]); c.cx(c1, carry[1])
        c.and_compute(carry[1], target[1], c2)
        c.cx(c1, carry[1]); c.cx(carry[1], target[1]); c.cx(c1, c2)
        # Q35: Erase c1 via HMR + CZ (0 T!) BEFORE allocating c3 -> live drops to 34!
        m_c1 = c.hmr(c1); c.free_([c1])
        c.cx(carry[0], target[0]); c.cz(carry[0], target[0], m_c1); c.cx(carry[0], target[0])
        c.cx(high[0], target[2]); c.cx(c2, target[2])
        if 2 in debts: c.z(c2, debts[2])
        c3 = c.alloc()[0]  # live 35!
        c.cx(high[0], target[2]); c.cx(c2, high[0])
        c.and_compute(high[0], target[2], c3)
        c.cx(c2, high[0]); c.cx(high[0], target[2]); c.cx(c2, c3)
        if 3 in debts: c.z(c3, debts[3])
        # Erase c2 via HMR + pay2 (+0.50 T, 0 extra wires!)
        # c2 = c1 ^ (carry[1]^c1)(carry[1]^target[1]) = c1 ^ carry[1]*(carry[1]^target[1]) ^ c1*(carry[1]^target[1])
        #    = (carry[1] & (carry[1]^target[1])) ^ (c1 & ~(carry[1]^target[1]))!
        m_c2 = c.hmr(c2); c.free_([c2])
        # Pay (-1)^(m_c2 * c2) with c1 = carry[0] & (carry[0]^target[0]):
        c.cx(carry[1], target[1])
        c.cz(carry[1], target[1], m_c2)
        c.x(target[1])
        c.cx(carry[0], target[0])
        c.ccz(carry[0], target[0], target[1], m_c2)
        c.cx(carry[0], target[0])
        c.x(target[1])
        c.cx(carry[1], target[1])
        c.cx(carry[0], carry[1])

        m_h0 = c.hmr(high[0]); c.free_([high[0]])  # live 33 (2 free wires for _roll6_two_clean!)
        sub_debts = {k - 3: m for k, m in debts.items() if k > 3}
        _roll6_two_clean(c, [high[1]] * 8, target[3:], c3, sub_debts)

        g3 = c.hmr(c3); c.free_([c3])
        c.reclaim([high[0]])  # live 33 (2 free wires!)
        w_c1, w_c2 = c.alloc(2)  # live 35!
        c.cx(carry[0], carry[1])
        c.cx(carry[0], target[0]); c.cand_compute(carry[0], target[0], w_c1, g3); c.cx(carry[0], target[0])
        c.cx(carry[1], target[1]); c.cx(w_c1, carry[1])
        c.cand_compute(carry[1], target[1], w_c2, g3)
        c.cx(w_c1, carry[1]); c.cx(carry[1], target[1]); c.cx(w_c1, w_c2, g3)
        # Q35: Erase w_c1 now (0 T!) so we can reuse that wire as w_b!
        c.cx(carry[0], target[0]); c.cand_erase(carry[0], target[0], w_c1, g3); c.cx(carry[0], target[0])
        c.cx(carry[0], carry[1])
        w_b = w_c1  # reuse the clean wire! (peak stays 35!)
        xs2 = carry + folded.fold(c, T, 3)
        c.xor(high[1], xs2[0], xs2[1], xs2[4])
        xs2.append(high[1])
        def term2(j, fn):
            g = p["gates"][j]
            logic.evaluate(c, xs2, g["left"], g["right"], fn)
        term2(1, lambda x, y: c.cand_compute(x, y, w_b, g3))
        xs2.append(w_b)
        term2(2, lambda x, y: c.cand_compute(x, y, high[0], g3))
        c.cx(xs2[0], high[0], g3); c.cx(xs2[1], high[0], g3); c.cx(xs2[4], high[0], g3)
        c.z(high[0], m_h0); c.z(w_c2, g3)
        c.cx(high[0], target[2]); c.cx(w_c2, high[0])
        c.cz(high[0], target[2], g3)
        c.cx(w_c2, high[0]); c.cx(high[0], target[2])
        c.cx(xs2[4], high[0], g3); c.cx(xs2[1], high[0], g3); c.cx(xs2[0], high[0], g3)
        term2(2, lambda x, y: c.cand_erase(x, y, high[0], g3))
        term2(1, lambda x, y: c.cand_erase(x, y, w_b, g3))
        c.bit_store0(m_h0, g3)
        for i in (0, 1, 4): c.z(xs2[i], m_h0)
        term2(1, lambda x, y: c.cand_compute(x, y, w_b, m_h0))
        term2(2, lambda x, y: c.cz(x, y, m_h0))
        term2(1, lambda x, y: c.cand_erase(x, y, w_b, m_h0))
        term2(0, lambda x, y: c.and_erase(x, y, high[1], free=False))
        folded.fold(c, T, 3)
        # Erase w_c2 under g3 via HMR + conditional pay2 (+0.25 T!!)!
        c.push_cond(g3)
        m_wc2 = c.hmr(w_c2)
        c.cx(carry[0], carry[1])
        c.cx(carry[1], target[1])
        c.cz(carry[1], target[1], m_wc2)
        c.x(target[1])
        c.cx(carry[0], target[0])
        c.ccz(carry[0], target[0], target[1], m_wc2)
        c.cx(carry[0], target[0])
        c.x(target[1])
        c.cx(carry[1], target[1])
        c.cx(carry[0], carry[1])
        c.pop_cond()
        c.free_([w_b, w_c2])

    c.install(init, reverse_lift_q35)
    start = len(c.ops)
    p_m, q_m = c.hmr(high[0]), c.hmr(high[1])
    def undo():
        c.z(high[0], p_m); c.z(high[1], q_m)
    c.install(start, undo)
    c.free_(high)
    slot = carry[0]
    c.cx(T[0], slot)
    c.tag("RECOVER")
    def repair():
        z = folded.fold(c, T, 5)
        c.cx(slot, T[0])
        rebuild_q35(c, z + [L[6], T[0]], carry[1], high)
        c.cx(slot, T[0])
        folded.fold(c, T, 5)
    c.erase_later(carry[1], repair)
    return [slot] + L + T


if __name__ == "__main__":
    print("Building key13 Stages 1-9 (Q=36)...")
    c36, res36 = build_stages1to9_q36()
    print("Building prototype Stages 1-9 (Q=35)...")
    c35, res35 = build_stages1to9_q35()

    print(f"\nQ36 peak={c36.peak}, Q35 peak={c35.peak}")
    assert c35.peak <= 35, f"Exceeded Q35: peak={c35.peak}"

    # Compare stage-by-stage exact expected Toffolis!
    sum36 = c36.summary()
    sum35 = c35.summary()
    print(f"\n{'Stage':<12} {'Pk36':>4} {'Pk35':>4} | {'Fwd36':>7} {'Rev36':>7} {'Tot36':>7} | {'Fwd35':>7} {'Rev35':>7} {'Tot35':>7} | {'Delta':>7}")
    print("-" * 86)
    tot36_all = 0.0
    tot35_all = 0.0
    stage_rows = []
    for s36, s35 in zip(sum36, sum35):
        nm, _, pk36, f36, r36 = s36
        _, _, pk35, f35, r35 = s35
        t36 = f36 + r36
        t35 = f35 + r35
        tot36_all += t36; tot35_all += t35
        print(f"{nm:<12} {pk36:>4} {pk35:>4} | {f36:>7.2f} {r36:>7.2f} {t36:>7.2f} | {f35:>7.2f} {r35:>7.2f} {t35:>7.2f} | {t35-t36:>+7.3f}")
        stage_rows.append({"stage": nm, "pk36": pk36, "pk35": pk35, "t36": t36, "t35": t35, "delta": t35 - t36})
    print("-" * 86)
    print(f"{'TOTAL 1-9':<12} {c36.peak:>4} {c35.peak:>4} | {'':>15} {tot36_all:>7.2f} | {'':>15} {tot35_all:>7.2f} | {tot35_all - tot36_all:>+7.3f}")

    # Verify bit-for-bit forward equivalence AND exact roundtrip (x restored, scratch==0, sign==0) on Sim!
    xs = np.r_[np.arange(1, 513, dtype=np.int64),
               np.array([4**j + d for j in range(1, 11) for d in (-1, 0, 1) if 1 <= 4**j + d <= 3133452], dtype=np.int64),
               np.array([521286, 183, 732, 3171, 3133452], dtype=np.int64),
               np.random.default_rng(2026).integers(1, 3133453, 3500, dtype=np.int64)]
    print(f"\nSimulating {len(xs)} inputs (including edge cases 1..512, 4^k+-1, 521286) through fwd + rev...")
    s36 = K.Sim(len(xs), 36, seed=101); s36.set_word(range(22), xs); s36.run(c36.ops)
    s35 = K.Sim(len(xs), 35, seed=202); s35.set_word(range(22), xs); s35.run(c35.ops)

    F36, v36, U36 = res36
    F35, v35, U35 = res35
    match_F = np.array_equal(s36.get_word(F36), s35.get_word(F35))
    match_v = np.array_equal(s36.get_word(v36), s35.get_word(v35))
    match_U = np.array_equal(s36.get_word(U36, signed=True), s35.get_word(U35, signed=True))
    print(f"Forward outputs match Q36 exactly: F={match_F}, v={match_v}, U={match_U}")
    assert match_F and match_v and match_U

    # Now run FULL reverse of Q35 across 3 independent random measurement seeds!
    undo35 = c35.rev(c35.ops)
    undo36 = c36.rev(c36.ops)
    for seed in (1, 42, 999):
        sr = K.Sim(len(xs), 35, seed=seed)
        sr.set_word(range(22), xs)
        start_q = sr.q.copy()
        sr.run(c35.ops)
        sr.bits[c35.low_debt] = np.zeros(len(xs), dtype=bool)
        sr.bits[c35.scale_debt] = np.zeros(len(xs), dtype=bool)
        sr.run(undo35)
        x_err = int(np.sum(sr.q[:22] != start_q[:22]))
        scr_err = int(np.sum(sr.q[22:]))
        s36r = K.Sim(len(xs), 36, seed=seed)
        s36r.set_word(range(22), xs)
        s36r.run(c36.ops)
        s36r.bits[c36.low_debt] = np.zeros(len(xs), dtype=bool)
        s36r.bits[c36.scale_debt] = np.zeros(len(xs), dtype=bool)
        s36r.run(undo36)
        sgn_diff = int(np.sum(sr.sign != s36r.sign))
        ang_diff = int(np.sum(sr.ang != s36r.ang))
        print(f"  Roundtrip seed={seed:3d}: x_err={x_err}, scratch_err={scr_err}, sign_diff_vs_key13={sgn_diff}, ang_diff_vs_key13={ang_diff}")
        assert x_err == 0 and scr_err == 0 and sgn_diff == 0 and ang_diff == 0

    (OUT / "proto_stages1to9_q35.json").write_text(json.dumps({
        "peak_q36": c36.peak, "peak_q35": c35.peak,
        "total_t_q36": tot36_all, "total_t_q35": tot35_all,
        "delta_t_1to9": tot35_all - tot36_all,
        "stages": stage_rows,
        "verified_inputs": len(xs),
        "verified_seeds": [1, 42, 999],
    }, indent=2) + "\n")
    print("ALL STAGES 1-9 AT Q=35 PASSED 100% BIT-EXACT AND PHASE-EXACT VERIFICATION!")
