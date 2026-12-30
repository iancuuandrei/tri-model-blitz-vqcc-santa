# SPDX-License-Identifier: Apache-2.0
# Adapted from new_m6/verify_norm_q34_35.py for the two calibrated small triples.
# Direct T includes the high phase digit. The decoder uses bits 4 and 7.
from core import Tape, norm_root as NR

def norm_fwd_q35(c: Tape, X: list[int], small) -> list[int]:
    """35-wire normalization with the m=6 phase and small cases."""
    P = [None] + c.alloc(10)
    top = X[2:22]
    for w in top:
        c.x(w)
    c.cx(X[21], P[1]); c.cx(X[20], P[1]); c.x(P[1])

    Lodd = c.alloc(1)[0]
    c.x(Lodd); c.cx(X[21], Lodd); c.cx(Lodd, X[21])

    t2 = None
    for j in range(2, 11):
        a, b = X[23 - 2 * j], X[22 - 2 * j]
        q = c.and_compute(P[j - 1], a)
        c.and_compute(q, b, P[j])
        if j == 10:
            c.x(X[0])
            t2 = c.and_compute(P[10], X[0])
            c.x(X[0])
            c.cx(P[8], q); c.cx(P[9], q); c.cx(P[10], q); c.cx(t2, q)
            c.zp(q, 1 << 61)
            c.cx(t2, q); c.cx(P[10], q); c.cx(P[9], q); c.cx(P[8], q)
        c.cx(P[j - 1], Lodd); c.cx(q, Lodd)
        c.cx(P[j - 1], a); c.cx(q, a)
        c.cx(P[j], q); c.cx(P[j], P[j - 1])
        c.x(Lodd); c.and_erase(P[j - 1], Lodd, q); c.x(Lodd)
        c.cx(P[j], P[j - 1])

    c.cx(P[10], P[9])
    for w in top:
        c.x(w)

    s = c.alloc(1)[0]
    def sel(terms):
        for t in terms:
            if t == 0:
                c.x(s)
            else:
                c.cx(P[t], s)
    for _, a, b, terms in NR.NET11:
        sel(terms); c.cswap(s, X[2 * a], X[2 * b]); sel(terms)
    for _, a, b, terms in NR.NET10:
        sel(terms); c.cswap(s, X[2 * a + 1], X[2 * b + 1]); sel(terms)

    c.cx(Lodd, X[21]); c.cx(X[21], Lodd)
    c.free_([s, Lodd])

    c.x(X[17])
    t1 = c.and_compute(P[10], X[17])
    c.x(X[17])
    c.z(P[10]); c.z(t1)
    n1, n2, n3 = small
    d1, d2, d3 = n1 ^ (1 << 16), n2 ^ (2 << 16), n3 ^ (3 << 16)
    for bit in range(22):
        if (d3 >> bit) & 1:
            c.cx(P[10], X[bit])
        if ((d1 ^ d3) >> bit) & 1:
            c.cx(t1, X[bit])
        if ((d2 ^ d3) >> bit) & 1:
            c.cx(t2, X[bit])
    high=X[1 if small[2]%2==0 else 0]
    c.cx(high,X[4]);c.and_erase(P[10],X[4],t2);c.cx(high,X[4])
    c.and_erase(P[10],X[7],t1)
    c.and_erase(P[8],high,P[10])

    for j in range(2, 10):
        c.cx(P[j], P[1])
    c.cx(P[4], P[2]); c.cx(P[6], P[2]); c.cx(P[8], P[2]); c.cx(P[8], P[4])
    f0, f1, f2, f3 = P[1], P[2], P[4], P[8]
    c.and_erase(f3, f0, P[9])
    c.cx(f3, P[6])
    c.cx(f3, P[7]); c.and_erase(P[6], f0, P[7])
    c.cx(f3, P[3]); c.cx(f2, P[3]); c.cx(P[6], f1); c.and_erase(f1, f0, P[3]); c.cx(P[6], f1)
    c.cx(f3, P[5]); c.cx(P[6], P[5]); c.cx(P[6], f2); c.and_erase(f2, f0, P[5]); c.cx(P[6], f2)
    c.and_erase(f2, f1, P[6])
    return [f0, f1, f2, f3]


def norm_rev_q35(c: Tape, X: list[int], F: list[int], small, use_u5=False):
    """Exact Q=35 compressed NORM reverse!
    Saves 1 qubit vs fusion36 (peak 35 instead of 36) by:
      1. Running lane 0 with ONLY 4 aux (a6,a7,a8,hm) -> peak 33.
      2. Erasing U[4]=f0f1 (0 T) before allocating b2,b7,b8 -> peak 35.
      3. Running lane 1 i=16..10 (never reads U[4]!), then erasing U[5]=f0f2 (0 T)
         and recomputing U[4]=f0f1 (+1 T) for i=9..0 -> peak 35.
      4. Before transform: erasing U[6]=f1f2 (0 T) and computing S=(f0^f1)&f2 (+1 T) -> 6 U wires!
         Notice Q4=f2^f3, Q5=f2^f0f1^S, Q8=f3, Q9^P1=f0^f1^S ALL lie in span(f0,f1,f2,f3,f0f1,S)!!
         Erase p9 (frees 1 wire -> 34!), then recompute U[6]=f1f2 (+1 T) and finish linear map -> Q2,Q4,Q5,Q6,Q7,Q8!
    Total extra cost vs fusion36's 42.75 T: ONLY +3.0 T (45.75 T)!!
    """
    f0, f1, f2, f3 = F
    n1, n2, n3 = small
    high=X[1 if small[2]%2==0 else 0]
    p10=c.and_compute(f3,high)
    c.cx(high,X[4]);t2_u=c.and_compute(p10,X[4]);c.cx(high,X[4])
    t1_u=c.and_compute(p10,X[7])
    u1, u2, u3 = n1 ^ (1 << 18), n2 ^ (2 << 18), n3 ^ (3 << 18)
    for bit in range(22):
        if (u3 >> bit) & 1:
            c.cx(p10, X[bit])
        if ((u1 ^ u3) >> bit) & 1:
            c.cx(t1_u, X[bit])
        if ((u2 ^ u3) >> bit) & 1:
            c.cx(t2_u, X[bit])
    c.x(X[19]); c.and_erase(p10, X[19], t1_u); c.x(X[19])
    c.x(X[18]); c.and_erase(p10, X[18], t2_u); c.x(X[18])
    c.cx(p10, f0)
    c.x(X[20]); c.x(X[21]); c.and_erase(X[20], X[21], p10); c.x(X[21]); c.x(X[20])

    if use_u5:
        from short_u5 import u5_reverse
        return u5_reverse(c,X,F)
    u4 = c.and_compute(f0, f1)
    u5 = c.and_compute(f0, f2)
    u6 = c.and_compute(f1, f2)
    U = [f0, f1, f2, f3, u4, u5, u6]

    routes = (
        (
            [0, 7, [0], []], [2, 5, [0], []], [4, 3, [0], []], [6, 1, [0], ['a8']],
            [8, 9, [0, 5], ['a2', 'a6']], [0, 4, [2], ['a7']], [0, 8, [0, 1, 2, 3, 4, 5], []],
            [0, 10, [0, 1, 4, 5], ['a6']], [2, 6, [0, 1, 2], []], [2, 8, [1], []],
            [2, 10, [2, 3, 4, 6], ['a8']], [4, 6, [1], []], [1, 3, [0, 1], ['hm']],
            [5, 7, [0, 1], []], [1, 5, [0, 1, 2], []], [1, 9, [1, 2, 3, 6], []], [3, 7, [0, 2], []],
        ),
        (
            [7, 3, [2, 4], ['b8']], [9, 1, [1, 2, 3, 6], []], [9, 5, [0, 1, 2, 4], []],
            [5, 3, [0, 1], ['b7', 'b8', 'hm']], [9, 7, [1], []], [4, 0, [1, 2], []],
            [6, 2, [2], ['hm']], [4, 2, [1], ['b6']], [8, 0, [1, 2, 3, 6], []],
            [8, 6, [0, 1], []], [10, 0, [0, 1, 5, 6], ['b2', 'b8']], [10, 2, [0, 2, 3], ['b8', 'hm']],
            [2, 1, [0, 5], []], [4, 5, [0, 6], ['hm']], [6, 9, [0], []], [8, 7, [0], []],
            [10, 3, [0], ['b7', 'b8', 'hm']],
        ),
    )

    aux = {k: c.alloc()[0] for k in ('a6', 'a7', 'a8', 'hm')}  # 22 + 7 + 4 = 33!
    def switch(lane, a, b, q_w, records):
        y = X[2 * a + lane]
        for k in records:
            c.cx(y, aux[k])
        c.cswap(q_w, y, X[2 * b + lane])
        for k in records:
            c.cx(y, aux[k])

    for i in range(16, -1, -1):
        if i == 4:
            continue
        a, b, indices, records = routes[0][i]
        qw = U[indices[0]]
        for j in indices[1:]: c.cx(U[j], qw)
        switch(0, a, b, qw, records)
        for j in indices[1:]: c.cx(U[j], qw)

    c.and_erase(f0, f1, u4)
    U[4] = None
    for k in ('b2', 'b7', 'b8'):
        aux[k] = c.alloc()[0]

    for i in range(16, 9, -1):
        a, b, indices, records = routes[1][i]
        assert 4 not in indices
        qw = U[indices[0]]
        for j in indices[1:]: c.cx(U[j], qw)
        switch(1, a, b, qw, records)
        for j in indices[1:]: c.cx(U[j], qw)

    c.and_erase(f0, f2, u5)
    U[5] = None
    u4 = c.and_compute(f0, f1)
    U[4] = u4

    for i in range(9, -1, -1):
        if i in (5, 6, 7):
            continue
        a, b, indices, records = routes[1][i]
        assert 5 not in indices
        qw = U[indices[0]]
        for j in indices[1:]: c.cx(U[j], qw)
        switch(1, a, b, qw, records)
        for j in indices[1:]: c.cx(U[j], qw)
    c.cx(X[7], aux['b8'])

    c.and_erase(f1, f2, u6)
    c.cx(f1, f0)
    S = c.and_compute(f0, f2)  # S = (f0 ^ f1) & f2 = f0f2 ^ f1f2!
    c.cx(f1, f0)

    c.cx(f1, f0); c.cx(S, f0); c.xor(f0, "1", X[20], X[21])  # wire f0 is now Q9!
    c.cx(f2, u4)                                              # wire u4 is now Q7 = f2^f0f1!
    c.cx(u4, S)                                               # wire S  is now Q5 = f2^f0f1^S!
    c.cx(f3, f2)                                              # wire f2 is now Q4 = f2^f3!
    q = {'4': f2, '5': S, '7': u4, '8': f3, '9': f0}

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
                a_, b_ = term.split('*')
                c.cz(loc(a_), loc(b_), m)
            else:
                c.z(loc(term), m)
        c.free_([wire])

    erase('p9')
    c.cx(q['8'], q['4'])  # q['4'] temporarily = f2
    u6 = c.and_compute(f1, q['4'])
    c.cx(q['4'], f1)      # f1 = f1 ^ f2
    c.cx(q['8'], q['4'])  # q['4'] restored to Q4 = f2 ^ f3
    c.cx(q['8'], u6)      # u6 = f3 ^ f1f2 = Q6!
    c.cx(u6, f1)          # f1 = f1 ^ f2 ^ f3 ^ f1f2 = Q2!
    q['2'] = f1
    q['6'] = u6

    m_a8 = c.hmr(aux['a8'])
    def loc_no1(k):
        if k[0] == 'x': return X[int(k[1:])]
        return q[k] if k.isdecimal() else aux[k]
    for term in repairs['a8'].split():
        a_, b_ = term.split('*')
        if a_ == '1':
            wb = loc_no1(b_)
            c.z(wb, m_a8); c.cz(X[20], wb, m_a8); c.cz(X[21], wb, m_a8)
        else:
            c.cz(loc_no1(a_), loc_no1(b_), m_a8)
    c.free_([aux['a8']])  # now 34 live wires!

    q['1'] = c.alloc()[0]  # 35 live wires!
    c.xor(q['1'], "1", X[20], X[21])
    c.xor(q['1'], "1", X[20], X[21])
    c.free_([q['1']])  # 34 live wires!

    aux['b6'] = c.alloc()[0]  # 35 live wires!
    for i, terms in ((7, '2468'), (6, '48'), (5, '26')):
        a_, b_, _, records = routes[1][i]
        ctrl = q[terms[0]]
        for j in terms[1:]: c.cx(q[j], ctrl)
        switch(1, a_, b_, ctrl, records)
        for j in terms[1:]: c.cx(q[j], ctrl)
    m_b8 = c.hmr(aux['b8'])
    for term in repairs['b8'].split():
        if '*' in term:
            a_, b_ = term.split('*')
            if a_ == '1':
                wb = loc_no1(b_)
                c.z(wb, m_b8); c.cz(X[20], wb, m_b8); c.cz(X[21], wb, m_b8)
            else:
                c.cz(loc_no1(a_), loc_no1(b_), m_b8)
        else:
            c.z(loc_no1(term), m_b8)
    c.free_([aux['b8']])  # 34 live wires!

    q['1'] = c.alloc()[0]  # 35 live wires!
    c.xor(q['1'], "1", X[20], X[21])
    erase('p8')
    aux['a2'] = c.alloc()[0]
    c.cx(q['2'], q['1'])
    switch(0, 8, 9, q['1'], ('a2', 'a6'))
    c.cx(q['2'], q['1'])
    c.cx(X[16], aux['a2']); c.cx(X[18], aux['a2']); c.cx(X[16], aux['a6'])
    for name in ('a7', 'b7', 'hm', 'p7', 'a6', 'b6'):
        erase(name)

    a, b = aux['a2'], aux['b2']
    c.cx(q['2'], a); c.cx(q['2'], b)
    z = q['6']
    m6 = c.hmr(z)
    c.cand_compute(a, b, z, m6)
    c.cx(z, q['5'])
    c.x(X[10]); c.x(X[11]); c.ccz(q['5'], X[10], X[11], m6); c.x(X[10]); c.x(X[11])
    c.cx(z, q['5'])
    m5 = c.hmr(q['5'])
    c.cz(a, b, m5)
    c.x(X[12]); c.x(X[13]); c.ccz(q['4'], X[12], X[13], m5); c.x(X[12]); c.x(X[13])
    m4 = c.hmr(q['4'])
    c.x(X[14]); c.x(X[15])
    c.push_cond(m6); c.ccz(z, X[14], X[15], m4); c.pop_cond()
    c.bit_store0(m4, m6)
    c.push_cond(m4); c.ccx(a, b, z); c.ccz(z, X[14], X[15]); c.pop_cond()
    c.x(X[14]); c.x(X[15])
    prior = [m6, m4]
    tag = c.hmr(z)
    for m in prior:
        c.push_cond(m); c.cz(a, b, tag); c.pop_cond()
    c.free_([z, q['4'], q['5']])
    c.cx(q['2'], a); c.cx(q['2'], b)
    h = c.hmr(a)
    for xw in (X[16], X[18]):
        c.z(xw, h); c.cz(q['1'], xw, h)
    c.cz(q['2'], X[16], h)
    h = c.hmr(b)
    c.cz(q['1'], X[1], h); c.cz(q['2'], X[1], h); c.cz(q['2'], X[17], h)
    c.free_([a, b])
    h = c.hmr(q['2'])
    c.x(X[18]); c.x(X[19]); c.ccz(q['1'], X[18], X[19], h); c.x(X[18]); c.x(X[19])
    c.xor(q['1'], "1", X[20], X[21])
    c.free_([q['1'], q['2']])


