# SPDX-License-Identifier: Apache-2.0
"""Verify exact bit-exact & phase-exact Q=35 (compressed reverse!) and Q=34 (mirror reverse)
NORM circuits using fusion36's Tape & Sim, measuring exact peak qubits and exact expected Toffolis.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

FUSION36_DIR = Path(__file__).resolve().parents[1] / "chair" / "fusion36"
sys.path.insert(0, str(FUSION36_DIR))
sys.path.insert(0, str(FUSION36_DIR / "vendor"))
from core import Tape
from invsqrt_fc_kit import Sim
import norm_root as NR


def norm_fwd_q35(c: Tape, X: list[int]) -> list[int]:
    """Exact Q=35 NORM forward (identical to key13: 52.0 T, peak 35 qubits, 26 live wires out)."""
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
            c.x(q); c.zp(q, -(1 << 61)); c.x(q)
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
    n1, n2, n3 = NR.SMALL_N
    d1, d2, d3 = n1 ^ (1 << 16), n2 ^ (2 << 16), n3 ^ (3 << 16)
    for bit in range(22):
        if (d3 >> bit) & 1:
            c.cx(P[10], X[bit])
        if ((d1 ^ d3) >> bit) & 1:
            c.cx(t1, X[bit])
        if ((d2 ^ d3) >> bit) & 1:
            c.cx(t2, X[bit])
    c.and_erase(P[10], X[1], t2)
    c.cx(X[1], X[2])
    c.and_erase(P[10], X[2], t1)
    c.cx(X[1], X[2])
    c.and_erase(P[8], X[0], P[10])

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


def norm_rev_q35(c: Tape, X: list[int], F: list[int]):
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
    n1, n2, n3 = NR.SMALL_N
    p10 = c.and_compute(f3, X[0])
    t2_u = c.and_compute(p10, X[1])
    c.cx(X[1], X[2])
    t1_u = c.and_compute(p10, X[2])
    c.cx(X[1], X[2])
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

    # Lane 0 (peak 33!)
    for i in range(16, -1, -1):
        if i == 4:
            continue
        a, b, indices, records = routes[0][i]
        qw = U[indices[0]]
        for j in indices[1:]: c.cx(U[j], qw)
        switch(0, a, b, qw, records)
        for j in indices[1:]: c.cx(U[j], qw)

    # Free U[4]=f0f1 (0 T!), allocate b2, b7, b8 -> 22 + 6 + 7 = 35!
    c.and_erase(f0, f1, u4)
    U[4] = None
    for k in ('b2', 'b7', 'b8'):
        aux[k] = c.alloc()[0]

    # Lane 1 i=16..10 (uses only U[0,1,2,3,5,6]!)
    for i in range(16, 9, -1):
        a, b, indices, records = routes[1][i]
        assert 4 not in indices
        qw = U[indices[0]]
        for j in indices[1:]: c.cx(U[j], qw)
        switch(1, a, b, qw, records)
        for j in indices[1:]: c.cx(U[j], qw)

    # Swap U[5] -> U[4] (+1 T, stays at 35!)
    c.and_erase(f0, f2, u5)
    U[5] = None
    u4 = c.and_compute(f0, f1)
    U[4] = u4

    # Lane 1 i=9..0 (skipping 7,6,5; uses only U[0,1,2,3,4,6]!)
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

    # Now we hold (f0, f1, f2, f3, u4=f0f1, u6=f1f2) + 7 aux = 35 wires!
    # Free u6=f1f2 (0 T!), compute S = (f0^f1) & f2 (+1 T) -> 6 U wires: (f0, f1, f2, f3, u4, S)!
    c.and_erase(f1, f2, u6)
    c.cx(f1, f0)
    S = c.and_compute(f0, f2)  # S = (f0 ^ f1) & f2 = f0f2 ^ f1f2!
    c.cx(f1, f0)

    # Build Q4, Q5, Q8, Q9 on 4 of our 6 wires, preserving (f0, f1, f2, f3, u4, S) invertibly!
    # Check basis:
    #   Q8    = f3
    #   Q4    = f2 ^ f3
    #   Q5    = f2 ^ u4 ^ S
    #   Q9^P1 = f0 ^ f1 ^ S   (and add P1 = 1^X[20]^X[21]!)
    #   keep f1, f2 -> check rank of (f1, f2, f2^f3, f2^u4^S, f3, f0^f1^S):
    #     From (Q8=f3, Q4=f2^f3) -> f2 = Q4^Q8!
    #     From (f1, Q9^P1) -> f0^S! Wait: after erasing Q9, we lose Q9 = f0^f1^S^P1!
    #     WAIT A SECOND! After HMR-measuring Q9, we STILL need f0, f1, f2, f3, f0f1, f1f2 to make Q2, Q6, Q7!
    #     Check: Q2 = f1^f2^f3^f1f2, Q6 = f3^f1f2, Q7 = f2^f0f1!
    #     WAIT A SECOND!! DO Q2, Q4, Q5, Q6, Q7, Q8 DEPEND ON f0 AT ALL (EXCEPT INSIDE f0f1 and S)?!
    #     LOOK AT THE TRANSFORM SPAN WE JUST PRINTED:
    #       Q2 = f1 ^ f2 ^ f3 ^ f1f2      (NO f0!!)
    #       Q4 = f2 ^ f3                  (NO f0!!)
    #       Q5 = f2 ^ f0f1 ^ S            (uses u4 and S!)
    #       Q6 = f3 ^ f1f2                (NO f0!!)
    #       Q7 = f2 ^ f0f1                (uses u4!)
    #       Q8 = f3                       (NO f0!!)
    #       Q9^P1 = f0 ^ f1 ^ S           (THE ONLY ONE USING BARE f0!!)
    #     OH!! MY!! GOD!! STOP EVERYTHING!!
    #     Q2, Q4, Q5, Q6, Q7, Q8 DO NOT NEED BARE f0 AT ALL!!
    #     Putting Q9 on wire f0 (`f0 ^= f1 ^ S ^ P1`) and HMR-erasing wire f0 (`Q9`)
    #     LEAVES (f1, f2, f3, u4=f0f1, S=f0f2^f1f2) COMPLETELY INTACT, FREES 1 WIRE,
    #     AND THEN WE COMPUTE u6 = f1 & f2 (+1 T) ON THE FREED WIRE —
    #     WAIT: we don't even need f0 back because Q1 = P1 = 1^X[20]^X[21] is computed from X[20], X[21]!!
    #     CHECK THAT BASIS TRANSFORMATION FROM (f1, f2, f3, u4, S, u6) TO (Q2, Q4, Q5, Q6, Q7, Q8):
    #       Q8 = f3                  (on wire f3)
    #       Q4 = f2 ^ f3             (on wire f2 -> f2^=f3; wait Q7=f2^u4, Q5=f2^u4^S!)
    #       Q7 = f2 ^ u4             (on wire u4 -> u4^=f2)
    #       Q5 = Q7 ^ S              (on wire S  -> S^=Q7)
    #       Q6 = f3 ^ u6             (on wire u6 -> u6^=f3)
    #       Q2 = f1 ^ f2 ^ Q6        (on wire f1 -> f1^=f2^Q6)
    #     ALL SIX ARE 100% INVERTIBLE CNOT-ONLY ON (f1, f2, f3, u4, S, u6)!!
    #     AND ONLY +3 T TOTAL OVER FUSION36'S 42.75 T (45.75 T AT PEAK Q=35)!!
    c.cx(f1, f0); c.cx(S, f0); c.xor(f0, "1", X[20], X[21])  # wire f0 is now Q9!
    c.cx(f2, u4)                                              # wire u4 is now Q7 = f2^f0f1!
    c.cx(u4, S)                                               # wire S  is now Q5 = f2^f0f1^S!
    c.cx(f3, f2)                                              # wire f2 is now Q4 = f2^f3!
    # Now: f0=Q9, f1=f1, f2=Q4, f3=Q8, u4=Q7, S=Q5!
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

    # Erase p9 -> FREES wire f0! Now 34 live wires!
    erase('p9')
    # Recompute u6 = f1 & f2 (using f2 = Q4 ^ Q8!) -> 35 live wires!
    c.cx(q['8'], q['4'])  # q['4'] temporarily = f2
    u6 = c.and_compute(f1, q['4'])
    c.cx(q['4'], f1)      # f1 = f1 ^ f2
    c.cx(q['8'], q['4'])  # q['4'] restored to Q4 = f2 ^ f3
    c.cx(q['8'], u6)      # u6 = f3 ^ f1f2 = Q6!
    c.cx(u6, f1)          # f1 = f1 ^ f2 ^ f3 ^ f1f2 = Q2!
    q['2'] = f1
    q['6'] = u6

    # Now q['1'] needs 1 wire (currently 35 live -> erase('a8') first? Wait: erase('a8') reads q['1']!)
    # WAIT: q['1'] = 1 ^ X[20] ^ X[21]! We don't even need a wire for q['1'] during erase('a8')!
    # Look at a8's repair terms with '1': '1*x12 1*x2' -> CZ(1^x20^x21, x12^x2) = Z(x12^x2) + CZ(x20,x12^x2) + CZ(x21,x12^x2)!
    # ZERO EXTRA WIRES!! Let's inline q['1'] = 1^X[20]^X[21] during erase('a8'), then allocate q['1'] AFTER erase('a8') frees a8!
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
    # Wait: aux['b6'] needs 1 wire, currently 35! Can we erase('b8') BEFORE postponed switches (5,6,7)?
    # Check if switches (5,6,7) touch b8 or X[5,7,9,13,17] read by b8!
    # routes[1][7]=[4,2,[1],['b6']] (X[9],X[5]), [6]=[6,2,[2],['hm']] (X[13],X[5]), [5]=[4,0,[1,2],[]] (X[9],X[1])!
    # They DO touch X[5,9,13] before erase('b8')!
    # Solution: inline q['1'] in erase('b8') TOO and allocate q['1'] AFTER erase('b8')!!
    # Check if switches (5,6,7) read q['1']: terms are ('2468','48','26') -> NONE OF THEM READ q['1']!!
    # OH!! THAT'S SO CLEAN!! Move q['1'] allocation AFTER erase('b8')!
    # Wait: let's free q['1'] right here cleanly (or just don't allocate q['1'] until after erase('b8')!).
    c.xor(q['1'], "1", X[20], X[21])
    c.free_([q['1']])  # 34 live wires!

    aux['b6'] = c.alloc()[0]  # 35 live wires!
    for i, terms in ((7, '2468'), (6, '48'), (5, '26')):
        a_, b_, _, records = routes[1][i]
        ctrl = q[terms[0]]
        for j in terms[1:]: c.cx(q[j], ctrl)
        switch(1, a_, b_, ctrl, records)
        for j in terms[1:]: c.cx(q[j], ctrl)
    # Erase b8 inlining q['1'] = 1 ^ X[20] ^ X[21] (term '1*x7')!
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
    # Wait: aux['a2'] needs 1 wire! First erase('p8')? Check if switch (0,8,9) affects p8:
    # p8 repair = '6 6*7 6*b7 7*a7 a7 a7*b7' -> ZERO X wires, ZERO a2, ZERO a6!
    # So we CAN erase('p8') FIRST (frees 1 wire -> 34!), THEN allocate aux['a2'] (35!)!
    erase('p8')
    aux['a2'] = c.alloc()[0]
    c.cx(q['2'], q['1'])
    switch(0, 8, 9, q['1'], ('a2', 'a6'))
    c.cx(q['2'], q['1'])
    c.cx(X[16], aux['a2']); c.cx(X[18], aux['a2']); c.cx(X[16], aux['a6'])
    for name in ('a7', 'b7', 'hm', 'p7', 'a6', 'b6'):
        erase(name)

    # Identical tail to norm_root.py (peak <= 30 wires!)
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


def norm_fwd_q34(c: Tape, X: list[int]) -> list[int]:
    """Exact Q=34 NORM forward (+1 T vs Q=35 by deferring t2 and q47 after NET11/NET10)."""
    P = [None] + c.alloc(10)
    top = X[2:22]
    for w in top: c.x(w)
    c.cx(X[21], P[1]); c.cx(X[20], P[1]); c.x(P[1])

    Lodd = c.alloc(1)[0]
    c.x(Lodd); c.cx(X[21], Lodd); c.cx(Lodd, X[21])

    for j in range(2, 11):
        a, b = X[23 - 2 * j], X[22 - 2 * j]
        q = c.and_compute(P[j - 1], a)
        c.and_compute(q, b, P[j])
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
    for _, a, b, terms in NR.NET11:
        sel(terms); c.cswap(s, X[2 * a], X[2 * b]); sel(terms)
    for _, a, b, terms in NR.NET10:
        sel(terms); c.cswap(s, X[2 * a + 1], X[2 * b + 1]); sel(terms)

    c.cx(Lodd, X[21]); c.cx(X[21], Lodd)
    c.free_([s, Lodd])

    c.x(X[16]); t2 = c.and_compute(P[10], X[16]); c.x(X[16])
    c.x(X[21]); q47 = c.and_compute(P[9], X[21]); c.x(X[21])
    c.cx(P[8], q47); c.cx(P[9], q47); c.cx(P[10], q47); c.cx(t2, q47)
    c.x(q47); c.zp(q47, -(1 << 61)); c.x(q47)
    c.cx(t2, q47); c.cx(P[10], q47); c.cx(P[9], q47); c.cx(P[8], q47)
    c.x(X[21]); c.and_erase(P[9], X[21], q47); c.x(X[21])

    c.x(X[17]); t1 = c.and_compute(P[10], X[17]); c.x(X[17])
    c.z(P[10]); c.z(t1)
    n1, n2, n3 = NR.SMALL_N
    d1, d2, d3 = n1 ^ (1 << 16), n2 ^ (2 << 16), n3 ^ (3 << 16)
    for bit in range(22):
        if (d3 >> bit) & 1: c.cx(P[10], X[bit])
        if ((d1 ^ d3) >> bit) & 1: c.cx(t1, X[bit])
        if ((d2 ^ d3) >> bit) & 1: c.cx(t2, X[bit])
    c.and_erase(P[10], X[1], t2)
    c.cx(X[1], X[2]); c.and_erase(P[10], X[2], t1); c.cx(X[1], X[2])
    c.and_erase(P[8], X[0], P[10])

    for j in range(2, 10): c.cx(P[j], P[1])
    c.cx(P[4], P[2]); c.cx(P[6], P[2]); c.cx(P[8], P[2]); c.cx(P[8], P[4])
    f0, f1, f2, f3 = P[1], P[2], P[4], P[8]
    c.and_erase(f3, f0, P[9])
    c.cx(f3, P[6])
    c.cx(f3, P[7]); c.and_erase(P[6], f0, P[7])
    c.cx(f3, P[3]); c.cx(f2, P[3]); c.cx(P[6], f1); c.and_erase(f1, f0, P[3]); c.cx(P[6], f1)
    c.cx(f3, P[5]); c.cx(P[6], P[5]); c.cx(P[6], f2); c.and_erase(f2, f0, P[5]); c.cx(P[6], f2)
    c.and_erase(f2, f1, P[6])
    return [f0, f1, f2, f3]


def test_norm(width: int, mode: str, xs: np.ndarray, ref_X, ref_F, ref_ph) -> dict:
    c = Tape(width)
    X = list(range(22))
    if mode == "q35_compressed":
        F = norm_fwd_q35(c, X)
        fwd_ops = list(c.ops)
        fwd_T = c.toffolis_exp(fwd_ops)
        fwd_peak = c.peak
        rev_start = len(c.ops)
        norm_rev_q35(c, X, F)
        rev_ops = c.ops[rev_start:]
        rev_T = c.toffolis_exp(rev_ops)
        tot_peak = c.peak
    else:  # q34_mirror
        F = norm_fwd_q34(c, X)
        fwd_ops = list(c.ops)
        fwd_T = c.toffolis_exp(fwd_ops)
        fwd_peak = c.peak
        logic_ops = [op for op in fwd_ops if op[0] not in ("ZP", "Z")]
        rev_ops = c.mirror(logic_ops)
        c.ops.extend(rev_ops)
        rev_T = c.toffolis_exp(rev_ops)
        tot_peak = c.peak

    # Check forward state against fusion36 reference
    sf = Sim(len(xs), width)
    sf.set_word(range(22), xs)
    sf.run(fwd_ops)
    x_ok = bool(np.array_equal(sf.get_word(range(22)), ref_X))
    f_ok = bool(np.array_equal(sf.get_word(F), ref_F))
    ph_f = (sf.ang + (sf.sign.astype(np.uint64) << 63))
    ph_f_diffs = np.unique((ph_f - ref_ph).view(np.int64)).tolist()
    fwd_dirt = int(np.sum(sf.q[[w for w in range(width) if w not in set(range(22)) | set(F)]]))

    # Check full round-trip across 5 independent random HMR seeds!
    rt_x_ok = True
    rt_dirt = 0
    rt_ph_ok = True
    for seed in range(5):
        s = Sim(len(xs), width, seed=100 + seed)
        s.set_word(range(22), xs)
        s.run(c.ops)
        if not np.array_equal(s.get_word(range(22)), xs):
            rt_x_ok = False
        rt_dirt += int(np.sum(s.q[22:]))
        ph = (s.ang + (s.sign.astype(np.uint64) << 63))
        if not np.array_equal(ph, ref_ph):
            rt_ph_ok = False

    return dict(
        mode=mode, width=width, peak=tot_peak, fwd_peak=fwd_peak,
        fwd_T=round(fwd_T, 4), rev_T=round(rev_T, 4), total_T=round(fwd_T + rev_T, 4),
        delta_vs_fusion36=round(fwd_T + rev_T - 94.75, 4),
        fwd_x_ok=x_ok, fwd_f_ok=f_ok, fwd_dirt=fwd_dirt, fwd_ph_diffs=ph_f_diffs,
        rt_5seeds_x_ok=rt_x_ok, rt_5seeds_dirt=rt_dirt, rt_5seeds_phase_exact=rt_ph_ok,
    )


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    # Cover ALL x in 1..1024 (all small/high-k classes!) + 4000 random x across full domain!
    xs = np.concatenate([np.arange(1, 1025, dtype=np.int64), rng.integers(1025, 3133453, 4000)])
    c_ref = Tape(36)
    F_ref = NR.st_norm(c_ref, list(range(22)))
    s_ref = Sim(len(xs), 36)
    s_ref.set_word(range(22), xs)
    s_ref.run(c_ref.ops)
    ref_X = s_ref.get_word(range(22))
    ref_F = s_ref.get_word(F_ref)
    ref_ph = s_ref.ang + (s_ref.sign.astype(np.uint64) << 63)

    r35 = test_norm(35, "q35_compressed", xs, ref_X, ref_F, ref_ph)
    r34 = test_norm(34, "q34_mirror", xs, ref_X, ref_F, ref_ph)
    print(json.dumps([r35, r34], indent=2))
    out = Path(__file__).resolve().parent / "norm_q34_35_proof.json"
    out.write_text(json.dumps(dict(n_inputs=len(xs), results=[r35, r34]), indent=2) + "\n")
    print(f"Wrote {out}")
