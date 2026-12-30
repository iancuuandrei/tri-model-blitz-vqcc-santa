# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Recode the high quotient and dispatch the four-residue router."""

from core import *
from program import via, program
from scale import unscale


def recode(c, v, reg):
    c.flip(reg[2:])
    word = reg[2:]
    M = v[::-1]
    z = c.alloc()[0]
    # Two independent feature products are collected before the q18
    # measurement. Its freed line takes the two output products directly.
    # On the six input wires ordered q21,q20,q19,q18,q17,w22,
    # A=(q21+q20+q19) q18 + q18 and B=(q21+q19+q18)(q19+q17+w22).
    from sparse import term
    other=c.alloc()[0]
    x=M[:5]+[word[-1]]
    term(c,x,[0,1,2],[3],z)
    c.cx(x[3],z)
    term(c,x,[0,2,3],[2,4,5],other)
    marks=[c.hmr(x[3])]
    short=x[:3]+x[4:]+[z,other]
    c.xor(x[3],short[4],short[5])
    term(c,short,[0,2,3,4,5],[1,2,3,4,6],x[3])
    term(c,short,[2,4,5],[3,4],x[3])
    ma=c.hmr(z)
    mb=c.hmr(other)
    # First part of B excludes q18. Its remaining terms are repaid
    # as the needed inverse digits reappear.
    c.z(x[2],mb)
    for r,s in ((2,4),(0,4),(0,2),(5,2),(5,0)):c.cz(x[r],x[s],mb)
    c.swap(z,x[3])
    c.free_([other])
    w=c.alloc()[0]
    from formulae import w24b
    c.free_([v[3]])
    via(c, M[:3] + [word[-1], z], w, w24b, reg[:2])
    c.ccx(M[1], w, M[0])
    c.x(M[0])
    word = word + [z, w, M[0]]
    for q in v[4:6]:
        marks.append(c.hmr(q))
        c.free_([q])

    def restore():
        bits = {f"w{j + 1}": x for j, x in enumerate(word)}
        bits.update({f"q{15 + j}": x for j, x in enumerate(v)})
        for j, q in enumerate(v[3:6]):
            c.reclaim([q])
            prog = program(f"q{18 + j}")
            xs=[bits[x] for x in prog['inputs']]
            if j==0:
                from shear import restore18
                restore18(c,xs,q)
            elif j==1:
                # Translate w22 directly into q19 and swap it out. Initially
                # xs=(q18,w21,w22,w23,w24,w25). With J=w22 the two features
                # are A=J+w24(w23+w25), B=J+(q18+w21+J+w23+w24)(J+w23+w25).
                t=c.alloc()[0]
                term(c,xs,[4],[3,5],q)
                term(c,xs,[0,1,2,3,4],[2,3,5],t)
                J=xs[2]
                c.cx(J,q); c.cx(J,t)
                front=xs[:2]+xs[3:]+[q,t]
                c.xor(J,front[0],front[1],front[3],front[6])
                term(c,front,[0,3,6],[1,3,6],J)
                term(c,front,[2,6],[5],J)
                c.cx(q,t)
                c.ops.append(('HMR',t,c.join_sign))
                c.free_([t])
                # B+A. Before retiring A there are three extra CZ terms.
                m=c.join_sign
                for other in (J,xs[4],xs[5]):c.cz(q,other,m)
                c.ops.append(('HMR',q,c.top_measure))
                c.swap(J,q)
                c.free_([J])
                # All remaining terms are on the new coordinates. w22
                # reappears when the inverse division reaches the leading row.
                c.z(xs[3],m)
                for r,s in ((3,0),(3,1),(5,0),(5,1),(5,3)):c.cz(xs[r],xs[s],m)
                c.cz(xs[4],q,m)
                c.cz(xs[4],xs[3],c.top_measure)
                c.cz(xs[5],xs[4],c.top_measure)
            else:via(c,xs,q,prog,reg[:2])
            c.z(q, marks[j])
            if j==0:
                c.cz(v[3],v[2],mb)
                c.cz(v[3],word[21],mb)
            if j==1:
                c.cz(v[3],v[4],mb)
            if j==2:
                c.cz(q,word[23],c.join_sign)
        c.x(M[0])
        c.ccx(M[1], w, M[0])
        # A is quadratic once the original q bits have returned.
        c.z(v[3],ma)
        for t in (4,5,6):c.cz(v[t],v[3],ma)
        for a, b in [(w, 15), (z, 14)]:
            c.ops.append(("HMR", a, c.owed[b]))
            c.free_([a])
        c.flip(reg[2:23])
        # Retire reg[22] (= q26 = ~w21) by X-measurement to supply a 4th clean carry wire
        # across BM_TAIL and BM reverse rows t=0..11; restored & repaid before row t=12.
        c.ops.append(("HMR", reg[22], c.w21_measure))
        c.free_([reg[22]])

    return word, restore


def endpoint(c, F, v, reg, coeff):
    c.tag("END")
    ledger = {}
    i = len(c.ops)
    word, restore = recode(c, v, reg)

    def record(label):
        nonlocal i
        ledger[label] = c.toffolis_exp(c.ops[i:])
        i = len(c.ops)

    record("digits")
    flags, close = unscale(c, F, word, v, reg[:2])
    record("class")
    from router import route
    assert coeff['mode']==4
    k9 = route(c,flags,word,coeff)
    record("rotations")
    close(k9)
    record("unclass")
    restore()
    record("undigits")
    return ledger

