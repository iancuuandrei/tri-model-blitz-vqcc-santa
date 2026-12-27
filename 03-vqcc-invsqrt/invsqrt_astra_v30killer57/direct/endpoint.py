# SPDX-License-Identifier: Apache-2.0
"""Recode the high quotient and dispatch the four-residue router."""

from core import *
from program import via, program
from scale import unscale


def recode(c, v, reg):
    c.flip(reg[2:23])
    word = reg[2:]
    M = v[::-1]
    from oneclean import update
    c.reclaim([reg[23]])
    update(c,M[:6]+[word[-2]],reg[23],program("w22"),reg[:6])
    z = c.alloc()[0]
    from sparse import small
    update(c,M[:5]+[word[-1]],z,program("w23"),reg[:6])

    from formulae import w24b
    marks = [c.hmr(v[3])]
    c.free_([v[3]])
    w=c.alloc()[0]
    update(c,M[:3]+[word[-1],z],w,w24b,reg[:6])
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
            dest=c.alloc()[0]
            bits[f"q{18+j}"]=dest
            prog = program(f"q{18 + j}")
            xs=[bits[x] for x in prog['inputs']]
            update(c,xs,dest,prog,reg[:6])
            c.z(dest, marks[j])
            if j==1:
                # The last inverse digit uses w23..w25, so the measured
                # (negative) w22 can pay for its only clean temporary now.
                c.ops.append(("HMR",word[21],c.late_z))
                c.free_([word[21]])
        c.x(M[0])
        c.ccx(bits["q20"], w, M[0])
        for a, b in [(w, 15), (z, 14)]:
            c.ops.append(("HMR", a, c.owed[b]))
            c.free_([a])
        active=[bits[f"q{j}"] for j in range(18,21)]
        for j,q in enumerate(v[3:6]):
            old=active[j]
            if old!=q:
                c.swap(old,q)
                if q in active:active[active.index(q)]=old
                else:c.reclaim([q]);c.free_([old])
                active[j]=q
        c.flip(reg[2:23])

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
    flags, close = F, lambda: None
    record("class")
    from router import route
    assert coeff['mode']==4
    route(c,flags,word,coeff)
    record("rotations")
    close()
    record("unclass")
    restore()
    record("undigits")
    return ledger

