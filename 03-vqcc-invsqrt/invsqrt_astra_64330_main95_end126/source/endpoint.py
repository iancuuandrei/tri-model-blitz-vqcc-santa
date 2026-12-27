# SPDX-License-Identifier: Apache-2.0
"""Recode the high quotient and dispatch the four-residue router."""

from core import *
from program import via, program
from scale import unscale


def recode(c, v, reg):
    c.flip(reg[2:])
    word = reg[2:]
    M = v[::-1]
    z = c.alloc()[0]
    from w23 import digit
    digit(c,M[:5]+[word[-1]],z)
    w = c.alloc()[0]
    a,b,d,e=M[:4]
    # The shear toggles a and e together. It preserves a+d+e.
    c.xor(e,a,d);c.cx(d,b)
    c.xor(w,ONE,b)
    c.ccx(e,b,a)
    c.cx(z,d);c.ccx(a,d,w);c.cx(z,d)
    c.ccx(e,b,a)
    c.cx(d,b);c.xor(e,a,d)
    c.ccx(M[1], w, M[0])
    c.x(M[0])
    word = word + [z, w, M[0]]
    marks = []
    for q in v[3:6]:
        marks.append(c.hmr(q))
        c.free_([q])

    def restore():
        bits = {f"w{j + 1}": x for j, x in enumerate(word)}
        bits.update({f"q{15 + j}": x for j, x in enumerate(v)})
        for j, q in enumerate(v[3:6]):
            c.reclaim([q])
            prog = program(f"q{18 + j}")
            via(c,[bits[x] for x in prog["inputs"]],q,prog,reg[:2])
            c.z(q, marks[j])
        c.x(M[0])
        c.ccx(M[1], w, M[0])
        for a, b in [(w, 15), (z, 14)]:
            c.ops.append(("HMR", a, c.owed[b]))
            c.free_([a])
        c.flip(reg[2:])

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
    route(c,flags,word,coeff)
    record("rotations")
    close()
    record("unclass")
    restore()
    record("undigits")
    return ledger
