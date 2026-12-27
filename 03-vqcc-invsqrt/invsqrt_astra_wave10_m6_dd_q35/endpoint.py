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
    from sparse import small
    small(c,M[:5]+[word[-1]],z,"w23")
    w = c.alloc()[0]
    via(c, M[:4] + [z], w, program("w24"), reg[:2])
    c.ccx(M[1], w, M[0])
    c.x(M[0])
    word = word + [z, w, M[0]]
    marks = []
    for q in v[-4:-1]:
        marks.append(c.hmr(q))
        c.free_([q])

    def restore():
        bits = {f"w{j + 1}": x for j, x in enumerate(word)}
        bits.update({f"q{22-len(v) + j}": x for j, x in enumerate(v)})
        for j, q in enumerate(v[-4:-1]):
            c.reclaim([q])
            prog = program(f"q{18 + j}")
            xs=[bits[x] for x in prog['inputs']]
            if j==1:small(c,xs,q,'q19')
            else:via(c,xs,q,prog,reg[:2])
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

