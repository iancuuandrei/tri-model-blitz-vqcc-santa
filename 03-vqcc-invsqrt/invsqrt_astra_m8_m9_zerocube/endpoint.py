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
    from nested import nested
    nested(c,M[:5]+[word[-1]],z,"w23")
    w = c.alloc()[0]
    via(c, M[:4] + [z], w, program("w24"), reg[:2])
    c.ccx(M[1], w, M[0])
    c.x(M[0])
    word = word + [z, w, M[0]]
    marks = []
    keep=3 if getattr(c,'natural',False) else 4
    for q in v[-keep:-1]:
        marks.append(c.hmr(q))
        c.free_([q])

    def restore():
        bits = {f"w{j + 1}": x for j, x in enumerate(word)}
        bits.update({f"q{22-len(v)+j}": x for j, x in enumerate(v)})
        for j, q in enumerate(v[-keep:-1]):
            c.reclaim([q])
            prog = program(f"q{22-keep+j}")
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
    if len(reg)==24:word, restore = recode(c, v, reg)
    else:
        from narrow import high_digits
        word,restore=high_digits(c,v,reg)

    def record(label):
        nonlocal i
        ledger[label] = c.toffolis_exp(c.ops[i:])
        i = len(c.ops)

    record("digits")
    if getattr(c,'natural',False):flags,close=F,lambda:None
    else: flags, close = unscale(c, F, word, v, reg[:2])
    record("class")
    from router import route
    if len(v)==6:
        from reflection import ring
        ring(c,flags,word,coeff,reg[:2])
    else:
        assert coeff['mode']==4
        route(c,flags,word,coeff)
    record("rotations")
    close()
    record("unclass")
    restore()
    record("undigits")
    return ledger
