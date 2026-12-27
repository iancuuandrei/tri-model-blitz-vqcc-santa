# SPDX-License-Identifier: Apache-2.0
"""Recode the high quotient and dispatch the four-residue router."""

from core import *
from program import via, program
from scale import unscale
import os


def recode(c, v, reg):
    c.flip(reg[2:])
    word = reg[2:]
    M = v[::-1]
    z = c.alloc()[0]
    import os
    if os.environ.get("END_W23", "via") == "nested":
        from nested import nested
        nested(c,M[:5]+[word[-1]],z,"w23")
    else:
        via(c, M[:5] + [word[-1]], z, program("w23"), reg[:2])
    w = c.alloc()[0]
    marks = []
    if os.environ.get("END_W24", "early") == "early":
        # q18 is not an input of the w digit in this form: measure it first
        # and use its wire as the clean temporary of the digit's product.
        marks.append(c.hmr(v[3]))
        c.free_([v[3]])
        via(c, [M[0], M[1], M[2], word[-1], z], w, program("w24b"), reg[:2])
    else:
        via(c, M[:4] + [z], w, program("w24"), reg[:2])
    c.ccx(M[1], w, M[0])
    c.x(M[0])
    word = word + [z, w, M[0]]
    for q in v[3 + len(marks):6]:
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
