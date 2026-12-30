# SPDX-License-Identifier: Apache-2.0
"""Recode the leading three decisions and retire divisor digits."""

from core import *
from program import via, program
from scale import unscale
from contextlib import contextmanager
import json


def recode(c, v, reg):
    c.flip(reg[2:])
    word = reg[2:]
    M = v[::-1]
    z = c.alloc()[0]
    via(c, M[:5] + [word[-1]], z, program("w23"), reg[:2])
    w = c.alloc()[0]
    via(c, M[:4] + [z], w, program("w24"), reg[:2])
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
            via(c, [bits[x] for x in prog["inputs"]], q, prog, reg[:2])
            c.z(q, marks[j])
        c.x(M[0])
        c.ccx(M[1], w, M[0])
        for a, b in [(w, 15), (z, 14)]:
            c.ops.append(("HMR", a, c.owed[b]))
            c.free_([a])
        c.flip(reg[2:])

    return word, restore
