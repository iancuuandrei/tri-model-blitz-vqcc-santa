# SPDX-License-Identifier: Apache-2.0
"""Expand transient operands at their use instead of storing an entire word."""

from core import *


def splice(c, ops, maps, w, source):
    out = c.ops
    c.ops = []
    recent = None

    def end():
        if recent is not None:
            c.ops.extend(restore)

    for op in ops:
        g = op[0]
        if g in ("CBEG", "CEND", "BBEG", "BEND", "NEG"):
            c.ops.append(op)
            continue
        qq = 1 if g in ("X", "HMR", "Z", "CREDIT") else 2 if g in ("CX", "CZ") else 3
        qs = op[1 : 1 + qq]
        names = set(qs).intersection(maps)
        if names:
            assert len(names) == 1
            j = names.pop()
            if recent != j:
                end()
                k = len(c.ops)
                source(j, w)
                restore = c.mirror(c.ops[k:])
                recent = j
            qs = tuple(w if q == j else q for q in qs)
            op = (g,) + qs + op[1 + qq :]
        c.ops.append(op)
    end()
    ret = c.ops
    c.ops = out
    return ret


def vadd(c, src, tgt, cin, source):
    w = c.alloc()[0]
    start = len(c.ops)
    b0 = len(c.blocks)
    plus(c, src, tgt, cin)
    codes = {q for q in src if isinstance(q, int) and q < 0}
    assert len(c.blocks) == b0 + 1
    c.ops[start + 1 : -1] = splice(c, c.ops[start + 1 : -1], codes, w, source)
    c.blocks[b0] = splice(c, c.blocks[b0], codes, w, source)
    c.free_([w])
