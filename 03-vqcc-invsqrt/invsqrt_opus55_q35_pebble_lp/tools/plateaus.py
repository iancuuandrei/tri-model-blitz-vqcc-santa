#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Plateau anatomy from a liveness profile (liveness.py): which ops sit at width >= LEVEL, and for each such run
which busy wires are idle across it (untouched from their previous touch to their next touch), with the spans.
A set of wires that covers every run with idle spans is what a 'park and rebuild' transform would need.

  python plateaus.py CIRCUIT.kmx LIVE.npz [LEVEL] [--tags]
"""
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B  # noqa: E402


def runs_of(mask):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def main():
    path, livep = sys.argv[1], sys.argv[2]
    ops, header, xq, nq = B.load(path)
    L = np.load(livep)
    width, busy, touched, nz = L['width'], L['busy'], L['touched'], L['nz']
    level = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else int(width.max())
    tags = [(i, o.text) for i, o in enumerate(ops) if o.code == B.C_INFO]
    def tag_of(i):
        t = None
        for j, s in tags:
            if j <= i:
                t = s
            else:
                break
        return t
    rs = runs_of(width >= level)
    print(f'{len(rs)} runs at width >= {level}, {int((width >= level).sum())} ops')
    # touch index per wire
    touch_ops = [np.where(touched[:, w])[0] for w in range(nq)]
    idle_count = Counter()
    for (a, b) in rs:
        live = [w for w in range(nq) if busy[a:b, w].any()]
        idle = []
        for w in live:
            t = touch_ops[w]
            inside = t[(t >= a) & (t < b)]
            if len(inside) == 0:
                prev = t[t < a]
                nxt = t[t >= b]
                idle.append((w, int(prev[-1]) if len(prev) else -1, int(nxt[0]) if len(nxt) else -1))
                idle_count[w] += 1
        kinds = Counter(B.KINDS[ops[i].code] for i in range(a, b))
        print(f'[{a},{b}) len {b - a} {tag_of(a) or ""} kinds {dict(kinds)}')
        print('   idle across run: ' + ', '.join(f'q{w}({p}..{n})' for w, p, n in idle))
    print('wires idle across the most runs:', idle_count.most_common(12))


if __name__ == '__main__':
    main()
