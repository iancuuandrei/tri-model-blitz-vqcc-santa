# SPDX-License-Identifier: Apache-2.0
"""Bit-fixing rotation networks on a 2^m ring with the L lane positions embedded as an
arithmetic progression c*p+o.  Counts the switches that touch a real item in some class."""
import itertools, sys

def search(L, K, m):
    N = 1 << m
    best = {}
    for c in range(1, N, 2):
        for o in range(N):
            slot = [(c * p + o) % N for p in range(L)]
            real = set(slot)
            if len(real) != L:
                continue
            for order in itertools.permutations(range(m)):
                used = set()
                ok = True
                fire = {}
                for k in range(K + 1):
                    cur = {i: slot[i] for i in range(L - k)}
                    for st, b in enumerate(order):
                        d = 1 << b
                        nxt = {}
                        moves = {}
                        for i, s in cur.items():
                            t = slot[i + k]
                            ns = (s & ~d) | (t & d)
                            if ns not in real:
                                ok = False
                                break
                            nxt[i] = ns
                            pair = (st, min(s, s ^ d))
                            want = ns != s
                            if moves.setdefault(pair, want) != want:
                                ok = False
                                break
                        if not ok:
                            break
                        if len(set(nxt.values())) != len(nxt):
                            ok = False
                            break
                        for pair, want in moves.items():
                            if want:
                                used.add(pair)
                                fire.setdefault(pair, set()).add(k)
                        cur = nxt
                    if not ok:
                        break
                if ok:
                    n = len(used)
                    if n < best.get('n', 99):
                        best = dict(n=n, c=c, o=o, order=order, fire={str(p): sorted(v) for p, v in fire.items()}, slot=slot)
    return best

for L, K in [(11, 9), (11, 10), (10, 9), (10, 8), (9, 9)]:
    for m in (4, 5):
        b = search(L, K, m)
        print(L, K, 'ring', 1 << m, 'best', b.get('n'), 'c', b.get('c'), 'o', b.get('o'), 'order', b.get('order'), flush=True)
