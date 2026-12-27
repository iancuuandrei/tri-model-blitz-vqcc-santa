# SPDX-License-Identifier: Apache-2.0
# Modified for this study. Accept an explicit four-bit scale as well.
"""A streamed reflection router with one reusable auxiliary wire."""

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


def mcx(c, controls, t, dirty):
    if len(controls) == 1:
        c.cx(controls[0], t)
        return
    if len(controls) == 2:
        c.ccx(*controls, t)
        return
    a, b, *rest = controls
    if c.free:
        u = c.and_compute(a, b)
        mcx(c, [u] + rest, t, dirty)
        c.and_erase(a, b, u)
    else:
        z = dirty[0]
        for _ in range(2):
            c.ccx(a, b, z)
            mcx(c, [z] + rest, t, dirty[1:])


def feature(c, f, s, t, j, dirty):
    a, b, d, g = f

    # Slot j receives the constant-one token at k=j+1.
    # An OR of the high class flags can then be expanded with few products.
    def emit(*lst):
        mcx(c, list(lst), t, dirty)

    def p(u):  # t ^= b (d xor g) u
        c.cx(d, g)
        emit(b, g, u)
        c.cx(d, g)

    if j in (0, 1):
        if j == 0:
            c.cx(a, s)
            c.cx(a, t)
        c.cx(b, d)
        c.cx(g, d)
        emit(d, s)
        c.cx(g, d)
        c.cx(b, d)
        p(s)
        if j == 0:
            c.cx(a, s)
    if j in (2, 3):
        c.cx(g, d)
        emit(d, s)
        c.cx(g, d)
        if j == 2:
            emit(a, b)
            p(a)
    if j == 4:
        # s (g + d (a OR b)) = sg + sdb + d a !b  (k=5 -> s=1)
        emit(s, g)
        emit(d, a)
        c.cx(a, s)
        emit(s, d, b)
        c.cx(a, s)
    if j == 5:
        emit(s, g)
        emit(s, b, d)
    if j == 6:
        emit(s, g)
        p(a)
    if j == 7:
        emit(s, g)
    if j == 8:
        c.cx(a, b)
        emit(s, b, g)
        c.cx(a, b)


def erase_token(c, F, s, t, j):
    a, b, d, g = F
    m = c.hmr(t)

    def trip(x, y, z):
        c.cand_compute(x, y, t, m)
        c.cz(t, z, m)
        c.cand_erase(x, y, t, m)

    def p(w):
        c.cx(d, g)
        trip(b, g, w)
        c.cx(d, g)

    if j in (0, 1):
        if j == 0:
            c.cx(a, s)
            c.z(a, m)
        c.cz(b, s, m)
        c.cz(d, s, m)
        c.cz(g, s, m)
        p(s)
        if j == 0:
            c.cx(a, s)
    if j in (2, 3):
        c.cz(d, s, m)
        c.cz(g, s, m)
        if j == 2:
            c.cz(a, b, m)
            p(a)
    if j == 4:
        c.cz(s, g, m)
        c.cz(d, a, m)
        c.cx(a, s)
        trip(s, d, b)
        c.cx(a, s)
    if j == 5:
        c.cz(s, g, m)
        trip(s, b, d)
    if j == 6:
        c.cz(s, g, m)
        p(a)
    if j == 7:
        c.cz(s, g, m)
    if j == 8:
        c.cx(a, b)
        trip(s, b, g)
        c.cx(a, b)


CENTERS = [2, 6, 24, 0, 25]
CONTROLS = [(1, 2), (0, 3), (1, 1, 2, 3), (1, 0, 1), (1, 0)]


def schedule(spare_count=0):
    walk = [p for j in range(13) for p in (13 + j, 12 - j)]
    windows = []
    for stage, h in enumerate(CENTERS):
        for a in range(26):
            b = (h - a) % 26
            if a >= b:
                continue
            cone = {a, b}
            for h1 in CENTERS[stage + 1 :]:
                cone |= {(h1 - i) % 26 for i in cone}
            ids = [walk.index(i) for i in cone]
            windows.append((min(ids), max(ids), stage, a, b))
    # A held pair never spans a visit which uses the work wire for a wrap.
    live = {j for j, r in enumerate(walk) if (r + 5) % 26 < 9}
    held = set()
    for key in sorted(windows, key=lambda t: (t[1], -t[0])):
        interval = set(range(key[0], key[1] + 1))
        if not interval & live:
            held.add(key)
            live |= interval
    spare = set()
    occupied = [0]*len(walk)
    for key in sorted(windows,key=lambda t:(t[1],-t[0])):
        if key in held:
            continue
        interval=range(key[0],key[1]+1)
        if all(occupied[i] < spare_count for i in interval):
            spare.add(key)
            for i in interval:
                occupied[i]+=1
    return walk, windows, held,spare


def ring(c, F, word, coeff, dirty):
    units = coeff["angles"]
    comp = coeff["complement"]
    one, t = c.alloc(2)
    c.x(one)
    if coeff["add_t"]:
        c.zp(one, 1 << 62)
    W = word + [one]
    walk, windows, held,spare = schedule(max(0,len(c.free)-1))
    cache={}

    @contextmanager
    def control(stage):
        inv, j, *ind = CONTROLS[stage]
        k = F[j]
        if inv:
            c.x(k)
        for i in ind:
            c.cx(F[i], k)
        yield k
        for i in reversed(ind):
            c.cx(F[i], k)
        if inv:
            c.x(k)

    def pair(key, shut):
        _, _, stage, a, b = key
        x, y = W[a], W[b]
        with control(stage) as ctrl:
            if key not in held and key not in spare:
                c.cswap(ctrl, x, y)
            elif not shut:
                temp=c.alloc()[0] if key in spare else t
                cache[key]=temp
                c.cx(x, y)
                c.ccx(ctrl, y, temp)
                c.cx(x, y)
                c.cx(temp, x)
                c.cx(temp, y)
            else:
                temp=cache.pop(key)
                c.cx(temp, y)
                c.cx(temp, x)
                m = c.hmr(temp)
                c.cz(ctrl, x, m)
                c.cz(ctrl, y, m)
                if key in spare:
                    c.free_([temp])

    def rotate(w, ang, complement=comp):
        if complement:
            c.x(w)
        c.zp(w, ang)
        if complement:
            c.x(w)

    for i, r in enumerate(walk):
        for key in windows:
            if i == key[0]:
                pair(key, False)
        j = (r + 5) % 26
        s = W[r]
        if j < 9:
            a = len(c.ops)
            feature(c, F, s, t, j, dirty)
            seq = c.ops[a:]
            if comp and j < 7:
                c.cx(t, s)
        orient = coeff["mask"][j]
        rotate(s, -units[j] if orient else units[j], orient)
        if j < 9:
            if comp and j < 7:
                c.cx(t, s)
            if j < 7:
                orient = coeff["mask"][j + 26]
                rotate(t, -units[j + 26] if orient else units[j + 26], orient)
            if j == 7:
                rotate(t, -(1 << 61) if coeff["add_t"] else 1 << 61, coeff["add_t"])
            if j == 8:
                rotate(t, 1 << 62, False)
            # Coefficients of each measured token are cubic or lower.
            # Compile the phase polynomial instead of reversing the dirty MCX network.
            erase_token(c, F, s, t, j)
        for key in reversed(windows):
            if i == key[1]:
                pair(key, True)
    assert not cache
    c.cz(F[1], F[3])
    c.x(one)
    c.free_([one, t])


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
    flags, close = unscale(c, F, word, v, reg[:2]) if len(F)==3 else (F,lambda:None)
    record("class")
    ring(c, flags, word, coeff, reg[:2])
    record("rotations")
    close()
    record("unclass")
    restore()
    record("undigits")
    return ledger
