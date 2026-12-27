# SPDX-License-Identifier: Apache-2.0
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
    for q in v[-4:-1]:
        marks.append(c.hmr(q))
        c.free_([q])

    def restore():
        bits = {f"w{j + 1}": x for j, x in enumerate(word)}
        bits.update({f"q{22-len(v) + j}": x for j, x in enumerate(v)})
        for j, q in enumerate(v[-4:-1]):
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
        c.cx(g, d)
        c.cx(s,t)
        c.x(b)
        c.x(d)
        emit(b,d,s)
        c.x(d)
        c.x(b)
        c.cx(g, d)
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
        # (s+a)(g+db)+a(g+d). The shear on g is restored immediately.
        c.cx(g,d)
        emit(d,a)
        c.cx(g,d)
        c.cx(a, s)
        c.ccx(d,b,g)
        emit(s,g)
        c.ccx(d,b,g)
        c.cx(a, s)
    if j == 5:
        emit(s, g)
        emit(s, b, d)
    if j == 6:
        # sg + ab(d+g) = sd + (s+ab)(d+g).
        emit(s,d)
        c.ccx(a,b,s)
        c.cx(g,d)
        emit(s,d)
        c.cx(g,d)
        c.ccx(a,b,s)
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


def schedule():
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
    return walk, windows, held


def ring(c, F, word, coeff, dirty):
    from logic import plain,evaluate
    wraps=json.loads((ROOT/'analysis/wrap.json').read_text())
    units = coeff["angles"]
    comp = coeff["complement"]
    one, t = c.alloc(2)
    c.x(one)
    if coeff["add_t"]:
        c.zp(one, 1 << 62)
    W = word + [one]
    walk, windows, held = schedule()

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
            if key not in held:
                c.cswap(ctrl, x, y)
            elif not shut:
                c.cx(x, y)
                c.ccx(ctrl, y, t)
                c.cx(x, y)
                c.cx(t, x)
                c.cx(t, y)
            else:
                c.cx(t, y)
                c.cx(t, x)
                m = c.hmr(t)
                c.cz(ctrl, x, m)
                c.cz(ctrl, y, m)

    def rotate(w, ang, complement=comp):
        if complement:
            c.x(w)
        c.zp(w, ang)
        if complement:
            c.x(w)

    def wrapped(j,s):
        # Rotate the low signal before any reversible change of coordinates.
        orient=coeff['mask'][j]
        rotate(s,-units[j] if orient else units[j],orient)
        p=wraps[j]
        wires=F+[s]
        def reframe():
            if p['shear'] is not None:
                w,a,b=p['shear']
                evaluate(c,wires,a,b,lambda x,y:c.ccx(x,y,wires[w]))
        reframe()
        plain(c,t,wires,p['terms'])
        if j<7:
            rev=coeff['mask'][j+26]
            angle=units[j+26]
            rotate(t,-angle if rev else angle,rev)
        elif j==7:rotate(t,-(1<<61) if coeff['add_t'] else 1<<61,coeff['add_t'])
        elif j==8:rotate(t,1<<62,False)
        m=c.hmr(t)
        plain(c,None,wires,p['terms'],phase=m)
        reframe()

    for i, r in enumerate(walk):
        for key in windows:
            if i == key[0]:
                pair(key, False)
        j = (r + 5) % 26
        s = W[r]
        opt=j<9 and wraps[j] is not None and not comp
        if opt:
            wrapped(j,s)
        elif j < 9:
            feature(c, F, s, t, j, dirty)
            if comp and j < 7:
                c.cx(t, s)
        orient = coeff["mask"][j]
        if not opt:rotate(s, -units[j] if orient else units[j], orient)
        if j < 9 and not opt:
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
    flags, close = unscale(c, F, word, v, reg[:2])
    record("class")
    ring(c, flags, word, coeff, reg[:2])
    record("rotations")
    close()
    record("unclass")
    restore()
    record("undigits")
    return ledger

