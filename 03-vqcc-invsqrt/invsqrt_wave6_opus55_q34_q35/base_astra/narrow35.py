# SPDX-License-Identifier: Apache-2.0
"""A 35-wire alternative with the same phase observables and more borrowed data operations."""

from build import *
import bm
import h1 as ho
from prefix import states, anf

from scale import specs, project, drop
from functools import lru_cache


def mcx(c, controls, target, dirty):
    n = len(controls)
    if n == 0:
        c.x(target)
        return
    if n == 1:
        c.cx(controls[0], target)
        return
    if n == 2:
        c.ccx(*controls, target)
        return
    if c.free:
        a, b, *rest = controls
        t = c.and_compute(a, b)
        mcx(c, [t] + rest, target, dirty)
        c.and_erase(a, b, t)
        return
    assert len(dirty) >= n - 2 and not set(dirty) & set(controls + [target])
    for _ in range(2):
        for i in range(n - 1, 1, -1):
            c.ccx(controls[i], dirty[i - 2], target if i == n - 1 else dirty[i - 1])
        c.ccx(controls[0], controls[1], dirty[0])
        for i in range(2, n - 1):
            c.ccx(controls[i], dirty[i - 2], dirty[i - 1])


def liftadd(c, src, tgt, v):
    # Dirty high addend cancels in a shorter second subtraction.
    shift = len(src)
    if shift >= len(tgt):
        return
    extension = v[: len(tgt) - 1 - shift]
    assert len(extension) == len(tgt) - 1 - shift
    z = c.alloc()[0]
    bm.dirty(c, src + extension, tgt, z)
    c.flip(tgt[shift:])
    bm.dirty(c, extension, tgt[shift:], z)
    c.flip(tgt[shift:])
    c.free_([z])


def cube_first(c, T, L, v):
    d, b, a = ho.fold(c, T, 3)
    s = T[-1]
    # The low bit starts at zero. Write the signed cube parity directly.
    c.cx(a, d)
    c.ccx(b, d, L[0])
    c.cx(a, d)
    c.cx(a, L[0])
    for w in L[1:]:
        c.cx(s, w)
    z = c.alloc()[0]
    c.flip(L[3:])
    bm.dirty(c, v[:6], L[3:], z)
    c.flip(L[3:])
    c.free_([z])
    q = c.and_compute(a, d)
    r = c.and_compute(a, b)
    z = c.and_compute(s, L[0])
    bm.dirty(c, [q, r] + v[:6], L[1:], z)
    c.and_erase(s, L[0], z)
    c.and_erase(a, b, r)
    c.and_erase(a, d, q)
    for w in L[1:]:
        c.cx(s, w)
    ho.fold(c, T, 3)


def narrow_h(c, P, v):
    from reduce import grouped

    c.tag("H1")
    T = P[7:]
    slot = c.alloc()[0]
    L = [slot] + P[:7]
    carry = c.alloc(2)
    cube_first(c, T, L + carry, v)
    ho.square_raw(c, T, L + carry)
    d, b, a = ho.fold(c, T, 3)
    c.cx(a, d)
    c.ccx(b, d, slot)
    c.cx(a, d)
    c.cx(a, slot)
    ho.fold(c, T, 3)
    c.xor(slot, T[0])
    Z = [None] + T[::-1]
    for i in range(1, 7):
        c.xor(slot, Z[i], Z[13 - i])
    c.tag("H1_LIFT")
    high = c.alloc(2)
    c.cx(T[0], slot)
    c.free_([slot])
    ho.upper(c, T, carry, high)
    liftadd(c, carry + high, T, v)
    # Subtract one on the high ten bits via dirty addend cancellation.
    c.flip(T[2:])
    z = c.alloc()[0]
    # Keep one low constant 1 and borrow the extension bits.
    ext = v + [L[1]]
    bm.dirty(c, [ONE] + ext, T[2:])
    c.flip(T[3:])
    bm.dirty(c, ext, T[3:], z)
    c.flip(T[3:])
    c.free_([z])
    c.flip(T[2:])
    c.reclaim([slot])
    c.xor(slot, T[0], carry[0])
    start = len(c.ops)
    p, q = c.hmr(high[0]), c.hmr(high[1])

    def undo():
        c.xor(slot, T[0], carry[0])
        c.free_([slot])
        ho.upper(c, T, carry, high)
        c.z(high[0], p)
        c.z(high[1], q)
        c.reclaim([slot])
        c.xor(slot, T[0], carry[0])

    c.install(start, undo)
    c.free_(high)

    def repair():
        z = ho.fold(c, T, 5)
        grouped(c, [carry[0], L[7]] + z, carry[1])
        ho.fold(c, T, 5)

    c.erase_later(carry[1], repair)
    c.xor(carry[0], slot, T[0])
    c.free_([carry[0]])
    return L + T


@lru_cache(None)
def truth():
    v, w, s = states()
    t = {f"v{j}": v >> j & 1 for j in range(7)}
    t.update({f"b{j}": 1 - s[j - 9] for j in range(19, 26)})
    t.update({f"r{j}": w[j] >> 23 & 1 for j in range(13, 17)})
    t.update({f"s{j}": s[j] for j in range(13, 17)})
    return t


@lru_cache(None)
def formula(spec, names):
    t = truth()
    y = t[spec[0]].copy()
    for q in spec[1:]:
        y ^= t[q]
    # Try a few orderings of the available addresses for a small ANF completion.
    best = None
    for order in [names, names[::-1], names[::2] + names[1::2]]:
        terms = anf([t[k] for k in order], y, 7)
        if terms is None:
            continue
        w = sum(1 if len(a) == 2 else max(0, 4 * (len(a) - 2)) for a in terms)
        if best is None or w < best[0]:
            best = w, [[order[j] for j in a] for a in terms]
    if best is None:
        raise ValueError((spec, names))
    return best[1]


from covers import emit as covered

COV = (
    json.loads((ROOT / "analysis/cover35.json").read_text())
    if (ROOT / "analysis/cover35.json").exists()
    else {}
)


def toggle(c, w, goal, inputs, dirty):
    key = ".".join(goal) + "_" + "_".join(inputs)
    if key in COV and goal != ["v3"]:
        return covered(c, w, list(inputs.values()), COV[key], dirty, mcx)
    name = tuple(inputs)
    terms = formula(tuple(goal), name)
    low = []
    for group in terms:
        if len(group) <= 2:
            low.append([name.index(k) for k in group])
        else:
            mcx(c, [inputs[k] for k in group], w, dirty)
    from logic import plain

    plain(c, w, list(inputs.values()), low)


def main35(c, U, v):
    c.tag("BM_HEAD")
    reg = U + c.alloc(4)
    for t in reg[len(U) :]:
        c.cx(U[-1], t)
    src = [ONE] + v + [ONE]
    for t in (18, 17):
        win = reg[t:]
        c.flip(win)
        bm.dirty(c, src, win)
        c.flip(win)
    c.owed = {14: c.bit()}
    s = c.alloc()[0]
    # The control itself is the high residue code. At each transition
    # only the difference of the two consecutive signs is needed.
    for t in (16, 15, 14):
        inp = {f"v{i}": v[i] for i in range(6, 2, -1)}
        inp[f"r{t}"] = reg[23]
        toggle(c, s, [f"s{t}"] + ([f"s{t + 1}"] if t < 16 else []), inp, reg[:6])
        win = reg[t:]
        for w in win:
            c.xor(w, ONE, s)
        bm.dirty(c, src, win)
        for w in win:
            c.xor(w, ONE, s)

    def rebuild():
        inp = {f"v{i}": v[i] for i in range(6, 1, -1)}
        inp["r13"] = reg[23]
        toggle(c, s, ["s14"], inp, reg[:6])
        c.z(s, c.owed[14])
        c.neg(c.owed[14])

    c.erase_later(s, rebuild)
    c.tag("BM")
    for t in range(13, -1, -1):
        win = reg[t : t + 10]
        s = reg[t + 10]
        for w in win:
            c.xor(w, ONE, s)
        bm.dirty(c, src, win)
        for w in win:
            c.xor(w, ONE, s)
    c.tag("BM_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2:
            ref = s
        p = int(j == 7)
        win = reg[p : 10 - j]
        sub = src[j + p :]
        for w in win:
            c.xor(w, ONE, s)
        if j in (3, 4):
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            bm.dirty(c, [a] + sub, [b] + win, s)
            c.xor(s, a, ref)
            c.xor(b, s, ref)
        elif j == 5:
            a, b = src[3], src[4]
            c.xor(a, s, ref)
            z = c.alloc()[0]
            c.ccx(a, b, z)
            c.xor(z, a, b)
            bm.dirty(c, sub, win, z)
            c.xor(z, a, b)
            c.and_erase(a, b, z)
            c.xor(a, s, ref)
        else:
            if j == 2:
                c.x(s)
            cin = s if j <= 2 else src[j + p - 1]
            if j == 7:
                plus(c, sub, win, cin)
            else:
                bm.dirty(c, sub, win, cin)
            if j == 2:
                c.x(s)
        for w in win:
            c.xor(w, ONE, s)
    return reg


def high35(c, reg, v):
    c.flip(reg[2:])
    digits = reg[2:]
    tail = {f"b{j + 1}": q for j, q in enumerate(digits)}
    vd = {f"v{j}": q for j, q in enumerate(v)}
    extra = c.alloc()[0]
    scratch = reg[:8]
    toggle(
        c,
        extra,
        ["b23"],
        {k: vd[k] for k in ("v6", "v5", "v4", "v3", "v2")} | {"b22": digits[-1]},
        scratch,
    )
    tail["b23"] = extra
    for bit, label in ((5, "b24"), (6, "b25")):
        addr = {k: q for k, q in vd.items() if k != f"v{bit}" and k not in ("v0", "v1", "v2")}
        addr.update({k: q for k, q in tail.items() if int(k[1:]) >= 20})
        toggle(c, v[bit], [label, f"v{bit}"], addr, scratch)
        tail[label] = v[bit]
        del vd[f"v{bit}"]
    digits = digits + [extra, v[5], v[6]]
    marks = []
    for q in v[3:5]:
        marks.append(c.hmr(q))
        c.free_([q])

    def restore():
        for j, q in enumerate(v[3:5]):
            c.reclaim([q])
            dct = {f"v{j + 2}": v[j + 2]} | {k: q for k, q in tail.items() if int(k[1:]) >= 20 + j}
            toggle(c, q, [f"v{j + 3}"], dct, scratch)
            c.z(q, marks[j])

        for bit, label in ((6, "b25"), (5, "b24")):
            del tail[label]
            addr = {k: q for k, q in vd.items() if k not in ("v0", "v1", "v2")}
            addr.update({k: q for k, q in tail.items() if int(k[1:]) >= 20})
            toggle(c, v[bit], [label, f"v{bit}"], addr, scratch)
            vd[f"v{bit}"] = v[bit]

        c.ops.append(("HMR", extra, c.owed[14]))
        c.free_([extra])
        c.flip(reg[2:])

    return digits, restore


def scale35(c, F, word, v, rest):
    signals = word + v[:3] + rest
    _, p1, p2 = specs()
    g = c.alloc()[0]

    def gate():
        t = project(c, signals, p1)
        mcx(c, F + [t], g, rest)
        drop(c, signals, p1, t)

    def finish():
        c.cx(g, F[2])
        for f, p in zip(F[:2], p2):
            t = project(c, signals, p)
            c.ccx(g, t, f)
            drop(c, signals, p, t)

    gate()
    finish()

    def restore():
        finish()
        gate()
        c.free_([g])

    return F + [g], restore


def rotate35(c, flags, W, angles, rest):
    from endpoint import CONTROLS

    def forward():
        for h, (inv, j, *others) in zip((2, 6, -2, 0, -1), CONTROLS):
            q = flags[j]
            if inv:
                c.x(q)
            for i in others:
                c.cx(flags[i], q)
            for a in range(25):
                b = (h - a) % 25
                if b > a:
                    c.cswap(q, W[a], W[b])
            for i in reversed(others):
                c.cx(flags[i], q)
            if inv:
                c.x(q)

    pos = len(c.ops)
    forward()
    rev = c.mirror(c.ops[pos:])
    W = W[-5:] + W[:-5]
    t = c.alloc()[0]
    # The leading T correction supplies the offset with the same phase convention as Q36.
    c.x(t)
    c.zp(t, 1 << 62)
    c.x(t)

    def turn(w, j):
        if j == 33:
            c.x(w)
            c.zp(w, -(1 << 61))
            c.x(w)
        elif j == 34:
            c.zp(w, 1 << 62)
        elif j < 33:
            s = angles["mask"][j]
            if s:
                c.x(w)
            c.zp(w, (-1 if s else 1) * angles["angles"][j])
            if s:
                c.x(w)

    for j in range(25):
        if j >= 10:
            turn(W[j], j)
            continue
        wires = flags + [W[j], W[j + 1]]
        aux = rest + W[12:17]

        def toggle_terms(label):
            covered(c, t, wires, COV[f"{j}_{label}"], aux, mcx)

        toggle_terms("l")
        turn(t, j)
        if j < 9:
            toggle_terms("d")
            turn(t, 26 + j)
            toggle_terms("h")
        else:
            toggle_terms("l")

    # The leading one is stationary at slot 25 only for k=0.
    # Otherwise slot 25 is the bit that wraps into position zero of this shorter ring.
    def top():
        c.cx(W[0], t)
        c.flip(flags + [W[0]])
        mcx(c, flags + [W[0]], t, rest + W[12:17])
        c.flip(flags + [W[0]])

    top()
    turn(t, 25)
    top()
    c.cz(flags[1], flags[3])
    c.free_([t])
    c.ops.extend(rev)


def make35(coeff):
    c = Tape(35)
    F, d, v = front_start(c)
    D = div1(c, d, v)
    P = div2(c, D, v)
    F = saturate(c, F, P, v)
    U = narrow_h(c, P, v)
    reg = main35(c, U, v)
    undo = c.rev(c.ops)
    c.tag("END")
    W, revert = high35(c, reg, v)
    flags, close = scale35(c, F, W, v, reg[:2])
    rotate35(c, flags, W, coeff, reg[:2])
    close()
    revert()
    stages = c.summary()
    c.ops.extend(undo)
    return c, dict(stages=stages, endpoint={}, estimate=c.toffolis_exp(), rows=c.rows)


if __name__ == "__main__":
    import build as driver

    driver.make = make35
    driver.build(sys.argv[1] if len(sys.argv) > 1 else "q35")
