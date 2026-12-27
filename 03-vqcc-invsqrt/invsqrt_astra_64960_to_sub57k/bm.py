# SPDX-License-Identifier: Apache-2.0
"""Folded top, sliding non-restoring division and tapered final seven rows."""

from core import *
from front import mux
from program import via, program


def dirty(c, src, tgt, cin=None):
    """Use source bits to carry a Cuccaro chain. The last carry is accumulated in place."""
    src = (src + [None] * len(tgt))[: len(tgt)]
    no = cin is None and src[0] == ONE
    carry = tgt[0] if no else cin
    assert isinstance(carry, int)
    chain = []
    for i in range(int(no), len(tgt) - 2):
        a, b = src[i], tgt[i]
        assert isinstance(a, int)
        c.cx(a, b)
        c.cx(a, carry)
        c.ccx(carry, b, a)
        chain.append((a, b, carry))
        carry = a
    out, t, a = tgt[-1], tgt[-2], src[-2]
    c.xor(out, src[-1])
    if a == ONE or a is None:
        c.ccx(carry, t, out)
        if a == ONE:
            c.xor(out, t, carry)
            c.x(t)
    else:
        c.cx(carry, a)
        c.cx(carry, t)
        c.ccx(a, t, out)
        c.cx(carry, out)
        c.cx(carry, t)
        c.cx(carry, a)
        c.cx(a, t)
    c.cx(carry, t)
    for a, b, lo in reversed(chain):
        c.ccx(lo, b, a)
        c.cx(a, lo)
        c.cx(lo, b)
    if no:
        c.x(tgt[0])


def mainstage(c, U, v):
    import json
    c.tag("BM_HEAD")
    reg = U + c.alloc(4)

    c.owed = {15: c.bit(), 14: c.bit()}
    src = [ONE] + v + [ONE]
    # Form (U - d * 2**18) mod 2**24 on the four sign extension wires.
    a, s = reg[18:20]
    c.x(s)
    c.x(a)
    for i in range(1, 5):
        x, z = v[i - 1], reg[19 + i]
        lo = reg[18 + i] if i > 1 else a
        # MAJ(v[i-1], ~sign, previous carry)
        c.cx(s, x)
        c.cx(s, lo)
        c.and_compute(x, lo, z)
        c.cx(s, lo)
        c.cx(s, x)
        c.cx(s, z)
    c.x(s)
    for i in range(2, 6):
        c.xor(reg[18 + i], s, v[i - 1])
    c.xor(s, a, v[0])
    row(c,None,src,reg[17:])
    from formulae import frame16,frame15,frame14
    tables={'16':frame16,'15':frame15,'14':frame14}
    # Commuting each frame through the upper boundary leaves bit 23
    # unframed. A difference of consecutive decisions toggles bits 14..22.
    def frame(p,ins,flip,debts):
        j=len(c.ops)
        q=reg[14]
        for w in reg[15:23]: c.cx(q,w)
        if flip: c.x(q)
        via(c,ins,q,p,reg[:3],initial_zero=False)
        for w in reg[15:23]: c.cx(q,w)
        inv=c.mirror(c.ops[j:])
        if debts:
            def undo():
                for bit in debts: c.z(q,bit)
                c.ops.extend(inv)
                for bit in debts: c.z(q,bit)
            c.install(j,undo)
    for t in (16,15,14):
        spec=tables[str(t)]
        assert spec['inputs']==['v6','v5','v4','v3',f'r{t}']
        frame(spec,v[::-1][:4]+[reg[23]],t==16,[c.owed[15]] if t==14 else [])
        plus(c,src,reg[t:])
    c.x(reg[23])
    frame(program('w23'),v[::-1][:5]+[reg[23]],False,list(c.owed.values()))
    c.x(reg[23])
    c.tag("BM")
    for t in range(13, -1, -1):
        row(c, reg[t + 10], src, reg[t : t + 10])
        if t == 13:
            z = reg[23]

            def restore():
                c.x(reg[22])
                via(c, v[::-1][:6] + [reg[22]], z, program("w22"), reg[:2])
                c.x(reg[22])
                c.x(z)

            pos = len(c.ops)
            top_measure = c.bit()

            def rev():
                restore()
                c.z(z, top_measure)

            c.install(pos, rev)
            c.extra.append(z)
    c.tag("BM_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2:
            ref = s
        low = int(j == 7)
        win = reg[low : 10 - j]
        sub = src[j + low :]
        for w in win:
            c.xor(w, ONE, s)
        if j in (3, 4):
            # MAJ(a,b,a XOR z) = a XOR z(a XOR b), with z=s XOR ref.
            # The virtual low sum b XOR z is restored by two CNOTs.
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            plus(c, [a] + sub, [b] + win, s)
            c.xor(s, a, ref)
            c.xor(b, s, ref)
        elif j == 5:
            a, b = src[j - 2], src[j - 1]
            c.xor(a, s, ref)
            plus(c, [ONE] + sub, [b] + win, a)
            c.xor(b, ONE, a)
            c.xor(a, s, ref)
        else:
            if j == 2:
                c.x(s)
            plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2:
                c.x(s)
        for w in win:
            c.xor(w, ONE, s)
    c.extra = []

    # Leave the top sign in use through the endpoint. Its measurement
    # supplies the third carry workspace to the reverse rows.
    def finish():
        c.ops.append(("HMR", z, top_measure))

    return reg, finish


if __name__ == "__main__":
    from numeric import main, frontend
    from h1 import correction

    c = Tape(36)
    c.alloc(8)

    def data(x):
        k, q, p = frontend(x)
        u = 2 * p + correction()[(p >> 7) + 2048]
        y, r = main(q, u)
        return q, u, y, r

    reg, finish = mainstage(c, list(range(20)), list(range(20, 27)))
    print(c.summary(), flush=True)
    sim = K.Sim(30000, 36)
    x = np.arange(sim.n) + 1
    x[256:] = np.random.default_rng(42).integers(1, 3133453, sim.n - 256)
    q, u, y, r = data(x)
    sim.set_word(range(20), u)
    sim.set_word(range(20, 27), q)
    orig = sim.q.copy()
    sim.run(c.ops)
    obs = sim.get_word(reg)
    truth = ((~y << 2) | (r & 3)) & ((1 << 24) - 1)
    ix = np.flatnonzero(obs != truth)
    print(
        "different",
        len(ix),
        [(int(x[j]), int(q[j]), int(u[j]), int(obs[j]), int(truth[j])) for j in ix[:5]],
    )
    rev = c.rev(c.ops)
    p = len(c.ops)
    finish()
    for g in c.owed.values():
        sim.bits[g] = np.zeros(sim.n, bool)
    sim.run(c.ops[p:])
    sim.run(rev)
    print("dirty", np.nonzero(np.any(sim.q != orig, axis=1)), sim.sign.sum())
    print([a[-2:] for a in c.rows])
