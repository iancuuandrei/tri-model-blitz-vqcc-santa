"""Reversible arithmetic blocks on top of rsim.Tape (Gidney-style, measured uncompute)."""
from rsim import Tape


def add(t: Tape, a, b, cin=None, carry_out=None):
    """a += b (+cin) mod 2^len(a); len(b) <= len(a).  len(a)-1 ANDs (+1 with carry_out),
    len(a)-1 transient carry wires.  If carry_out is a clean wire it receives the carry."""
    n, nb = len(a), len(b)
    assert nb <= n
    last = n if carry_out is not None else n - 1
    cs = [cin]                       # cs[i] = wire holding carry into bit i (None == 0)
    for i in range(last):
        c = cs[i]
        if i < nb:
            if c is None:
                tq = t.and_(a[i], b[i])
            else:
                t.cx(c, a[i]); t.cx(c, b[i])
                tq = t.and_(a[i], b[i])
                t.cx(c, tq)
        else:
            if c is None:
                tq = None
            else:
                tq = t.and_(a[i], c)   # incrementer: carry = a_i & c_i
        cs.append(tq)
    if carry_out is not None:
        if cs[n] is not None:
            t.cx(cs[n], carry_out)
    else:
        if nb == n:
            t.cx(b[n - 1], a[n - 1])
        if cs[n - 1] is not None:
            t.cx(cs[n - 1], a[n - 1])
    for i in reversed(range(last)):
        c, tq = cs[i], cs[i + 1]
        if i < nb:
            if c is None:
                t.unand(tq, a[i], b[i])
            else:
                t.cx(c, tq)
                t.unand(tq, a[i], b[i])
                t.cx(c, b[i])
            t.cx(b[i], a[i])           # a_i (^c) ^ b_i  -> sum bit
        else:
            if tq is not None:
                t.unand(tq, a[i], c)
            if c is not None:
                t.cx(c, a[i])


def sub(t: Tape, a, b):
    """a -= b mod 2^len(a)  (complement trick, same price as add)."""
    for q in a:
        t.x(q)
    add(t, a, b)
    for q in a:
        t.x(q)


def addsub(t: Tape, a, b, sgn):
    """a += b if sgn==0 else a -= b.  Free conditional complement around one adder."""
    for q in a:
        t.cx(sgn, q)
    add(t, a, b)
    for q in a:
        t.cx(sgn, q)


def ctrl_add(t: Tape, a, b, ctrl):
    """a += ctrl*b : len(b) ANDs for the gated addend (measured away) + adder."""
    g = [t.and_(ctrl, q) for q in b]
    add(t, a, g)
    for gq, q in zip(reversed(g), reversed(b)):
        t.unand(gq, ctrl, q)


def qrom_xor(t: Tape, addr, table, targets):
    """XOR table[address] into targets by unary iteration: 2^p - 2 ANDs (p=len(addr)>=2),
    p-1 transient wires.  table[j] is an int; bit i goes to targets[i]."""
    p = len(addr)

    def rec(level, prefix, ctrl):
        # ctrl: wire equal to [address top bits == prefix] (None at the root)
        if level < 0:
            v = table[prefix] if prefix < len(table) else 0
            for i, q in enumerate(targets):
                if (v >> i) & 1:
                    t.cx(ctrl, q)
            return
        bit = addr[level]
        if ctrl is None:
            t.x(bit); rec(level - 1, prefix << 1, bit); t.x(bit)
            rec(level - 1, (prefix << 1) | 1, bit)
            return
        hi = t.and_(ctrl, bit)                 # ctrl & bit
        rec(level - 1, (prefix << 1) | 1, hi)
        t.cx(ctrl, hi)                         # -> ctrl & ~bit
        rec(level - 1, prefix << 1, hi)
        t.cx(ctrl, hi)
        t.unand(hi, ctrl, bit)

    rec(p - 1, 0, None)
