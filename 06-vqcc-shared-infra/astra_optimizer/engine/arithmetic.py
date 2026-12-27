"""Reversible fixed point kernels. All lists put least significant bit first."""
from math import gcd


def cxcopy(c, a, b):
    for x, y in zip(a, b, strict=True):
        c.emit("CX", x, y)


def add(c, src, dst):
    """dst += src mod 2^n, even when src is shorter. Exactly n-1 ANDs.

    carry(a,b,c) = c xor ((a xor c) and (b xor c)). When a=0
    use b and c instead, then form the sum after erasing the carry.
    """
    if not src or len(src) > len(dst):
        raise ValueError("invalid add widths")
    carry = c.allocate(len(dst)-1)
    for i, t in enumerate(carry):
        if i >= len(src):
            c.emit("AND", carry[i-1], dst[i], t)
        else:
            if i:
                c.emit("CX", carry[i-1], src[i])
                c.emit("CX", carry[i-1], dst[i])
            c.emit("AND", src[i], dst[i], t)
            if i:
                c.emit("CX", carry[i-1], t)
    if carry:
        c.emit("CX", carry[-1], dst[-1])
    if len(src) == len(dst):
        c.emit("CX", src[-1], dst[-1])
    for i in reversed(range(len(carry))):
        if i >= len(src):
            c.emit("AND_DAG", carry[i-1], dst[i], carry[i])
            c.emit("CX", carry[i-1], dst[i])
        else:
            if i:
                c.emit("CX", carry[i-1], carry[i])
            c.emit("AND_DAG", src[i], dst[i], carry[i])
            if i:
                c.emit("CX", carry[i-1], src[i])
            c.emit("CX", src[i], dst[i])
    c.free(carry)


def product(c, a, u, drop=0):
    """Sum columns j>=drop of a*u. No carry from discarded columns.

    After u[0..i], the largest reachable value is less than
    2**(len(a)+i+1-drop). This bounds the ripple window for each row.
    """
    n = len(a) + len(u) - drop
    if n < 1:
        raise ValueError("empty product")
    out = c.allocate(n)
    first = True
    for i, bit in enumerate(u):
        row = a[max(0, drop-i):]
        if not row:
            continue
        lo = max(0, i-drop)
        if first:
            for j, x in enumerate(row):
                c.emit("AND", x, bit, out[lo+j])
            first = False
        else:
            mark = len(c.gates)
            tmp = c.allocate(len(row))
            for x, t in zip(row, tmp):
                c.emit("AND", x, bit, t)
            load = c.gates[mark:]
            add(c, tmp, out[lo:lo+len(row)+1])
            c.undo(load)
    return out


def cswap(c, ctl, a, b):
    c.emit("CX", a, b)
    c.emit("CCX", ctl, b, a)
    c.emit("CX", a, b)


def rotate(c, ctl, word, amount):
    """Controlled logical left rotate. Decompose each permutation cycle."""
    n = len(word)
    for start in range(gcd(amount, n)):
        j = (start + amount) % n
        while j != start:
            cswap(c, ctl, word[start], word[j])
            j = (j + amount) % n


def normalize(c, compact):
    """Shift the highest nonzero base-4 digit to the top, zero stays zero.

    Unary version keeps all leading-empty flags. Binary version collects
    their parity at each bit transition, then erases the entire prefix tree.
    """
    n = len(c.x)//2-1
    binary = c.allocate(n.bit_length()) if compact else []
    mark = len(c.gates)
    flags = []
    for i in range(n):
        a, b = c.x[-2*i-2:len(c.x)-2*i]
        c.emit("X", a)
        c.emit("X", b)
        p, = c.allocate()
        c.emit("AND", a, b, p)
        c.emit("X", b)
        c.emit("X", a)
        if flags:
            t, = c.allocate()
            c.emit("AND", flags[-1], p, t)
            flags.append(t)
        else:
            flags.append(p)
    if compact:
        prefixes = c.gates[mark:]
        for j, t in enumerate(binary):
            for f in flags[(1 << j)-1::1 << j]:
                c.emit("CX", f, t)
        c.undo(prefixes)
        shifts = [(t, 1 << j) for j, t in enumerate(binary)]
    else:
        shifts = [(t, 1) for t in flags]
    for ctl, s in shifts:
        rotate(c, ctl, c.x, 2*s)
    return shifts


def phase(c, result, shifts):
    """Normalized value at b fractional bits multiplied by 2^(CLZ4 - n_p)."""
    mark = len(c.gates)
    extended = result + c.allocate(len(c.x)//2-1)
    for ctl, s in shifts:
        rotate(c, ctl, extended, s)
    c.phase_gradient_add(extended[:-1])  # integer bit contributes a full turn
    c.undo(c.gates[mark:-1])
