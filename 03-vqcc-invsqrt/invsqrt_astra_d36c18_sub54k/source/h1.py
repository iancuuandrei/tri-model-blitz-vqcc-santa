# SPDX-License-Identifier: Apache-2.0
"""Signed pair expansion with a parity slot, modulo-1024 accumulator and a small carry decoder."""

from core import *

from hsearch import spec
from functools import lru_cache


def correction():
    return spec(8, 13, 4, -5, 0)


@lru_cache(None)
def tables():
    P = np.arange(-262144, 262144)
    T = P >> 7
    U = 2 * P + correction()[T + 2048]
    keep = (U < 524288) & (U >= -524288)
    U = U[keep]
    T = T[keep]
    Tp = U >> 8
    C = Tp - T
    assert np.all(((T ^ U) & 1) == 0)
    ret = []
    for bits, high, sig in ((1, 5, 1), (2, 3, 0)):
        outputs = []
        for h in (T, Tp):
            z = (h ^ (h >> 15)) >> (11 - high)
            outputs.append(
                (z << (bits + sig)) | (((U & 255) >> (8 - sig)) << bits) | (C & ((1 << bits) - 1))
            )
        n = high + sig + bits
        y = np.full(1 << n, -99)
        for t in outputs:
            y[t] = C >> bits
        for t in outputs:
            assert np.all(y[t] == (C >> bits))
        ret.append(y)
    return ret


def fold(c, T, n):
    for w in T[-1 - n : -1]:
        c.cx(T[-1], w)
    return T[-1 - n : -1]


def upper(c, T, lo, hi):
    from program import CP, json

    prog = json.loads((ROOT / "analysis/lift.json").read_text())
    CP.emit_acc(c, prog, lo + fold(c, T, 3), hi, len(c.free))
    fold(c, T, 3)


def cube(c, T, L):
    from stream import vadd

    z = T[-1]
    D, B, A = fold(c, T, 3)

    def source(j, t):
        if j == -1:
            c.cx(A, D)
            c.and_compute(B, D, t)
            c.cx(A, D)
            c.cx(A, t)
        if j == -2:
            c.and_compute(A, D, t)
        if j == -3:
            c.and_compute(A, B, t)

    for w in L:
        c.cx(z, w)
    vadd(c, [-1, -2, -3], L, None, source)
    for w in L:
        c.cx(z, w)
    c.cx(A, D)
    c.ccx(B, D, L[0])
    c.cx(A, D)
    c.cx(A, L[0])
    fold(c, T, 3)


def h1(c, P):
    c.tag("H1")
    T = P[7:]
    slot = c.alloc()[0]
    L = [slot] + P[:7]
    carry = c.alloc(2)
    # The least bit must be retained for all adds. Accumulate parity changes at the end.
    square_raw(c, T, L + carry)
    cube(c, T, L + carry)
    c.xor(slot, T[0])
    Z = [None] + T[::-1]
    for i in range(1, 7):
        c.xor(slot, Z[i], Z[13 - i])
    # z_1 xor z_12 is complemented, cancelling the odd offset -5
    c.tag("H1_LIFT")
    high = c.alloc(2)

    def populate():
        upper(c, T, carry, high)

    c.cx(T[0], slot)
    c.free_([slot])
    populate()
    # The lift computes floor(c/4)+1 in two bits. Subtract the bias
    # in the *operand* modulo four. Its signed extension is correct
    # except at c=8, when it denotes -8. c ranges from -1 to 8, so
    # the sign digit and not-c0 detect this case. Conditional complement
    # conjugates the adder to subtraction, giving +8 without an increment.
    c.x(high[0])
    c.cx(high[0],high[1])
    def direction():
        for w in T[1:]: c.cx(T[0],w)
        c.x(carry[0])
        c.ccx(carry[0],high[1],T[0])
        c.x(carry[0])
        for w in T[1:]: c.cx(T[0],w)
    direction()
    plus(c, carry + high + [high[1]] * (len(T)-4), T)
    direction()
    c.cx(high[0], high[1])
    c.x(high[0])
    c.reclaim([slot])
    c.xor(slot, T[0], carry[0])
    # Decode high bits on the updated word as well.
    start = len(c.ops)
    p, q = c.hmr(high[0]), c.hmr(high[1])

    def undo():
        c.xor(slot, T[0], carry[0])
        c.free_([slot])
        populate()
        c.z(high[0], p)
        c.z(high[1], q)
        c.reclaim([slot])
        c.xor(slot, T[0], carry[0])

    c.install(start, undo)
    c.free_(high)
    c.tag("H1_C1")

    def repair():
        z = fold(c, T, 5)
        from carry_emit import rebuild_c1
        rebuild_c1(c, [carry[0], L[7]] + z, carry[1])
        fold(c, T, 5)

    c.erase_later(carry[1], repair)
    c.xor(carry[0], slot, T[0])
    c.free_([carry[0]])
    return L + T


def square_raw(c, T, L):
    Z = [None] + T[::-1]
    c.flip(T[:-1])
    for i in range(1, 5):
        rowbits = [Z[j] for j in range(13 - i, i, -1)]
        for t in rowbits:
            c.cx(Z[i], t)
        row(c, None, rowbits, L, ONE if i <= 5 else None)
        for t in rowbits:
            c.cx(Z[i], t)
    # The last two triangular words share their three sign inputs.
    # With a=z5^z8, b=z5^z7, d=z5^z6 the original subtrahend
    # is a+2*b+4*d+(b^d)+1 = a + ~(b^d) + 2*d + 4*(b|d).
    # The bits of the RHS need just one transient product, with a as cin.
    a,b,d=Z[8],Z[7],Z[6]
    for t in (a,b,d):c.cx(Z[5],t)
    c.x(b);c.x(d)
    u=c.and_compute(b,d)
    c.x(u)
    c.x(d);c.cx(d,b)
    row(c,None,[b,d,u],L,a)
    c.cx(d,b);c.x(d)
    c.x(u);c.and_erase(b,d,u)
    c.x(d);c.x(b)
    for t in (a,b,d):c.cx(Z[5],t)
    c.flip(T[:-1])


if __name__ == "__main__":
    c = Tape(36)
    c.alloc(7)
    U = h1(c, list(range(19)))

    def init(s, x):
        s.set_word(range(19), x % 522216 - 261092)

    def ref(x):
        p = x % 522216 - 261092
        return [p * 2 + correction()[(p >> 7) + 2048]]

    print(c.summary())
    test(c, [U], ref, init)
