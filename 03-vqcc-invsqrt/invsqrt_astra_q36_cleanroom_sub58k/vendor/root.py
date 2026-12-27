# SPDX-License-Identifier: Apache-2.0
# Extracted root and centring stages of invsqrt_fc_g8.py. Imports narrowed. See NOTICE.
import invsqrt_fc_arith as A
ONE = A.ONE
def st_root(c, X, m):
    """W(p) = X[p + sh]; after: q_t stored as NOT q at W(t + m + 2) (t = 0..m-1), r_nr at W(0..m+2)."""
    sh = 2 * (10 - m)
    W = lambda p: X[p + sh]  # noqa: E731
    c.cx(W(2 * m), W(2 * m + 1))
    c.x(W(2 * m + 1))
    c.x(W(2 * m))
    for j in range(m - 1, -1, -1):
        tgt = [W(p) for p in range(2 * j, j + m + 3)]
        if j == m - 1:
            for t in tgt:
                c.x(t)
            A.add(c, [ONE, None, ONE], tgt)
            for t in tgt:
                c.x(t)
            continue
        sig = W(j + m + 3)
        cp = c.alloc(1)[0]
        c.cx(sig, cp)
        qsrc = [W(j + m + 3 + k) for k in range(0, m - 1 - j)]
        A.frame(c, sig, tgt)
        for w in qsrc:
            c.x(w)
        A.add(c, [ONE, cp] + qsrc + [ONE], tgt)
        for w in qsrc:
            c.x(w)
        A.frame(c, sig, tgt)
        c.cx(sig, cp)
        c.free_([cp])


def st_centre(c, X, m):
    """delta (22 - m bits, two's complement) on X[0 .. 21-m]; v (m bits, true form) on X[22-m .. 21]."""
    lo = 2 * (9 - m)
    cw = X[22 - m]
    tgt = X[lo:22 - m]
    cp = c.alloc(1)[0]
    c.cx(cw, cp)
    A.frame(c, cw, tgt)
    qs = [X[22 - m + t] for t in range(0, m)]
    for w in qs:
        c.x(w)
    A.add(c, [ONE, cp] + qs + [ONE], tgt)
    for w in qs:
        c.x(w)
    A.frame(c, cw, tgt)
    c.cx(cw, cp)
    c.free_([cp])
    for w in X[22 - m:22]:
        c.x(w)


