# SPDX-License-Identifier: Apache-2.0
"""ROOT and CENTRE for m = 6 (own code; recurrence as in the family-C reference, re-derived for n >> 8).

n on X[0..21]. W(p) = X[p + 8] holds Np = n >> 8 (14 bits). Non-restoring root, 7 digits (q6 = 1):
  rem6 = top pair - 1; for j = 5..0: rem_j = 4 rem_{j+1} + pair_j - (4Q + 1) if rem_{j+1} >= 0 else + (4Q + 3).
In place: rem_j on W(2j .. j+8), sign of rem_{j+1} (= NOT q_{j+1}) on W(j+9) is the frame control.
After ROOT: X[0..7] = n & 255, W(0..8) = rem_0 (9-bit signed, sign W(8) = NOT q0), W(9..13) = NOT q1..q5.
CENTRE: delta = R' - (256Q + 64) if rem_0 >= 0 else R' + (256Q + 192), R' = X[0..16] signed; one framed add mod 2^16
on X[6..15] with frame control X[16]; operand 256Q + 64 + 128c. After: X[0..15] = delta (16-bit signed),
X[16..21] = NOT q0..q5; finally X'ed so X[16..21] = q0..q5 = d's variable bits a1..a6 (d = 2Q + 1).
All adds are clean (every carry held, no phase debt); the undo subtracts the same operands in reverse order.
"""
from __future__ import annotations

import rows as R


def _frame0(c, f, T):
    """complement T iff f == 0 (f a wire) / always when f is None (constant sign 0)."""
    for w in T:
        if f is not None:
            c.cx(f, w)
        c.x(w)


def _root_step_ops(X, j):
    W = lambda p: X[p + 8]  # noqa: E731
    if j == 5:
        T = [W(p) for p in range(10, 14)]
        A = [1, None, 1, None]
        return None, T, A
    f = W(j + 9)
    T = [W(p) for p in range(2 * j, j + 9)]
    A = [1, (f, 0), (f, 1)] + [(X[i + 16], 1) for i in range(j + 2, 6)] + [1, None]
    assert len(A) == len(T), (j, len(A), len(T))
    return f, T, A


def root_forward(c, X):
    W = lambda p: X[p + 8]  # noqa: E731
    c.cx(W(12), W(13))
    c.x(W(13))
    c.x(W(12))
    for j in range(5, -1, -1):
        f, T, A = _root_step_ops(X, j)
        _frame0(c, f, T)
        R.add_clean(c, T, A)
        _frame0(c, f, T)


def root_undo(c, X):
    W = lambda p: X[p + 8]  # noqa: E731
    for j in range(0, 6):
        f, T, A = _root_step_ops(X, j)
        _frame0(c, f, T)
        R.add_undo(c, T, A)
        _frame0(c, f, T)
    c.x(W(12))
    c.x(W(13))
    c.cx(W(12), W(13))


def _centre_ops(X):
    f = X[16]
    T = [X[p] for p in range(6, 16)]
    # positions 6..15: [1, c, q0..q5, 1, 0]; q_t = NOT X[16 + t]; c = X[16] (= NOT q0)
    A = [1, (f, 0)] + [(X[16 + t], 1) for t in range(6)] + [1, None]
    assert len(A) == len(T)
    return f, T, A


def centre_forward(c, X):
    f, T, A = _centre_ops(X)
    _frame0(c, f, T)
    R.add_clean(c, T, A)
    _frame0(c, f, T)
    for w in X[16:22]:
        c.x(w)


def centre_undo(c, X):
    for w in X[16:22]:
        c.x(w)
    f, T, A = _centre_ops(X)
    _frame0(c, f, T)
    R.add_undo(c, T, A)
    _frame0(c, f, T)
