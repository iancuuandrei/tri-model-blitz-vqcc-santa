# SPDX-License-Identifier: Apache-2.0
"""ROOT and CENTRE for m = 7 (own code; non-restoring root recurrence re-derived for n >> 6).

n on X[0..21]. W(p) = X[p + 6] holds Np = n >> 6 (16 bits). Non-restoring root, 8 digits (q7 = 1):
  rem7 = top pair - 1;  for j = 6..0: rem_j = 4 rem_{j+1} + pair_j - (4Q + 1) if rem_{j+1} >= 0 else + (4Q + 3),
  Q = 2Q + [rem_j >= 0].
In place: rem_j on W(2j .. j+9) (10 - j bits, sign at W(j+9) = NOT q_j); the frame control of step j is the sign of
rem_{j+1} on W(j+10).  After ROOT: X[0..5] = n & 63, W(0..9) = rem_0 (sign W(9) = NOT q0), W(10..15) = NOT q1..q6.
CENTRE: delta = n - (8Q + 4)^2 = R' - (64Q + 16) if rem_0 >= 0 else R' + (64Q + 48), R' = X[0..15] signed.
One framed add on X[4..14] (15-bit result; the frame X[15] is not touched); operand 64Q + 16 + 32 f.
After: X[0..14] = delta (15-bit signed), X[15..21] = NOT q0..q6, then X'ed: X[15..21] = q0..q6 = d's variable bits
(d = 2Q + 1 = 2^8 + sum q_i 2^(i+1) + 1).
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


def _W(X, p):
    return X[p + 6]


def _root_step_ops(X, j):
    W = lambda p: _W(X, p)  # noqa: E731
    if j == 6:
        T = [W(p) for p in range(12, 16)]
        A = [1, None, 1, None]          # 4*1 + 1 = 5, rem7 >= 0 always
        return None, T, A
    f = W(j + 10)
    T = [W(p) for p in range(2 * j, j + 10)]
    A = [1, (f, 0), (f, 1)] + [(W(i + 9), 1) for i in range(j + 2, 7)] + [1, None]
    assert len(A) == len(T), (j, len(A), len(T))
    return f, T, A


def root_forward(c, X):
    W = lambda p: _W(X, p)  # noqa: E731
    c.cx(W(14), W(15))
    c.x(W(15))
    c.x(W(14))
    for j in range(6, -1, -1):
        f, T, A = _root_step_ops(X, j)
        _frame0(c, f, T)
        R.add_clean(c, T, A)
        _frame0(c, f, T)


def root_undo(c, X):
    W = lambda p: _W(X, p)  # noqa: E731
    for j in range(0, 7):
        f, T, A = _root_step_ops(X, j)
        _frame0(c, f, T)
        R.add_undo(c, T, A)
        _frame0(c, f, T)
    c.x(W(14))
    c.x(W(15))
    c.cx(W(14), W(15))


def _centre_ops(X):
    f = X[15]
    T = [X[p] for p in range(4, 15)]
    # positions 4..14: [1, f, q0..q6, 1, 0]; q_t = NOT X[15 + t]
    A = [1, (f, 0)] + [(X[15 + t], 1) for t in range(7)] + [1, None]
    assert len(A) == len(T)
    return f, T, A


def centre_forward(c, X):
    f, T, A = _centre_ops(X)
    _frame0(c, f, T)
    R.add_clean(c, T, A)
    _frame0(c, f, T)
    for w in X[15:22]:
        c.x(w)


def centre_undo(c, X):
    for w in X[15:22]:
        c.x(w)
    f, T, A = _centre_ops(X)
    _frame0(c, f, T)
    R.add_undo(c, T, A)
    _frame0(c, f, T)
