# SPDX-License-Identifier: Apache-2.0
"""Reversible folding of the high magnitude digits."""
def fold(c, T, n):
    for w in T[-1 - n : -1]:
        c.cx(T[-1], w)
    return T[-1 - n : -1]
