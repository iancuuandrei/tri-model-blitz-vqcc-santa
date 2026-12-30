# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC NORM + ROOT + CENTRE optimization track.
"""Drop-in Q = 36 (m = 7) NORM + ROOT + CENTRE front-start module.

Drop-in replacement for `architecture/q36_back_end/front_start_opt.py` with identical
`(F, delta, v)` interface, `c.rare = 35` transport, and exact `c.free` stack order.

Key improvement over `council58/skip`:
  - `nocp` `st_root` & `st_centre`: eliminates the redundant `cp` copy ancilla of `sig`/`cw`
    by toggling `c.x(sig)` directly around bit index `i = 2` inside `add_gidney_nocp`,
    and uses `direct_top` CCX on `CENTRE` (and optionally `ROOT j = 0`).
  - Drops `ROOT + CENTRE` peak live width from `36Q -> 35Q` (even WITH `c.rare` transported!)
    at `0.00 T` Toffoli overhead (`ROOT = 70.00 T`, `CENTRE = 18.00 T`) while reducing total
    CNOT/X gate count (no `cp` alloc/copy/uncompute/free across 7 adders x 2 directions).

Audited Q = 36, m = 7 cost breakdown (182.75 T arith + 0.25 T direct T = 183.00 T; ZERO affine_erase):
  - NORM   : 52.00 fwd (peak 35Q) + 42.75 rev (U7, peak 36Q) = 94.75 T (+ 0.25 T direct -T)
  - ROOT   : 35.00 fwd + 35.00 rev = 70.00 T (peak 35Q with c.rare, was 36Q)
  - CENTRE :  9.00 fwd +  9.00 rev = 18.00 T (peak 35Q with c.rare, was 36Q)
"""
from __future__ import annotations

import sys
from pathlib import Path

SKIP_ROOT = Path(__file__).resolve().parent.parent / "council58" / "skip"
for _p in (str(SKIP_ROOT), str(SKIP_ROOT / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import invsqrt_fc_arith as A  # noqa: E402
import norm_root as _norm_root  # noqa: E402


def add_gidney_nocp(c, sig: int, qsrc: list[int], tgt: list[int], direct_top: bool = False) -> None:
    """In-place Gidney adder for `src = [ONE, sig, ~sig, ~qsrc[1], ..., ~qsrc[-1], ONE, None...]`
    WITHOUT allocating a separate `cp` copy of `sig`.

    Saves 1 full ancilla qubit (and 2 CNOTs per call) by toggling `c.x(sig)` directly around
    bit index `i = 2` in both the carry-compute pass and the sum/carry-erase pass.
    `qsrc[0]` must be `sig`.
    """
    assert qsrc[0] == sig
    n = len(tgt)
    src = [A.ONE, sig, sig] + list(qsrc[1:]) + [A.ONE]
    src = src + [None] * (n - len(src))
    assert len(src) == n

    for w in qsrc[1:]:
        c.x(w)

    carries = [(None, "in")]
    upto = n - 1 - int(direct_top)
    for i in range(upto):
        if i == 2:
            c.x(sig)
        t, kind = A._maj_compute(c, src[i], tgt[i], carries[-1][0])
        carries.append((t, kind))
        if i == 2:
            c.x(sig)

    if direct_top:
        assert src[-2] == A.ONE and src[-1] is None
        b, d, z = tgt[-2], carries[-1][0], tgt[-1]
        assert isinstance(d, int)
        c.cx(b, z)
        c.cx(d, z)
        c.ccx(b, d, z)

    for i in range(upto, -1, -1):
        if i == 2:
            c.x(sig)
        A._sum_into(c, src[i], carries[i][0], tgt[i])
        if i == 2:
            c.x(sig)
        if i >= 1:
            t, kind = carries[i]
            if i - 1 == 2:
                c.x(sig)
            A._maj_erase(c, src[i - 1], tgt[i - 1], carries[i - 1][0], t, kind)
            if i - 1 == 2:
                c.x(sig)

    for w in qsrc[1:]:
        c.x(w)


def st_norm(c, X: list[int]) -> list[int]:
    """Normalize 22-bit X in place and return 4-bit scale register F (Q = 36, U7 5.75-T reverse)."""
    return _norm_root.st_norm(c, X)


def st_root(c, X: list[int], m: int = 7, direct_top_j0: bool = True) -> None:
    """Non-restoring m-bit binary square root on X[2*(10-m)..21] (cp-free, 35.00 T each way)."""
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
            A.add(c, [A.ONE, None, A.ONE], tgt)
            for t in tgt:
                c.x(t)
            continue
        sig = W(j + m + 3)
        qsrc = [W(j + m + 3 + k) for k in range(0, m - 1 - j)]
        A.frame(c, sig, tgt)
        add_gidney_nocp(c, sig, qsrc, tgt, direct_top=(direct_top_j0 and j == 0))
        A.frame(c, sig, tgt)


def st_centre(c, X: list[int], m: int = 7, direct_top: bool = True) -> None:
    """Center remainder into (22-m)-bit signed delta on X[0..21-m] and true-form v on X[22-m..21]
    (cp-free, 9.00 T each way, peak 35Q with c.rare)."""
    lo = 2 * (9 - m)
    cw = X[22 - m]
    tgt = X[lo : 22 - m]
    qs = [X[22 - m + t] for t in range(0, m)]
    A.frame(c, cw, tgt)
    add_gidney_nocp(c, cw, qs, tgt, direct_top=direct_top)
    A.frame(c, cw, tgt)
    for w in X[22 - m : 22]:
        c.x(w)


def front_start(c, m: int = 7):
    """Run NORM + nocp ROOT + nocp CENTRE on Q = 36 wires 0..21; return (F, delta, v)."""
    X = list(range(22))
    c.tag("NORM")
    F = st_norm(c, X)
    c.tag("ROOT")
    st_root(c, X, m, direct_top_j0=True)
    c.tag("CENTRE")
    st_centre(c, X, m, direct_top=True)
    return F, X[: 22 - m], X[22 - m :]
