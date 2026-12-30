# SPDX-License-Identifier: Apache-2.0
# Drop-in optimized m=6, F1=5 DIV1 replacement at Q=35 (architecture/o35_div1/).
# Preserves all upstream Apache-2.0 / third-party notices in LICENSE, NOTICE, LICENSES/.
"""Reversible drop-in replacement for council58/short_div1.build(c=None, retire=False).

Matches D (19-bit signed), v (6-bit), k (4-bit), retained low bits u&3 (when
retire=False), clean 6-wire exit (when retire=True), and exact adjoint / HMR
signs without monkeypatching any shared module.

Supported strategies (for reproducible ablation & benchmarking):
  - 'S1' : Optimal C=4 carry-pebbling schedules (L=11, L=12) + pay2 across DIV1.
  - 'S2' : S1 + early in-place carries & wire freeing on j=6, j=7, and j=8 (r[-5] freed).
  - 'S3a': S2 + bundled j=7,8 reverse freeing both r[-4] and r[-5] before j=8 adder (C=5).
  - 'S3c': S2 + bundled j=7,8 reverse freeing r[-4] inside j=8, keeping w1 on r[-5] (C=4).
  - 'S4' : S3c + bundled tail replay (j=16..18 + retire, 4 kept carries).
  - 'S5a': S4 + 2-AND direct R^(9) synthesis in retire (4 kept carries).
  - 'S5b': S3c + 2-AND direct R^(9) + no-update j=18 + 3 kept carries (default best).
"""
from __future__ import annotations

import functools
import sys
from pathlib import Path

try:
    import core
    from stream import splice
except ImportError:
    _ENG = Path(__file__).resolve().parent.parent / "council58" / "engine"
    if str(_ENG) not in sys.path:
        sys.path.insert(0, str(_ENG))
    if str(_ENG / "vendor") not in sys.path:
        sys.path.insert(0, str(_ENG / "vendor"))
    import core
    from stream import splice

ONE = core.ONE
NW = core.NW


# =====================================================================
# 1. Self-contained optimal carry-pebbling engine (no shared monkeypatch)
# =====================================================================

def _narrow_path_opt(L: int, C: int):
    """Exact optimal carry-pebbling move lists for regimes beyond NW.sched(L, C),
    specifically (L=11, C=4) at 15.75 T and (L=12, C=4) at 17.50 T (with pay2 + CREDIT)."""
    if C == 4 and L == 11:
        return (
            ("place", 1), ("place", 2), ("place", 3), ("place", 4),
            ("remove", 3), ("remove", 2), ("remove", 1),
            ("place", 5), ("place", 6), ("remove", 5),
            ("place", 7), ("place", 8), ("remove", 7),
            ("ghost", 6),
            ("place", 9), ("place", 10), ("remove", 9),
            ("place", 11), ("top",), ("remove", 11),
            ("ghost", 10),
            ("ghost", 8),
            ("ghost", 4),
        )
    if C == 4 and L == 12:
        return (
            ("place", 1), ("place", 2), ("place", 3), ("place", 4),
            ("remove", 3), ("remove", 2), ("remove", 1),
            ("place", 5), ("place", 6), ("place", 7), ("remove", 6), ("remove", 5),
            ("place", 8), ("place", 9), ("remove", 8),
            ("ghost", 7),
            ("place", 10), ("place", 11), ("remove", 10),
            ("place", 12), ("top",), ("remove", 12),
            ("ghost", 11),
            ("ghost", 9),
            ("ghost", 4),
        )
    return NW.narrow_path(L, C)


@functools.lru_cache(maxsize=None)
def _plan_opt(L: int, C: int):
    """Best carry schedule for L non-free carries in C clean wires."""
    sizes, _ = NW.sched(L, C)
    if sizes is not None:
        return tuple(NW._moves_from_sizes(L, sizes))
    mv = _narrow_path_opt(L, C)
    if mv is not None:
        return tuple(mv)
    return None


def _run_moves_opt(L: int, C: int, moves, ops):
    """Execute carry-pebbling moves with pay2 checked BEFORE wire-budget pebbling
    so pay2 saves both 1 wire (need-1 instead of need) and 1 HMR pair."""
    present = set()
    pending = {}
    placed = set()

    def anchor(g):
        below = [p for p in present if p < g]
        return max(below) if below else 0

    def flush(leaving):
        for g in sorted(pending, reverse=True):
            a = anchor(g)
            if a != leaving:
                continue
            need = g - a - 1
            use_pay2 = ("pay2" in ops and need >= 1 and (g - 1) not in pending)
            if use_pay2 and len(present) + (need - 1) <= C:
                pmv = (
                    tuple(("place", r) for r in range(1, need))
                    + (("pay2",),)
                    + tuple(("remove", r) for r in range(need - 1, 0, -1))
                )
            elif len(present) + need <= C:
                pmv = (
                    tuple(("place", r) for r in range(1, need + 1))
                    + (("repay",),)
                    + tuple(("remove", r) for r in range(need, 0, -1))
                )
                if use_pay2 and pmv[need - 1 : need + 2] == (("place", need), ("repay",), ("remove", need)):
                    pmv = pmv[: need - 1] + (("pay2",),) + pmv[need + 2 :]
            else:
                pm = NW._peb(need, C - len(present))
                if pm is None:
                    return False
                _, pmv = pm
                if use_pay2 and len(pmv) >= need + 2 and pmv[need - 1 : need + 2] == (("place", need), ("repay",), ("remove", need)):
                    pmv = pmv[: need - 1] + (("pay2",),) + pmv[need + 2 :]

            b = pending[g]
            if "mark" in ops:
                ops["mark"](("CBEG", b))
            paid = set()
            for m_ in pmv:
                if m_[0] == "place":
                    k = a + m_[1]
                    ops["place"](k, False, b)
                    if k in pending and anchor(k) == a and k not in paid and "credit" in ops:
                        ops["credit"](k, pending[k], b)
                        paid.add(k)
                elif m_[0] == "remove":
                    ops["remove"](a + m_[1], b)
                elif m_[0] == "pay2":
                    ops["pay2"](g, b)
                else:
                    ops["repay"](g, b)
            if "mark" in ops:
                ops["mark"](("CEND", b))
            del pending[g]
        return True

    for mv in moves:
        if mv[0] == "place":
            k = mv[1]
            assert k - 1 == 0 or (k - 1) in present
            present.add(k)
            assert len(present) <= C
            first = k not in placed
            placed.add(k)
            ops["place"](k, first, None)
        elif mv[0] == "top":
            assert L == 0 or L in present
            ops["top"]()
        else:
            k = mv[1]
            assert flush(k), f"flush failed at k={k}, L={L}, C={C}"
            if mv[0] == "remove":
                assert k - 1 == 0 or (k - 1) in present
                ops["remove"](k, None)
                present.discard(k)
            else:
                b = ops["ghost"](k)
                present.discard(k)
                if b is not None:
                    pending[k] = b
    assert flush(0), f"final flush failed L={L}, C={C}"
    assert not present and not pending and len(placed) == L


def game_add_opt(c, src, tgt, cin, debts, C, *, use_pay2=True):
    """Self-contained s-form reverse adder with pay2 and generalized C=4 schedules."""
    n = len(tgt)
    src = list(src) + [None] * (n - len(src))
    if n == 0:
        return
    carry = {0: NW._lit(cin)}
    if n == 1:
        NW._xor_src(c, src[0], tgt[0])
        NW._xor_lit(c, carry[0], tgt[0])
        return

    def write_sum(r):
        NW._xor_src(c, src[r], tgt[r])
        NW._xor_lit(c, carry[r], tgt[r])

    write_sum(0)
    F = 0
    while F + 1 <= n - 2:
        f = NW._form_s(src[F], tgt[F], carry[F])
        if f[0] == "and":
            break
        carry[F + 1] = ("k", f[1]) if f[0] == "const" else ("w", f[1], f[2])
        F += 1
        write_sum(F)
    L = n - 2 - F
    fresh = set()

    def place(r, first, cond=None):
        f = NW._form_s(src[r - 1], tgt[r - 1], carry[r - 1])
        assert f[0] == "and"
        _, xw, yw, ops = f
        t = c.alloc(1)[0]
        NW._emit(c, ops)
        if cond is None:
            c.and_compute(xw, yw, t)
        else:
            c.cand_compute(xw, yw, t, cond)
        NW._emit(c, ops[::-1])
        NW._xor_lit(c, carry[r - 1], t, cond)
        carry[r] = ("w", t, 0)
        fresh.add(r)
        if first:
            write_sum(r)
            if r in debts:
                c.z(t, debts[r])

    def remove(r, cond=None):
        t = carry[r][1]
        NW._xor_lit(c, carry[r - 1], t, cond)
        f = NW._form_s(src[r - 1], tgt[r - 1], carry[r - 1])
        _, xw, yw, ops = f
        NW._emit(c, ops)
        if cond is None:
            c.and_erase(xw, yw, t)
        else:
            c.cand_erase(xw, yw, t, cond)
            c.free_([t])
        NW._emit(c, ops[::-1])
        del carry[r]
        fresh.discard(r)

    def ghost(r):
        t = carry[r][1]
        g = c.hmr(t)
        c.free_([t])
        del carry[r]
        fresh.discard(r)
        return g

    def repay(r, g, lo=None):
        if lo is None:
            lo = carry[r - 1]
        if lo[0] == "k":
            if lo[1]:
                c.neg(g)
        else:
            c.z(lo[1], g)
            if lo[2]:
                c.neg(g)
        f = NW._form_s(src[r - 1], tgt[r - 1], lo)
        _, xw, yw, ops = f
        NW._emit(c, ops)
        c.cz(xw, yw, g)
        NW._emit(c, ops[::-1])

    def pay2(r, g):
        lo = carry[r - 2]
        repay(r, g, lo)
        a, t = src[r - 1], tgt[r - 1]
        _, x, y, ops = NW._form_s(src[r - 2], tgt[r - 2], lo)
        NW._xor_src(c, a, t)
        c.x(t)
        NW._emit(c, ops)
        c.ccz(x, y, t, g)
        NW._emit(c, ops[::-1])
        c.x(t)
        NW._xor_src(c, a, t)

    def top():
        tw = tgt[n - 1]
        f = NW._form_s(src[n - 2], tgt[n - 2], carry[n - 2])
        if f[0] == "const":
            if f[1]:
                c.x(tw)
        elif f[0] == "alias":
            c.cx(f[1], tw)
            if f[2]:
                c.x(tw)
        else:
            _, xw, yw, ops = f
            NW._emit(c, ops)
            c.ccx(xw, yw, tw)
            NW._emit(c, ops[::-1])
            NW._xor_lit(c, carry[n - 2], tw)
        NW._xor_src(c, src[n - 1], tw)

    moves = _plan_opt(L, C)
    if moves is None:
        raise ValueError(f"game_add_opt: no schedule for L={L} at C={C}")
    cb = {
        "place": lambda k, first, cond: place(F + k, first, cond),
        "remove": lambda k, cond: remove(F + k, cond),
        "ghost": lambda k: ghost(F + k),
        "repay": lambda k, b: repay(F + k, b),
        "top": top,
        "credit": lambda k, l, h: c.ops.append(("CREDIT", carry[F + k][1], l, h)),
        "mark": lambda m: c.ops.append(m),
    }
    if use_pay2:
        cb["pay2"] = lambda k, b: pay2(F + k, b)
    _run_moves_opt(L, C, moves, cb)
    assert not fresh


def plus_opt(c, src, tgt, cin=None, *, use_pay2=True):
    """Drop-in replacement for core.plus using game_add_opt with pay2 & C=4 optimal schedules."""
    if not tgt:
        return
    src = (list(src) + [None] * len(tgt))[: len(tgt)]
    n = len(tgt)
    if n == 1:
        c.xor(tgt[0], src[0], cin)
        return
    L = max(0, n - 2 - NW.free_prefix(src, n, cin))
    bank = c.free + c.extra
    C = len(bank)
    start = len(c.ops)
    debts = NW.fwd(c, src, tgt, cin)

    def inverse():
        c.flip(tgt)
        if L == 0:
            NW.fwd(c, src, tgt, cin)
        else:
            game_add_opt(c, src, tgt, cin, debts, C, use_pay2=use_pay2)
        c.flip(tgt)

    c.install(start, inverse, bank)
    f = c.ops[start:]
    c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), C,
                   c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


# =====================================================================
# 2. Small gate-level MAJ helpers (in-place / clean-wire / CCX into dst)
# =====================================================================

def _maj_andc(c, a, b, cin, dst=None):
    """Compute dst (clean 0) <- MAJ(a, b, cin) where a, b, cin are distinct wire ints."""
    if dst is None:
        dst = c.alloc(1)[0]
    c.cx(cin, a); c.cx(cin, b)
    c.and_compute(a, b, dst)
    c.cx(cin, dst)
    c.cx(cin, b); c.cx(cin, a)
    return dst


def _maj_ande(c, a, b, cin, dst, free=True):
    """Erase dst = MAJ(a, b, cin) via and_erase (0 T)."""
    c.cx(cin, dst)
    c.cx(cin, a); c.cx(cin, b)
    c.and_erase(a, b, dst, free=free)
    c.cx(cin, b); c.cx(cin, a)


def _maj_ccx(c, a, b, cin, dst):
    """dst ^= MAJ(a, b, cin) using 1 CCX (no clean wires)."""
    c.cx(cin, a); c.cx(cin, b)
    c.ccx(a, b, dst)
    c.cx(cin, dst)
    c.cx(cin, b); c.cx(cin, a)


# =====================================================================
# 3. Optimized DIV1 builder (supports S1, S2, S3a, S3c, S4, S5a, S5b)
# =====================================================================

def build(c=None, retire=False, strategy="S5b"):
    """Optimized drop-in replacement for short_div1.build(c=None, retire=False).

    Parameters
    ----------
    c : core.Tape or None
        35-wire tape with wires 0..15 = delta, 16..21 = v, 22..25 = k, and 9 clean wires.
    retire : bool
        If False, retain [r[-5], r[-4]] (holding u & 3), leaving 4 clean wires.
        If True, measure/retire [r[-5], r[-4]] with exact inverse restoration, leaving 6 clean wires.
    strategy : str
        One of 'S1', 'S2', 'S3a', 'S3c', 'S4', 'S5a', 'S5b' (default 'S5b').

    Returns
    -------
    (c, D_wires, left_wires) matching short_div1.build exactly.
    """
    assert strategy in ("S1", "S2", "S3a", "S3c", "S4", "S5a", "S5b"), strategy
    if c is None:
        c = core.Tape(35)
        c.reclaim(range(22, 26))
    c.tag("D1")
    r = dict(enumerate(range(16)))
    v = list(range(16, 22))
    sig = {}

    def dig(j, k):
        if k == 14 - j:
            return ONE
        t = k + j - 8
        return v[t] if t >= 0 else sig.get(-t)

    # Helper: replay single row j on 2-bit low register [r[-5], r[-4]] (2 T for j<=16, 1 T for j>=17)
    def replay_step(j, low):
        a = sig[j]
        src = [dig(j, -5), dig(j, -4)]
        neg = [dig(j, k) for k in (-5, -4) if k < 8 - j]
        for w in low:
            c.xor(w, ONE, a)
        c.flip(neg)
        if j <= 16:
            x, y = dig(j, -7), dig(j, -6)
            flip = [dig(j, k) for k in (-7, -6) if k + j < 8]
            c.flip(flip)
            ref = sig[7]
            one = ONE if ref in flip else None
            # Compute cb = x ^ ((x ^ y) & (a ^ ref ^ one))
            c.xor(a, ref, one)
            c.cx(x, y)
            cb = c.and_compute(a, y)
            c.cx(x, y)
            c.xor(a, ref, one)
            c.cx(x, cb)
            # Add src[0], cb into low[0], carry into low[1], add src[1] into low[1]
            _maj_ccx(c, src[0], low[0], cb, low[1])
            c.xor(low[1], src[1])
            c.xor(low[0], src[0], cb)
            # Erase cb
            c.cx(x, cb)
            c.xor(a, ref, one)
            c.cx(x, y)
            c.and_erase(a, y, cb)
            c.cx(x, y)
            c.xor(a, ref, one)
            c.flip(flip)
        else:
            cin = dig(j, -6)
            _maj_ccx(c, src[0], low[0], cin, low[1])
            c.xor(low[1], src[1])
            c.xor(low[0], src[0], cin)
        c.flip(neg)
        for w in low:
            c.xor(w, ONE, a)

    # -----------------------------------------------------------------
    # Rows j = 1..5 (same forward/reverse structure, with pay2 enabled!)
    # -----------------------------------------------------------------
    for j in range(1, 6):
        a = sig[j] = r[16 - j]
        pos = {4: 1, 5: 0}.get(j, max(-5, 6 - 2 * j))
        tgt = [r[i] for i in range(pos, 16 - j)]
        src = [dig(j, k) for k in range(pos, 15 - j)] + [None]
        for w in tgt:
            c.xor(w, ONE, a)
        if j <= 3:
            src[:3] = [ONE, -1, -2]
            neg = [t for t in src if isinstance(t, int) and t >= 0 and t in sig.values()]
            c.flip(neg)
            start = len(c.ops)
            blk = len(c.blocks)
            plus_opt(c, src, tgt)
            def emit(slot, w):
                if slot == -2:
                    c.x(w)
            assert c.ops[start][0] == "BBEG"
            c.ops[start + 1 : -1] = splice(c, c.ops[start + 1 : -1], {-1, -2}, a, emit)
            c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, a, emit)
            c.flip(neg)
        else:
            neg = [dig(j, k) for k in range(pos, 8 - j)]
            cin = dig(j, pos - 1)
            c.flip(neg + [cin])
            plus_opt(c, src, tgt, cin)
            c.flip(neg + [cin])
        for w in tgt:
            c.xor(w, ONE, a)

    # -----------------------------------------------------------------
    # Rows j = 6, 7, 8
    # -----------------------------------------------------------------
    if strategy == "S1":
        # Exact baseline structure for j=6,7,8, only upgrading core.plus -> plus_opt!
        for j in (6, 7, 8):
            a = sig[j] = r[16 - j]
            pos = {6: -2, 7: -4, 8: -5}[j]
            for k in range(-1, pos - 1, -1):
                if k not in r:
                    r[k] = c.alloc()[0]
            if j == 6:
                c.xor(r[-1], ONE, sig[4], sig[5])
                c.x(r[-2])
            elif j == 7:
                c.cx(sig[5], r[-3]); c.cx(sig[6], r[-4])
            elif j == 8:
                c.xor(r[-5], ONE, sig[7])
            tgt = [r[i] for i in range(pos, 16 - j)]
            src = [dig(j, k) for k in range(pos, 15 - j)] + [None]
            for w in tgt:
                c.xor(w, ONE, a)
            neg = [dig(j, k) for k in range(pos, 8 - j)]
            c.flip(neg)
            if j == 6:
                c.x(sig[5])
                cin = c.and_compute(a, sig[5])
                plus_opt(c, src, tgt, cin)
                c.and_erase(a, sig[5], cin)
                c.x(sig[5])
            elif j == 7:
                c.x(a); cin = c.and_compute(a, sig[6]); c.x(cin)
                plus_opt(c, src, tgt, cin)
                c.x(cin); c.and_erase(a, sig[6], cin); c.x(a)
            else:
                x, y = dig(j, -7), dig(j, -6)
                flip = [dig(j, k) for k in (-7, -6) if k + j < 8]
                c.flip(flip)
                ref = sig[7]; one = ONE if ref in flip else None
                c.xor(a, x, ref, one)
                plus_opt(c, [x] + src, [y] + tgt, a)
                c.xor(a, x, ref, one)
                c.xor(y, a, ref, one)
                c.flip(flip)
            c.flip(neg)
            for w in tgt:
                c.xor(w, ONE, a)
    else:
        # ---- Optimized j = 6 (12.0 fwd / 11.0 rev, -3.0 T vs baseline!) ----
        a6 = sig[6] = r[10]
        s5, s4, s3 = sig[5], sig[4], sig[3]
        start6 = len(c.ops)
        r[-1] = c.alloc()[0]
        r[-2] = c.alloc()[0]
        rm1, rm2 = r[-1], r[-2]
        # Forward j=6:
        # 1) rm2 = s6 & ~s5
        c.x(s5); c.and_compute(a6, s5, rm2); c.x(s5)
        # 2) rm1 = c1(j=6) = rm2 ^ (~s4 & (s6 ^ rm2))
        c.x(s4); c.cx(rm2, a6); c.and_compute(s4, a6, rm1); c.cx(rm2, a6); c.x(s4); c.cx(rm2, rm1)
        # 3) w2 = c2(j=6) = MAJ(~s3, s4^s5^s6, rm1)
        c.x(s3); c.cx(s5, s4); c.cx(a6, s4)
        w2 = _maj_andc(c, s3, s4, rm1)
        c.cx(a6, s4); c.cx(s5, s4); c.x(s3)
        # 4) Finalize rm2 = s4 ^ (s6 & ~s5), rm1 = s3 ^ s4 ^ s5 ^ c1(j=6)
        c.cx(s4, rm2)
        c.xor(rm1, s3, s4, s5)
        # 5) Upper adder r[0..9] (n=10) with cin = w2
        tgt6_hi = [r[i] for i in range(0, 10)]
        src6_hi = [dig(6, k) for k in range(0, 9)] + [None]
        neg6_hi = [dig(6, k) for k in range(0, 2)]  # sig[2], sig[1]
        for w in tgt6_hi:
            c.xor(w, ONE, a6)
        c.flip(neg6_hi)
        d6 = NW.fwd(c, src6_hi, tgt6_hi, w2)
        d6_c2 = c.hmr(w2)
        c.free_([w2])
        c.flip(neg6_hi)
        for w in tgt6_hi:
            c.xor(w, ONE, a6)

        def undo_j6():
            # Entry: rm1, rm2 live (free=7). Exit: rm1, rm2 freed (free=9)!
            c.cx(s4, rm2)               # rm2 = s6 & ~s5
            c.xor(rm1, s3, s4, s5)      # rm1 = c1(j=6)
            c.x(s3); c.cx(s5, s4); c.cx(a6, s4)
            w2_r = _maj_andc(c, s3, s4, rm1)
            c.cx(a6, s4); c.cx(s5, s4); c.x(s3)
            c.z(w2_r, d6_c2)
            for w in tgt6_hi:
                c.xor(w, ONE, a6)
            c.flip(neg6_hi)
            c.flip(tgt6_hi)
            game_add_opt(c, src6_hi, tgt6_hi, w2_r, d6, len(c.free))
            c.flip(tgt6_hi)
            c.flip(neg6_hi)
            for w in tgt6_hi:
                c.xor(w, ONE, a6)
            c.x(s3); c.cx(s5, s4); c.cx(a6, s4)
            _maj_ande(c, s3, s4, rm1, w2_r)
            c.cx(a6, s4); c.cx(s5, s4); c.x(s3)
            # Erase rm1 = c1(j=6) using rm2 (0 T) and free rm1
            c.cx(rm2, rm1); c.x(s4); c.cx(rm2, a6); c.and_erase(s4, a6, rm1); c.cx(rm2, a6); c.x(s4)
            # Erase rm2 = s6 & ~s5 (0 T) and free rm2
            c.x(s5); c.and_erase(a6, s5, rm2); c.x(s5)

        c.install(start6, undo_j6)

        # ---- Optimized j = 7 and j = 8 ----
        a7 = sig[7] = r[9]
        a8 = sig[8] = r[8]

        def emit_j7_fwd():
            r[-3] = c.alloc()[0]
            r[-4] = c.alloc()[0]
            rm3, rm4 = r[-3], r[-4]
            # 1) rm4 = ~s6 & s7
            c.x(a6); c.and_compute(a6, a7, rm4); c.x(a6)
            # 2) rm3 = c1(j=7) = (1 ^ s6 ^ s7) ^ (~s5 & rm4)
            c.x(s5); c.and_compute(s5, rm4, rm3); c.x(s5); c.xor(rm3, ONE, a6, a7)
            # 3) Finalize rm4 = s5 ^ (s6 & s7) = rm4 ^ s5 ^ s7
            c.xor(rm4, s5, a7)
            # 4) w2_7 = c2(j=7) = MAJ(~s4, 1^s7^s5, rm3)
            c.x(s4); c.x(s5); c.cx(a7, s5)
            w2_7 = _maj_andc(c, s4, s5, rm3)
            c.cx(a7, s5); c.x(s5); c.x(s4)
            # 5) Finalize rm3 = (~s4) ^ s5 ^ c1(j=7)
            c.xor(rm3, ONE, s4, s5)
            # 6) Upper adder r[-2..8] (n=11) with cin = w2_7
            tgt7_hi = [r[i] for i in range(-2, 9)]
            src7_hi = [dig(7, k) for k in range(-2, 8)] + [None]
            neg7_hi = [dig(7, k) for k in range(-2, 1)]  # sig[3], sig[2], sig[1]
            for w in tgt7_hi:
                c.xor(w, ONE, a7)
            c.flip(neg7_hi)
            d7 = NW.fwd(c, src7_hi, tgt7_hi, w2_7)
            d7_c2 = c.hmr(w2_7)
            c.free_([w2_7])
            c.flip(neg7_hi)
            for w in tgt7_hi:
                c.xor(w, ONE, a7)
            return tgt7_hi, src7_hi, neg7_hi, d7, d7_c2

        def emit_j7_rev_body(tgt7_hi, src7_hi, neg7_hi, d7, d7_c2, *, rm4_already_freed):
            rm3, rm4, rm2 = r[-3], r[-4], r[-2]
            if not rm4_already_freed:
                c.cx(s5, rm4)
                c.and_erase(a6, a7, rm4)
            # rm3 -> c1(j=7) in-place (0 T, free=6)
            c.xor(rm3, ONE, s4, s5)
            c.x(s4); c.x(s5); c.cx(a7, s5)
            w2_7 = _maj_andc(c, s4, s5, rm3)
            c.cx(a7, s5); c.x(s5); c.x(s4)
            c.z(w2_7, d7_c2)
            for w in tgt7_hi:
                c.xor(w, ONE, a7)
            c.flip(neg7_hi)
            c.flip(tgt7_hi)
            game_add_opt(c, src7_hi, tgt7_hi, w2_7, d7, len(c.free))
            c.flip(tgt7_hi)
            c.flip(neg7_hi)
            for w in tgt7_hi:
                c.xor(w, ONE, a7)
            c.x(s4); c.x(s5); c.cx(a7, s5)
            _maj_ande(c, s4, s5, rm3, w2_7)
            c.cx(a7, s5); c.x(s5); c.x(s4)
            # Now rm2 holds r[-2]_after_6 = s4 ^ (s6 & ~s5).
            # Exact Clifford erasure of rm3 = c1(j=7) = 1 ^ s6 ^ s7*(s4 ^ s5 ^ rm2) (0 T!):
            m_c1 = c.hmr(rm3)
            c.free_([rm3])
            c.neg(m_c1)
            c.z(a6, m_c1)
            c.cz(a7, s4, m_c1)
            c.cz(a7, s5, m_c1)
            c.cz(a7, rm2, m_c1)

        if strategy == "S2":
            # Separate j=7 (13.0 rev) and j=8 (15.5 rev: frees r[-5] only, L=10 C=4 + CCZ c2)
            start7 = len(c.ops)
            j7_data = emit_j7_fwd()
            c.install(start7, lambda: emit_j7_rev_body(*j7_data, rm4_already_freed=False))

            start8 = len(c.ops)
            r[-5] = c.alloc()[0]
            rm5, rm4 = r[-5], r[-4]
            # Forward j=8 (step c1 onto rm5, c2 onto w_c2, upper r[-4..7] n=12)
            c.cx(a7, a6); c.cx(a7, a8); c.and_compute(a6, a8, rm5); c.cx(a7, a8); c.cx(a7, a6)
            c.xor(rm5, ONE, a7)  # c1(j=8)
            c.x(s5); c.cx(a7, a8)
            w_c2 = _maj_andc(c, s5, a8, rm5)
            c.cx(a7, a8); c.x(s5)
            c.xor(rm5, s5, a7)  # r[-5]_after_8 = 1 ^ s5 ^ w1
            tgt8_hi = [r[i] for i in range(-4, 8)]
            src8_hi = [dig(8, k) for k in range(-4, 7)] + [None]
            neg8_hi = [dig(8, k) for k in range(-4, 0)]  # sig[4], sig[3], sig[2], sig[1]
            for w in tgt8_hi:
                c.xor(w, ONE, a8)
            c.flip(neg8_hi)
            d8 = NW.fwd(c, src8_hi, tgt8_hi, w_c2)
            d8_c2 = c.hmr(w_c2)
            c.free_([w_c2])
            c.flip(neg8_hi)
            for w in tgt8_hi:
                c.xor(w, ONE, a8)

            def undo_j8_s2():
                # Entry: rm5, rm4 live (free=4). Exit: rm5 freed (free=5), rm4 restored!
                c.xor(rm5, s5, a7)  # rm5 = c1(j=8)
                c.x(s5); c.cx(a7, a8)
                wc2 = _maj_andc(c, s5, a8, rm5)
                c.cx(a7, a8); c.x(s5)
                c.z(wc2, d8_c2)
                # Erase rm5 = c1(j=8) = 1 ^ s7 ^ w1 via and_erase(w1) (0 T, free=4!)
                c.xor(rm5, ONE, a7)
                c.cx(a7, a6); c.cx(a7, a8); c.and_erase(a6, a8, rm5); c.cx(a7, a8); c.cx(a7, a6)
                for w in tgt8_hi:
                    c.xor(w, ONE, a8)
                c.flip(neg8_hi)
                c.flip(tgt8_hi)
                game_add_opt(c, src8_hi, tgt8_hi, wc2, d8, len(c.free))
                c.flip(tgt8_hi)
                c.flip(neg8_hi)
                for w in tgt8_hi:
                    c.xor(w, ONE, a8)
                # Erase wc2 = c2(j=8) = CCZ(s5, s6^s7, s7^s8) ^ 1 ^ s5 ^ s5*s8 ^ s7*s8 (0.5 T)
                m2 = c.hmr(wc2)
                c.free_([wc2])
                c.neg(m2); c.z(s5, m2); c.cz(s5, a8, m2); c.cz(a7, a8, m2)
                c.cx(a7, a6); c.cx(a7, a8)
                c.ccz(s5, a6, a8, m2)
                c.cx(a7, a8); c.cx(a7, a6)

            c.install(start8, undo_j8_s2)
        else:
            # Bundled j=7 + j=8 reverse (S3a / S3c / S4 / S5a / S5b): j=8 drops to 15.0 T!
            start78 = len(c.ops)
            j7_data = emit_j7_fwd()

            # Forward j=8: compute rm5=w1, w_c2=c2, w_c3=c3, and_erase(w_c2), upper r[-3..7] (13.0 T)
            r[-5] = c.alloc()[0]
            rm5, rm4 = r[-5], r[-4]
            c.cx(a7, a6); c.cx(a7, a8); c.and_compute(a6, a8, rm5); c.cx(a7, a8); c.cx(a7, a6)
            c.xor(rm5, ONE, a7)  # rm5 = c1(j=8)
            c.x(s5); c.cx(a7, a8)
            w_c2 = _maj_andc(c, s5, a8, rm5)
            c.cx(a7, a8); c.x(s5)
            c.xor(rm4, ONE, a8)  # frame rm4 by ~s8
            c.x(s4)
            w_c3 = _maj_andc(c, s4, rm4, w_c2)
            c.x(s4)
            c.xor(rm4, s4, a8, w_c2)  # update & unframe rm4 -> r[-4]_after_8
            # and_erase(w_c2) using rm5 = c1(j=8) (0 T, no d8[2] debt!)
            c.x(s5); c.cx(a7, a8)
            _maj_ande(c, s5, a8, rm5, w_c2)
            c.cx(a7, a8); c.x(s5)
            c.xor(rm5, s5, a7)  # rm5 = 1 ^ s5 ^ w1 = r[-5]_after_8

            tgt8_hi = [r[i] for i in range(-3, 8)]
            src8_hi = [dig(8, k) for k in range(-3, 7)] + [None]
            neg8_hi = [dig(8, k) for k in range(-3, 0)]  # sig[3], sig[2], sig[1]
            for w in tgt8_hi:
                c.xor(w, ONE, a8)
            c.flip(neg8_hi)
            d8 = NW.fwd(c, src8_hi, tgt8_hi, w_c3)
            d8_c3 = c.hmr(w_c3)
            c.free_([w_c3])
            c.flip(neg8_hi)
            for w in tgt8_hi:
                c.xor(w, ONE, a8)

            def undo_j78():
                # Entry: rm5, rm4, rm3, rm2, rm1 live (free=4). Exit: rm5, rm4, rm3 freed (free=7)!
                # 1) rm5 -> c1(j=8)
                c.xor(rm5, s5, a7)
                # 2) Compute wc2 = c2(j=8) (1 T, free=3)
                c.x(s5); c.cx(a7, a8)
                wc2 = _maj_andc(c, s5, a8, rm5)
                c.cx(a7, a8); c.x(s5)
                # 3) Restore rm4 to framed pre8: rm4 ^= s4 ^ s8 ^ wc2
                c.xor(rm4, s4, a8, wc2)
                # 4) Compute wc3 = c3(j=8) (1 T, free=2), pay d8_c3
                c.x(s4)
                wc3 = _maj_andc(c, s4, rm4, wc2)
                c.x(s4)
                c.z(wc3, d8_c3)
                # 5) and_erase(wc2) using rm5 (0 T, free=3)
                c.x(s5); c.cx(a7, a8)
                _maj_ande(c, s5, a8, rm5, wc2)
                c.cx(a7, a8); c.x(s5)
                # 6) Unframe rm4 -> s5 ^ (s6 & s7), erase rm4 (0 T, free=4!)
                c.xor(rm4, ONE, a8)
                c.cx(s5, rm4)
                c.and_erase(a6, a7, rm4)
                # Make rm5 hold w1 = (s6^s7)&(s7^s8)
                c.xor(rm5, ONE, a7)

                if strategy == "S3a":
                    # Design 8-A: free rm5 BEFORE game_add (C=5 -> 12.0 T), then CANDC w1 + CCZ (1.0 T)
                    c.cx(a7, a6); c.cx(a7, a8); c.and_erase(a6, a8, rm5); c.cx(a7, a8); c.cx(a7, a6)
                    for w in tgt8_hi:
                        c.xor(w, ONE, a8)
                    c.flip(neg8_hi); c.flip(tgt8_hi)
                    game_add_opt(c, src8_hi, tgt8_hi, wc3, d8, len(c.free))
                    c.flip(tgt8_hi); c.flip(neg8_hi)
                    for w in tgt8_hi:
                        c.xor(w, ONE, a8)
                    # Erase wc3 via HMR -> m3, then under m3 compute w1 (0.5 T) + CCZ (0.5 T)
                    m3 = c.hmr(wc3)
                    c.free_([wc3])
                    tw1 = c.alloc()[0]
                    c.cx(a7, a6); c.cx(a7, a8)
                    c.cand_compute(a6, a8, tw1, m3)
                    c.cx(a7, a8); c.cx(a7, a6)
                    # c3 = CCZ(s4, s5^s6^s8, 1^s5^s6^w1) ^ 1 ^ s5 ^ s7 ^ w1 ^ s4*s7 ^ s4*w1 ^ s5*s7 ^ s5*s8 ^ s6*s7 ^ s6*w1
                    c.neg(m3); c.z(s5, m3); c.z(a7, m3); c.z(tw1, m3)
                    for u, wv in ((s4, a7), (s4, tw1), (s5, a7), (s5, a8), (a6, a7), (a6, tw1)):
                        c.cz(u, wv, m3)
                    c.cx(s5, a8); c.cx(a6, a8)
                    c.x(tw1); c.cx(s5, tw1); c.cx(a6, tw1)
                    c.ccz(s4, a8, tw1, m3)
                    c.cx(a6, tw1); c.cx(s5, tw1); c.x(tw1)
                    c.cx(a6, a8); c.cx(s5, a8)
                    c.cx(a7, a6); c.cx(a7, a8)
                    c.cand_erase(a6, a8, tw1, m3)
                    c.cx(a7, a8); c.cx(a7, a6)
                    c.free_([tw1])
                else:
                    # Design 8-C: keep rm5=w1 during game_add (C=4 -> 12.5 T), erase wc3 via 1 CCZ (0.5 T), erase rm5 (0 T)!
                    for w in tgt8_hi:
                        c.xor(w, ONE, a8)
                    c.flip(neg8_hi); c.flip(tgt8_hi)
                    game_add_opt(c, src8_hi, tgt8_hi, wc3, d8, len(c.free))
                    c.flip(tgt8_hi); c.flip(neg8_hi)
                    for w in tgt8_hi:
                        c.xor(w, ONE, a8)
                    # Erase wc3 using live rm5 = w1 (0.5 T)
                    m3 = c.hmr(wc3)
                    c.free_([wc3])
                    c.neg(m3); c.z(s5, m3); c.z(a7, m3); c.z(rm5, m3)
                    for u, wv in ((s4, a7), (s4, rm5), (s5, a7), (s5, a8), (a6, a7), (a6, rm5)):
                        c.cz(u, wv, m3)
                    c.cx(s5, a8); c.cx(a6, a8)
                    c.x(rm5); c.cx(s5, rm5); c.cx(a6, rm5)
                    c.ccz(s4, a8, rm5, m3)
                    c.cx(a6, rm5); c.cx(s5, rm5); c.x(rm5)
                    c.cx(a6, a8); c.cx(s5, a8)
                    # Erase rm5 = w1 (0 T, free=6!)
                    c.cx(a7, a6); c.cx(a7, a8); c.and_erase(a6, a8, rm5); c.cx(a7, a8); c.cx(a7, a6)

                # Now run j=7 reverse with rm4 already freed (free=6 -> 7)!
                emit_j7_rev_body(*j7_data, rm4_already_freed=True)

            c.install(start78, undo_j78)

    # -----------------------------------------------------------------
    # Rows j = 9..15 (plus j=16..18 if not bundling tail with retire)
    # -----------------------------------------------------------------
    bundle_tail = retire and strategy in ("S4", "S5a", "S5b")
    j_split = 16 if bundle_tail else 19

    for j in range(9, j_split):
        a = sig[j] = r[16 - j]
        tgt = [r[i] for i in range(-5, 16 - j)]
        src = [dig(j, k) for k in range(-5, 15 - j)] + [None]
        for w in tgt:
            c.xor(w, ONE, a)
        neg = [dig(j, k) for k in range(-5, 8 - j)]
        c.flip(neg)
        if j <= 16:
            x, y = dig(j, -7), dig(j, -6)
            flip = [dig(j, k) for k in (-7, -6) if k + j < 8]
            c.flip(flip)
            ref = sig[7]; one = ONE if ref in flip else None
            c.xor(a, x, ref, one)
            plus_opt(c, [x] + src, [y] + tgt, a)
            c.xor(a, x, ref, one)
            c.xor(y, a, ref, one)
            c.flip(flip)
        else:
            plus_opt(c, src, tgt, dig(j, -6))
        c.flip(neg)
        for w in tgt:
            c.xor(w, ONE, a)

    left = [r[-5], r[-4]]

    # -----------------------------------------------------------------
    # Tail & retire
    # -----------------------------------------------------------------
    if not retire:
        c.x(sig[1])
        return c, [r[i] for i in range(-3, 16)], left

    if not bundle_tail:
        # Unbundled retire (for S1, S2, S3a, S3c ablation)
        start = len(c.ops)
        m0, m1 = c.hmr(r[-5]), c.hmr(r[-4])
        def recover_plain():
            c.xor(r[-5], ONE, sig[7])
            c.cx(sig[5], r[-4]); c.ccx(sig[6], sig[7], r[-4])
            for j in range(8, 19):
                replay_step(j, [r[-5], r[-4]])
            c.z(r[-5], m0); c.z(r[-4], m1)
        c.install(start, recover_plain)
        c.free_(left)
        left = []
        c.x(sig[1])
        return c, [r[i] for i in range(-3, 16)], left

    # ---- Bundled tail j=16, 17, 18 + retire (S4, S5a, S5b) ----
    bundle_start = len(c.ops)
    use_r9_synth = strategy in ("S5a", "S5b")
    no_upd_j18 = (strategy == "S5b")

    # Forward j=16
    a16 = sig[16] = r[0]
    tgt16 = [r[i] for i in range(-5, 0)]
    src16 = [dig(16, k) for k in range(-5, -1)] + [None]  # [v3, v4, v5, ONE, None]
    x16, y16 = dig(16, -7), dig(16, -6)  # v1, v2 (not flipped since k+16 >= 9 >= 8)
    for w in tgt16:
        c.xor(w, ONE, a16)
    c.xor(a16, x16, sig[7])
    d16 = NW.fwd(c, [x16] + src16, [y16] + tgt16, a16)
    c.xor(a16, x16, sig[7])
    c.xor(y16, a16, sig[7])
    for w in tgt16:
        c.xor(w, ONE, a16)

    # Forward j=17
    a17 = sig[17] = r[-1]
    tgt17 = [r[i] for i in range(-5, -1)]
    src17 = [dig(17, k) for k in range(-5, -2)] + [None]  # [v4, v5, ONE, None]
    cin17 = dig(17, -6)  # v3
    for w in tgt17:
        c.xor(w, ONE, a17)
    d17 = NW.fwd(c, src17, tgt17, cin17)
    for w in tgt17:
        c.xor(w, ONE, a17)

    # Forward j=18
    a18 = sig[18] = r[-2]
    tgt18 = [r[i] for i in range(-5, -2)]
    src18 = [dig(18, k) for k in range(-5, -3)] + [None]  # [v5, ONE, None]
    cin18 = dig(18, -6)  # v4

    def emit_j18_noupd():
        # Update ONLY r[-3] (top bit) without modifying r[-5], r[-4]! (2 T, 0 HMR debts, self-inverse!)
        for w in tgt18:
            c.xor(w, ONE, a18)
        t18 = _maj_andc(c, v[5], r[-5], v[4])
        # r[-3] ^= MAJ(ONE, r[-4], t18) = 1 ^ (~r[-4] & ~t18)
        c.x(r[-4]); c.x(t18); c.ccx(r[-4], t18, r[-3]); c.x(t18); c.x(r[-4]); c.x(r[-3])
        _maj_ande(c, v[5], r[-5], v[4], t18)
        for w in tgt18:
            c.xor(w, ONE, a18)

    if no_upd_j18:
        emit_j18_noupd()
        d18 = None
    else:
        for w in tgt18:
            c.xor(w, ONE, a18)
        d18 = NW.fwd(c, src18, tgt18, cin18)
        for w in tgt18:
            c.xor(w, ONE, a18)

    # Retire r[-5], r[-4]
    m0 = c.hmr(r[-5])
    m1 = c.hmr(r[-4])
    c.free_(left)

    def restore_tail_bundle():
        # Entry: free has 6 wires (including r[-5], r[-4]). Reclaim r[-5], r[-4] -> free = 4!
        c.reclaim(left)
        rm5, rm4 = r[-5], r[-4]

        # 1) Initialize (rm5, rm4) to R^(9) (post j=8)
        if use_r9_synth:
            # Synthesized 2-AND R^(9) (saves 1.0 T vs init+replay(8), 0 extra wires, 0 HMRs!)
            s4_, s5_, s6_, s7_, s8_ = sig[4], sig[5], sig[6], sig[7], sig[8]
            # rm5 = w1 = (s6^s7) & (s7^s8)
            c.cx(s7_, s6_); c.cx(s7_, s8_)
            c.and_compute(s6_, s8_, rm5)
            c.cx(s7_, s8_); c.cx(s7_, s6_)
            # rm4 = w2 = (1^s5^s6^s8) & (s5^s6^w1)
            c.x(s8_); c.cx(s5_, s8_); c.cx(s6_, s8_)
            c.cx(s5_, rm5); c.cx(s6_, rm5)
            c.ccx(s8_, rm5, rm4)
            c.cx(s6_, rm5); c.cx(s5_, rm5)
            c.cx(s6_, s8_); c.cx(s5_, s8_); c.x(s8_)
            # Final linear shifts: rm4 ^= s4 ^ s7, rm5 ^= 1 ^ s5
            c.xor(rm4, s4_, s7_)
            c.xor(rm5, ONE, s5_)
        else:
            c.xor(rm5, ONE, sig[7])
            c.cx(sig[5], rm4); c.ccx(sig[6], sig[7], rm4)
            replay_step(8, [rm5, rm4])

        # 2) Replay j = 9..15 on [rm5, rm4] (14.0 T)
        for j in range(9, 16):
            replay_step(j, [rm5, rm4])

        # 3) Replay j = 16 keeping cb16 and c1_16 on 2 wires (2.0 T, free: 4 -> 2)
        for w in (rm5, rm4):
            c.xor(w, ONE, a16)
        c.cx(sig[7], a16); c.cx(x16, y16)
        w_cb16 = c.and_compute(a16, y16)
        c.cx(x16, y16); c.cx(sig[7], a16); c.cx(x16, w_cb16)
        w_c1_16 = _maj_andc(c, v[3], rm5, w_cb16)
        c.xor(rm5, v[3], w_cb16)
        c.xor(rm4, v[4], w_c1_16)
        for w in (rm5, rm4):
            c.xor(w, ONE, a16)

        # 4) Replay j = 17 keeping c1_17 on 1 wire (1.0 T, free: 2 -> 1)
        for w in (rm5, rm4):
            c.xor(w, ONE, a17)
        w_c1_17 = _maj_andc(c, v[4], rm5, v[3])
        c.xor(rm5, v[4], v[3])
        c.xor(rm4, v[5], w_c1_17)
        for w in (rm5, rm4):
            c.xor(w, ONE, a17)

        # 5) j = 18 + pay m0, m1
        if no_upd_j18:
            # Pay m0, m1 at post-j=17, then run self-inverse no-update j=18 using the 1 free wire!
            c.z(rm5, m0); c.z(rm4, m1)
            emit_j18_noupd()
        else:
            # Keep c1_18 on the 4th wire (free: 1 -> 0)
            for w in (rm5, rm4):
                c.xor(w, ONE, a18)
            w_c1_18 = _maj_andc(c, v[5], rm5, v[4])
            c.xor(rm5, v[5], v[4])
            c.xor(rm4, ONE, w_c1_18)
            for w in (rm5, rm4):
                c.xor(w, ONE, a18)
            c.z(rm5, m0); c.z(rm4, m1)
            # Undo j=18 consuming w_c1_18 (1.0 T, frees w_c1_18 -> free = 1!)
            for w in tgt18:
                c.xor(w, ONE, a18)
            c.z(w_c1_18, d18[1])
            # Undo r[-4], r[-3]: top carry of (ONE, ~rm4_post, w_c1_18) = MAJ(ONE, rm4_pre, w_c1_18)
            c.xor(rm4, ONE, w_c1_18)  # restores framed rm4 to pre-j=18!
            c.x(rm4); c.x(w_c1_18); c.ccx(rm4, w_c1_18, r[-3]); c.x(w_c1_18); c.x(rm4); c.x(r[-3])
            c.xor(rm5, v[5], v[4])    # restores framed rm5 to pre-j=18!
            _maj_ande(c, v[5], rm5, v[4], w_c1_18)
            for w in tgt18:
                c.xor(w, ONE, a18)

        # 6) Undo j = 17 consuming w_c1_17 (2.0 T, frees w_c1_17 -> free = 2!)
        for w in tgt17:
            c.xor(w, ONE, a17)
        c.z(w_c1_17, d17[1])
        upper17 = [rm4, r[-3], r[-2]]
        c.flip(upper17)
        game_add_opt(c, [v[5], ONE, None], upper17, w_c1_17, {1: d17[2]}, len(c.free))
        c.flip(upper17)
        c.xor(rm5, v[4], v[3])
        _maj_ande(c, v[4], rm5, v[3], w_c1_17)
        for w in tgt17:
            c.xor(w, ONE, a17)

        # 7) Undo j = 16 consuming w_cb16, w_c1_16 (3.0 T, frees both -> free = 4!)
        for w in tgt16:
            c.xor(w, ONE, a16)
        c.z(w_cb16, d16[1])
        c.z(w_c1_16, d16[2])
        upper16 = [rm4, r[-3], r[-2], r[-1]]
        c.flip(upper16)
        game_add_opt(c, [v[4], v[5], ONE, None], upper16, w_c1_16, {1: d16[3], 2: d16[4]}, len(c.free))
        c.flip(upper16)
        c.xor(rm5, v[3], w_cb16)
        _maj_ande(c, v[3], rm5, w_cb16, w_c1_16)
        c.cx(x16, w_cb16); c.cx(sig[7], a16); c.cx(x16, y16)
        c.and_erase(a16, y16, w_cb16)
        c.cx(x16, y16); c.cx(sig[7], a16)
        for w in tgt16:
            c.xor(w, ONE, a16)

    c.install(bundle_start, restore_tail_bundle)
    left = []
    c.x(sig[1])
    return c, [r[i] for i in range(-3, 16)], left
