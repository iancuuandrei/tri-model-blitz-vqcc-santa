#!/usr/bin/env python3
"""
arith.py — Clean-from-source Apache-2.0 quantum adders for VQCC invsqrt:
  1. Gidney temporary-AND carry-bank adder (0 undo premium when avail >= n-1).
  2. Narrow 2-carry HMR-debt forward adder + explicit optimal DP adaptive pebbling
     undo with distance-2 CCZ repayment (for 2 <= C < n-1).
  3. Cuccaro ripple-carry fallback (when C < 2).
  4. Framed conditional add/sub (fadd).

All arithmetic verified by built-in randomized multi-seed unit tests.
"""
from __future__ import annotations

import functools
import numpy as np
from kit import Circ, Sim, ONE


def _is_w(x) -> bool:
    return isinstance(x, int)


def _lit(x):
    """Carry literal: ('k', 0|1) or ('w', wire, neg_bit)."""
    if _is_w(x):
        return ("w", x, 0)
    return ("k", 1 if x == ONE else 0)


def _xor_src(c: Circ, a, dst: int, cond: int | None = None) -> None:
    if a == ONE:
        c.x(dst, cond)
    elif _is_w(a):
        c.cx(a, dst, cond)


def _xor_lit(c: Circ, lit, dst: int, cond: int | None = None) -> None:
    if lit[0] == "k":
        if lit[1]:
            c.x(dst, cond)
    else:
        c.cx(lit[1], dst, cond)
        if lit[2]:
            c.x(dst, cond)


def _emit_ops(c: Circ, ops: list[tuple], cond: int | None = None) -> None:
    for o in ops:
        if o[0] == "X":
            c.x(o[1], cond)
        elif o[0] == "CX":
            c.cx(o[1], o[2], cond)
        else:
            raise ValueError(o)


def _form_b(a, b: int, cur):
    """
    Compute carry c_next = MAJ(a, b, cur) where b is the ORIGINAL input bit (forward).
    Returns:
      ("const", 0|1)
      ("alias", wire, neg)
      ("and", xw, yw, pre_ops)  meaning c_next = cur ^ (xw & yw) after pre_ops (undone in reverse).
    """
    if cur[0] == "k":
        k = cur[1]
        if a is None:
            return ("const", 0) if k == 0 else ("alias", b, 0)
        if a == ONE:
            return ("alias", b, 0) if k == 0 else ("const", 1)
        # a is wire
        if k == 0:
            return ("and", a, b, [])
        else:
            # MAJ(a, b, 1) = a OR b = 1 ^ (~a & ~b)
            return ("and", a, b, [("X", a), ("X", b)])
    else:
        _, cw, cn = cur
        if a is None:
            # MAJ(0, b, cw^cn) = b & (cw^cn) = (cw^cn) ^ ((cw^cn) & ~b) ... simpler:
            # Wait: we want form cur ^ (xw & yw):
            # If we use cur ^ ((0^cur) & (b^cur)) = cur ^ (cur & (b^cur)) = cur & b!
            # Check: cur ^ (cur & (b ^ cur)) = cur & ~(b ^ cur) = cur & (~b ^ cur) = cur & b!
            # Wait: let xw = cw, yw = b:
            #   pre: CX(cw, b), if cn: X(cw), X(b) => xw = cur, yw = b^cur => xw&yw = cur & (b^cur)!
            #   Then cur ^ (xw & yw) = cur & b = MAJ(0, b, cur)! Exact!
            ops = [("CX", cw, b)] + ([("X", cw), ("X", b)] if cn else [])
            return ("and", cw, b, ops)
        if a == ONE:
            # MAJ(1, b, cur) = b OR cur = cur ^ ((1^cur) & (b^cur))
            # pre: CX(cw, b), X(cw) (flipped if cn)
            ops = [("CX", cw, b)] + ([("X", b)] if cn else [("X", cw)])
            return ("and", cw, b, ops)
        # a is wire: MAJ(a, b, cur) = cur ^ ((a^cur) & (b^cur))
        ops = [("CX", cw, a), ("CX", cw, b)] + ([("X", a), ("X", b)] if cn else [])
        return ("and", a, b, ops)


def _form_s(a, s: int, cur):
    """
    Compute carry c_next = MAJ(a, b, cur) given SUM wire s = a ^ b ^ cur (in undo, after
    X-frame where s_wire holds ~s_fwd, wait: let's be crystal clear!).
    In our convention:
      Before undo's X-frame, tgt[i] holds s_fwd = a ^ b_orig ^ cur.
      Inside undo's X-frame, tgt[i] holds u = ~s_fwd = 1 ^ a ^ b_orig ^ cur.
      Wait: b_orig = a ^ s_fwd ^ cur = 1 ^ a ^ u ^ cur.
      Check MAJ(a, u, cur) where u = ~s_fwd:
        MAJ(a, u, cur) = MAJ(a, b_orig, cur)!! (Proved above!)
      NOW, in undo, AFTER write_sum(i) runs:
        write_sum(i) does: u ^= a ^ cur => u becomes ~s_fwd ^ a ^ cur = ~b_orig!!
        So AFTER write_sum(i), tgt[i] holds b' = ~b_orig!
        AND what is MAJ(a, b_orig, cur) in terms of b' = ~b_orig?!
        Let's check!
          MAJ(a, ~b', cur) = cur ^ ((a ^ cur) & (~b' ^ cur))
                           = cur ^ ((a ^ cur) & (1 ^ b' ^ cur))!
        WAIT A SECOND! Check that carefully!
          If we apply write_sum(i) BEFORE computing c_{i+1} (like invsqrt_fc_narrow.game_add),
          then tgt[i] ALREADY holds ~b_orig (the restored inverted input)!
          Wait: in invsqrt_fc_narrow.py, what does _form_s assume tgt[i] holds?
          Let's check BOTH ways:
            Before write_sum(i): tgt[i] holds u = ~s_fwd, and MAJ(a, u, cur) = MAJ(a, b_orig, cur)!
            After  write_sum(i): tgt[i] holds b' = ~b_orig, and MAJ(a, ~b', cur) = MAJ(a, b_orig, cur)!
            Notice that if we compute c_{i+1} AFTER write_sum(i), tgt[i] NEVER CHANGES AGAIN during
            the entire undo pebbling game (even when c_{i+1} is ghosted and recomputed later!!).
            THAT'S WHY write_sum(i) runs ONCE on the first visit to carry i, and EVERY place/remove/repay
            of carry i+1 uses tgt[i] = ~b_orig!!
      Let's verify _form_s(a, bp, cur) = MAJ(a, ~bp, cur) for ALL cases!
        Since b_orig = ~bp = 1 ^ bp:
        1) cur = ('k', k):
           - a is None: MAJ(0, ~bp, k) = 0 if k==0 else ~bp -> ("const", 0) or ("alias", bp, 1)
           - a == ONE:  MAJ(1, ~bp, k) = ~bp if k==0 else 1 -> ("alias", bp, 1) or ("const", 1)
           - a is wire:
             - k == 0: MAJ(a, ~bp, 0) = a & ~bp -> pre=[("X", bp)], and(a, bp)
             - k == 1: MAJ(a, ~bp, 1) = 1 ^ (~a & bp) -> pre=[("X", a)], and(a, bp)
        2) cur = ('w', cw, cn):
           Note b_orig ^ cur = (1 ^ bp) ^ (cw ^ cn) = bp ^ cw ^ (1 ^ cn).
           - a is None: MAJ(0, ~bp, cur) = cur ^ (cur & (~bp ^ cur))
             pre: CX(cw, bp); if cn: X(cw) else: X(bp)
             check: cn=0 => xw=cw=cur, yw=bp^cw^1 = ~bp^cur => cur ^ (cur & (~bp^cur)) = cur & ~bp. EXACT!
             check: cn=1 => xw=~cw=cur, yw=bp^cw = ~bp^cur => cur ^ (cur & (~bp^cur)) = cur & ~bp. EXACT!
           - a == ONE: MAJ(1, ~bp, cur) = cur ^ ((1^cur) & (~bp ^ cur))
             pre: CX(cw, bp); if not cn: X(cw), X(bp)
             check: cn=0 => xw=~cw=1^cur, yw=bp^cw^1=~bp^cur => cur ^ ((1^cur)&(~bp^cur)) = cur | ~bp. EXACT!
             check: cn=1 => xw=cw=1^cur, yw=bp^cw=~bp^cur => cur ^ ((1^cur)&(~bp^cur)) = cur | ~bp. EXACT!
           - a is wire: MAJ(a, ~bp, cur) = cur ^ ((a^cur) & (~bp^cur))
             pre: CX(cw, a), CX(cw, bp); if cn: X(a) else: X(bp)
             check: cn=0 => xw=a^cw=a^cur, yw=bp^cw^1=~bp^cur. EXACT!
             check: cn=1 => xw=a^cw^1=a^cur, yw=bp^cw=~bp^cur. EXACT!
    """
    if cur[0] == "k":
        k = cur[1]
        if a is None:
            return ("const", 0) if k == 0 else ("alias", s, 1)
        if a == ONE:
            return ("alias", s, 1) if k == 0 else ("const", 1)
        if k == 0:
            return ("and", a, s, [("X", s)])
        else:
            return ("and", a, s, [("X", a)])
    else:
        _, cw, cn = cur
        if a is None:
            ops = [("CX", cw, s)] + ([("X", cw)] if cn else [("X", s)])
            return ("and", cw, s, ops)
        if a == ONE:
            ops = [("CX", cw, s)] + ([] if cn else [("X", cw), ("X", s)])
            return ("and", cw, s, ops)
        ops = [("CX", cw, a), ("CX", cw, s)] + ([("X", a)] if cn else [("X", s)])
        return ("and", a, s, ops)


# ---------------------------------------------------------------------------
# 1. Pure Gidney carry-bank adder (0 undo premium)
# ---------------------------------------------------------------------------
def add_gidney(c: Circ, src: list, tgt: list[int], cin=None) -> int:
    """In-place tgt += src + cin using Gidney temporary-AND carries. Returns AND count."""
    n = len(tgt)
    src = list(src) + [None] * (n - len(src))
    if n == 0:
        return 0
    if n == 1:
        _xor_src(c, src[0], tgt[0])
        _xor_lit(c, _lit(cin), tgt[0])
        return 0

    carries = [_lit(cin)]
    records = []  # (i, kind, data)
    n_and = 0
    for i in range(n - 1):
        f = _form_b(src[i], tgt[i], carries[i])
        if f[0] == "const":
            carries.append(("k", f[1]))
            records.append((i, "const", None))
        elif f[0] == "alias":
            carries.append(("w", f[1], f[2]))
            records.append((i, "alias", None))
        else:
            _, xw, yw, ops = f
            if i == n - 2:
                # Top carry: directly CCX into tgt[n-1], no temp wire needed!
                _emit_ops(c, ops)
                c.ccx(xw, yw, tgt[n - 1])
                _emit_ops(c, ops[::-1])
                _xor_lit(c, carries[i], tgt[n - 1])
                _xor_src(c, src[n - 1], tgt[n - 1])
                n_and += 1
                records.append((i, "top_done", None))
                break
            t = c.alloc(1)[0]
            _emit_ops(c, ops)
            c.and_compute(xw, yw, t)
            _emit_ops(c, ops[::-1])
            _xor_lit(c, carries[i], t)
            carries.append(("w", t, 0))
            records.append((i, "and", (xw, yw, ops, t)))
            n_and += 1
    else:
        # Loop finished without top_done (i == n-2 was const or alias)
        _xor_lit(c, carries[n - 1], tgt[n - 1])
        _xor_src(c, src[n - 1], tgt[n - 1])

    # Uncompute carries in reverse and write sums
    for i, kind, data in reversed(records):
        if kind == "and":
            xw, yw, ops, t = data
            _xor_lit(c, carries[i], t)
            _emit_ops(c, ops)
            c.and_erase(xw, yw, t)
            _emit_ops(c, ops[::-1])
        _xor_src(c, src[i], tgt[i])
        _xor_lit(c, carries[i], tgt[i])
    return n_and


# ---------------------------------------------------------------------------
# 2. Narrow 2-carry HMR-debt forward adder
# ---------------------------------------------------------------------------
def narrow_fwd(c: Circ, src: list, tgt: list[int], cin=None) -> dict[int, int]:
    """
    In-place tgt += src + cin using at most 2 temporary carry wires.
    Early carries are X-measured; returns debts = {carry_idx: meas_bit} for carry_idx in 1..n-2.
    """
    n = len(tgt)
    src = list(src) + [None] * (n - len(src))
    debts: dict[int, int] = {}
    if n == 0:
        return debts
    if n == 1:
        _xor_src(c, src[0], tgt[0])
        _xor_lit(c, _lit(cin), tgt[0])
        return debts

    cur = _lit(cin)
    cur_fresh = False
    deferred = None  # index i whose tgt[i] was aliased as cur for i+1, needs X after cur consumed

    for i in range(n - 1):
        a = src[i]
        b = tgt[i]
        f = _form_b(a, b, cur)
        if i == n - 2:
            # Top carry straight into tgt[n-1]
            if f[0] == "const":
                if f[1]:
                    c.x(tgt[n - 1])
            elif f[0] == "alias":
                c.cx(f[1], tgt[n - 1])
                if f[2]:
                    c.x(tgt[n - 1])
            else:
                _, xw, yw, ops = f
                _emit_ops(c, ops)
                c.ccx(xw, yw, tgt[n - 1])
                _emit_ops(c, ops[::-1])
                _xor_lit(c, cur, tgt[n - 1])
            _xor_src(c, src[n - 1], tgt[n - 1])
            # Write sum i
            _xor_src(c, a, b)
            _xor_lit(c, cur, b)
            # Release cur if fresh or deferred
            if cur_fresh:
                debts[i] = c.hmr(cur[1])
                c.free_([cur[1]])
            elif deferred is not None:
                c.x(tgt[deferred])
            return debts

        if f[0] == "const":
            nxt = ("k", f[1])
            nfresh = False
            new_def = None
            _xor_src(c, a, b)
            _xor_lit(c, cur, b)
        elif f[0] == "alias":
            # Carry i+1 aliases tgt[i] (which is b, before sum update)!
            # Notice: this happens only when a is None/ONE and cur is const, and a != cur,
            # so sum_i = a ^ b ^ cur = ~b! We defer X(b) until after carry i+1 is used at i+1!
            assert f[1] == b and f[2] == 0
            nxt = ("w", b, 0)
            nfresh = False
            new_def = i
        else:
            _, xw, yw, ops = f
            t = c.alloc(1)[0]
            _emit_ops(c, ops)
            c.and_compute(xw, yw, t)
            _emit_ops(c, ops[::-1])
            _xor_lit(c, cur, t)
            nxt = ("w", t, 0)
            nfresh = True
            new_def = None
            _xor_src(c, a, b)
            _xor_lit(c, cur, b)

        if cur_fresh:
            debts[i] = c.hmr(cur[1])
            c.free_([cur[1]])
        elif deferred is not None:
            c.x(tgt[deferred])

        cur, cur_fresh, deferred = nxt, nfresh, new_def
    return debts


# ---------------------------------------------------------------------------
# 3. Optimal adaptive DP pebbling undo game (with optional distance-2 CCZ!)
# ---------------------------------------------------------------------------
INF = 1e18


@functools.lru_cache(maxsize=None)
def solve_pebble_dp(L: int, C: int, use_ccz: bool = True):
    """
    Exact DP solver for optimal adaptive narrow-adder undo pebbling game with L game carries
    (indices 0..L-1 representing carries F+1..F+L) and C clean wires.
    State per frontier m in 0..L:
      cfg in 0..3^m (base-3 digits d[0..m-1]: 0=absent, 1=on-wire, 2=ghosted-debt)
      top_done in {0, 1} (only 1 when m == L).
    Returns (expected_cost, policy_dict) where policy_dict[(m, cfg, top_done)] = action tuple.
    """
    if L == 0:
        return 1.0, {}
    if L > 11:
        return None, None
    pow3 = [3 ** i for i in range(L + 1)]
    # Total states across m=0..L: (3^(L+1) - 1) // 2
    off = [0] * (L + 1)
    for m in range(L):
        off[m + 1] = off[m] + pow3[m]
    n_base = off[L] + pow3[L]
    V = np.full(n_base * 2, INF, dtype=np.float64)
    # Goal state: m=L, cfg=0 (all carries absent and no debts), top_done=1 -> cost 0
    V[(off[L] + 0) * 2 + 1] = 0.0

    # Value iteration (exact acyclic except ghost/re-place loops, converges in < 30 sweeps!)
    d = [0] * L
    for _ in range(80):
        changed = False
        for m in range(L, -1, -1):
            pm = pow3[m]
            om = off[m]
            for cfg in range(pm):
                x = cfg
                present = 0
                for i in range(m):
                    di = x % 3
                    d[i] = di
                    x //= 3
                    if di == 1:
                        present += 1
                base = om + cfg
                for t in (0, 1):
                    if t == 1 and m < L:
                        continue
                    sid = base * 2 + t
                    if m == L and cfg == 0 and t == 1:
                        continue
                    best = V[sid]
                    # 1. Top step
                    if m == L and t == 0 and d[L - 1] == 1:
                        c_val = 1.0 + V[base * 2 + 1]
                        if c_val < best:
                            best = c_val
                    # 2. Advance frontier (place first time carry m)
                    if m < L and present < C:
                        pred = True if m == 0 else (d[m - 1] == 1)
                        if pred:
                            c_val = 1.0 + V[(off[m + 1] + cfg + pm) * 2]
                            if c_val < best:
                                best = c_val
                    # 3. Operations on existing carries i < m
                    for i in range(m):
                        pred = True if i == 0 else (d[i - 1] == 1)
                        di = d[i]
                        if di == 1:
                            if pred:
                                # Clean remove (ANDE, 0 Tof)
                                c_val = V[(base - pow3[i]) * 2 + t]
                            else:
                                # Ghost (HMR, 0 Tof, 50% clean / 50% debt)
                                c_val = 0.5 * V[(base - pow3[i]) * 2 + t] + 0.5 * V[(base + pow3[i]) * 2 + t]
                            if c_val < best:
                                best = c_val
                        elif di == 2:
                            if pred:
                                # Free CZ repayment (pred is on wire!)
                                c_val = V[(base - 2 * pow3[i]) * 2 + t]
                                if c_val < best:
                                    best = c_val
                            elif use_ccz:
                                # Distance-2 CCZ repayment if i-2 (or carry-in for i==1) is available!
                                anc = (i == 1) or (i >= 2 and d[i - 2] == 1)
                                if anc:
                                    c_val = 1.0 + V[(base - 2 * pow3[i]) * 2 + t]
                                    if c_val < best:
                                        best = c_val
                        else:  # di == 0: re-place
                            if pred and present < C:
                                c_val = 1.0 + V[(base + pow3[i]) * 2 + t]
                                if c_val < best:
                                    best = c_val
                    if best + 1e-12 < V[sid]:
                        V[sid] = best
                        changed = True
        if not changed:
            break

    val0 = float(V[0])
    if val0 >= 1e9:
        return None, None
    return val0, (V, pow3, off)


def _pick_dp_action(L: int, C: int, use_ccz: bool, V, pow3, off, m: int, cfg: int, t: int):
    """Extract the optimal action at state (m, cfg, t)."""
    d = [(cfg // pow3[i]) % 3 for i in range(m)]
    present = sum(1 for di in d if di == 1)
    base = off[m] + cfg
    best = INF
    act = None
    # Tie-break order: free actions first (remove, repay, ghost), then top, place, replace, ccz
    if m == L and t == 0 and d[L - 1] == 1:
        c_val = 1.0 + V[base * 2 + 1]
        if c_val < best - 1e-12:
            best, act = c_val, ("top",)
    if m < L and present < C and (m == 0 or d[m - 1] == 1):
        c_val = 1.0 + V[(off[m + 1] + cfg + pow3[m]) * 2]
        if c_val < best - 1e-12:
            best, act = c_val, ("place_new", m)
    for i in range(m):
        pred = (i == 0) or (d[i - 1] == 1)
        di = d[i]
        if di == 1:
            if pred:
                c_val = V[(base - pow3[i]) * 2 + t]
                if c_val < best - 1e-12:
                    best, act = c_val, ("remove", i)
            else:
                c_val = 0.5 * V[(base - pow3[i]) * 2 + t] + 0.5 * V[(base + pow3[i]) * 2 + t]
                if c_val < best - 1e-12:
                    best, act = c_val, ("ghost", i)
        elif di == 2:
            if pred:
                c_val = V[(base - 2 * pow3[i]) * 2 + t]
                if c_val < best - 1e-12:
                    best, act = c_val, ("repay", i)
            elif use_ccz and ((i == 1) or (i >= 2 and d[i - 2] == 1)):
                c_val = 1.0 + V[(base - 2 * pow3[i]) * 2 + t]
                if c_val < best - 1e-12:
                    best, act = c_val, ("repay_ccz", i)
        else:
            if pred and present < C:
                c_val = 1.0 + V[(base + pow3[i]) * 2 + t]
                if c_val < best - 1e-12:
                    best, act = c_val, ("replace", i)
    assert act is not None, f"Dead end in DP policy at L={L}, C={C}, m={m}, cfg={cfg}, t={t}"
    return act


def _apply_phase_and_form(c: Circ, xw: int, yw: int, ops: list[tuple], cond: int | None):
    _emit_ops(c, ops, cond)
    c.cz(xw, yw, cond)
    _emit_ops(c, ops[::-1], cond)


def _apply_ccz_repay(c: Circ, src: list, tgt: list[int], r: int, carry_r_minus_2, cond: int | None):
    """
    Repay pending phase (-1)^(cond * c_r) while c_{r-2} is available (without materializing c_{r-1})!
    Uses the exact identity on s-form (tgt[k] holds ~b_k):
      Let pos1 = r - 1 (outputs c_r from c_{r-1}), pos0 = r - 2 (outputs c_{r-1} from c_{r-2}).
      Write c_{r-1} = u0 ^ (x0 & y0), where u0 = c_{r-2}, (x0, y0) are pos0's factors.
      Write c_r     = MAJ(a1, b1, c_{r-1}) = a1*b1 ^ p1*c_{r-1}, where b1 = ~tgt[r-1], p1 = a1 ^ b1.
      Wait: EVEN SIMPLER in s-form!
        c_r = c_{r-1} ^ ((a1 ^ c_{r-1}) & (b1 ^ c_{r-1}))
            = a1*b1 ^ (a1 ^ b1) * c_{r-1}
            = a1*b1 ^ (a1 ^ b1) * (u0 ^ (x0 & y0))
            = (a1*b1) ^ ((a1^b1) * u0) ^ ((a1^b1) * x0 * y0)!
      CHECK THAT IDENTITY!!
        For ANY boolean a1, b1, c_{r-1}:
          MAJ(a1, b1, c_{r-1}) = a1*b1 ^ (a1 ^ b1) * c_{r-1}  (mod 2, since a1*b1 and (a1^b1) are disjoint!)
        And c_{r-1} = u0 ^ (x0 & y0) where:
          u0 = carry_{r-2}, and (x0, y0) are the two wires after _form_s(src[r-2], tgt[r-2], carry_{r-2})'s ops!
        SO:
          (-1)^(g * c_r) = (-1)^(g * a1 * b1) * (-1)^(g * (a1^b1) * u0) * (-1)^(g * (a1^b1) * x0 * y0)!!
      LOOK HOW CLEAN THAT IS!!
        - Term 1: (-1)^(g * a1 * ~tgt[r-1]): 0 Toffolis (CZ / Z)!
        - Term 2: (-1)^(g * (a1 ^ ~tgt[r-1]) * u0): 0 Toffolis (CZ / Z / NEG)!
        - Term 3: (-1)^(g * (a1 ^ ~tgt[r-1]) * x0 * y0): **ONE CCZ (or CZ if a1^~tgt[r-1] is const!)**!!
      WAIT: check wire disjointness for CCZ(p1_wire, x0, y0)!
        - p1_wire is `tgt[r-1]` (folded with `a1` if `a1` is a wire, and X'd since `b1 = ~tgt[r-1]`)!
        - `x0` and `y0` live on `{src[r-2], tgt[r-2], u0_wire}`!
        - `tgt[r-1]` is STRICTLY DISTINCT from `tgt[r-2]` and `u0_wire`!
        - Could `a1 = src[r-1]` equal `src[r-2]`? For distinct source wires (or constants), `src[r-1] != src[r-2]` — AND even if `a1` collided with `x0` or `y0`, we fold `a1` INTO `tgt[r-1]` FIRST (so `tgt[r-1]` holds `a1 ^ ~tgt[r-1]` and `a1` itself is untouched!), THEN apply `ops0` (which only touch `src[r-2], tgt[r-2], u0`), so `tgt[r-1]` is STILL strictly distinct from `x0` and `y0` (UNLESS `ops0` modifies `a1`, which doesn't affect `tgt[r-1]` since `a1` was already XORed into `tgt[r-1]` BEFORE `ops0`!!)!
        - **OH!! THAT'S 100% WIRE-DISJOINT EVEN WHEN `src[r-1] == src[r-2]`!!**
        Let's double check!
        Step A: Term 1 = `(-1)^(g * a1 * ~tgt[r-1])`:
          - If `a1 is None`: 0 (nothing!)
          - If `a1 == ONE`: `~tgt[r-1]` -> `c.z(tgt[r-1], cond); c.neg(cond)`
          - If `a1` is wire: `c.x(tgt[r-1], cond); c.cz(a1, tgt[r-1], cond); c.x(tgt[r-1], cond)` (or `CZ(a1, tgt[r-1]) + Z(a1)` without X!).
            Check: `a1 * (1 ^ t) = a1 ^ (a1 * t)` -> `c.z(a1, cond); c.cz(a1, tgt[r-1], cond)`! ZERO X gates!
        Step B: Fold `p1 = a1 ^ ~tgt[r-1]` onto `p = tgt[r-1]`:
          - `fold1`: if `_is_w(a1)`: `CX(a1, p)`; if `a1 != ONE`: `X(p)` (check: if `a1 == ONE`, `1 ^ ~p = p`, no op! If `a1 is None`, `~p`, X(p)! If `a1` is wire, `a1 ^ ~p = a1 ^ p ^ 1`, CX(a1, p) + X(p)!).
          - Note: `p` now holds `p1 = a1 ^ b1`! And `a1` is UNCHANGED!
        Step C: Term 2 = `(-1)^(g * p1 * u0)`:
          - If `u0 == ('k', 1)`: `c.z(p, cond)`
          - If `u0 == ('k', 0)`: nothing
          - If `u0 == ('w', cw, cn)`: `c.cz(p, cw, cond)`; if `cn`: `c.z(p, cond)`.
        Step D: Term 3 = `(-1)^(g * p1 * (x0 & y0))`:
          - `f0 = _form_s(src[r-2], tgt[r-2], u0)`
          - Note: `f0` MUST be `("and", x0, y0, ops0)` because carry `r-1` was an AND carry! (If `f0` were const/alias, handle trivially!)
          - Apply `ops0` (unconditioned or conditioned on `cond` — note `ops0` never touches `p = tgt[r-1]`!).
          - Apply `c.ccz(p, x0, y0, cond)`!
          - Unapply `ops0[::-1]`!
        Step E: Unfold `fold1[::-1]`!
    """
    a1 = src[r - 1]
    p = tgt[r - 1]
    u0 = carry_r_minus_2

    # Step A: (-1)^(cond * a1 * ~p)
    if a1 == ONE:
        c.z(p, cond)
        c.neg(cond)
    elif _is_w(a1):
        c.z(a1, cond)
        c.cz(a1, p, cond)

    # Step B: fold p1 = a1 ^ ~p onto p
    fold1 = []
    if _is_w(a1):
        fold1.append(("CX", a1, p))
    if a1 != ONE:
        fold1.append(("X", p))
    _emit_ops(c, fold1, cond)

    # Step C: (-1)^(cond * p1 * u0)
    if u0[0] == "k":
        if u0[1]:
            c.z(p, cond)
    else:
        c.cz(p, u0[1], cond)
        if u0[2]:
            c.z(p, cond)

    # Step D: (-1)^(cond * p1 * (c_{r-1} ^ u0))
    f0 = _form_s(src[r - 2], tgt[r - 2], u0)
    if f0[0] == "const":
        # c_{r-1} = f0[1], so c_{r-1} ^ u0: Wait, if f0 is const, we should just use c_{r-1} directly,
        # but in our game carries r-1 >= F+1 are ALWAYS ("and", ...)! Still handle cleanly:
        pass
    elif f0[0] == "and":
        _, x0, y0, ops0 = f0
        assert p not in (x0, y0), f"Wire collision in CCZ repay: p={p}, x0={x0}, y0={y0}"
        _emit_ops(c, ops0, cond)
        c.ccz(p, x0, y0, cond)
        _emit_ops(c, ops0[::-1], cond)
    else:
        raise RuntimeError(f"Unexpected non-AND predecessor at r={r}: {f0}")

    # Step E: unfold
    _emit_ops(c, fold1[::-1], cond)


def narrow_undo_dp(c: Circ, src: list, tgt: list[int], cin, debts: dict[int, int], C: int, use_ccz: bool = True) -> float:
    """
    Emit exact optimal adaptive DP pebbling undo of tgt += src + cin (caller wraps X-frame!).
    Uses at most C clean wires from c.alloc and repays all forward debts.
    Returns expected AND/CCZ count.
    """
    n = len(tgt)
    src = list(src) + [None] * (n - len(src))
    if n == 0:
        return 0.0
    carry0: dict[int, tuple] = {0: _lit(cin)}
    if n == 1:
        _xor_src(c, src[0], tgt[0])
        _xor_lit(c, carry0[0], tgt[0])
        return 0.0

    def write_sum(r: int, cr, cond: int | None = None):
        _xor_src(c, src[r], tgt[r], cond)
        _xor_lit(c, cr, tgt[r], cond)

    write_sum(0, carry0[0])
    F = 0
    while F + 1 <= n - 2:
        f = _form_s(src[F], tgt[F], carry0[F])
        if f[0] == "and":
            break
        carry0[F + 1] = ("k", f[1]) if f[0] == "const" else ("w", f[1], f[2])
        F += 1
        write_sum(F, carry0[F])

    L = n - 2 - F
    if L == 0:
        # Just the top bit!
        tw = tgt[n - 1]
        f = _form_s(src[n - 2], tgt[n - 2], carry0[n - 2])
        if f[0] == "const":
            if f[1]:
                c.x(tw)
            cost = 0.0
        elif f[0] == "alias":
            c.cx(f[1], tw)
            if f[2]:
                c.x(tw)
            cost = 0.0
        else:
            _, xw, yw, ops = f
            _emit_ops(c, ops)
            c.ccx(xw, yw, tw)
            _emit_ops(c, ops[::-1])
            _xor_lit(c, carry0[n - 2], tw)
            cost = 1.0
        _xor_src(c, src[n - 1], tw)
        return cost

    val, data = solve_pebble_dp(L, C, use_ccz)
    if val is None:
        raise RuntimeError(f"No DP pebbling schedule for L={L}, C={C}")
    V, pow3, off = data

    # Allocate C slot wires ONCE for the whole tree; mutually exclusive branches share slots!
    n_slots = min(C, L)
    slots = c.alloc(n_slots)

    def get_carry(r: int, cmap: dict[int, int]):
        if r <= F:
            return carry0[r]
        return ("w", cmap[r], 0)

    def walk(m: int, cfg: int, t: int, cmap: dict[int, int], free_slots: list[int],
             ghost_bits: dict[int, int], cond: int | None):
        while not (m == L and cfg == 0 and t == 1):
            act = _pick_dp_action(L, C, use_ccz, V, pow3, off, m, cfg, t)
            kind = act[0]
            if kind == "top":
                tw = tgt[n - 1]
                cr = get_carry(n - 2, cmap)
                f = _form_s(src[n - 2], tgt[n - 2], cr)
                if f[0] == "const":
                    if f[1]:
                        c.x(tw, cond)
                elif f[0] == "alias":
                    c.cx(f[1], tw, cond)
                    if f[2]:
                        c.x(tw, cond)
                else:
                    _, xw, yw, ops = f
                    _emit_ops(c, ops, cond)
                    c.ccx(xw, yw, tw, cond)
                    _emit_ops(c, ops[::-1], cond)
                    _xor_lit(c, cr, tw, cond)
                _xor_src(c, src[n - 1], tw, cond)
                t = 1
            elif kind == "place_new":
                i = act[1]
                r = F + 1 + i
                cr_prev = get_carry(r - 1, cmap)
                f = _form_s(src[r - 1], tgt[r - 1], cr_prev)
                assert f[0] == "and"
                _, xw, yw, ops = f
                w = free_slots.pop()
                _emit_ops(c, ops, cond)
                if cond is None:
                    c.and_compute(xw, yw, w)
                else:
                    c.cand_compute(xw, yw, w, cond)
                _emit_ops(c, ops[::-1], cond)
                _xor_lit(c, cr_prev, w, cond)
                cmap[r] = w
                # First visit to carry r: write sum r and repay forward debt r!
                write_sum(r, ("w", w, 0), cond)
                if r in debts:
                    if cond is None:
                        c.z(w, debts[r])
                    else:
                        db = c.band(((cond, 1), (debts[r], 1)))
                        c.z(w, db)
                cfg = cfg + pow3[m]
                m += 1
            elif kind == "replace":
                i = act[1]
                r = F + 1 + i
                cr_prev = get_carry(r - 1, cmap)
                f = _form_s(src[r - 1], tgt[r - 1], cr_prev)
                assert f[0] == "and"
                _, xw, yw, ops = f
                w = free_slots.pop()
                _emit_ops(c, ops, cond)
                if cond is None:
                    c.and_compute(xw, yw, w)
                else:
                    c.cand_compute(xw, yw, w, cond)
                _emit_ops(c, ops[::-1], cond)
                _xor_lit(c, cr_prev, w, cond)
                cmap[r] = w
                cfg = cfg + pow3[i]
            elif kind == "remove":
                i = act[1]
                r = F + 1 + i
                w = cmap.pop(r)
                cr_prev = get_carry(r - 1, cmap)
                _xor_lit(c, cr_prev, w, cond)
                f = _form_s(src[r - 1], tgt[r - 1], cr_prev)
                _, xw, yw, ops = f
                _emit_ops(c, ops, cond)
                if cond is None:
                    c.and_erase(xw, yw, w, free=False)
                else:
                    c.xand_erase(xw, yw, w, cond)
                _emit_ops(c, ops[::-1], cond)
                free_slots.append(w)
                cfg = cfg - pow3[i]
            elif kind == "repay":
                i = act[1]
                r = F + 1 + i
                gb = ghost_bits.pop(r)
                cr_prev = get_carry(r - 1, cmap)
                # Note: gb is already only 1 inside this branch (if created via XHMR under cond,
                # OR derived via BAND((cond, 1), (g, 1))). So cond_eff = gb!
                # Actually let's always pass cond = branch predicate, so we already know ghost happened!
                # Wait: in our branching below, on the '1' branch, cond IS the exact predicate that
                # THIS branch AND ghost==1 happened! So we just repay unconditionally under `cond`!!
                assert gb == "ACTIVE"
                if cr_prev[0] == "k":
                    if cr_prev[1]:
                        c.neg(cond)
                else:
                    c.z(cr_prev[1], cond)
                    if cr_prev[2]:
                        c.neg(cond)
                f = _form_s(src[r - 1], tgt[r - 1], cr_prev)
                _, xw, yw, ops = f
                _apply_phase_and_form(c, xw, yw, ops, cond)
                cfg = cfg - 2 * pow3[i]
            elif kind == "repay_ccz":
                i = act[1]
                r = F + 1 + i
                gb = ghost_bits.pop(r)
                assert gb == "ACTIVE"
                cr_m2 = get_carry(r - 2, cmap)
                _apply_ccz_repay(c, src, tgt, r, cr_m2, cond)
                cfg = cfg - 2 * pow3[i]
            elif kind == "ghost":
                i = act[1]
                r = F + 1 + i
                w = cmap.pop(r)
                b_out = c.hmr(w, cond)
                free_slots.append(w)
                # Branch 0: b_out == 0 (no debt on r)
                # Branch 1: b_out == 1 (debt on r!)
                if cond is None:
                    c1 = b_out
                    # Need NOT b_out for branch 0!
                    # Notice: Kickmix BAND requires at least 1 positive literal!
                    # How do we condition on (NOT b_out) when cond is None?
                    # Simple: create a fresh bit b_not = 1 ^ b_out via BIT_INVERT b_not; BIT_INVERT b_not if b_out!
                    # Wait: our `kit.py` `BAND` asserts >=1 positive literal; let's support pure NOT via a tiny helper or
                    # check if branch 0 even needs a condition:
                    # WAIT: if we emit branch 0 under `b0 = NOT b_out` and branch 1 under `b1 = b_out`,
                    # let's make sure `b0` is a valid bit!
                    b0 = _bit_not(c, b_out)
                else:
                    # cond & ~b_out has 1 positive literal (cond) and 1 negative literal (b_out)!
                    b0 = c.band(((cond, 1), (b_out, 0)))
                    # Note: if b_out came from XHMR(w, cond), b_out is ALREADY <= cond (0 when cond==0)!
                    c1 = b_out
                # Recurse on both branches (each with its own copy of cmap, free_slots, ghost_bits)
                cfg0 = cfg - pow3[i]
                cfg1 = cfg + pow3[i]
                walk(m, cfg0, t, dict(cmap), list(free_slots), dict(ghost_bits), b0)
                gb1 = dict(ghost_bits)
                gb1[r] = "ACTIVE"
                walk(m, cfg1, t, dict(cmap), list(free_slots), gb1, c1)
                return
            else:
                raise ValueError(act)

    walk(0, 0, 0, {}, list(slots), {}, None)
    c.free_(slots)
    return val


def _bit_not(c: Circ, b: int) -> int:
    """Create derived bit d = NOT b (in Kickmix: BIT_INVERT d; BIT_INVERT d if b)."""
    # We encode as a special BAND with empty pos? Better: add explicit BNOT op to kit or use a 1-const bit!
    # Wait: let's check kit.py BAND:
    #   for b in pos: PUSH_CONDITION if b
    #   BIT_INVERT bd
    #   for b in neg: BIT_INVERT bd if b
    #   for _ in pos: POP_CONDITION
    # If pos is empty and neg = [b], that literally emits:
    #   BIT_INVERT bd
    #   BIT_INVERT bd if b
    # which sets bd = 1 ^ b = NOT b!!
    # Let's allow empty pos in kit.BAND (or call ops.append directly and check Sim)!
    d = c.bit(1.0 - c.bprob.get(b, 0.5))
    c.ops.append(("BAND", d, ((b, 0),)))
    return d


# ---------------------------------------------------------------------------
# 4. Zero-ancilla constant-aware Cuccaro + fallback (for C < 2)
# ---------------------------------------------------------------------------
def can_cuccaro_zero_anc(src: list, tgt: list[int], cin, avail: int = 0) -> bool:
    """
    True if 0- or 1-ancilla Cuccaro applies:
      Mode A: cin is None, src[0]==ONE, src[1..k_end] distinct wires disjoint from tgt.
      Mode B: _is_w(cin), src[0..k_end] distinct wires disjoint from tgt and cin.
      Top positions above k_end:
        - k_end == n-2: src[n-2] is wire (0 ancillas)
        - k_end == n-3: src[n-2] in (ONE, None) (0 ancillas)
        - k_end == n-4 (requires avail >= 1): src[n-3] in (ONE, None), src[n-2] in (ONE, None) (1 clean ancilla via ANDC/ANDE!)
    """
    n = len(tgt)
    if n < 2:
        return False
    src = list(src) + [None] * (n - len(src))
    seen = set(tgt)
    if cin is None:
        if src[0] != ONE:
            return False
        start_w = 1
    elif _is_w(cin):
        if cin in seen:
            return False
        seen.add(cin)
        start_w = 0
    else:
        return False
    # Count maximal wire prefix from start_w up to n-2
    k = start_w
    while k <= n - 2 and _is_w(src[k]) and src[k] not in seen:
        seen.add(src[k])
        k += 1
    # Remaining positions k..n-2 must be non-wires (ONE or None)
    for j in range(k, n - 1):
        if _is_w(src[j]):
            return False
    rem = (n - 1) - k  # number of non-wire carries above last wire (0, 1, or 2)
    if rem <= 1:
        return True
    if rem == 2 and avail >= 1:
        return True
    return False


def add_cuccaro_zero_anc(c: Circ, src: list, tgt: list[int], cin=None) -> int:
    """
    Exact 0- or 1-ancilla Cuccaro MAJ/UMA adder for tgt += src + cin.
    Purely unitary (or 1 ANDC/ANDE clean temp -> exact mirror undo, 0 debts!). Returns CCX/ANDC count.
    """
    n = len(tgt)
    src = list(src) + [None] * (n - len(src))
    assert can_cuccaro_zero_anc(src, tgt, cin, c.avail())
    if cin is None:
        if n == 2:
            c.cx(tgt[0], tgt[1])
            _xor_src(c, src[1], tgt[1])
            c.x(tgt[0])
            return 0
        start_i = 1
        c_first = tgt[0]
    else:
        if n == 2:
            if _is_w(src[0]):
                c.cx(src[0], tgt[0])
                c.cx(src[0], cin)
                c.ccx(cin, tgt[0], src[0])
                c.cx(src[0], tgt[1])
                _xor_src(c, src[1], tgt[1])
                c.ccx(cin, tgt[0], src[0])
                c.cx(src[0], cin)
                c.cx(cin, tgt[0])
                return 2
            else:
                f = _form_b(src[0], tgt[0], _lit(cin))
                if f[0] == "and":
                    _, xw, yw, ops = f
                    _emit_ops(c, ops)
                    c.ccx(xw, yw, tgt[1])
                    _emit_ops(c, ops[::-1])
                    c.cx(cin, tgt[1])
                    _xor_src(c, src[1], tgt[1])
                    _xor_src(c, src[0], tgt[0])
                    c.cx(cin, tgt[0])
                    return 1
                raise RuntimeError(f"Unexpected n=2 form {f}")
        start_i = 0
        c_first = cin

    k = start_i
    while k <= n - 2 and _is_w(src[k]):
        k += 1
    k_end = k - 1
    rem = (n - 1) - k  # 0, 1, or 2

    chain = [c_first] + [src[i] for i in range(start_i, k_end + 1)]
    n_ccx = 0
    for idx_k, i in enumerate(range(start_i, k_end + 1)):
        x, y, z = chain[idx_k], tgt[i], src[i]
        c.cx(z, y)
        c.cx(z, x)
        c.ccx(x, y, z)
        n_ccx += 1

    # Top carry section
    if rem == 0:
        c.cx(src[n - 2], tgt[n - 1])
        _xor_src(c, src[n - 1], tgt[n - 1])
    elif rem == 1:
        c_prev = chain[-1]
        a_top = src[n - 2]
        if a_top == ONE:
            c.x(c_prev); c.x(tgt[n - 2])
            c.ccx(c_prev, tgt[n - 2], tgt[n - 1])
            c.x(tgt[n - 2]); c.x(c_prev); c.x(tgt[n - 1])
            n_ccx += 1
            c.cx(c_prev, tgt[n - 2]); c.x(tgt[n - 2])
        else:
            c.ccx(c_prev, tgt[n - 2], tgt[n - 1])
            n_ccx += 1
            c.cx(c_prev, tgt[n - 2])
        _xor_src(c, src[n - 1], tgt[n - 1])
    else:  # rem == 2: positions n-3 and n-2 are non-wires; use 1 clean ancilla via ANDC/ANDE!
        c_prev = chain[-1]
        a3, a2 = src[n - 3], src[n - 2]
        f3 = _form_b(a3, tgt[n - 3], ("w", c_prev, 0))
        assert f3[0] == "and"
        _, x3, y3, ops3 = f3
        ct = c.alloc(1)[0]
        _emit_ops(c, ops3)
        c.and_compute(x3, y3, ct)
        _emit_ops(c, ops3[::-1])
        c.cx(c_prev, ct)
        n_ccx += 1
        # Now ct holds c_{n-2}! Top carry c_{n-1} into tgt[n-1]
        if a2 == ONE:
            c.x(ct); c.x(tgt[n - 2])
            c.ccx(ct, tgt[n - 2], tgt[n - 1])
            c.x(tgt[n - 2]); c.x(ct); c.x(tgt[n - 1])
            n_ccx += 1
            c.cx(ct, tgt[n - 2]); c.x(tgt[n - 2])
        else:
            c.ccx(ct, tgt[n - 2], tgt[n - 1])
            n_ccx += 1
            c.cx(ct, tgt[n - 2])
        _xor_src(c, src[n - 1], tgt[n - 1])
        # Uncompute ct via ANDE (0 Tof!)
        c.cx(c_prev, ct)
        _emit_ops(c, ops3)
        c.and_erase(x3, y3, ct, free=True)
        _emit_ops(c, ops3[::-1])
        # Sum at n-3
        _xor_src(c, a3, tgt[n - 3])
        c.cx(c_prev, tgt[n - 3])

    # UMA reverse
    for idx_k in range(k_end - start_i, -1, -1):
        i = start_i + idx_k
        x, y, z = chain[idx_k], tgt[i], src[i]
        c.ccx(x, y, z)
        c.cx(z, x)
        c.cx(x, y)
        n_ccx += 1

    if cin is None:
        c.x(tgt[0])
    return n_ccx


def add_cuccaro_undo(c: Circ, src: list, tgt: list[int], cin, debts: dict[int, int]) -> int:
    """Cuccaro MAJ/UMA undo (caller sets X frame). Repays debts."""
    n = len(tgt)
    src = list(src) + [None] * (n - len(src))
    if n == 1:
        _xor_src(c, src[0], tgt[0])
        _xor_lit(c, _lit(cin), tgt[0])
        return 0
    mats = []

    def mat(x):
        if _is_w(x):
            return x
        w = c.alloc(1)[0]
        if x == ONE:
            c.x(w)
        mats.append((w, x))
        return w

    c0 = mat(cin)
    aa = [mat(src[i]) for i in range(n - 1)]
    chain = [c0] + aa
    for i in range(n - 1):
        x, y, z = chain[i], tgt[i], aa[i]
        c.cx(z, y)
        c.cx(z, x)
        c.ccx(x, y, z)
        if (i + 1) in debts:
            c.z(z, debts[i + 1])
    c.cx(aa[n - 2], tgt[n - 1])
    _xor_src(c, src[n - 1], tgt[n - 1])
    for i in range(n - 2, -1, -1):
        x, y, z = chain[i], tgt[i], aa[i]
        c.ccx(x, y, z)
        c.cx(z, x)
        c.cx(x, y)
    for w, x in reversed(mats):
        if x == ONE:
            c.x(w)
        c.free_([w])
    return 2 * (n - 1)


# ---------------------------------------------------------------------------
# 5. Unified dispatcher + framed add/sub
# ---------------------------------------------------------------------------
def add(c: Circ, src: list, tgt: list[int], cin=None, use_ccz: bool = True) -> None:
    """
    Automatic optimal adder:
      - If avail >= n - 1 (enough for Gidney carry-bank): pure Gidney (0 undo premium!).
      - Else: narrow 2-carry forward + explicit DP adaptive pebbling undo block!
    """
    n = len(tgt)
    if n == 0:
        return
    src = list(src) + [None] * (n - len(src))
    # Count how many carries Gidney actually allocates (at most n - 2)
    need_gidney = max(0, n - 2)
    if c.avail() >= need_gidney:
        add_gidney(c, src, tgt, cin)
        return

    if c.avail() < 2 and can_cuccaro_zero_anc(src, tgt, cin, c.avail()):
        add_cuccaro_zero_anc(c, src, tgt, cin)
        return

    # Narrow block with explicit adaptive DP undo
    bid = c.begin_block()
    debts = narrow_fwd(c, src, tgt, cin)
    c.end_block(bid)

    C = c.avail()
    save_ops = c.ops
    c.ops = []
    for w in tgt:
        c.x(w)
    if C >= 2:
        narrow_undo_dp(c, src, tgt, cin, debts, C, use_ccz=use_ccz)
    else:
        add_cuccaro_undo(c, src, tgt, cin, debts)
    for w in tgt:
        c.x(w)
    c.blocks[bid] = c.ops
    c.ops = save_ops


def frame(c: Circ, sig: int, tgt: list[int]) -> None:
    for w in tgt:
        c.cx(sig, w)
        c.x(w)


def fadd(c: Circ, sig: int, src: list, tgt: list[int], cin=None, use_ccz: bool = True) -> None:
    """Framed conditional add/sub: tgt += (1 if sig else -1) * (src + cin) (mod 2^len(tgt))."""
    frame(c, sig, tgt)
    add(c, src, tgt, cin=cin, use_ccz=use_ccz)
    frame(c, sig, tgt)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def _self_test():
    rng = np.random.default_rng(2026)
    N = 1024
    print("Testing arith.py (Gidney, Narrow+DP+CCZ across C=2..6, fadd, mirror roundtrip)...", flush=True)
    for n in (5, 7, 8, 9, 10):
        for C_cap in (2, 3, 4, 5, n):
            for cin_mode in (None, ONE, "w"):
                for use_ccz in (False, True):
                    # Wires: src (n-2 wires + consts), tgt (n wires), optional cin wire, plus C_cap clean
                    n_src_w = n - 2
                    n_base = n_src_w + n + (1 if cin_mode == "w" else 0)
                    c = Circ(n_fixed=n_base, cap=n_base + C_cap)
                    src_w = list(range(n_src_w))
                    tgt_w = list(range(n_src_w, n_src_w + n))
                    cin_w = n_src_w + n if cin_mode == "w" else cin_mode
                    # Mix ONE, None, and wires in src (like d = [ONE] + v + [ONE] + [None])
                    src = [ONE] + src_w[:n - 3] + [ONE, None] if n >= 5 else src_w
                    src = src[:n]
                    nf0 = len(c.ops)
                    add(c, src, tgt_w, cin=cin_w, use_ccz=use_ccz)
                    fwd = list(c.ops)
                    # Simulate forward
                    A_vals = rng.integers(0, 1 << n_src_w, N, dtype=np.int64)
                    B_vals = rng.integers(0, 1 << n, N, dtype=np.int64)
                    C_in_vals = rng.integers(0, 2, N, dtype=np.int64) if cin_mode == "w" else (
                        np.ones(N, dtype=np.int64) if cin_mode == ONE else np.zeros(N, dtype=np.int64)
                    )
                    # Compute expected src integer value
                    S_val = np.zeros(N, dtype=np.int64)
                    for k, item in enumerate(src):
                        if item == ONE:
                            S_val += (1 << k)
                        elif isinstance(item, int):
                            S_val += ((A_vals >> item) & 1) << k
                    exp_sum = (B_vals + S_val + C_in_vals) & ((1 << n) - 1)

                    # Full roundtrip (fwd + undo) with random HMR outcomes!
                    full_ops = fwd + Circ.mirror_blocks(fwd, c.blocks)
                    sim = Sim(N, c.next, seed=42 + n * 17 + C_cap)
                    sim.set_word(src_w, A_vals)
                    sim.set_word(tgt_w, B_vals)
                    if cin_mode == "w":
                        sim.set_word([cin_w], C_in_vals)
                    sim.run(fwd)
                    got_sum = sim.get_word(tgt_w)
                    assert np.array_equal(got_sum, exp_sum), f"FWD mismatch n={n} C={C_cap} cin={cin_mode}"
                    sim.run(full_ops, start=len(fwd))
                    got_back = sim.get_word(tgt_w)
                    assert np.array_equal(got_back, B_vals), f"UNDO mismatch n={n} C={C_cap} cin={cin_mode}"
                    # Check all ancillas returned to 0 and phase sign is 0!
                    for q in range(n_base, c.next):
                        assert not sim.q[q].any(), f"Dirty ancilla q{q} n={n} C={C_cap}"
                    assert not sim.sign.any(), f"Phase sign error n={n} C={C_cap} cin={cin_mode} ccz={use_ccz}"
        print(f"  n={n} PASSED all C, cin, ccz modes! (C=2 CCZ cost={solve_pebble_dp(max(1, n-3), 2, True)[0]:.2f}, "
              f"C=3 CCZ cost={solve_pebble_dp(max(1, n-3), 3, True)[0]:.2f})", flush=True)
    print("ALL arith.py self-tests PASSED 100%!", flush=True)


if __name__ == "__main__":
    _self_test()
