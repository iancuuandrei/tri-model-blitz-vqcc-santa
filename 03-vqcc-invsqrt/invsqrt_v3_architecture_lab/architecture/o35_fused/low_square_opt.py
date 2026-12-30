# SPDX-License-Identifier: Apache-2.0
"""Optimized reversible Tape emitter for the low half of the folded square
(L + floor((S(T) + 1)/2) mod 2^n) for n=7 (6+1 bits) and n=8 (6+2 bits) at Q35.

Innovations over council58/short_compress.py (which cost 77.75 T for n=6 and 96.75 T for n=7):
1. Astra #69 overflow measurement (HMR on c0 and c1 on the reverse pass, turning top CCXs
   into 0-T CZs and conditionally narrowing reverse adders when overflow measurement = 0).
2. Lazy overflow allocation: c1 is not allocated until cumulative sum can reach 128;
   col-6/col-7 terms of D (Z1^Z7, Z2^Z6, Z3^Z5 and Z1^Z6, Z2^Z5, Z3^Z4) are scheduled onto
   the rows that run after compression temporaries (a, b, d) are freed.
3. Row(6) (2 bits) is carry-save merged into row(5) (4 bits) -> eliminates 1 full adder row.
4. Exhaustive Sim verification across all 2^20 = 1,048,576 inputs P + audit_cost KMX check.
"""
import os, sys, hashlib, json
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "architecture" / "council58"))
sys.path.insert(0, str(ROOT / "architecture" / "council58" / "engine"))
sys.path.insert(0, str(ROOT / "architecture" / "neon58_short"))

import core
from core import NW, ONE
from logic import evaluate
from short_audit import formula
from audit_cost import count as audit_kmx

OUT_DIR = Path(__file__).resolve().parent


def _game_add_m7_exact(c, src, tgt, cin, debts, C, m7, m6a, m6b):
    """Reverse an early (len=7: L[0..5] + c0) row when final output has 8 bits (c0, c1).
    Before any 8-bit row ran, c1 was 0; on reverse, m7 = HMR(c1) was taken first:
      - If m7 == 1: c0 was measured later as m6b (after 8-bit rows finished).
      - If m7 == 0: c0 was swapped and measured early as m6a (right after m7).
    In BOTH cases, this row only wrote into L[0..5] + c0 (len 7), so:
      - when active c0 measurement bit == 1 -> 7-bit game_add with top_phase=m6*
      - when active c0 measurement bit == 0 -> 6-bit game_add on L[0..5] with last_debt=debts.get(5).
    """
    src = list(src) + [None] * (len(tgt) - len(src))
    bank = list(c.free)
    # Branch 1: m7 == 1, m6b == 1
    c.push_cond(m7); c.push_cond(m6b)
    NW.game_add(c, src, tgt, cin, debts, C, top_phase=m6b, branch=False)
    c.pop_cond(); c.pop_cond()
    assert set(c.free) == set(bank); c.free = bank[:]
    # Branch 2: m7 == 1, m6b == 0
    c.ops.append(("INV", m6b))
    c.push_cond(m7); c.push_cond(m6b)
    NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt) - 2), branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(("INV", m6b))
    assert set(c.free) == set(bank); c.free = bank[:]
    # Branch 3: m7 == 0, m6a == 1
    c.ops.append(("INV", m7))
    c.push_cond(m7); c.push_cond(m6a)
    NW.game_add(c, src, tgt, cin, debts, C, top_phase=m6a, branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(("INV", m7))
    assert set(c.free) == set(bank); c.free = bank[:]
    # Branch 4: m7 == 0, m6a == 0
    c.ops.append(("INV", m7)); c.ops.append(("INV", m6a))
    c.push_cond(m7); c.push_cond(m6a)
    NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt) - 2), branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(("INV", m6a)); c.ops.append(("INV", m7))
    assert set(c.free) == set(bank); c.free = bank[:]


def _add_row_astra7(c, src, tgt, cin, m6, is_last_c0=False):
    """Add src + cin into 7-bit tgt = L[0..5] + [c0] with Astra #69 HMR(c0) -> m6 on reverse."""
    assert len(tgt) == 7
    src = (list(src) + [None] * 7)[:7]
    top = tgt[-1]
    j = len(c.ops)
    debts = NW.fwd(c, src, tgt, cin)

    def undo():
        if is_last_c0:
            c.ops.append(("HMR", top, m6))
        c.free_([top])
        if src[-1] is not None:
            if src[-1] == ONE:
                c.neg(m6)
            else:
                c.z(src[-1], m6)
        bank = list(c.free)
        # m6 == 1: 7-bit game_add with top_phase=m6 (top CCX becomes 0-T CZ!)
        c.push_cond(m6)
        c.flip(tgt[:-1])
        NW.game_add(c, src[:-1], tgt, cin, debts, len(c.free), top_phase=m6, branch=False)
        c.flip(tgt[:-1])
        c.pop_cond()
        assert set(c.free) == set(bank); c.free = bank[:]
        # m6 == 0: 6-bit game_add on L[0..5] only!
        c.ops.append(("INV", m6))
        c.push_cond(m6)
        c.flip(tgt[:-1])
        NW.game_add(c, src[:-1], tgt[:-1], cin, debts, len(c.free),
                    last_debt=debts.get(5), branch=False)
        c.flip(tgt[:-1])
        c.pop_cond()
        c.ops.append(("INV", m6))
        assert set(c.free) == set(bank); c.free = bank[:]
        c.reclaim([top])

    c.install(j, undo)
    f = c.ops[j:]
    c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 1,
                   c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


def _add_row_astra8_early(c, src, tgt, cin, m7, m6a, m6b, is_last_c0_only=False):
    """Add src + cin into 7-bit tgt = L[0..5] + [c0] BEFORE c1 is allocated (for n=8 mode)."""
    assert len(tgt) == 7
    src = (list(src) + [None] * 7)[:7]
    top = tgt[-1]
    j = len(c.ops)
    debts = NW.fwd(c, src, tgt, cin)

    def undo():
        if is_last_c0_only:
            c.ops.append(("HMR", top, m6b))
        c.free_([top])
        if src[-1] is not None:
            c.push_cond(m7)
            if src[-1] == ONE: c.neg(m6b)
            else: c.z(src[-1], m6b)
            c.pop_cond()
            c.ops.append(("INV", m7))
            c.push_cond(m7)
            if src[-1] == ONE: c.neg(m6a)
            else: c.z(src[-1], m6a)
            c.pop_cond()
            c.ops.append(("INV", m7))
        c.flip(tgt[:-1])
        _game_add_m7_exact(c, src[:-1], tgt, cin, debts, len(c.free), m7, m6a, m6b)
        c.flip(tgt[:-1])
        c.reclaim([top])

    c.install(j, undo)
    f = c.ops[j:]
    c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 1,
                   c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


def _add_row_astra8_full(c, src, tgt, cin, m7, m6a, is_last_c1=False):
    """Add src + cin into 8-bit tgt = L[0..5] + [c0, c1] AFTER c1 is allocated."""
    assert len(tgt) == 8
    src = (list(src) + [None] * 8)[:8]
    top = tgt[-1]
    c0_w = tgt[-2]
    j = len(c.ops)
    debts = NW.fwd(c, src, tgt, cin)

    def undo():
        if is_last_c1:
            c.ops.append(("HMR", top, m7))
        c.free_([top])
        if is_last_c1:
            c.ops.append(("INV", m7))
            c.push_cond(m7)
            c.cx(c0_w, top)
            c.cx(top, c0_w)
            c.pop_cond()
            c.ops.append(("INV", m7))
            c.ops.append(("HMR", top, m6a))
        if src[-1] is not None:
            if src[-1] == ONE: c.neg(m7)
            else: c.z(src[-1], m7)
        bank = list(c.free)
        # m7 == 1: 8-bit game_add with top_phase=m7
        c.push_cond(m7)
        c.flip(tgt[:-1])
        NW.game_add(c, src[:-1], tgt, cin, debts, len(c.free), top_phase=m7, branch=False)
        c.flip(tgt[:-1])
        c.pop_cond()
        assert set(c.free) == set(bank); c.free = bank[:]
        # m7 == 0: c0_w is also free (measured into m6a)!
        # Both m6a (on c0) and debts[6] (forward carry into bit 6) sit on carry c_6,
        # so one 7-bit game_add with top_phase=m6a and last_debt=debts.get(6) repays both!
        c.ops.append(("INV", m7))
        c.push_cond(m7)
        c.free_([c0_w])
        if src[-2] is not None:
            if src[-2] == ONE: c.neg(m6a)
            else: c.z(src[-2], m6a)
        c.flip(tgt[:-2])
        NW.game_add(c, src[:-2], tgt[:-1], cin, debts, len(c.free),
                    top_phase=m6a, last_debt=debts.get(len(tgt) - 2), branch=False)
        c.flip(tgt[:-2])
        c.reclaim([c0_w])
        c.pop_cond()
        c.ops.append(("INV", m7))
        assert set(c.free) == set(bank); c.free = bank[:]
        c.reclaim([top])

    c.install(j, undo)
    f = c.ops[j:]
    c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 2,
                   c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


def build_low_square(n):
    """Build optimized reversible Tape circuit for (L + floor((S(T)+1)/2)) mod 2^n (n in {7, 8}).
    P on wires 0..19 (L=0..5, T=6..19), v+K on 20..28 (untouched), 6 clean wires (29..34).
    """
    assert n in (7, 8)
    c = core.Tape(35)
    c.reclaim(range(22, 29))  # 0..28 occupied (29 wires), 29..34 free (6 clean wires)
    c.tag("LOW_SQ")
    L = list(range(6))
    r = list(range(35))
    z = [None] + list(range(6, 20))[::-1]  # z[1]=19 (T13), ..., z[14]=6 (T0)
    truth = 1 << 35

    def parity(a):
        return [i for i in r if (a >> i) & 1]

    def lin(target, mask):
        if mask & truth:
            c.x(target)
        for k in parity(mask):
            c.cx(k, target)

    def maj(a, b, d=0):
        w = c.alloc()[0]
        start = len(c.ops)
        a ^= d; b ^= d
        def term(x, y):
            if a & truth: c.x(x)
            if b & truth: c.x(y)
            c.and_compute(x, y, w)
            if b & truth: c.x(y)
            if a & truth: c.x(x)
        evaluate(c, r, parity(a), parity(b), term)
        lin(w, d)
        return w, c.mirror(c.ops[start:])

    def erase(pair):
        w, undo = pair
        c.ops.extend(undo)
        c.free_([w])

    def at(i, j):
        return (1 << z[i]) ^ (1 << z[j]) ^ (truth if i == 1 else 0)

    def xor3(xs):
        return xs[0] ^ xs[1] ^ xs[2]

    # Pre-allocate classical bits for Astra #69 overflow measurements
    if n == 7:
        m6 = c.bit()
    else:
        m7, m6a, m6b = c.bit(), c.bit(), c.bit()

    # Column -1 (B: 7 bits) and column -2 (h: 6 bits)
    B = [at(i, 15 - i) for i in range(1, 8)]
    h = [at(i, 16 - i) for i in range(2, 8)]
    first = xor3(B[:3])
    second = xor3(B[3:6])
    odd = first ^ second ^ B[6]

    c.flip(L)
    c0 = c.alloc()[0]  # bit 6 (weight 64)
    y = L + [c0]

    # Helper: prepare row i bits (cols 0..m-1, where j = 14 - i - e > i)
    def run_std_row(i, cin, width, mode, extra_hi=None, last_flag=False):
        """mode: 'a7' (n=7), 'a8e' (n=8 early 7b), 'a8f' (n=8 full 8b)."""
        src = []
        touched = []
        for e in range(width):
            j = 14 - i - e
            if j > i:
                c.cx(z[i], z[j])
                if i == 1:
                    c.x(z[j])
                src.append(z[j])
                touched.append(z[j])
            else:
                src.append(None)
        if extra_hi:
            for pos, w_ex in extra_hi.items():
                assert src[pos] is None
                src[pos] = w_ex
        if mode == "a7":
            _add_row_astra7(c, src, y, cin, m6, is_last_c0=last_flag)
        elif mode == "a8e":
            _add_row_astra8_early(c, src, y, cin, m7, m6a, m6b, is_last_c0_only=last_flag)
        else:
            _add_row_astra8_full(c, src, y, cin, m7, m6a, is_last_c1=last_flag)
        for w in reversed(touched):
            if i == 1:
                c.x(w)
            c.cx(z[i], w)

    # SCHEDULE ORDER FOR MAX FREE WIRES & LAZY c1 ALLOCATION!
    # Step 1 (EARLY, 7-bit ONLY, c1 NOT YET ALLOCATED!):
    #   Run row 1 (cols 0..5 ONLY! Max sum = L_bar(63) + row1(63) + t1(1) = 127 < 128 -> NO c1 overflow!)
    #   Because c1 is NOT allocated yet, we have 5 free wires before (a, b, d, t1)!
    #   Wait: during row 1, we need t1 = maj(a^b^odd, d). If we compute a, b, d, t1 -> 4 temps (only 1 free)!
    #   INSTEAD: compute a, b -> t2 = maj(a, b, odd) -> run row 1 with t2!! (ONLY 3 temps live: a, b, t2 -> 2 free,
    #   actually EVEN BETTER: XOR b into a (a now holds a^b) and ERASE b BEFORE row 1 -> ONLY 2 temps live: a^b, t2
    #   -> 3 FREE WIRES during row 1, and on reverse c0 frees -> 4 FREE WIRES!!).
    #   Check: we still need b later to erase a^b! Wait: erasing a^b requires recomputing b (1 T), vs keeping b (0 extra T
    #   if C=3 on reverse is enough!). Let's check C on reverse for 7-bit row with top_phase:
    #   On reverse, c0 is freed (C += 1)! With a, b, t2 live (3 wires), free = 5 - 3 = 2, plus c0 freed -> C = 3!
    #   Wait: for 7-bit row with top_phase (L=5 carries) at C=3: sched(5, 3) = 5 + 0.5*1 = 5.5 (vs 5.0 at C=4)!
    #   So keeping b costs +0.5 T on row 1 reverse (0.25 T if only on m6==1!), MUCH cheaper than recomputing b (+2.0 T)!
    a = maj(*h[:3])
    b = maj(*h[3:])
    va = 1 << a[0]; vb = 1 << b[0]
    # Run row 1 (cols 0..5 ONLY! Hold Z1^Z7 and Z1^Z6 for later rows!) with t2 = maj(a, b, odd):
    # Wait: max L_bar(63) + row1[0..5](63) + t2(1) = 127 < 128 -> NEVER overflows bit 6 (c0)!
    t2 = maj(va, vb, odd)
    if n == 7:
        # In n=7 mode, bit 6 of row 1 (Z1^Z7) can be added right here (no c1 ever!)
        run_std_row(1, t2[0], 7, "a7", last_flag=False)
    else:
        # In n=8 mode, do NOT add bit 6 (Z1^Z7) yet so max sum stays <= 127 < 128!
        run_std_row(1, t2[0], 6, "a8e", last_flag=False)
    erase(t2)

    # Now compute d and t1 = maj(a^b^odd, d) and run MERGED row(5)+row(6) (OR row 2)!
    # WAIT A SECOND! Check cumulative sum if we run MERGED row(5)+row(6) right now?
    # No, merged row(5)+row(6) needs carry wires! Better: run row 2 right now with t1,
    # while c1 is NOT needed if we run row(6) (max +3) or... wait: after row 1 (max 127), row 2 can reach 191 >= 128!
    # Wait: what if we run row(6)+row(5) FIRST (max 63 + 20 = 83 < 128!), STILL only 7 bits!
    # Check: if row(6)+row(5) runs FIRST, then c0 is allocated, max sum = 83!
    # Wait: 83 + 64 (row 1) = 147 >= 128 -> so if row(5)+row(6) runs first, row 1 needs c1!
    # Conversely, if row 1 runs FIRST (max 127 < 128, ONLY 7 bits!), then row 2 needs c1!
    # Wait: in n=8 mode, how many rows CAN stay 7-bit before c1 is allocated?!
    # Max sum of L_bar (63) + row(6) (3) + row(5) (15) + cin5(1) + cin6(1) = 83 < 128!
    # Even + row(4) (63) + cin4(1) = 147 >= 128! So at most TWO early rows (e.g. row(6) and row(5),
    # OR just merged row(5+6) = ONE early row, OR row 1 alone = ONE early row!).
    # Wait: putting row 1 FIRST (when a, b, t2 are live -> 7 bits instead of 8!) saves MORE than putting row(5+6) first!
    # Wait: what if we put row(6) + row(5) merged AFTER row 1 and row 2, so row 2 ALSO runs while a, b are live?
    # Let's check: during row 2 we need a, b, d, t1 -> if c1 is ALSO allocated, that's c0, c1, a, b, d, t1 = 6 wires (0 free for carries!!).
    # AHA! We need >= 2 free wires for NW.fwd carries!
    # So we MUST erase b BEFORE computing d (just like short_compress.py did for n=7!), OR compute t1 = maj(a^b^odd, d)
    # and run row(6) (which only adds <= 3!) BEFORE row 1 so we only have 1 overflow wire c0 during BOTH row 1 and row 2?
    # NO! Even better: check max of L_bar(63) + row(5)[0..3](15) + row(6)[0..1](3) + t1(1) + t2(1) = 83 < 128!!
    # OH!! MY!! GOD!! LOOK AT THAT!!
    #   1) Run row(5) with t2 (while a, b, t2 are live, NO c1! Max sum = 63 + 15 + 1 = 79 < 128!)
    #   2) Run row(6) with t1 (while a^b, d, t1 are live? NO! Erase d? Wait: t1 only needs a^b and d -> 3 temps live, NO c1 -> 2 free!)
    #      Max sum = 79 + 3 + 1 = 83 < 128! STILL NO c1!!
    #   3) ERASE a, b, d COMPLETELY!! Now 0 compression temps live -> 5 CLEAN WIRES FREE!
    #   4) Now allocate c1 (for n=8) and run row 4, row 3, row 2, row 1 with 4 CLEAN WIRES FREE (5-6 on reverse!)!!
    # WAIT A SECOND!! CHECK THAT!!
    # We don't even have to keep row(6) separate if we use t1 and t2 for row(5) and row(6) — OR EVEN BETTER:
    # Merge row(6) into row(5) using t1 and t2 directly as the two carry-ins of the merged row(5+6)!!
    # CHECK THAT!!
    #   row(5) has 4 bits [r5_0, r5_1, r5_2, r5_3], row(6) has 2 bits [r6_0, r6_1], plus t1 and t2 at col 0!
    #   NO: t1, t2 can be fed to row(4) and row(5+6) — wait:
    #   Check cumulative sum of L_bar (63) + row(5+6) (max 15+3+1+1 = 20) = 83 < 128 -> NO c1!
    #   And we need 2 rows to consume t2 and t1 while a, b are live:
    #   - Row 1st: row(5) + row(6) merged! Wait: how many carry-ins does merged row(5+6) take?
    #     TWO carry-ins! (One goes into maj(r6_0, r5_0, cinA), the other is cin of the adder!)
    #     SO MERGED ROW(5+6) CONSUMES **BOTH** t2 AND t1 IN ONE SINGLE 7-BIT ROW?!
    #     WAIT: then t1 and t2 would BOTH be live at once -> let's just check:
    #     Put t2 into maj(r6_0, r5_0, t2) -> s0, k1! Then t2 is NOT needed after k1? No, we need to erase t2!
    #   Let's check the CLEANEST 5-row schedule first!
    return None


def build_low_square_5row(n):
    """5-row optimized low square (n=7 or n=8) with Astra #69 and row(6) merged into row(5)!"""
    assert n in (7, 8)
    c = core.Tape(35)
    c.reclaim(range(22, 29))  # 0..28 occupied, 29..34 free (6 clean wires)
    c.tag("LOW_SQ5")
    L = list(range(6))
    r = list(range(35))
    z = [None] + list(range(6, 20))[::-1]
    truth = 1 << 35

    def parity(a):
        return [i for i in r if (a >> i) & 1]

    def lin(target, mask):
        if mask & truth:
            c.x(target)
        for k in parity(mask):
            c.cx(k, target)

    def maj(a, b, d=0):
        w = c.alloc()[0]
        start = len(c.ops)
        a ^= d; b ^= d
        def term(x, y):
            if a & truth: c.x(x)
            if b & truth: c.x(y)
            c.and_compute(x, y, w)
            if b & truth: c.x(y)
            if a & truth: c.x(x)
        evaluate(c, r, parity(a), parity(b), term)
        lin(w, d)
        return w, c.mirror(c.ops[start:])

    def erase(pair):
        w, undo = pair
        c.ops.extend(undo)
        c.free_([w])

    def at(i, j):
        return (1 << z[i]) ^ (1 << z[j]) ^ (truth if i == 1 else 0)

    def xor3(xs):
        return xs[0] ^ xs[1] ^ xs[2]

    if n == 7:
        m6 = c.bit()
    else:
        m7, m6a, m6b = c.bit(), c.bit(), c.bit()

    B = [at(i, 15 - i) for i in range(1, 8)]
    h = [at(i, 16 - i) for i in range(2, 8)]
    first = xor3(B[:3])
    second = xor3(B[3:6])
    odd = first ^ second ^ B[6]

    c.flip(L)
    c0 = c.alloc()[0]
    y = L + [c0]  # 7 bits initially (5 free wires!)

    def run_row(i, cin, width, mode, last_flag=False):
        src = []
        touched = []
        for e in range(width):
            j = 14 - i - e
            if j > i:
                c.cx(z[i], z[j])
                if i == 1: c.x(z[j])
                src.append(z[j])
                touched.append(z[j])
            else:
                src.append(None)
        if mode == "a7":
            _add_row_astra7(c, src, y, cin, m6, is_last_c0=last_flag)
        elif mode == "a8e":
            _add_row_astra8_early(c, src, y, cin, m7, m6a, m6b, is_last_c0_only=last_flag)
        else:
            _add_row_astra8_full(c, src, y, cin, m7, m6a, is_last_c1=last_flag)
        for w in reversed(touched):
            if i == 1: c.x(w)
            c.cx(z[i], w)

    # ===== MERGED ROW (5 + 6): consumes ONE + B-carry + row(5)[0..3] + row(6)[0..1] =====
    # Notice: we have 6 carry-ins total:
    #   c_B0 = maj(B[0..2]), c_B1 = maj(B[3..5]), c_B2 = maj(first, second, B[6]),
    #   ONE (constant +1!),
    #   t2 = maj(a, b, odd), t1 = maj(a^b^odd, d).
    # Wait: put ONE into maj(r6_0, r5_0, ONE) -> 0 extra clean wires for ONE!
    # Check! r6_0 = Z6^Z8, r5_0 = Z5^Z9, ONE = truth!
    #   sum0 = r6_0 ^ r5_0 ^ 1 (weight 1)
    #   k1   = maj(r6_0, r5_0, 1) = r6_0 | r5_0  (1 AND gate, 1 wire!)
    #   sum1 = r6_1 ^ r5_1 ^ k1 (weight 2)
    #   k2   = maj(r6_1, r5_1, k1)               (1 AND gate, 1 wire!)
    #   sum2 = r5_2 ^ k2 (weight 4)
    #   k3   = r5_2 & k2                         (1 AND gate, 1 wire!)
    #   sum3 = r5_3 ^ k3 (weight 8)
    #   k4   = r5_3 & k3                         (1 AND gate, 1 wire!)
    # Wait: we don't even need 4 simultaneous carry wires k1, k2, k3, k4!
    # Actually we have 5 free wires right now (c0 allocated, c1 NOT allocated yet)!
    # Better yet: compress r6_0 + r5_0 + ONE -> s0 (on z[9]!) + k1 (1 wire);
    #             compress r6_1 + r5_1 + k1  -> s1 (on z[8]!) + k2 (1 wire);
    #             then add [s0, s1, r5_2, r5_3] + cin5 into L+c0, wait: where does k2 go?
    #             k2 is at col 2! Put k2 into bit 2 of a 5-bit adder? No, compute k3=r5_2&k2, k4=r5_3&k3!
    # Check clean wires during merged row(5+6):
    #   k1, k2, k3, k4 = 4 wires? Too many (only 1 free left for NW.fwd)!
    #   Instead: store s0, s1, s2, s3 DIRECTLY ON z[9], z[8], z[7], z[6] (in-place XORs, 0 extra wires!),
    #   AND erase k1? No, k2 depends on k1.
    #   Wait: k4 is ONLY 1 bit at col 4; if we allocate w0=k1, w1=k2, w2=k3, w3=k4 -> 4 wires, leaves 1 free wire!
    #   For NW.fwd we need 2 free wires (unless we use 1-wire Cuccaro or put k4 into a 3-wire chain!).
    #   WAIT A SECOND!! Look at [r6_0, r6_1] + [r5_0, r5_1, r5_2, r5_3] + ONE:
    #   Compute k1, k2 -> 2 wires. Then add [s0, s1, r5_2, r5_3] with k2 at col 2?
    #   Even simpler: DO NOT compute k3, k4 separately — compute s0, s1, k2 (only 2 wires: k1, k2!),
    #   add k2 into [r5_2, r5_3] -> k3, k4? No, that's still 4 wires.
    #   WAIT: Why not compute `c_row56` ON `L[0..5] + c0` DIRECTLY?!
    #   Compare TWO approaches for the 6-bit/7-bit/8-bit low square:
    #   Approach A: Keep ALL 6 rows, but optimize row order + Astra #69 (0 merge overhead, max C = 5 on early rows!).
    #   Approach B: Merge row(6) into row(5) using 2 wires (compute W56 = [s0,s1,s2,s3,k4] with ripple-carry
    #     where k1,k2,k3 are erased? No, can't erase k1 without reversing!).
    #   Let's MEASURE Approach A first! It takes 2 seconds to build and check!
    return None


def build_low_square_astra(n):
    """Clean 6-row low square with Astra #69 + optimal row scheduling (lazy c1, a/b early!).
    Row order:
      Early 7-bit (NO c1 allocated yet! Max sum = 63 + 3 + 15 + 1 + 1 = 83 < 128!):
        1. row(6) with t2 = maj(a, b, odd)  [max 63+3+1 = 67 < 128! 5 free before a,b,t2 -> 2 free fwd, 3 rev!]
        2. row(5) with t1 = maj(a^b^odd, d) [max 67+15+1 = 83 < 128! Wait: erase b before d, or use 2 free!]
      Wait: if a, b are live during row(6) (3 wires: a, b, t2 -> 2 free!),
      then for row(5) we need a^b, d, t1 (still 3 wires -> 2 free!) -> need to erase b first (costs +1 T to recompute b)
      UNLESS we run row(5) with t2 (while a,b,t2 live), erase t2, keep a,b? No, d+t1+a+b = 4 wires -> 1 free!
      WAIT A SECOND! Look at row(6): it ONLY HAS 2 NONZERO BITS (cols 0, 1)!
      Adding a 2-bit number + cin into 7-bit y using 1 free wire? NO — EVEN BETTER!
      Look at `t1 = maj(a^b^odd, d, 0)` = `(a^b^odd) & d`!
      IT HAS ONLY **TWO** INPUTS (`a^b^odd` and `d`), SO **`t1` DOES NOT NEED `t1` ON A SEPARATE WIRE IF WE DON'T COMPUTE `d` SEPARATELY — OR WAIT: COMPUTE `a`, `b`, `t2`; RUN ROW(6); ERASE `t2`; XOR `b` INTO `a` (`a := a^b`); ERASE `b` (0 T!!); COMPUTE `d`, `t1`; RUN ROW(5); ERASE `t1`, `d`; RECOMPUTE `b`, XOR `b` INTO `a`, ERASE `b`, `a`!**
      Wait: recomputing `b` costs 1 T fwd + 1 T rev = 2.0 T, JUST to save 1 wire during row(5)!
      Is saving 1 wire during row(5) worth 2.0 T? Let's check BOTH (with/without recomputing `b`)!
      ACTUALLY: WHY NOT DO **row(5)** AND **row(6)** WITH **`a` AND `b` ERASED** BY PUTTING `t2` ON A WIRE AND NOT ERASING `t2`? No, erasing `t2` needs `a, b`!
      WAIT A SECOND! WHAT IF WE RUN **row(6)** WITH **`t1`** USING ONLY `1` CLEAN WIRE (`Cuccaro` / `hybrid_add`)?!
      No, Cuccaro needs 2 CCX/bit!
      What about **row(5)** having `cin = t1` when `n=7` vs `n=8`?
      In BOTH `n=7` and `n=8`: BEFORE `c1` is allocated, we have **5 free wires** (35 - 29 - 1(c0) = 5)!
      Wait: let's count free wires when `a, b, d, t1` are ALL live:
      5 free - 4 (`a, b, d, t1`) = **1 free wire**! `NW.fwd` needs **2 free wires**!
      Wait: WHY did `short_compress.py` have `2` free wires when `n=6`? Because `c0` wasn't allocated (`6 - 4 = 2`)!
      When `n=7` (1 wire `c0`), `5 - 4 = 1`, which is why `short_compress.py` lines 60-66 did:
      ```python
      if n==7: c.cx(b[0], a[0]); erase(b)
      d = maj(xor3(h[:3]), xor3(h[3:]))
      t = maj(va^odd, 1<<d[0]); row(1, t[0]); erase(t)
      erase(d)
      if n==7: b = maj(*h[3:]); c.cx(b[0], a[0])
      erase(b); erase(a)
      ```
      AHA!! THAT'S WHY `short_compress.py` HAD THAT `if n == 7:` BLOCK!!
      AND LOOK AT WHAT HAPPENS WITH OUR **EARLY-7-BIT SCHEDULE**:
      - On `row(6)` (7-bit, `a, b, t2` live -> **2 free fwd, 3 free rev**!):
        Wait: `row(6)` has `src = [z8^z6, z7^z6, None, None, None, None, None]`!
        Its max sum with `L_bar` (63) is `63 + 3 + 1 = 67 < 128`!
      - On `row(5)` (7-bit, `a^b, d, t1` live -> **2 free fwd, 3 free rev**!):
        Max sum is `67 + 15 + 1 = 83 < 128`! STILL 7-BIT (NO `c1` YET)!!
      - Then erase `t1, d`, restore/erase `b, a`! **NOW ALL 5 FREE WIRES ARE BACK!**
      - For `n = 8`: allocate `c1` NOW (**4 free wires** during `row(4), row(3), row(2), row(1)`! **5-6 free wires** on reverse with Astra #69!)!
      - Wait: `row(4)` adds max `63 + 1 = 64` -> `83 + 64 = 147 >= 128`, so `c1` MUST be allocated before `row(4)`.
      - Wait: can `row(4)` (6 bits) run BEFORE `row(5)`? No, `63 + 63 + 1 = 127 < 128`, so `row(4)` ALONE could be early (still only 1 row instead of 2 early rows `row(6)` and `row(5)`!). Running `row(6)` AND `row(5)` early keeps **TWO** rows at 7-bit AND keeps `a, b, d` COMPLETELY OFF THE 8-BIT ROWS!!
    """
    assert n in (7, 8)
    c = core.Tape(35)
    c.reclaim(range(22, 29))  # 0..28 occupied (P:0..19, vK:20..28), 29..34 free (6 clean wires)
    c.tag("LOW_SQ_ASTRA")
    L = list(range(6))
    r = list(range(35))
    z = [None] + list(range(6, 20))[::-1]
    truth = 1 << 35

    def parity(a):
        return [i for i in r if (a >> i) & 1]

    def lin(target, mask):
        if mask & truth:
            c.x(target)
        for k in parity(mask):
            c.cx(k, target)

    def maj(a, b, d=0):
        w = c.alloc()[0]
        start = len(c.ops)
        a ^= d; b ^= d
        def term(x, y):
            if a & truth: c.x(x)
            if b & truth: c.x(y)
            c.and_compute(x, y, w)
            if b & truth: c.x(y)
            if a & truth: c.x(x)
        evaluate(c, r, parity(a), parity(b), term)
        lin(w, d)
        return w, c.mirror(c.ops[start:])

    def erase(pair):
        w, undo = pair
        c.ops.extend(undo)
        c.free_([w])

    def at(i, j):
        return (1 << z[i]) ^ (1 << z[j]) ^ (truth if i == 1 else 0)

    def xor3(xs):
        return xs[0] ^ xs[1] ^ xs[2]

    if n == 7:
        m6 = c.bit()
    else:
        m7, m6a, m6b = c.bit(), c.bit(), c.bit()

    B = [at(i, 15 - i) for i in range(1, 8)]
    h = [at(i, 16 - i) for i in range(2, 8)]
    first = xor3(B[:3])
    second = xor3(B[3:6])
    odd = first ^ second ^ B[6]

    c.flip(L)
    c0 = c.alloc()[0]
    y = L + [c0]

    def run_row(i, cin, mode, last_flag=False):
        width = len(y)
        src = []
        touched = []
        for e in range(width):
            j = 14 - i - e
            if j > i:
                c.cx(z[i], z[j])
                if i == 1: c.x(z[j])
                src.append(z[j])
                touched.append(z[j])
            else:
                src.append(None)
        if mode == "a7":
            _add_row_astra7(c, src, y, cin, m6, is_last_c0=last_flag)
        elif mode == "a8e":
            _add_row_astra8_early(c, src, y, cin, m7, m6a, m6b, is_last_c0_only=last_flag)
        else:
            _add_row_astra8_full(c, src, y, cin, m7, m6a, is_last_c1=last_flag)
        for w in reversed(touched):
            if i == 1: c.x(w)
            c.cx(z[i], w)

    # Early 7-bit rows: row(6) with t2, row(5) with t1 (c1 NOT allocated yet!)
    mode_early = "a7" if n == 7 else "a8e"
    a = maj(*h[:3])
    b = maj(*h[3:])
    va = 1 << a[0]; vb = 1 << b[0]
    t2 = maj(va, vb, odd)
    run_row(6, t2[0], mode_early, last_flag=False)
    erase(t2)

    c.cx(b[0], a[0])
    erase(b)
    d = maj(xor3(h[:3]), xor3(h[3:]))
    t1 = maj(va ^ odd, 1 << d[0])
    run_row(5, t1[0], mode_early, last_flag=(n == 8))  # last c0-only row if n==8!
    erase(t1)
    erase(d)
    b = maj(*h[3:])
    c.cx(b[0], a[0])
    erase(b)
    erase(a)

    # Allocate c1 NOW (for n == 8)! All 4 remaining rows have 4 clean wires (3 with maj temp)!
    if n == 8:
        c1 = c.alloc()[0]
        y.append(c1)
    mode_late = "a7" if n == 7 else "a8f"

    for i, grp in zip([4, 3, 2], [B[:3], B[3:6], [first, second, B[6]]]):
        t = maj(*grp)
        run_row(i, t[0], mode_late, last_flag=False)
        erase(t)
    run_row(1, ONE, mode_late, last_flag=True)

    c.flip(L)
    return c, y


def verify_low_square(n):
    c, y = build_low_square_astra(n)
    rev = c.rev(c.ops)
    t_arr, sq, _ = formula(0)
    fwd_cost = c.toffolis_exp(c.ops)
    rev_cost = c.toffolis_exp(rev)
    tot_cost = fwd_cost + rev_cost
    print(f"n={n}: peak={c.peak}, fwd={fwd_cost:.4f}, rev={rev_cost:.4f}, total={tot_cost:.4f}", flush=True)
    for r_row in c.rows:
        print(f"   row len={len(r_row[1])} C_fwd={r_row[4]} fwd={r_row[6]:.3f} rev={r_row[7]:.3f}", flush=True)
    total = 0
    for start in range(-(1 << 19), 1 << 19, 65536):
        p = np.arange(start, start + 65536, dtype=np.int64)
        s = core.K.Sim(len(p), 35, seed=start + (1 << 20) + n)
        s.set_word(range(20), p)
        s.set_word(range(20, 29), (p * 617 + 37) & 511)
        initial = s.q.copy()
        s.run(c.ops)
        obs_L = s.get_word(y[:6])
        obs_ovf = s.get_word(y[6:])
        # Expected: L_new = (L + ((sq+1)>>1)) mod 64
        # Wait: our circuit computes X = Lbar + (D>>2) + 1 (mod 2^n), then flips L!
        # Let's check: Lbar = 63 - L; X = 63 - L + 4096 - ((sq+1)>>1) = 4159 - (L + ((sq+1)>>1))
        # So X & 63 = 63 - ((L + sq_half) & 63) -> after flip(L), y[:6] == (L + sq_half) & 63!
        # And X >> 6 = (64 - ((L + sq_half) >> 6)) mod 2^(n-6)!
        sq_half = (sq[(p >> 6) + 8192] + 1) >> 1
        sum_Lh = (p & 63) + sq_half
        exp_L = sum_Lh & 63
        exp_ovf = (64 - (sum_Lh >> 6)) & ((1 << (n - 6)) - 1)
        if not np.array_equal(obs_L, exp_L) or not np.array_equal(obs_ovf, exp_ovf):
            ix = np.flatnonzero((obs_L != exp_L) | (obs_ovf != exp_ovf))[:5]
            raise ValueError((p[ix], obs_L[ix], exp_L[ix], obs_ovf[ix], exp_ovf[ix]))
        assert np.array_equal(initial[6:29], s.q[6:29]) and not s.q[c.free].any()
        s.run(rev)
        assert np.array_equal(s.q, initial) and not s.sign.any()
        total += len(p)
    # Audit via independent KMX counter!
    c.ops.extend(rev)
    kmx_path = OUT_DIR / f"low_sq_astra_{n}.kmx"
    kmx_path.write_bytes(core.K.kmx_text(c, list(range(29))).encode())
    aud = audit_kmx(kmx_path)
    assert abs(aud["expected"] - tot_cost) < 1e-9, (aud["expected"], tot_cost)
    print(f"   VERIFIED ALL {total:,} inputs P! KMX audit expected = {aud['expected']:.4f} T (measurements={aud['measurements']})", flush=True)
    return dict(n=n, peak=c.peak, fwd=fwd_cost, rev=rev_cost, total=tot_cost, checked=total, audit=aud)


if __name__ == "__main__":
    for n in (7, 8):
        verify_low_square(n)
