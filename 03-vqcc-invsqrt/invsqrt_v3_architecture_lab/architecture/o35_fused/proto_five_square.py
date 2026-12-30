# SPDX-License-Identifier: Apache-2.0
"""Gate-level Tape prototype & exact audit benchmark for optimized low square (FIVE skeleton):
  - Generalized Astra #69 Stash Theorem (row(5) stashes c_4 in c0 -> row(6) absorbs c_4 @4 with 0 T!)
  - Support L=6 (6+2 = 8 bits) AND L=7 (7+2 = 9 bits)
  - Support nh in {6, 5, 3} (nh=5 uses exact 2-AND h-compression, dropping d, t1, and b-recompute!)
  - c.tag('FIVE') enabling pay2, exact K.Sim verification (forward + reverse), and audit_cost.count!"""
import os, sys
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "architecture" / "council58"))
sys.path.insert(0, str(ROOT / "architecture" / "council58" / "engine"))
sys.path.insert(0, str(ROOT / "architecture" / "neon58_short"))
sys.path.insert(0, str(ROOT / "architecture" / "o35_curve"))

import core
from core import NW, ONE
from logic import evaluate
from audit_cost import count as audit_kmx
from screen_v2 import z_bits
from explore_sweet_spots import folded_square_partial_h

OUT_DIR = Path(__file__).resolve().parent


def _game_add_mhi_exact(c, src, tgt, cin, debts, C, mhi, mlo_a, mlo_b):
    """Reverse an early (L+1)-bit row when final output has (L+2) bits (c0, c1)."""
    src = list(src) + [None] * (len(tgt) - len(src))
    bank = list(c.free)
    # mhi == 1, mlo_b == 1
    c.push_cond(mhi); c.push_cond(mlo_b)
    NW.game_add(c, src, tgt, cin, debts, C, top_phase=mlo_b, branch=False)
    c.pop_cond(); c.pop_cond()
    assert set(c.free) == set(bank); c.free = bank[:]
    # mhi == 1, mlo_b == 0
    c.ops.append(("INV", mlo_b))
    c.push_cond(mhi); c.push_cond(mlo_b)
    NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt) - 2), branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(("INV", mlo_b))
    assert set(c.free) == set(bank); c.free = bank[:]
    # mhi == 0, mlo_a == 1
    c.ops.append(("INV", mhi))
    c.push_cond(mhi); c.push_cond(mlo_a)
    NW.game_add(c, src, tgt, cin, debts, C, top_phase=mlo_a, branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(("INV", mhi))
    assert set(c.free) == set(bank); c.free = bank[:]
    # mhi == 0, mlo_a == 0
    c.ops.append(("INV", mhi)); c.ops.append(("INV", mlo_a))
    c.push_cond(mhi); c.push_cond(mlo_a)
    NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt) - 2), branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(("INV", mlo_a)); c.ops.append(("INV", mhi))
    assert set(c.free) == set(bank); c.free = bank[:]


def _add_row_early(c, src, tgt, cin, mhi, mlo_a, mlo_b, is_last_c0_only=False):
    """Standard (L+1)-bit early row (before c1 is allocated)."""
    n = len(tgt)
    src = (list(src) + [None] * n)[:n]
    top = tgt[-1]
    j = len(c.ops)
    debts = NW.fwd(c, src, tgt, cin)

    def undo():
        if is_last_c0_only:
            c.ops.append(("HMR", top, mlo_b))
        c.free_([top])
        if src[-1] is not None:
            c.push_cond(mhi)
            if src[-1] == ONE: c.neg(mlo_b)
            else: c.z(src[-1], mlo_b)
            c.pop_cond()
            c.ops.append(("INV", mhi))
            c.push_cond(mhi)
            if src[-1] == ONE: c.neg(mlo_a)
            else: c.z(src[-1], mlo_a)
            c.pop_cond()
            c.ops.append(("INV", mhi))
        c.flip(tgt[:-1])
        _game_add_mhi_exact(c, src[:-1], tgt, cin, debts, len(c.free), mhi, mlo_a, mlo_b)
        c.flip(tgt[:-1])
        c.reclaim([top])

    c.install(j, undo)
    f = c.ops[j:]
    c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 1,
                   c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


def _add_row_stashed(c, src, tgt, k_stash, cin, stash_bits, mhi, mlo_a, mlo_b):
    """Generalized Astra #69 Stash Row A (first row, c0=0):
    src has nonzero bits ONLY at 0..k_stash-1. Forward runs ONLY on tgt[:k_stash] + [c0],
    stashing carry c_{k_stash} in c0! Reverse runs full (L+1)-bit game_add repaying
    both its own carries 1..k_stash-1 AND stash_bits[k_stash..n-2] shared with Row B!"""
    n = len(tgt)
    src_full = (list(src) + [None] * n)[:n]
    assert all(x is None for x in src_full[k_stash:])
    top = tgt[-1]
    j = len(c.ops)
    debts = NW.fwd(c, src_full[:k_stash] + [None], tgt[:k_stash] + [top], cin)
    for pos, mb in stash_bits.items():
        assert pos not in debts
        debts[pos] = mb

    def undo():
        c.free_([top])
        c.flip(tgt[:-1])
        _game_add_mhi_exact(c, src_full[:-1], tgt, cin, debts, len(c.free), mhi, mlo_a, mlo_b)
        c.flip(tgt[:-1])
        c.reclaim([top])

    c.install(j, undo)
    f = c.ops[j:]
    c.rows.append([c.tags[-1][1], list(tgt[:k_stash] + [top]), src_full, cin, len(c.free), len(c.free) + 1,
                   c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


def _add_row_absorb(c, src, tgt, k_stash, cin, stash_bits, mhi, mlo_a, mlo_b, is_last_c0_only=False):
    """Generalized Astra #69 Absorb Row B (immediately after Stash Row A):
    src has src[k_stash:] == None. Forward swaps stashed carry out of c0 into temp h,
    runs NW.fwd with h at position k_stash reserving carry debts k_stash+1..n-2 into stash_bits,
    and measures HMR(h, stash_bits[k_stash])! Reverse runs normal (L+1)-bit game_add WITHOUT h!"""
    n = len(tgt)
    src_base = (list(src) + [None] * n)[:n]
    assert all(x is None for x in src_base[k_stash:])
    top = tgt[-1]
    bank = c.free[:]
    j = len(c.ops)
    h = c.alloc()[0]
    c.swap(h, top)
    src_fwd = src_base[:]
    src_fwd[k_stash] = h
    reserved = {pos: mb for pos, mb in stash_bits.items() if pos > k_stash}
    debts = NW.fwd(c, src_fwd, tgt, cin, reserved=reserved)
    c.ops.append(("HMR", h, stash_bits[k_stash]))
    c.free_([h])

    def undo():
        if is_last_c0_only:
            c.ops.append(("HMR", top, mlo_b))
        c.free_([top])
        c.flip(tgt[:-1])
        _game_add_mhi_exact(c, src_base[:-1], tgt, cin, debts, len(c.free), mhi, mlo_a, mlo_b)
        c.flip(tgt[:-1])
        c.reclaim([top])

    c.install(j, undo, bank)
    f = c.ops[j:]
    c.rows.append([c.tags[-1][1], list(tgt), src_fwd, cin, len(bank) - 1, len(bank) + 1,
                   c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


def _add_row_full(c, src, tgt, cin, mhi, mlo_a, is_last_c1=False):
    """Full (L+2)-bit row AFTER c1 is allocated."""
    n = len(tgt)
    src = (list(src) + [None] * n)[:n]
    top = tgt[-1]
    c0_w = tgt[-2]
    j = len(c.ops)
    debts = NW.fwd(c, src, tgt, cin)

    def undo():
        if is_last_c1:
            c.ops.append(("HMR", top, mhi))
        c.free_([top])
        if is_last_c1:
            c.ops.append(("INV", mhi))
            c.push_cond(mhi)
            c.cx(c0_w, top)
            c.cx(top, c0_w)
            c.pop_cond()
            c.ops.append(("INV", mhi))
            c.ops.append(("HMR", top, mlo_a))
        if src[-1] is not None:
            if src[-1] == ONE: c.neg(mhi)
            else: c.z(src[-1], mhi)
        bank = list(c.free)
        # mhi == 1: n-bit game_add with top_phase=mhi
        c.push_cond(mhi)
        c.flip(tgt[:-1])
        NW.game_add(c, src[:-1], tgt, cin, debts, len(c.free), top_phase=mhi, branch=False)
        c.flip(tgt[:-1])
        c.pop_cond()
        assert set(c.free) == set(bank); c.free = bank[:]
        # mhi == 0: c0_w ALSO freed (measured into mlo_a)!
        c.ops.append(("INV", mhi))
        c.push_cond(mhi)
        c.free_([c0_w])
        if src[-2] is not None:
            if src[-2] == ONE: c.neg(mlo_a)
            else: c.z(src[-2], mlo_a)
        c.flip(tgt[:-2])
        NW.game_add(c, src[:-2], tgt[:-1], cin, debts, len(c.free),
                    top_phase=mlo_a, last_debt=debts.get(n - 2), branch=False)
        c.flip(tgt[:-2])
        c.reclaim([c0_w])
        c.pop_cond()
        c.ops.append(("INV", mhi))
        assert set(c.free) == set(bank); c.free = bank[:]
        c.reclaim([top])

    c.install(j, undo)
    f = c.ops[j:]
    c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 2,
                   c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


def build_square_opt(L_bits, nh_keep, use_stash=True):
    """Build optimized low square for L_bits in {6, 7}, output L_bits + 2 bits = (L + H_sq) mod 2^(L+2)."""
    B = 20 - L_bits
    c = core.Tape(35)
    c.reclaim(range(22, 29))  # 0..28 live (P:0..19, vK:20..28), 29..34 clean (6 wires!)
    c.tag("FIVE")
    L_w = list(range(L_bits))
    T_w = list(range(L_bits, 20))
    r = list(range(35))
    z = [None] + T_w[::-1]  # z[1] = T[-1] (sign), ..., z[B] = T[0]
    truth = 1 << 35

    def parity(a):
        return [i for i in r if (a >> i) & 1]

    def lin(target, mask):
        if mask & truth: c.x(target)
        for k in parity(mask): c.cx(k, target)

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

    mhi, mlo_a, mlo_b = c.bit(), c.bit(), c.bit()

    # Exact B (i+j == 15) and h (i+j == 16) pairs with 1 <= i < j <= B:
    B_list = [at(i, 15 - i) for i in range(1, B + 1) if i < 15 - i <= B]
    h_full = [at(i, 16 - i) for i in range(1, B + 1) if i < 16 - i <= B]
    h = h_full[:nh_keep]

    # Exact constant check for rounding:
    # We compute H_sq = (sq + 1) >> 1 where sq = round(c0) - int_sum - (half_sum >> 1).
    # Note: int_sum = sum_{i+j<=14} (Z_i^Z_j)*2^(15-i-j) + sum_{i+j==15} (Z_i^Z_j) = 2*I + B_sum!
    # So sq = C_sq - 2*I - B_sum - (h_sum >> 1).
    # Thus H_sq = (C_sq + 1 - 2*I - B_sum - (h_sum >> 1)) >> 1
    #           = ((C_sq + 1) >> 1) - I - ((B_sum + (h_sum >> 1) + ((C_sq + 1) & 1 == 0? wait)) >> 1)!
    # Let's check parity carefully:
    #   ((C_sq + 1) - (B_sum + (h_sum>>1))) >> 1:
    #   Let K_const = C_sq + 1.
    #   If K_const is EVEN (K_const = 2*M):  (2*M - X) >> 1 = M - ((X + 1) >> 1) = M - 1 - ((X - 1) >> 1)
    #   If K_const is ODD  (K_const = 2*M+1):(2*M + 1 - X) >> 1 = M - (X >> 1)!
    # In our Tape we compute L_bar + I + carries (mod 2^(L+2))!
    # Wait: (2^L - 1 - L) + (I + carries) = 2^L - 1 + I + carries - L!
    # And we want (L + H_sq) mod 2^(L+2):
    #   H_sq = M - I - carries  =>  L + H_sq = M + L - I - carries = M + (2^L - 1) - [L_bar + I + carries]!
    # So negating [L_bar + I + carries] mod 2^(L+2) gives (L + H_sq - M - 2^L + 1) mod 2^(L+2)!!
    # Check when K_const = 2*M + 1 (odd): carries = X >> 1 (NO +1 inside X!!),
    # Check when K_const = 2*M     (even): carries = (X + 1) >> 1 (i.e. +1 at col -1, OR +1 at col 0 + (X-1)>>1)!
    # Let's compute C_sq from folded_square_partial_h for exactness!
    t_g = np.arange(-(1 << (B - 1)), 1 << (B - 1), dtype=np.int64)
    sq_ref, _, _, _ = folded_square_partial_h(z_bits(t_g, B), B, 27 - 2 * L_bits, nh_keep, max_i=7)
    # Evaluate C_sq = sq_ref when all Z_i^Z_j == 0 (i.e. t_g = -1 -> Z = [1,0,0,...] or t_g = 0 -> Z = [0,1,1,...]?
    # Wait: Z[1]=0, Z[2..B]=0 is t = 2^(B-1)-1 = (1<<(B-1))-1 -> ALL Z_i = 0, so ALL Z_i^Z_j = 0!)
    C_sq = int(sq_ref[-1])  # t_g[-1] = 2^(B-1) - 1 -> Z[1..B] = 0 -> int_sum = 0, half_sum = 0!
    K_const = C_sq + 1
    need_half_one = (K_const % 2 == 0)  # if K_const even, carries = (X + 1) >> 1; if odd, carries = X >> 1!
    M_const = K_const // 2

    c.flip(L_w)
    c0 = c.alloc()[0]
    y = L_w + [c0]  # L+1 bits initially (5 free wires!)

    def row_src(i, width):
        src = []; touched = []
        for e in range(width):
            j = 14 - i - e
            if i < j <= B:
                c.cx(z[i], z[j])
                if i == 1: c.x(z[j])
                src.append(z[j]); touched.append(z[j])
            else:
                src.append(None)
        return src, touched

    def untouch(i, touched):
        for w in reversed(touched):
            if i == 1: c.x(w)
            c.cx(z[i], w)

    # Compress B and h into carry-ins for rows 5, 6, 4, 3, 2, 1!
    # Check each case cleanly:
    # Note: if need_half_one, we add +1 at col -1 (so col -1 has B_list + h_carries + ONE_half)!
    if L_bits == 6:
        assert len(B_list) == 7
        first = xor3(B_list[:3]); second = xor3(B_list[3:6]); odd = first ^ second ^ B_list[6]
    # General clean col -1 compression:
    # Remaining at col -1 after B0, B1 (, B2):
    #   - L=6: 1 bit `odd` (+ 1 const if need_half_one) + h_carries (3 for nh=6, 2 for nh=5, 1 for nh=3)
    #   - L=7: 2 bits `first, second` (+ 1 const if need_half_one) + h_carries (2 for nh=5, 1 for nh=3)
    # Notice: if need_half_one, adding constant 1 to (x0, x1, ...):
    #   - (odd, a, b) + 1 -> maj(odd, a, b) + (odd^a^b) [carry1 = maj(odd,a,b), carry2 = odd^a^b, NO EXTRA AND!!]
    #   - (odd, a) + 1    -> odd | a = maj(odd, a, truth) [1 AND!!]
    #   - (first, second, a) + 1 -> maj(first, second, a) + (first^second^a) [1 AND, 2 carries!]
    #   - (first, second, a, b) + 1 -> maj(a, b, first) + maj(a^b^first, second, truth) [2 ANDs, 2 carries!]
    # CHECK ALL OF THOSE!!

    # Build early rows (row 5 and row 6, plus row 4 if L=7!) with stashing:
    # Stash row 5 (bits 0..3 -> k_stash=4) into c0, absorb in row 6 (bits 0..1, h @4)!
    stash_bits = {pos: c.bit() for pos in range(4, len(y) - 1)} if use_stash else None

    def run_row5_and_row6(cin5, cin6, last_c0_after_6):
        if use_stash:
            src5, t5 = row_src(5, len(y))
            _add_row_stashed(c, src5, y, 4, cin5, stash_bits, mhi, mlo_a, mlo_b)
            untouch(5, t5)
            # Note: caller may erase cin5 temps between row 5 and row 6!
            # So we return a closure or split into two helpers!
        else:
            src5, t5 = row_src(5, len(y))
            _add_row_early(c, src5, y, cin5, mhi, mlo_a, mlo_b, is_last_c0_only=False)
            untouch(5, t5)

    def do_row5(cin5):
        src5, t5 = row_src(5, len(y))
        if use_stash:
            _add_row_stashed(c, src5, y, 4, cin5, stash_bits, mhi, mlo_a, mlo_b)
        else:
            _add_row_early(c, src5, y, cin5, mhi, mlo_a, mlo_b, is_last_c0_only=False)
        untouch(5, t5)

    def do_row6(cin6, is_last_c0):
        src6, t6 = row_src(6, len(y))
        if use_stash:
            _add_row_absorb(c, src6, y, 4, cin6, stash_bits, mhi, mlo_a, mlo_b, is_last_c0_only=is_last_c0)
        else:
            _add_row_early(c, src6, y, cin6, mhi, mlo_a, mlo_b, is_last_c0_only=is_last_c0)
        untouch(6, t6)

    # Extra linear carry-in mask (from +1 at col -1) if any:
    extra_cins = []

    if L_bits == 6:
        b_grps = [B_list[:3], B_list[3:6], [first, second, B_list[6]]]
        # Handle h compression + early rows (row 5 and row 6):
        if nh_keep == 6:
            assert not need_half_one, f"unexpected C_sq={C_sq}"
            # a, b, d, t2, t1 -> need TWO early rows with a, b live!
            # Notice: with use_stash, row 5 runs FIRST with t1 (or t2)!
            # Wait: row 6 (absorb) needs 1 extra wire `h` -> CANNOT run while 3 wires (a, b, t2) are live unless C_fwd=1 (too small)!
            # SO: put `a, b, t2` on row 5 (STASHED! Only needs 2 free wires!), erase t2, cx(b,a), erase b,
            #     wait: then row 6 (absorb) needs `h` + `a^b, d, t1` = 4 wires -> only 1 free wire!
            # INSTEAD: when nh=6 AND use_stash, run row 5 (cin=B0, 1 temp -> 4 free!) -> erase B0 ->
            #          row 6 (absorb h, cin=B1 -> 2 temps -> 3 free!) -> erase B1 ->
            #          WAIT: then t2, t1 would have to run on row 4 (8-bit, only 4 free wires)!
            #          Check! On L=6, max sum after row 5 + row 6 = 83; + row 4 (63+1) = 147 >= 128!
            #          So for L=6 nh=6 with stashing: can we put `t2` on row 5 (STASHED, 3 wires -> 2 free!)
            #          and `t1` on row 6? NO, `h` + `a^b, d, t1` = 4 wires -> 1 free!
            #          Check! Without `h` (non-stashed): row 6 (t2), row 5 (t1).
            #          WITH `h`: compute `a, b` -> `t2` -> row 5 (stashed! 3 wires -> 2 free!) -> erase `t2` ->
            #          wait: if row 5 ran FIRST with `t2`, `c0` holds `c_4` so row 6 MUST run NEXT to absorb `c_4`!
            #          Can `row 6` run with `cin = ONE` (0 temps + `h` = 1 wire -> 4 FREE!) while `a^b` stays alive?!
            #          HOLD ON!! `a` (1 wire) + `h` (1 wire) = ONLY 2 WIRES -> 3 FREE WIRES!!
            #          NO! We'd still need to run `t1` somewhere BEFORE `c1`! (After row 5+6, sum <= 83, no more <128 rows!)
            #          Aha! So for L=6 nh=6: either NO stash, OR row 5 stashes `c_4` with `t2`? No, check `nh=5` and `nh=3` first!
            a = maj(*h[:3]); b = maj(*h[3:])
            va = 1 << a[0]; vb = 1 << b[0]
            t2 = maj(va, vb, odd)
            src6, t6 = row_src(6, len(y))
            _add_row_early(c, src6, y, t2[0], mhi, mlo_a, mlo_b, is_last_c0_only=False)
            untouch(6, t6)
            erase(t2)
            c.cx(b[0], a[0]); erase(b)
            d = maj(xor3(h[:3]), xor3(h[3:]))
            t1 = maj(va ^ odd, 1 << d[0])
            src5, t5 = row_src(5, len(y))
            _add_row_early(c, src5, y, t1[0], mhi, mlo_a, mlo_b, is_last_c0_only=True)
            untouch(5, t5)
            erase(t1); erase(d)
            b = maj(*h[3:]); c.cx(b[0], a[0]); erase(b); erase(a)
            late_cins_mode = "B3_ONE"
        elif nh_keep == 5:
            # EXACT 2-AND h-compression! a = maj(h0..2), b = maj(xor3(h0..2), h3, h4)!
            # Col -1 remaining: (a, b, odd) [+ 1 if need_half_one]!
            #   t2 = maj(a, b, odd) -> runs on row 5 (STASHED! 3 wires -> 2 free!)
            #   if need_half_one: extra carry = a ^ b ^ odd!!
            #   WAIT: a ^ b ^ odd IS STILL LINEAR IN (a, b, odd) -> AFTER erasing t2, cx(b,a), erase(b),
            #   `a` holds `a ^ b` -> XOR `odd` into `a`? Wait: we'd need `b` to erase `a`?
            #   NO! `a ^ b` = maj(h0..2) ^ maj(xor3(h0..2), h3, h4) -> only 1 wire `a` + `h` = 2 wires during row 6!
            #   AND if `need_half_one` is False: NO extra carry at all! (cin6 = None!)
            a = maj(*h[:3])
            b = maj(xor3(h[:3]), h[3], h[4])
            va = 1 << a[0]; vb = 1 << b[0]
            t2 = maj(va, vb, odd)
            do_row5(t2[0])
            erase(t2)
            if need_half_one:
                # Extra carry-in = a ^ b ^ odd! Compute on a wire? Even cleaner: XOR b into a (now a = a^b),
                # erase b (0 T), XOR odd into a (now a = a^b^odd), run row 6 with cin6 = a (only 2 wires: a, h -> 3 free!!),
                # XOR odd back into a, recompute b? No, check if need_half_one is True or False for nh=5!
                c.cx(b[0], a[0]); erase(b)
                lin(a[0], odd)
                do_row6(a[0], is_last_c0=True)
                lin(a[0], odd)
                b = maj(xor3(h[:3]), h[3], h[4]); c.cx(b[0], a[0]); erase(b); erase(a)
            else:
                erase(b); erase(a)
                do_row6(None, is_last_c0=True)
            late_cins_mode = "B3_ONE"
        elif nh_keep == 3:
            # ONLY 1 AND for h: a = maj(h0..2)!
            # Col -1 remaining: (a, odd) [+ 1 if need_half_one] -> t2 = maj(a, odd, truth if need_half_one else 0)!
            a = maj(*h[:3])
            va = 1 << a[0]
            t2 = maj(va, odd, truth if need_half_one else 0)
            do_row5(t2[0])
            erase(t2); erase(a)
            do_row6(None, is_last_c0=True)
            late_cins_mode = "B3_ONE"
        else:
            raise ValueError(nh_keep)

        # Allocate c1 NOW (8-bit!)
        c1 = c.alloc()[0]
        y.append(c1)
        for i, grp in zip([4, 3, 2], b_grps):
            t = maj(*grp)
            src_i, ti = row_src(i, len(y))
            _add_row_full(c, src_i, y, t[0], mhi, mlo_a, is_last_c1=False)
            untouch(i, ti)
            erase(t)
        src1, t1_w = row_src(1, len(y))
        # Note: we want L_bar + I + carries, NO extra +1 unless constant requires it!
        # Wait: in short_compress, sq = 8190 - 2I - B - h//2, so H = (8191 - 2I - B - h//2)>>1 = 4095 - I - ((B+h//2)>>1).
        #Wait: why did short_compress add ONE on row 3?! Because 4095 - L_bar - I - carries:
        # L_bar = 63 - L; 63 - L + I + carries + 1 = 64 - L + I + carries = -(L + 4095 - I - carries) + 4159!
        # Wait: WITHOUT +1, L_bar + I + carries = 63 - L + I + carries = 4158 - (L + H)!
        # Flipping L gives (63 - (63 - L + I + carries)) mod 64 = (L - I - carries) mod 64 = (L + H - 4095) mod 64 = (L + H + 1) mod 64!!
        # AHA!! Adding ONE at col 0 makes it (L + H) mod 64 (matching 4095 + 1 = 4096 = 0 mod 64)!!
        # Let's determine whether we need cin1 = ONE or None from M_const mod 64!!
        cin1 = ONE if ((M_const + (1 << L_bits) - 1) % (1 << L_bits) == 0) else None
        # Wait: let's check exact formula:
        #   If we add `const_add` into L_bar + I + carries:
        #   X = (2^L - 1 - L) + I + carries + const_add
        #   Flipping L gives: (2^L - 1) - X mod 2^L = (L - I - carries - const_add) mod 2^L
        #   We want (L + H) mod 2^L = (L + M_const - I - carries) mod 2^L!
        #   So we need (-const_add) ≡ M_const (mod 2^L) => const_add = (-M_const) mod 2^L!!
        const_add = (-M_const) % (1 << L_bits)
        assert const_add in (0, 1), f"const_add={const_add} (M_const={M_const}, C_sq={C_sq})"
        _add_row_full(c, src1, y, ONE if const_add == 1 else None, mhi, mlo_a, is_last_c1=True)
        untouch(1, t1_w)

    else:
        # L_bits == 7 (B = 13, 7+2 = 9 output bits!)
        assert L_bits == 7 and len(B_list) == 6
        first = xor3(B_list[:3]); second = xor3(B_list[3:6])
        b_grps = [B_list[:3], B_list[3:6]]
        # Max sum of L_bar(127) + row5(15) + row6(3) + row4(63) + 3 carries(3) = 211 < 256!
        # SO ALL THREE (row 5, row 6, row 4) STAY 8-BIT EARLY (BEFORE c1 IS ALLOCATED)!!
        if nh_keep == 5:
            # 5 h-bits -> a = maj(h0..2), b = maj(xor3(h0..2), h3, h4)!
            # Col -1 remaining: (a, b, first, second) [+ 1 if need_half_one]!
            #   t2 = maj(a, b, first) [1 AND]
            #   t1 = maj(a ^ b ^ first, second, truth if need_half_one else 0) [1 AND]
            # Run row 5 STASHED with t2 (3 temps: a, b, t2 -> 2 free!) -> erase t2 ->
            # cx(b, a), erase b -> compute t1 = maj(a ^ first, second, ...) (ONLY 2 temps: a^b, t1 -> 3 free!) ->
            # Run row 6 ABSORBING h with t1 (3 temps: a^b, t1, h -> 2 free!!) -> erase t1 ->
            # Wait: to erase a^b without recomputing b? On L=7 we have ONLY 2 temps (a^b, t1) + h = 3 temps!
            # Wait: if we run row 4 with t1 instead of row 6?
            # YES!! Run row 5 (stashed, cin=t2) -> erase t2, cx(b,a), erase b ->
            # row 6 (absorb h, cin=B0? Wait: a^b + h + B0 = 3 temps -> 2 free, OR erase a^b? Can't erase a^b before t1!)
            # EVEN BETTER: row 5 (stashed, cin=t2) -> erase t2 -> cx(b,a), erase b ->
            # compute t1 (2 temps: a^b, t1) -> row 6 (absorb h, cin=t1: 3 temps a^b, t1, h -> 2 free fwd, 3 rev!) ->
            # erase t1 -> restore b, cx(b,a), erase b, a (wait: recomputing b costs +2 T!).
            # CAN WE AVOID RECOMPUTING b ON L=7 nh=5?!
            # YES!! Check! On L=7, during row 5 (stashed @4, only 5 wires!), `NW.fwd` only needs 2 free wires.
            # During row 6 (not stashed), `a, b, t1` = 3 wires -> 2 free wires!
            # Look! If we DO NOT erase b before t1:
            #   a, b, t1 = ONLY **THREE** WIRES (because there is NO `d` for nh=5!!)!!
            #   OMG!! FOR nh=5 THERE IS NO `d`!!
            #   SO `a, b, t1` IS ONLY **3 WIRES**, NOT 4 WIRES!!
            #   Check!
            #   1. Compute a, b -> t2 = maj(a, b, first) [3 wires -> 2 free!]
            #   2. Run row 5 (STASHED! needs 2 free!) with t2 -> erase t2! [2 wires: a, b!]
            #   3. Compute t1 = maj(a ^ b ^ first, second, ...) [3 wires: a, b, t1 -> 2 free!]
            #   4. Run row 4? No, c0 has stashed c_4 from row 5, so row 6 MUST run before row 4!
            #      If row 6 runs with h + a, b, t1 -> 4 wires -> 1 free!
            #      INSTEAD: run row 4 FIRST (no stash!) with t2 [3 wires -> 2 free!], erase t2,
            #      run row 5 (STASHED!) with t1 [3 wires: a, b, t1 -> 2 free!], erase t1, erase b, erase a [0 temps -> 5 FREE!!],
            #      run row 6 (ABSORB h!) with cin = None [ONLY 1 wire h -> 4 FREE!!]!!
            #   WAIT A SECOND!! CHECK THAT!!
            #   1. row 4 (cin=t2): max 127 + 63 + 1 = 191 < 256! (8-bit! 3 wires a,b,t2 -> 2 free!)
            #   2. row 5 (STASHED? Wait: row 4 ALREADY touched bits 4,5,6, so c0 is ALREADY nonzero!
            #      Can't stash into c0 if c0 is nonzero!)
            #   OK, flip order!
            #   1. row 5 (STASHED! cin=None, 0 temps -> 5 free! Forward = 4.0 T, Reverse C_rev=6 -> 6.0 T!)
            #   2. row 6 (ABSORB h! cin=B0, 2 temps h,B0 -> 3 free!) -> erase B0, h! [0 temps -> 5 FREE!]
            #   3. NOW a, b, t2 on row 4 (8-bit! 127+15+3+63+2 = 210 < 256!! 3 wires -> 2 free!), erase t2 ->
            #      WAIT: where does t1 go?! Row 3 is 9-bit (c1 allocated -> 4 free, so a,b,t1 = 3 wires leaves 1 free!).
            #   AHA!! Look how easy: swap step 2 and 3? No, row 6 must follow row 5!
            #   What if row 5 (stashed, cin=t2: 3 wires -> 2 free!), erase t2, row 6 (absorb h, cin=None: a,b,h = 3 wires -> 2 free!!),
            #   then t1 = maj(a^b^first, second, ...) -> row 4 (a,b,t1 = 3 wires -> 2 free!!) -> erase t1, b, a!!
            #   **BINGO!! GENIUS!! CHECK EVERY SINGLE WIRE COUNT:**
            #     - a, b, t2 (3 wires) -> row 5 STASHED (needs 2 free: 5-3=2 OK!) -> erase t2 (2 wires: a, b!)
            #     - row 6 ABSORB h (cin=None, 3 wires: a, b, h -> 5-3=2 OK!) -> h measured (2 wires: a, b!)
            #     - t1 (3 wires: a, b, t1) -> row 4 (8-bit! 5-3=2 OK!) -> erase t1, b, a (0 wires -> 5 FREE!)
            #     - ZERO b-recompute!! ZERO extra ANDs!! STASHING ACTIVE (-3.0 T)!! ALL 3 EARLY ROWS 8-BIT!!
            a = maj(*h[:3])
            b = maj(xor3(h[:3]), h[3], h[4])
            va = 1 << a[0]; vb = 1 << b[0]
            t2 = maj(va, vb, first)
            do_row5(t2[0])
            erase(t2)
            do_row6(None, is_last_c0=False)
            t1 = maj(va ^ vb ^ first, second, truth if need_half_one else 0)
            src4, t4 = row_src(4, len(y))
            _add_row_early(c, src4, y, t1[0], mhi, mlo_a, mlo_b, is_last_c0_only=True)
            untouch(4, t4)
            erase(t1); erase(b); erase(a)
        elif nh_keep == 3:
            # ONLY 1 AND for h: a = maj(h0..2)!
            # Col -1 remaining: (a, first, second) [+ 1 if need_half_one]:
            #   t2 = maj(a, first, second) [1 AND]
            #   if need_half_one: extra carry = a ^ first ^ second!
            a = maj(*h[:3])
            va = 1 << a[0]
            t2 = maj(va, first, second)
            do_row5(t2[0])
            erase(t2)
            if need_half_one:
                # cin for row 6 = a ^ first ^ second (only 2 wires: a, h -> 3 free!)
                lin(a[0], first ^ second)
                do_row6(a[0], is_last_c0=False)
                lin(a[0], first ^ second)
                erase(a)
            else:
                erase(a)
                do_row6(None, is_last_c0=False)
            # Row 4 (8-bit, cin=None -> 5 free wires!!)
            src4, t4 = row_src(4, len(y))
            _add_row_early(c, src4, y, None, mhi, mlo_a, mlo_b, is_last_c0_only=True)
            untouch(4, t4)
        else:
            raise ValueError(nh_keep)

        # Allocate c1 NOW (9-bit!) -> ONLY 3 rows (row 3, row 2, row 1)!
        c1 = c.alloc()[0]
        y.append(c1)
        for i, grp in zip([3, 2], b_grps):
            t = maj(*grp)
            src_i, ti = row_src(i, len(y))
            _add_row_full(c, src_i, y, t[0], mhi, mlo_a, is_last_c1=False)
            untouch(i, ti)
            erase(t)
        const_add = (-M_const) % (1 << L_bits)
        assert const_add in (0, 1), f"const_add={const_add} (M_const={M_const}, C_sq={C_sq})"
        src1, t1_w = row_src(1, len(y))
        _add_row_full(c, src1, y, ONE if const_add == 1 else None, mhi, mlo_a, is_last_c1=True)
        untouch(1, t1_w)

    # Final Clifford fixup so y = L_w + [c0, c1] == (L + H_sq) mod 2^(L+2)!
    # Check: before fixup, y = ((2^L - 1 - L) + I + carries + const_add) mod 2^(L+2)
    #   = (2^L - 1 + M_const + const_add - (L + H_sq)) mod 2^(L+2)!
    # Let K_shift = (M_const + const_add) >> L  (mod 4)!
    #   Then y_lo = (2^L - 1) - ((L + H_sq) mod 2^L) -> c.flip(L_w) gives (L + H_sq) mod 2^L!
    #   And y_hi = (K_shift - ((L + H_sq) >> L)) mod 4!
    #   To get ((L + H_sq) >> L) mod 4:
    #     1) Negate y_hi mod 4: c.cx(c0, c1) -> now y_hi = (((L+H_sq)>>L) - K_shift) mod 4!
    #     2) Add K_shift mod 4 to (c0, c1) using 0-T Clifford!
    c.flip(L_w)
    c.cx(c0, c1)
    k_add = ((M_const + const_add) >> L_bits) & 3
    if k_add == 1:
        c.cx(c0, c1); c.x(c0)
    elif k_add == 2:
        c.x(c1)
    elif k_add == 3:
        c.x(c0); c.cx(c0, c1)

    return c, y, sq_ref


def test_cfg(L_bits, nh_keep, use_stash=True):
    c, y, sq_ref = build_square_opt(L_bits, nh_keep, use_stash=use_stash)
    rev = c.rev(c.ops)
    fwd_t = c.toffolis_exp(c.ops)
    rev_t = c.toffolis_exp(rev)
    tot_t = fwd_t + rev_t
    B = 20 - L_bits
    half_n = 1 << (B - 1)
    # Verify on 65536 stratified + extreme P (and full 2^20 on quick sweep):
    p = np.r_[np.arange(-(1 << 19), -(1 << 19) + 16384),
              np.arange(-16384, 16384),
              np.arange((1 << 19) - 16384, 1 << 19)].astype(np.int64)
    s = core.K.Sim(len(p), 35, seed=12345 + L_bits * 100 + nh_keep)
    s.set_word(range(20), p)
    s.set_word(range(20, 29), (p * 617 + 37) & 511)
    init = s.q.copy()
    s.run(c.ops)
    obs = s.get_word(y)
    H_sq = (sq_ref[(p >> L_bits) + half_n] + 1) >> 1
    exp = ((p & ((1 << L_bits) - 1)) + H_sq) & ((1 << (L_bits + 2)) - 1)
    if not np.array_equal(obs, exp):
        ix = np.flatnonzero(obs != exp)[:5]
        raise AssertionError(f"MISMATCH L={L_bits} nh={nh_keep}: p={p[ix]} obs={obs[ix]} exp={exp[ix]} diff={(obs[ix]-exp[ix])&( (1<<(L_bits+2))-1 )}")
    assert np.array_equal(init[L_bits:29], s.q[L_bits:29]) and not s.q[c.free].any()
    s.run(rev)
    assert np.array_equal(s.q, init) and not s.sign.any(), f"Rev fail! sign={s.sign.sum()}"
    c.ops.extend(rev)
    tmp_kmx = OUT_DIR / f"_tmp_sq_L{L_bits}_h{nh_keep}_s{int(use_stash)}.kmx"
    tmp_kmx.write_bytes(core.K.kmx_text(c, list(range(29))).encode())
    aud = audit_kmx(tmp_kmx)
    assert abs(aud["expected"] - tot_t) < 1e-9, (aud["expected"], tot_t)
    tmp_kmx.unlink()
    row_str = " ".join(f"({r[6]:.1f}+{r[7]:.2f})" for r in c.rows)
    print(f"PASS L={L_bits} ({L_bits}+2) nh={nh_keep} stash={int(use_stash)} | peak={c.peak} | fwd={fwd_t:5.2f} rev={rev_t:5.2f} TOT={tot_t:6.2f} T | rows: {row_str}", flush=True)


if __name__ == "__main__":
    for cfg in [
        (6, 6, False),
        (6, 5, False),
        (6, 5, True),
        (6, 3, True),
        (7, 5, False),
        (7, 5, True),
        (7, 3, True),
    ]:
        test_cfg(*cfg)
