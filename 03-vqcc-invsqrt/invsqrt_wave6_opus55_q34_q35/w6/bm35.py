# SPDX-License-Identifier: Apache-2.0
"""Q35 main division (record-like, m = 7): a 24-wire head, then the top stored digit leaves the field.

Width ledger of the forward main division at 35 wires:
  head (rows 18..14): 24 field + 7 divisor + 3 scale + 1 implicit-sign temporary = 35, rows as Cuccaro chains that
      carry in the divisor wires (astra's 35-wire head, unchanged);
  row 13: 24 field + 7 + 3 = 34, again a Cuccaro chain (its control, the sign of R_14, needs the full 24-bit field:
      on all x it is not a function of the divisor and R_14 mod 2^23);
  after row 13 the digit ~y21 on reg[23] is a function of (v, ~y20) on every legal x, so it is measured away and
      rebuilt on the way back; rows 12..0 then run on 23 field wires with two clean carry wires (35);
  optionally (drop20) ~y20 leaves after row 12 too, giving the body a third carry wire.
The tapered tail is astra's 36-wire tail (two carries suffice there).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'base_astra'))
sys.path.insert(0, HERE)

from core import ONE, plus, row  # noqa: E402
import bm  # noqa: E402
import narrow35 as N35  # noqa: E402
import early  # noqa: E402
from program import via, program  # noqa: E402


def emit_y21(c, w, v, nxt, borrow):
    """w ^= ~y21 from (v6..v1, ~y20) with the 6-AND program w22 (vendor, V155 lineage; astra's bm.restore)."""
    c.x(nxt)
    via(c, v[::-1][:6] + [nxt], w, program("w22"), borrow)
    c.x(nxt)
    c.x(w)


def head35(c, U, v):
    """astra's Q35 head (narrow35.main35, rows 18..14), unchanged. Returns reg (24 wires) and src."""
    c.tag("BM_HEAD")
    reg = U + c.alloc(4)
    for t in reg[len(U):]:
        c.cx(U[-1], t)
    src = [ONE] + v + [ONE]
    for t in (18, 17):
        win = reg[t:]
        c.flip(win)
        bm.dirty(c, src, win)
        c.flip(win)
    c.owed = {14: c.bit()}
    s = c.alloc()[0]
    for t in (16, 15, 14):
        inp = {f"v{i}": v[i] for i in range(6, 2, -1)}
        inp[f"r{t}"] = reg[23]
        N35.toggle(c, s, [f"s{t}"] + ([f"s{t + 1}"] if t < 16 else []), inp, reg[:6])
        win = reg[t:]
        for w in win:
            c.xor(w, ONE, s)
        bm.dirty(c, src, win)
        for w in win:
            c.xor(w, ONE, s)

    def rebuild():
        inp = {f"v{i}": v[i] for i in range(6, 1, -1)}
        inp["r13"] = reg[23]
        N35.toggle(c, s, ["s14"], inp, reg[:6])
        c.z(s, c.owed[14])
        c.neg(c.owed[14])

    c.erase_later(s, rebuild)
    return reg, src


def dirty_row(c, s, src, win):
    for w in win:
        c.xor(w, ONE, s)
    bm.dirty(c, src, win)
    for w in win:
        c.xor(w, ONE, s)


def drop_digit(c, name, w, v, nxt, dirty):
    """Measure the digit wire w away now; rebuild it from (v, nxt) on the way back. The endpoint re-measures a
    rebuilt copy into c.owed[name], whose phase the same rebuild pays."""
    c.owed[name] = c.bit()

    def rebuild():
        early.emit_digit(c, name, w, v, nxt, dirty)
        c.z(w, c.owed[name])

    c.erase_later(w, rebuild)


def tail36(c, reg, src):
    """astra's tapered tail (bm.mainstage), seven rows on the low window."""
    c.tag("BM_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2:
            ref = s
        low = int(j == 7)
        win = reg[low: 10 - j]
        sub = src[j + low:]
        for w in win:
            c.xor(w, ONE, s)
        if j in (3, 4):
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            plus(c, [a] + sub, [b] + win, s)
            c.xor(s, a, ref)
            c.xor(b, s, ref)
        elif j == 5:
            a, b = src[j - 2], src[j - 1]
            c.xor(a, s, ref)
            plus(c, [ONE] + sub, [b] + win, a)
            c.xor(b, ONE, a)
            c.xor(a, s, ref)
        else:
            if j == 2:
                c.x(s)
            plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2:
                c.x(s)
        for w in win:
            c.xor(w, ONE, s)


def main_w6(c, U, v, drop20=False):
    reg, src = head35(c, U, v)
    c.tag("BM")
    # row 13 on the full field: no clean wires for carries, Cuccaro chain in the divisor wires
    dirty_row(c, reg[23], src, reg[13:23])
    # ~y21 (reg[23]) = f(v, ~y20 = reg[22]) on every legal x
    drop_digit(c, 'y21', reg[23], v, reg[22], reg[:6])
    row(c, reg[22], src, reg[12:22])
    if drop20:
        drop_digit(c, 'y20', reg[22], v, reg[21], reg[:6])
    for t in range(11, -1, -1):
        row(c, reg[t + 10], src, reg[t: t + 10])
    tail36(c, reg, src)
    return reg


def restore_digits(c, reg, v, drop20=False):
    """Endpoint entry: put the dropped digits back on their wires (they are zero now)."""
    c.reclaim([reg[23]] + ([reg[22]] if drop20 else []))
    if drop20:
        early.emit_digit(c, 'y20', reg[22], v, reg[21], reg[:6])
    early.emit_digit(c, 'y21', reg[23], v, reg[22], reg[:6])


def release_digits(c, reg, drop20=False):
    """Endpoint exit: measure the rebuilt digits into the owed bits; the main-division undo pays their phase."""
    c.ops.append(("HMR", reg[23], c.owed['y21']))
    c.free_([reg[23]])
    if drop20:
        c.ops.append(("HMR", reg[22], c.owed['y20']))
        c.free_([reg[22]])
