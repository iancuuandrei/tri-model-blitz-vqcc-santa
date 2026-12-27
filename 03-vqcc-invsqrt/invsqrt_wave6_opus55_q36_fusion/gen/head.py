# SPDX-License-Identifier: Apache-2.0
"""Main-division head on a 24-wire field with the running sign on the top wire.

The non-restoring rows t = 18..14 of N = 2^27 + U divided by d = 257 + 2v are run on the remainder
modulo 2^23 (wires 0..22). Wire 23 holds the true sign of the remainder. Before row 14 the remainder
needs up to 27 bits, but its sign is a function of the divisor and bit 22 of the stored residue, so
the field never needs a 25th wire. After row 14 |V| < 2^23 and wire 23 is the ordinary two's
complement sign bit, which is the input format of the regular rows.

Per row: a framed adder on wires t..22 with the two free carry wires, then the sign wire is
toggled by delta_t = sign(V_{t+1}) xor sign(V_t), a Boolean function of v and bit 22 of the new
residue. The same function toggles it back in the reverse pass, so the forward and inverse halves
use identical gates. Rows 18 and 17 always subtract. The quotient digits of rows 16..14 are never
stored on a wire of their own.
"""

from core import *
import invsqrt_fw_chiprog as CP
import json

PROGS = {}


def load_programs(folder):
    for name in ("init16", "delta16", "delta15", "delta14", "s14given", "s15given"):
        f = folder / f"prog_{name}.json"
        if f.exists():
            PROGS[name] = json.loads(f.read_text())


def emit_into(c, prog, ins, target):
    """target ^= prog(ins) for a zero target (accumulator schedules may use the target as a temporary)."""
    n = len(ins)
    budget = len(c.free)
    sched = CP.schedule_acc(prog, n, budget)
    if sched is not None:
        CP.emit_acc(c, prog, ins, [target], budget, sched=sched)
        return
    sched = CP.schedule(prog, n, budget)
    assert sched is not None, ("no schedule", budget)
    CP.emit(c, prog, ins, [target], budget, sched=sched)


def plain_emit(c, prog, ins, t):
    """Test-only emitter: every gate on its own fresh wire, erased in reverse order."""
    n = len(ins)
    wires = list(ins)

    def val(form):
        # put the XOR of a form on its first member, return (carrier, others)
        car = form[0]
        for x in form[1:]:
            c.cx(wires[x], wires[car])
        return car

    def unval(form):
        car = form[0]
        for x in reversed(form[1:]):
            c.cx(wires[x], wires[car])

    made = []
    for g in prog["gates"]:
        L = [x for x in g["left"] if x not in g["right"]] + [x for x in g["left"] if x in g["right"]]
        R = [x for x in g["right"] if x not in g["left"]] + [x for x in g["right"] if x in g["left"]]
        a, b = val(L), val(R)
        w = c.and_compute(wires[a], wires[b])
        unval(R); unval(L)
        wires.append(w)
        made.append((L, R, w))
    for x in prog["outputs"][0]:
        if x == -1:
            c.x(t)
        else:
            c.cx(wires[x], t)
    for L, R, w in reversed(made):
        a, b = val(L), val(R)
        c.and_erase(wires[a], wires[b], w)
        unval(R); unval(L)


def head24(c, U, v):
    """U: 20 wires (two's complement), v: 7 divisor wires. Returns the 24-wire field holding V_14."""
    if not PROGS:
        load_programs(ROOT / "analysis" / "head")
    ext = c.alloc(4)
    reg = list(U) + ext
    for w in ext[:3]:
        c.cx(U[19], w)
    s = ext[3]
    c.owed = {15: c.bit(), 14: c.bit()}
    d = [ONE] + list(v) + [ONE]
    inputs = list(v[::-1]) + [reg[22]]

    def toggle(name):
        prog = PROGS[name]
        if len(prog["gates"]) > 6 or CP.schedule(prog, len(inputs), len(c.free)) is None:
            return plain_emit(c, prog, inputs, s)
        sched = CP.schedule(prog, len(inputs), len(c.free))
        assert sched is not None, (name, len(c.free))
        CP.emit(c, prog, inputs, [s], len(c.free), sched=sched)

    def owe(key):
        # Forward: nothing. Reverse: the sign wire holds not(y) for the digit END measured with c.owed[key].
        pos = len(c.ops)

        def rev():
            c.z(s, c.owed[key])
            c.neg(c.owed[key])

        c.install(pos, rev)

    row(c, None, d[:5], reg[18:23])
    row(c, None, d[:6], reg[17:23])
    toggle("init16")
    row(c, s, d[:7], reg[16:23])
    toggle("delta16")
    owe(15)
    row(c, s, d[:8], reg[15:23])
    toggle("delta15")
    owe(14)
    row(c, s, d[:9], reg[14:23])
    if "s14given" in PROGS and "s15given" in PROGS:
        # last head row: build sign(V_14) on a fresh wire from (v6..v1, bit 22, sign(V_15)), then measure the old
        # sign wire away; the reverse pass rebuilds sign(V_15) from (v6..v2, bit 22, sign(V_14)) and repays.
        a = c.alloc()[0]
        emit_into(c, PROGS["s14given"], list(v[::-1][:6]) + [reg[22], s], a)
        old = s
        c.erase_later(old, lambda: emit_into(c, PROGS["s15given"], list(v[::-1][:5]) + [reg[22], a], old))
        reg[23] = a
    else:
        toggle("delta14")
    return reg
